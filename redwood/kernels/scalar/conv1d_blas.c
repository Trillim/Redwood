#include "common.h"
#include <limits.h>
#include <stdatomic.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef struct {
    size_t channels, length, outputs, stride, output_length;
    uint32_t input_dtype, weight_dtype, bias_dtype, output_dtype;
} Parameters;

typedef void (*Sgemm)(int, int, int, int, int, int, float, const float *, int,
                      const float *, int, float, float *, int);
static Sgemm sgemm;
static atomic_uint blas_state;

#ifdef __APPLE__
static unsigned (*get_threading)(void);
static int (*set_threading)(unsigned);
#endif

static bool initialize_blas(void) {
    if (atomic_load_explicit(&blas_state, memory_order_acquire) == 2) {
        return sgemm != NULL;
    }
    unsigned expected = 0;
    if (atomic_compare_exchange_strong_explicit(&blas_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
#ifdef __APPLE__
        static const char *const names[] = {"/System/Library/Frameworks/Accelerate.framework/Accelerate"};
#elif defined(_WIN32)
        static const char *const names[] = {"libopenblas.dll", "openblas.dll"};
#else
        static const char *const names[] = {"libopenblas.so.0", "libopenblas.so"};
#endif
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
#ifdef _WIN32
            HMODULE library = LoadLibraryA(names[i]);
            FARPROC address = library ? GetProcAddress(library, "cblas_sgemm") : NULL;
#else
            void *library = dlopen(names[i], RTLD_LOCAL | RTLD_LAZY);
            void *address = library ? dlsym(library, "cblas_sgemm") : NULL;
#endif
            if (!library) {
                continue;
            }
#ifdef __APPLE__
            void *modern = dlsym(library, "cblas_sgemm$NEWLAPACK");
            if (modern != NULL) {
                address = modern;
            }
            void *getter = dlsym(library, "BLASGetThreading");
            void *setter = dlsym(library, "BLASSetThreading");
            memcpy(&get_threading, &getter, sizeof(get_threading));
            memcpy(&set_threading, &setter, sizeof(set_threading));
#endif
            if (address != NULL) {
                _Static_assert(sizeof(sgemm) == sizeof(address), "function pointer size");
                memcpy(&sgemm, &address, sizeof(sgemm));
                break;
            }
#ifdef _WIN32
            FreeLibrary(library);
#else
            dlclose(library);
#endif
        }
        atomic_store_explicit(&blas_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&blas_state, memory_order_acquire) != 2) {
            atomic_signal_fence(memory_order_acquire);
        }
    }
    return sgemm != NULL;
}

typedef struct {
    void *output;
    const void *input;
    const float *weight, *bias;
    float *scratch;
    const Parameters *p;
    const RedwoodKernelContext *context;
    size_t tile_positions;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((p->input_dtype != REDWOOD_FP32 && p->input_dtype != REDWOOD_BF16) ||
        p->weight_dtype != REDWOOD_FP32 || p->bias_dtype != REDWOOD_FP32 ||
        (p->output_dtype != REDWOOD_FP32 && p->output_dtype != REDWOOD_BF16) ||
        (p->stride != 1 && p->stride != 2) ||
        p->length < 128 || p->length > INT_MAX ||
        p->channels < 16 || p->channels > INT_MAX / 3 ||
        p->outputs < 16 || p->outputs > INT_MAX ||
        p->output_length != (p->length - 1) / p->stride + 1 ||
        p->channels > SIZE_MAX / sizeof(float) / p->length ||
        p->outputs > SIZE_MAX / sizeof(float) / (p->channels * 3) ||
        p->outputs > SIZE_MAX / sizeof(float) / p->output_length) {
        return REDWOOD_ERROR;
    }
    size_t row_count = p->channels * 3 + (p->output_dtype == REDWOOD_BF16 ? p->outputs : 0);
    if (row_count > (32 * 1024 * 1024 / sizeof(float)) / p->output_length || !initialize_blas()) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->channels * p->length * redwood_itemsize(p->input_dtype);
    inputs[1] = p->outputs * p->channels * 3 * sizeof(float);
    inputs[2] = p->outputs * sizeof(float);
    outputs[0] = p->outputs * p->output_length * redwood_itemsize(p->output_dtype);
    *scratch = p->output_length * row_count * sizeof(float);
    return REDWOOD_OK;
}

static void pack_row(const Task *task, size_t channel, size_t first, size_t count, float *restrict row) {
    const Parameters *p = task->p;
    size_t base = channel * p->length;
    if (p->input_dtype == REDWOOD_FP32 && p->stride == 1) {
        memcpy(row, (const float *)task->input + base + first, count * sizeof(float));
        return;
    }
    if (p->input_dtype == REDWOOD_FP32) {
        const float *data = (const float *)task->input + base + first;
        for (size_t i = 0; i < count; ++i) {
            row[i] = data[i * 2];
        }
    } else {
        const uint16_t *data = (const uint16_t *)task->input + base + first;
        if (p->stride == 1) {
            for (size_t i = 0; i < count; ++i) {
                row[i] = redwood_bf16(data[i]);
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                row[i] = redwood_bf16(data[i * 2]);
            }
        }
    }
}

static void multiply(const Task *task, const float *columns, size_t count, float *output, size_t leading) {
    const Parameters *p = task->p;
#ifdef __APPLE__
    unsigned previous = 1;
    bool restore = false;
    if (get_threading != NULL && set_threading != NULL) {
        previous = get_threading();
        restore = previous != 1 && set_threading(1) == 0;
    }
#endif
    int width = (int)(p->channels * 3);
    sgemm(101, 111, 111, (int)p->outputs, (int)count, width, 1.0f,
          task->weight, width, columns, (int)count, 0.0f, output, (int)leading);
#ifdef __APPLE__
    if (restore) {
        (void)set_threading(previous);
    }
#endif
}

static RedwoodStatus convolve(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t first = 1 + tile * task->tile_positions;
    /* Exclude padding so an omitted input never multiplies an infinite weight. */
    size_t end = p->output_length - ((p->length - 1) % p->stride == 0);
    size_t count = end - first < task->tile_positions ? end - first : task->tile_positions;
    size_t rows = p->channels * 3;
    if (p->output_dtype == REDWOOD_BF16) {
        rows += p->outputs;
    }
    float *columns = task->scratch + first * rows;
    for (size_t channel = 0; channel < p->channels; ++channel) {
        if ((channel & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t k = 0; k < 3; ++k) {
            pack_row(task, channel, first * p->stride + k - 1, count,
                     columns + (channel * 3 + k) * count);
        }
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t leading = p->output_length;
    float *result;
    if (p->output_dtype == REDWOOD_FP32) {
        result = (float *)task->output + first;
    } else {
        result = columns + p->channels * 3 * count;
        leading = count;
    }
    multiply(task, columns, count, result, leading);
    for (size_t output = 0; output < p->outputs; ++output) {
        if ((output & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float *row = result + output * leading;
        float bias = task->bias[output];
        if (p->output_dtype == REDWOOD_FP32) {
            for (size_t i = 0; i < count; ++i) {
                row[i] += bias;
            }
        } else {
            uint16_t *restrict dest = (uint16_t *)task->output + output * p->output_length + first;
            for (size_t i = 0; i < count; ++i) {
                dest[i] = redwood_to_bf16(row[i] + bias);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus convolve_edges(void *opaque, size_t output_block, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t start = output_block * 8;
    size_t end = p->outputs - start < 8 ? p->outputs : start + 8;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    bool last_is_edge = (p->length - 1) % p->stride == 0;
    for (size_t output = start; output < end; ++output) {
        float first = 0, last = 0;
        for (size_t channel = 0; channel < p->channels; ++channel) {
            if ((channel & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t base = channel * p->length;
            const float *weight = task->weight + (output * p->channels + channel) * 3;
            first += weight[1] * redwood_load(task->input, base, p->input_dtype).f;
            first += weight[2] * redwood_load(task->input, base + 1, p->input_dtype).f;
            if (last_is_edge) {
                last += weight[0] * redwood_load(task->input, base + p->length - 2, p->input_dtype).f;
                last += weight[1] * redwood_load(task->input, base + p->length - 1, p->input_dtype).f;
            }
        }
        size_t offset = output * p->output_length;
        RedwoodValue value = {.f = first + task->bias[output]};
        redwood_store(task->output, offset, p->output_dtype, value);
        if (last_is_edge) {
            value.f = last + task->bias[output];
            redwood_store(task->output, offset + p->output_length - 1, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_conv1d_blas(void *const *outputs, const void *const *inputs, void *scratch,
                                                       const void *parameters, const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!initialize_blas()) {
        return REDWOOD_ERROR;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t interior = p->output_length - 1 - ((p->length - 1) % p->stride == 0);
    size_t per_worker = interior / pool->worker_count + (interior % pool->worker_count != 0);
    size_t tile = (per_worker + 15) / 16 * 16;
    if (tile > 512) {
        tile = 512;
    }
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context, tile};
    RedwoodStatus status = pool->run(pool->context, (interior + tile - 1) / tile, convolve, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, (p->outputs + 7) / 8, convolve_edges, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_conv1d_blas_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _conv1d\n"
           "def bind(c):\n"
           "    p = _conv1d(c)\n"
           "    x, weight, bias = (c.inputs[name] for name in ('x', 'weight', 'bias'))\n"
           "    if weight.dtype != 'fp32' or bias.dtype != 'fp32':\n"
           "        raise ValueError('BLAS Conv1D requires FP32 weights and bias')\n"
           "    if any(dim.op != 'const' for dim in (*x.shape, *weight.shape)):\n"
           "        raise ValueError('BLAS Conv1D requires fixed channels and length')\n"
           "    if x.shape[0].value < 16 or x.shape[1].value < 128 or weight.shape[0].value < 16:\n"
           "        raise ValueError('BLAS Conv1D requires a larger input and output')\n"
           "    return p\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, kernel: tuple[int, ...] = (3,), stride = 1, "
           "padding = 1, dilation = 1, groups: int = 1, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    result = Conv(x, weight, bias=bias, kernel=kernel, stride=stride, padding=padding, "
           "dilation=dilation, groups=groups)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_conv1d_blas_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"stride", "size_t", offsetof(Parameters, stride), NULL},
        {"output_length", "size_t", offsetof(Parameters, output_length), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        3, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_conv1d_blas_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_PLATFORM_BLAS
    };
    return &caps;
}
