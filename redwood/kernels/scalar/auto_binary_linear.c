#include "common.h"
#include <stdatomic.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

enum { WEIGHT_GROUP = 128, ACTIVATION_GROUP = 32, ROWS = 4, COLUMNS = 16 };

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype, input_dtype;
} Parameters;

typedef struct {
    const void *input;
    const uint8_t *weight;
    void *output;
    int8_t *codes;
    float *scales;
    size_t activation_groups;
    atomic_bool ordinary;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static size_t ceil_div(size_t n, size_t d) {
    return n / d + (n % d != 0);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (p->weight_dtype != REDWOOD_GRP_BINARY || !redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    size_t in_bytes = redwood_itemsize(p->input_dtype), out_bytes = redwood_itemsize(p->output_dtype);
    if ((p->width && p->tokens > SIZE_MAX / p->width / in_bytes) ||
        p->tokens > SIZE_MAX / p->outputs / out_bytes ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    size_t count = p->tokens * p->width;
    size_t groups = ceil_div(p->width, ACTIVATION_GROUP);
    if (count > SIZE_MAX - 3 ||
        (groups && p->tokens > (SIZE_MAX - ((count + 3) & ~(size_t)3)) / sizeof(float) / groups)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = count * in_bytes;
    outputs[0] = p->tokens * p->outputs * out_bytes;
    *scratch = ((count + 3) & ~(size_t)3) + p->tokens * groups * sizeof(float);
    return REDWOOD_OK;
}

static RedwoodStatus prepare_row(void *opaque, size_t row, size_t worker) {
    (void)worker;
    Task *task = opaque;
    const Parameters *p = task->p;
    for (size_t group = 0; group < task->activation_groups; ++group) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t first = group * ACTIVATION_GROUP;
        size_t end = p->width - first < ACTIVATION_GROUP ? p->width : first + ACTIVATION_GROUP;
        float maximum = 0.0f;
        for (size_t k = first; k < end; ++k) {
            float x = redwood_load(task->input, row * p->width + k, p->input_dtype).f;
            if (!isfinite(x)) {
                atomic_store_explicit(&task->ordinary, false, memory_order_relaxed);
                return REDWOOD_OK;
            }
            maximum = fmaxf(maximum, fabsf(x));
        }
        /* Q8_0 rounds codes with the FP32 step and accumulates with its FP16 value. */
        float step = maximum / 127.0f;
        uint16_t bits = redwood_to_fp16(step);
        if (bits == 0x7c00 || (maximum != 0.0f && bits == 0)) {
            atomic_store_explicit(&task->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
        float inverse = step != 0.0f ? 1.0f / step : 0.0f;
        task->scales[row * task->activation_groups + group] = redwood_fp16(bits);
        for (size_t k = first; k < end; ++k) {
            float x = redwood_load(task->input, row * p->width + k, p->input_dtype).f * inverse;
            float magnitude = fabsf(x);
            int32_t code = (int32_t)magnitude;
            float fraction = magnitude - (float)code;
            if (fraction > 0.5f || (fraction == 0.5f && (code & 1))) {
                ++code;
            }
            task->codes[row * p->width + k] = (int8_t)(x < 0.0f ? -code : code);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = ceil_div(p->outputs, COLUMNS);
    size_t row = index / tiles * ROWS, first = index % tiles * COLUMNS;
    size_t rows = p->tokens - row < ROWS ? p->tokens - row : ROWS;
    size_t end = p->outputs - first < COLUMNS ? p->outputs : first + COLUMNS;
    size_t groups = ceil_div(p->width, WEIGHT_GROUP);
    bool ordinary = atomic_load_explicit(&task->ordinary, memory_order_relaxed);
    for (size_t column = first; column < end; ++column) {
        float totals[ROWS] = {0};
        if (ordinary) {
            for (size_t g = 0; g < groups; ++g) {
                if (task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float partial[ROWS] = {0};
                size_t first_group = g * (WEIGHT_GROUP / ACTIVATION_GROUP);
                size_t last_group = first_group + WEIGHT_GROUP / ACTIVATION_GROUP;
                if (last_group > task->activation_groups) {
                    last_group = task->activation_groups;
                }
                for (size_t a = first_group; a < last_group; ++a) {
                    size_t begin = a * ACTIVATION_GROUP;
                    size_t last = p->width - begin < ACTIVATION_GROUP ? p->width : begin + ACTIVATION_GROUP;
                    int32_t sums[ROWS] = {0};
                    for (size_t k = begin; k < last; ++k) {
                        size_t byte = (column * groups + g) * 16 + (k % WEIGHT_GROUP) / 8;
                        int32_t sign = (task->weight[byte] >> (7 - k % 8)) & 1 ? 1 : -1;
                        for (size_t r = 0; r < rows; ++r) {
                            sums[r] += sign * task->codes[(row + r) * p->width + k];
                        }
                    }
                    for (size_t r = 0; r < rows; ++r) {
                        partial[r] += (float)sums[r] * task->scales[(row + r) * task->activation_groups + a];
                    }
                }
                uint16_t bits;
                size_t block = column * groups + g;
                memcpy(&bits, task->weight + p->outputs * groups * 16 + block * 2, sizeof(bits));
                float scale = redwood_bf16(bits);
                for (size_t r = 0; r < rows; ++r) {
                    totals[r] += partial[r] * scale;
                }
            }
        } else {
            for (size_t k = 0; k < p->width; ++k) {
                if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float w = redwood_packed_read_float(task->weight, column * p->width + k,
                    p->weight_dtype, p->outputs, p->width);
                for (size_t r = 0; r < rows; ++r) {
                    float x = redwood_load(task->input, (row + r) * p->width + k, p->input_dtype).f;
                    totals[r] += x * w;
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            redwood_store(task->output, (row + r) * p->outputs + column,
                p->output_dtype, (RedwoodValue){.f = totals[r]});
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_auto_binary_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t sizes[2], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || !p->tokens || !p->outputs) {
        return status;
    }
    size_t count = p->tokens * p->width;
    Task task = {inputs[0], inputs[1], outputs[0], scratch,
        (float *)((uint8_t *)scratch + ((count + 3) & ~(size_t)3)),
        ceil_div(p->width, ACTIVATION_GROUP), ATOMIC_VAR_INIT(true), p, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    status = p->tokens == 1 ? prepare_row(&task, 0, 0) :
        pool->run(pool->context, p->tokens, prepare_row, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, ceil_div(p->tokens, ROWS) * ceil_div(p->outputs, COLUMNS), project, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_auto_binary_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, output = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if weight.dtype != 'grp_binary' or x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires grouped binary weights and floating activations')\n"
           "    for tensor in (x, weight):\n"
           "        if (tensor.strides or _contiguous_strides(tensor.shape)) != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    p = _linear(context)\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'], weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'], input_dtype=p['a_dtype'])\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating linear projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_auto_binary_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 2, 1,
        requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_auto_binary_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
