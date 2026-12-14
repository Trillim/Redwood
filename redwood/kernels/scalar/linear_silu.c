#include "common.h"
#include <math.h>

typedef struct {
    size_t batches;
    size_t m;
    size_t n;
    size_t k;
    size_t rank;
    const size_t *batch_shape;
    const size_t *a_batch_strides;
    const size_t *b_batch_strides;
    size_t a_row_stride;
    size_t a_col_stride;
    size_t b_row_stride;
    size_t b_col_stride;
    uint32_t a_dtype;
    uint32_t b_dtype;
    uint32_t out_dtype;
    size_t a_storage_rows;
    size_t a_storage_columns;
    size_t b_storage_rows;
    size_t b_storage_columns;
} MatmulParameters;

typedef struct {
    void *output;
    const void *a;
    const void *b;
    const MatmulParameters *p;
    const RedwoodKernelContext *context;
} MatmulTask;

static bool matrix_span(size_t base, size_t rows, size_t columns,
                        size_t row_stride, size_t col_stride, size_t capacity) {
    if (rows == 0 || columns == 0) {
        return true;
    }
    if (base >= capacity || (row_stride != 0 && rows - 1 > (capacity - 1 - base) / row_stride)) {
        return false;
    }
    base += (rows - 1) * row_stride;
    return col_stride == 0 || columns - 1 <= (capacity - 1 - base) / col_stride;
}

static inline float redwood_load_fp32(const void *data, size_t index) {
    float value;
    memcpy(&value, (const uint8_t *)data + index * sizeof(float), sizeof(value));
    return value;
}

static inline float redwood_load_bf16(const void *data, size_t index) {
    uint16_t value;
    memcpy(&value, (const uint8_t *)data + index * sizeof(value), sizeof(value));
    return redwood_bf16(value);
}

static inline float redwood_load_fp16(const void *data, size_t index) {
    uint16_t value;
    memcpy(&value, (const uint8_t *)data + index * sizeof(value), sizeof(value));
    return redwood_fp16(value);
}

#define REDWOOD_NATIVE_PROJECTION(NAME, LOAD_B) \
static RedwoodStatus redwood_native_##NAME( \
    const MatmulTask *task, size_t a_base, \
    size_t output, size_t first, size_t last \
) { \
    const MatmulParameters *p = task->p; \
    if (p->b_col_stride == 1) { \
        float sums[32] = {0}; \
        for (size_t start = 0; start < p->k; start += 256) { \
            if (task->context->is_cancelled(task->context->cancellation_context)) { \
                return REDWOOD_CANCELLED; \
            } \
            size_t end = p->k - start < 256 ? p->k : start + 256; \
            for (size_t k = start; k < end; ++k) { \
                float value = redwood_load_fp32(task->a, a_base + k * p->a_col_stride); \
                size_t offset = k * p->b_row_stride + first; \
                for (size_t column = 0; column < last - first; ++column) { \
                    sums[column] += value * LOAD_B(task->b, offset + column); \
                } \
            } \
        } \
        if (task->context->is_cancelled(task->context->cancellation_context)) { \
            return REDWOOD_CANCELLED; \
        } \
        for (size_t column = first; column < last; ++column) { \
            RedwoodValue result = {.f = sums[column - first]}; \
            redwood_store(task->output, output + column, p->out_dtype, result); \
        } \
        return REDWOOD_OK; \
    } \
    size_t column = first; \
    for (; last - column >= 4; column += 4) { \
        float sums[4] = {0}; \
        for (size_t start = 0; start < p->k; start += 1024) { \
            if (task->context->is_cancelled(task->context->cancellation_context)) { \
                return REDWOOD_CANCELLED; \
            } \
            size_t end = p->k - start < 1024 ? p->k : start + 1024; \
            for (size_t k = start; k < end; ++k) { \
                float value = redwood_load_fp32(task->a, a_base + k * p->a_col_stride); \
                size_t offset = k * p->b_row_stride + column * p->b_col_stride; \
                sums[0] += value * LOAD_B(task->b, offset); \
                sums[1] += value * LOAD_B(task->b, offset + p->b_col_stride); \
                sums[2] += value * LOAD_B(task->b, offset + 2 * p->b_col_stride); \
                sums[3] += value * LOAD_B(task->b, offset + 3 * p->b_col_stride); \
            } \
        } \
        if (task->context->is_cancelled(task->context->cancellation_context)) { \
            return REDWOOD_CANCELLED; \
        } \
        for (size_t i = 0; i < 4; ++i) { \
            RedwoodValue result = {.f = sums[i]}; \
            redwood_store(task->output, output + column + i, p->out_dtype, result); \
        } \
    } \
    for (; column < last; ++column) { \
        float sum = 0.0f; \
        for (size_t start = 0; start < p->k; start += 1024) { \
            if (task->context->is_cancelled(task->context->cancellation_context)) { \
                return REDWOOD_CANCELLED; \
            } \
            size_t end = p->k - start < 1024 ? p->k : start + 1024; \
            for (size_t k = start; k < end; ++k) { \
                sum += redwood_load_fp32(task->a, a_base + k * p->a_col_stride) * \
                       LOAD_B(task->b, k * p->b_row_stride + column * p->b_col_stride); \
            } \
        } \
        if (task->context->is_cancelled(task->context->cancellation_context)) { \
            return REDWOOD_CANCELLED; \
        } \
        RedwoodValue result = {.f = sum}; \
        redwood_store(task->output, output + column, p->out_dtype, result); \
    } \
    return REDWOOD_OK; \
}

REDWOOD_NATIVE_PROJECTION(fp32_bf16, redwood_load_bf16)
REDWOOD_NATIVE_PROJECTION(fp32_fp16, redwood_load_fp16)

#undef REDWOOD_NATIVE_PROJECTION

static inline RedwoodStatus scalar_linear_project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const MatmulTask *task = opaque;
    const MatmulParameters *p = task->p;
    size_t tiles = p->n / 32 + (p->n % 32 != 0);
    size_t row = index / tiles;
    size_t first = index % tiles * 32;
    size_t last = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = row * p->a_row_stride;
    if (p->b_dtype == REDWOOD_FP32 && p->b_col_stride == 1) {
        float sums[32] = {0};
        for (size_t start = 0; start < p->k; start += 256) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t end = p->k - start < 256 ? p->k : start + 256;
            for (size_t k = start; k < end; ++k) {
                float value = redwood_load_fp32(task->a, a_base + k * p->a_col_stride);
                size_t offset = k * p->b_row_stride + first;
                for (size_t column = 0; column < last - first; ++column) {
                    sums[column] += value * redwood_load_fp32(task->b, offset + column);
                }
            }
        }
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        memcpy((uint8_t *)task->output + (row * p->n + first) * sizeof(float),
               sums, (last - first) * sizeof(float));
        return REDWOOD_OK;
    }
    if (p->b_dtype == REDWOOD_FP32) {
        for (size_t column = first; column < last; ++column) {
            float sum = 0.0f;
            for (size_t start = 0; start < p->k; start += 1024) {
                if (task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t end = p->k - start < 1024 ? p->k : start + 1024;
                for (size_t k = start; k < end; ++k) {
                    sum += redwood_load_fp32(task->a, a_base + k * p->a_col_stride) *
                           redwood_load_fp32(task->b, k * p->b_row_stride + column * p->b_col_stride);
                }
            }
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            RedwoodValue result = {.f = sum};
            redwood_store(task->output, row * p->n + column, p->out_dtype, result);
        }
        return REDWOOD_OK;
    }
    if (p->b_dtype == REDWOOD_BF16) {
        return redwood_native_fp32_bf16(task, a_base, row * p->n, first, last);
    }
    return redwood_native_fp32_fp16(task, a_base, row * p->n, first, last);
}

static RedwoodStatus scalar_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const MatmulParameters *p = parameters;
    MatmulTask task = {outputs[0], inputs[0], inputs[1], p, context};
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t tiles = p->n / 32 + (p->n % 32 != 0);
    size_t tasks = p->m * tiles;
    return tasks == 1 ? scalar_linear_project(&task, 0, 0)
                      : context->thread_pool->run(context->thread_pool->context, tasks, scalar_linear_project, &task);
}

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

typedef struct {
    MatmulParameters projection;
    uint32_t bias_dtype;
} Parameters;

static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(Parameters, projection.batches), NULL},
        {"m", "size_t", offsetof(Parameters, projection.m), NULL},
        {"n", "size_t", offsetof(Parameters, projection.n), NULL},
        {"k", "size_t", offsetof(Parameters, projection.k), NULL},
        {"rank", "size_t", offsetof(Parameters, projection.rank), NULL},
        {"batch_shape", "size_t", offsetof(Parameters, projection.batch_shape), "rank"},
        {"a_batch_strides", "size_t", offsetof(Parameters, projection.a_batch_strides), "rank"},
        {"b_batch_strides", "size_t", offsetof(Parameters, projection.b_batch_strides), "rank"},
        {"a_row_stride", "size_t", offsetof(Parameters, projection.a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(Parameters, projection.a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, projection.b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(Parameters, projection.b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, projection.a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, projection.b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(Parameters, projection.out_dtype), NULL},
        {"a_storage_rows", "size_t", offsetof(Parameters, projection.a_storage_rows), NULL},
        {"a_storage_columns", "size_t", offsetof(Parameters, projection.a_storage_columns), NULL},
        {"b_storage_rows", "size_t", offsetof(Parameters, projection.b_storage_rows), NULL},
        {"b_storage_columns", "size_t", offsetof(Parameters, projection.b_storage_columns), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
};

enum { FIELD_COUNT = sizeof(fields) / sizeof(fields[0]) };

static RedwoodStatus requirements(const void *opaque, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *parameters = opaque;
    const MatmulParameters *p = &parameters->projection;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (p->batches != 1 || p->rank != 0 || p->a_dtype != REDWOOD_FP32 ||
        !redwood_float(p->b_dtype) || !redwood_float(parameters->bias_dtype) ||
        p->out_dtype != REDWOOD_FP32) {
        return REDWOOD_ERROR;
    }
    if (p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    if (p->m > SIZE_MAX / sizeof(float) / p->n) {
        return REDWOOD_ERROR;
    }
    size_t a_bytes = 0, b_bytes = 0;
    if (p->k != 0) {
        size_t b_itemsize = redwood_itemsize(p->b_dtype);
        if (p->a_storage_columns == 0 || p->b_storage_columns == 0 ||
            p->a_storage_rows > SIZE_MAX / sizeof(float) / p->a_storage_columns ||
            p->b_storage_rows > SIZE_MAX / b_itemsize / p->b_storage_columns) {
            return REDWOOD_ERROR;
        }
        size_t a_count = p->a_storage_rows * p->a_storage_columns;
        size_t b_count = p->b_storage_rows * p->b_storage_columns;
        if (!matrix_span(0, p->m, p->k, p->a_row_stride, p->a_col_stride, a_count) ||
            !matrix_span(0, p->k, p->n, p->b_row_stride, p->b_col_stride, b_count)) {
            return REDWOOD_ERROR;
        }
        a_bytes = a_count * sizeof(float);
        b_bytes = b_count * b_itemsize;
    }
    inputs[0] = a_bytes;
    inputs[1] = b_bytes;
    inputs[2] = p->n * redwood_itemsize(parameters->bias_dtype);
    outputs[0] = p->m * p->n * sizeof(float);
    return REDWOOD_OK;
}

static float silu(float value) {
    float e = expf(-fabsf(value));
    float denominator = 1.0f + e;
    float sigmoid = value >= 0.0f ? 1.0f / denominator : e / denominator;
    return value * sigmoid;
}


typedef struct {
    float *output;
    const void *bias;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus epilogue(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t total = task->p->projection.m * task->p->projection.n;
    size_t begin = tile * 1024;
    size_t end = total - begin < 1024 ? total : begin + 1024;
    while (begin < end) {
        size_t column = begin % task->p->projection.n;
        size_t count = task->p->projection.n - column;
        if (count > end - begin) {
            count = end - begin;
        }
        size_t lane = 0;

        for (; lane < count; ++lane) {
            float value = task->output[begin + lane] + redwood_load(task->bias, column + lane, task->p->bias_dtype).f;
            task->output[begin + lane] = silu(value);
        }
        begin += count;
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_linear_silu(void *const *outputs, const void *const *inputs,
                                    void *scratch, const void *parameters,
                                    const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t input_spans[3], output_spans[1], scratch_span;
    RedwoodStatus status = requirements(parameters, input_spans, output_spans, &scratch_span);
    if (status != REDWOOD_OK || p->projection.m == 0 || p->projection.n == 0) {
        return status;
    }
    status = scalar_linear(outputs, inputs, scratch, &p->projection, context);
    if (status != REDWOOD_OK) {
        return status;
    }
    Task task = {outputs[0], inputs[2], p, context};
    size_t count = p->projection.m * p->projection.n;
    size_t tiles = count / 1024 + (count % 1024 != 0);
    if (count <= 4096) {
        for (size_t tile = 0; tile < tiles; ++tile) {
            status = epilogue(&task, tile, 0);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return REDWOOD_OK;
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, epilogue, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_linear_silu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _DTYPE_IDS\n"
           "\n"
           "def bind(c):\n"
           "    x, weight, bias = (c.inputs[name] for name in ('x', 'weight', 'bias'))\n"
           "    output = c.outputs[0]\n"
           "    if not x.shape or len(weight.shape) != 2 or x.shape[-1] != weight.shape[1]:\n"
           "        raise ValueError('Linear-SiLU requires compatible channel and matrix dimensions')\n"
           "    if x.dtype != 'fp32' or weight.dtype not in {'fp16', 'bf16', 'fp32'} or bias.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype != 'fp32':\n"
           "        raise ValueError('Linear-SiLU requires FP32 activations with floating weights and bias')\n"
           "    if bias.shape != weight.shape[:1] or output.shape != (*x.shape[:-1], weight.shape[0]):\n"
           "        raise ValueError('Linear-SiLU requires a channel bias and the projected output shape')\n"
           "    for value in (bias, output):\n"
           "        if (value.strides or _contiguous_strides(value.shape)) != _contiguous_strides(value.shape):\n"
           "            raise ValueError('Linear-SiLU requires contiguous bias and output')\n"
           "    return dict(_linear(c), bias_dtype=_DTYPE_IDS[bias.dtype])\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Silu(Linear(x, weight, bias=bias)),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_linear_silu_parameters(void) {
    static const size_t input_alignments[] = {4, 4, 4}, output_alignments[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), FIELD_COUNT, fields,
        3, 1, requirements, NULL, input_alignments, output_alignments, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_linear_silu_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
