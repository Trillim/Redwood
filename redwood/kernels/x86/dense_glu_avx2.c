#include "common.h"
#include <immintrin.h>
#include <math.h>

#define VECTOR __attribute__((target("avx2")))

typedef struct {
    size_t batches, m, n, k, rank;
    const size_t *batch_shape, *a_batch_strides, *b_batch_strides;
    size_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
    uint32_t a_dtype, b_dtype, out_dtype;
    size_t a_storage_rows, a_storage_columns, b_storage_rows, b_storage_columns;
} Parameters;

typedef struct {
    void *output;
    const void *input, *weight, *up_weight;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static bool matrix_span(size_t base, size_t rows, size_t columns, size_t row_stride, size_t col_stride, size_t capacity) {
    if (!rows || !columns) {
        return true;
    }
    if (base >= capacity || (row_stride && rows - 1 > (capacity - 1 - base) / row_stride)) {
        return false;
    }
    base += (rows - 1) * row_stride;
    return !col_stride || columns - 1 <= (capacity - 1 - base) / col_stride;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) || !redwood_float(p->out_dtype)
        || p->out_dtype != REDWOOD_FP32 || (p->a_dtype == p->b_dtype && p->a_dtype != REDWOOD_FP32)
        || p->rank || p->batches != 1 || p->a_col_stride != 1 || p->b_row_stride != 1 || p->b_col_stride != p->k
    ) {
        return REDWOOD_ERROR;
    }
    if (!p->batches || !p->m || !p->n) {
        return REDWOOD_OK;
    }
    size_t a_span, b_span, batches = 1;
    if (!redwood_span(p->rank, p->batch_shape, p->a_batch_strides, &a_span) ||
        !redwood_span(p->rank, p->batch_shape, p->b_batch_strides, &b_span) ||
        p->m > SIZE_MAX / p->n || p->batches > SIZE_MAX / (p->m * p->n) ||
        p->batches * p->m * p->n > SIZE_MAX / redwood_itemsize(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    for (size_t axis = 0; axis < p->rank; ++axis) {
        if (p->batch_shape[axis] && batches > SIZE_MAX / p->batch_shape[axis]) {
            return REDWOOD_ERROR;
        }
        batches *= p->batch_shape[axis];
    }
    if (batches != p->batches) {
        return REDWOOD_ERROR;
    }
    if (p->k) {
        if ((p->a_storage_columns && p->a_storage_rows > SIZE_MAX / redwood_itemsize(p->a_dtype) / p->a_storage_columns) ||
            (p->b_storage_columns && p->b_storage_rows > SIZE_MAX / redwood_itemsize(p->b_dtype) / p->b_storage_columns)) {
            return REDWOOD_ERROR;
        }
        size_t a_count = p->a_storage_rows * p->a_storage_columns;
        size_t b_count = p->b_storage_rows * p->b_storage_columns;
        if (!matrix_span(a_span ? a_span - 1 : 0, p->m, p->k, p->a_row_stride, p->a_col_stride, a_count) ||
            !matrix_span(b_span ? b_span - 1 : 0, p->k, p->n, p->b_row_stride, p->b_col_stride, b_count)) {
            return REDWOOD_ERROR;
        }
        inputs[0] = a_count * redwood_itemsize(p->a_dtype);
        inputs[1] = b_count * redwood_itemsize(p->b_dtype);
    }
    inputs[2] = inputs[1];
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    return REDWOOD_OK;
}

VECTOR static inline __attribute__((always_inline)) __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    const uint16_t *source = (const uint16_t *)data + index;
    if (dtype == REDWOOD_BF16) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)source)), 16));
    }
    float values[8];
    for (size_t lane = 0; lane < 8; ++lane) {
        values[lane] = redwood_fp16(source[lane]);
    }
    return _mm256_loadu_ps(values);
}

VECTOR static float sum8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

VECTOR static void store(const Task *task, size_t index, size_t column, float value, float up) {
    const Parameters *p = task->p;
    (void)column;
    float decay = expf(-fabsf(value));
    float sigmoid = value >= 0 ? 1.0f / (1.0f + decay) : decay / (1.0f + decay);
    value = value * sigmoid * up;
    RedwoodValue result = {.f = value};
    redwood_store(task->output, index, p->out_dtype, result);
}

VECTOR static RedwoodStatus project_columns(const Task *task, size_t a_base, size_t b_base, size_t batch, size_t first_row, size_t rows, size_t first, size_t end) {
    const Parameters *p = task->p;
    for (size_t column = first; column < end; column += 8) {
        size_t count = end - column < 8 ? end - column : 8;
        __m256 sums[4], ups[4];
        for (size_t row = 0; row < rows; ++row) {
            sums[row] = ups[row] = _mm256_setzero_ps();
        }
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t index = b_base + k * p->b_row_stride + column;
            __m256 weight, up_weight = _mm256_setzero_ps();
            if (count == 8) {
                weight = load8(task->weight, index, p->b_dtype);
                up_weight = load8(task->up_weight, index, p->b_dtype);
            } else {
                float lanes[8] = {0}, up_lanes[8] = {0};
                for (size_t lane = 0; lane < count; ++lane) {
                    lanes[lane] = redwood_load(task->weight, index + lane, p->b_dtype).f;
                    up_lanes[lane] = redwood_load(task->up_weight, index + lane, p->b_dtype).f;
                }
                weight = _mm256_loadu_ps(lanes);
                up_weight = _mm256_loadu_ps(up_lanes);
            }
            for (size_t row = 0; row < rows; ++row) {
                __m256 input = _mm256_set1_ps(redwood_load(task->input, a_base + row * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f);
                sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(input, weight));
                ups[row] = _mm256_add_ps(ups[row], _mm256_mul_ps(input, up_weight));
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            float lanes[8], up_lanes[8];
            _mm256_storeu_ps(lanes, sums[row]);
            _mm256_storeu_ps(up_lanes, ups[row]);
            for (size_t lane = 0; lane < count; ++lane) {
                store(task, (batch * p->m + first_row + row) * p->n + column + lane, column + lane, lanes[lane], up_lanes[lane]);
            }
        }
    }
    return REDWOOD_OK;
}

VECTOR static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const size_t tile_rows = 2;
    size_t row_tiles = p->m / tile_rows + (p->m % tile_rows != 0);
    size_t column_tiles = p->n / 32 + (p->n % 32 != 0);
    size_t batch = tile / column_tiles / row_tiles;
    size_t first_row = tile / column_tiles % row_tiles * tile_rows;
    size_t rows = p->m - first_row < tile_rows ? p->m - first_row : tile_rows;
    size_t first = tile % column_tiles * 32;
    size_t end = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + first_row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    if (p->b_col_stride == 1) {
        return project_columns(task, a_base, b_base, batch, first_row, rows, first, end);
    }
    for (size_t column = first; column < end; column += 2) {
        size_t columns = end - column < 2 ? 1 : 2;
        __m256 sums[4][2], ups[4][2];
        for (size_t row = 0; row < rows; ++row) {
            for (size_t output = 0; output < columns; ++output) {
                sums[row][output] = _mm256_setzero_ps();
                ups[row][output] = _mm256_setzero_ps();
            }
        }
        size_t k = 0;
        if (p->a_col_stride == 1 && p->b_row_stride == 1) {
            for (; p->k - k >= 8; k += 8) {
                if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                __m256 weights[2];
                __m256 up_weights[2];
                for (size_t output = 0; output < columns; ++output) {
                    size_t index = b_base + (column + output) * p->b_col_stride + k;
                    weights[output] = load8(task->weight, index, p->b_dtype);
                    up_weights[output] = load8(task->up_weight, index, p->b_dtype);
                }
                for (size_t row = 0; row < rows; ++row) {
                    __m256 input = load8(task->input, a_base + row * p->a_row_stride + k, p->a_dtype);
                    for (size_t output = 0; output < columns; ++output) {
                        sums[row][output] = _mm256_add_ps(sums[row][output], _mm256_mul_ps(input, weights[output]));
                        ups[row][output] = _mm256_add_ps(ups[row][output], _mm256_mul_ps(input, up_weights[output]));
                    }
                }
            }
        }
        float values[4][2], up_values[4][2];
        for (size_t row = 0; row < rows; ++row) {
            for (size_t output = 0; output < columns; ++output) {
                values[row][output] = sum8(sums[row][output]);
                up_values[row][output] = sum8(ups[row][output]);
            }
        }
        for (; k < p->k; ++k) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t row = 0; row < rows; ++row) {
                float input = redwood_load(task->input, a_base + row * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                for (size_t output = 0; output < columns; ++output) {
                    size_t index = b_base + k * p->b_row_stride + (column + output) * p->b_col_stride;
                    values[row][output] += input * redwood_load(task->weight, index, p->b_dtype).f;
                    up_values[row][output] += input * redwood_load(task->up_weight, index, p->b_dtype).f;
                }
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            for (size_t output = 0; output < columns; ++output) {
                size_t index = (batch * p->m + first_row + row) * p->n + column + output;
                store(task, index, column + output, values[row][output], up_values[row][output]);
            }
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_glu(void *const *outputs, const void *const *inputs, void *scratch, const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_spans[3], output_span[1], scratch_span;
    RedwoodStatus status = requirements(parameters, input_spans, output_span, &scratch_span);
    if (status != REDWOOD_OK || !output_span[0]) {
        return status;
    }
    const Parameters *p = parameters;
    size_t rows = 2;
    size_t count = p->batches * (p->m / rows + (p->m % rows != 0)) * (p->n / 32 + (p->n % 32 != 0));
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context};
    return context->thread_pool->run(context->thread_pool->context, count, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_dense_glu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides\n"
           "from redwood.compiler.kernels.kernel_dataclasses import _KernelBindingContext\n"
           "from redwood.compiler.passes.infer import _promote\n"
           "def bind(c):\n"
           "    x, gate, up = c.inputs['x'], c.inputs['gate_weight'], c.inputs['up_weight']\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or gate.dtype != up.dtype or gate.shape != up.shape or len(gate.shape) != 2 or _promote(x.dtype, gate.dtype) != 'fp32' or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('fused GLU requires native floating projections to FP32')\n"
           "    for weight in (gate, up):\n"
           "        if weight.dtype not in {'fp16', 'bf16', 'fp32'} or (weight.strides or _contiguous_strides(weight.shape)) != _contiguous_strides(weight.shape):\n"
           "            raise ValueError('fused GLU requires canonical floating weights')\n"
           "    return _linear(_KernelBindingContext({'x': x, 'weight': gate}, c.outputs, c.attrs))\n"
           "def pattern(x: Tensor, gate_weight: Tensor, up_weight: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (SiluMul(Linear(x, gate_weight), Linear(x, up_weight), dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_glu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(Parameters, batches), NULL},
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"batch_shape", "size_t", offsetof(Parameters, batch_shape), "rank"},
        {"a_batch_strides", "size_t", offsetof(Parameters, a_batch_strides), "rank"},
        {"b_batch_strides", "size_t", offsetof(Parameters, b_batch_strides), "rank"},
        {"a_row_stride", "size_t", offsetof(Parameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(Parameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(Parameters, b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(Parameters, out_dtype), NULL},
        {"a_storage_rows", "size_t", offsetof(Parameters, a_storage_rows), NULL},
        {"a_storage_columns", "size_t", offsetof(Parameters, a_storage_columns), NULL},
        {"b_storage_rows", "size_t", offsetof(Parameters, b_storage_rows), NULL},
        {"b_storage_columns", "size_t", offsetof(Parameters, b_storage_columns), NULL},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_glu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &caps;
}
