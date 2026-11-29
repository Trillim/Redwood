#include "common.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))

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
} RedwoodMatmulParameters;

static inline bool redwood_payload_size(size_t rows, size_t columns, uint32_t dtype, size_t *bytes) {
    size_t itemsize = redwood_itemsize(dtype);
    if (columns != 0 && rows > SIZE_MAX / columns) {
        return false;
    }
    size_t count = rows * columns;
    if (itemsize != 0) {
        if (count > SIZE_MAX / itemsize) {
            return false;
        }
        *bytes = count * itemsize;
        return true;
    }
    if (dtype == REDWOOD_ROW_INT8) {
        if (rows > (SIZE_MAX - count) / 2) {
            return false;
        }
        *bytes = count + rows * 2;
        return true;
    }
    size_t group;
    size_t record;
    switch (dtype) {
    case REDWOOD_MAT_TERNARY: group = 128; record = 32; break;
    case REDWOOD_GRP_INT8: group = 32; record = 34; break;
    case REDWOOD_GRP_INT4: group = 32; record = 18; break;
    case REDWOOD_GRP_INT5: group = 32; record = 22; break;
    case REDWOOD_DUBGRP_INT6: group = 256; record = 210; break;
    case REDWOOD_GRP_BINARY: group = 128; record = 18; break;
    case REDWOOD_GRP_TERNARY: group = 128; record = 34; break;
    case REDWOOD_MXFP4: group = 32; record = 17; break;
    default: return false;
    }
    size_t groups = columns / group + (columns % group != 0);
    if (rows != 0 && groups > SIZE_MAX / record / rows) {
        return false;
    }
    *bytes = rows * groups * record;
    if (dtype == REDWOOD_MAT_TERNARY) {
        if (*bytes > SIZE_MAX - sizeof(float)) {
            return false;
        }
        *bytes += sizeof(float);
    }
    return true;
}

static inline float redwood_read_float(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    if (redwood_itemsize(dtype) != 0) {
        RedwoodValue value = redwood_load(data, index, dtype);
        if (redwood_float(dtype)) {
            return value.f;
        }
        return redwood_unsigned(dtype) ? (float)value.u : (float)value.i;
    }
    const uint8_t *values = (const uint8_t *)data;
    size_t row = index / columns;
    size_t column = index % columns;
    if (dtype == REDWOOD_ROW_INT8) {
        uint16_t bits;
        int8_t code;
        memcpy(&bits, values + rows * columns + row * 2, 2);
        memcpy(&code, values + index, 1);
        return (float)code * redwood_bf16(bits);
    }
    size_t group = dtype == REDWOOD_DUBGRP_INT6 ? 256 :
        ((dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_BINARY ||
          dtype == REDWOOD_GRP_TERNARY) ? 128 : 32);
    size_t groups = columns / group + (columns % group != 0);
    size_t total = rows * groups;
    size_t block = row * groups + column / group;
    size_t offset = column % group;
    if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        size_t code = (values[block * 32 + offset % 32] >> (6 - (offset / 32) * 2)) & 3;
        float scale;
        if (dtype == REDWOOD_MAT_TERNARY) {
            memcpy(&scale, values + total * 32, sizeof(scale));
        } else {
            uint16_t bits;
            memcpy(&bits, values + total * 32 + block * 2, 2);
            scale = redwood_bf16(bits);
        }
        return code == 3 ? NAN : (float)((int32_t)code - 1) * scale;
    }
    if (dtype == REDWOOD_MXFP4) {
        static const float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        uint8_t code = (values[block * 16 + offset / 2] >> ((offset % 2) * 4)) & 15;
        uint8_t exponent = values[total * 16 + block];
        float value = magnitudes[code & 7];
        if ((code & 8) != 0) {
            value = -value;
        }
        return exponent == 255 ? NAN : ldexpf(value, (int)exponent - 127);
    }
    size_t value_width = dtype == REDWOOD_GRP_INT8 ? 32 :
        (dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16);
    size_t scale_start = total * value_width;
    uint16_t bits;
    memcpy(&bits, values + scale_start + block * 2, 2);
    float scale = redwood_bf16(bits);
    if (dtype == REDWOOD_GRP_INT8) {
        int8_t code;
        memcpy(&code, values + block * 32 + offset, 1);
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_BINARY) {
        int32_t code = ((values[block * 16 + offset / 8] >> (7 - offset % 8)) & 1) ? 1 : -1;
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
        int32_t code = (values[block * 16 + offset % 16] >> ((offset / 16) * 4)) & 15;
        if (dtype == REDWOOD_GRP_INT5) {
            code |= ((values[scale_start + total * 2 + block * 4 + offset / 8] >> (offset % 8)) & 1) << 4;
        }
        return (float)(code - (dtype == REDWOOD_GRP_INT4 ? 8 : 16)) * scale;
    }
    size_t half = offset / 128;
    size_t lane = (offset % 128) / 32;
    size_t low = block * 128 + half * 64 + (lane / 2) * 32 + offset % 32;
    size_t high = scale_start + total * 2 + block * 64 + half * 32 + offset % 32;
    int32_t code = (values[low] >> ((lane % 2) * 4)) & 15;
    code |= ((values[high] >> (lane * 2)) & 3) << 4;
    int8_t subscale;
    memcpy(&subscale, values + scale_start + total * (2 + 64) + block * 16 + offset / 16, 1);
    return (float)((code - 32) * subscale) * scale;
}

REDWOOD_AVX2 static inline __m256 redwood_avx2_load8(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    if (dtype == REDWOOD_BF16) {
        __m128i values = _mm_loadu_si128((const __m128i *)((const uint8_t *)data + index * 2));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(values), 16));
    }
    float values[8];
    for (size_t i = 0; i < 8; ++i) {
        values[i] = redwood_read_float(data, index + i, dtype, rows, columns);
    }
    return _mm256_loadu_ps(values);
}

REDWOOD_AVX2 static inline float redwood_avx2_sum(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

typedef struct {
    void *output;
    const void *a;
    const void *b;
    const RedwoodMatmulParameters *p;
    const RedwoodKernelContext *context;
} RedwoodMatmulTask;

static inline bool redwood_matrix_span(size_t base, size_t rows, size_t columns, size_t row_stride, size_t col_stride, size_t capacity) {
    if (rows == 0 || columns == 0) {
        return true;
    }
    if (row_stride != 0 && rows - 1 > (SIZE_MAX - base) / row_stride) {
        return false;
    }
    base += (rows - 1) * row_stride;
    if (col_stride != 0 && columns - 1 > (SIZE_MAX - base) / col_stride) {
        return false;
    }
    return base + (columns - 1) * col_stride <= capacity;
}

static inline RedwoodStatus redwood_matmul_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodMatmulParameters *p = (const RedwoodMatmulParameters *)parameters;
    size_t bytes = redwood_itemsize(p->out_dtype);
    size_t a_span, b_span;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if ((p->a_dtype != REDWOOD_FP32 && p->a_dtype != REDWOOD_BF16) ||
        (p->out_dtype != REDWOOD_FP32 && p->out_dtype != REDWOOD_BF16) ||
        !redwood_span(p->rank, p->batch_shape, p->a_batch_strides, &a_span) ||
        !redwood_span(p->rank, p->batch_shape, p->b_batch_strides, &b_span)) {
        return REDWOOD_ERROR;
    }
    if (p->batches == 0 || p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    if (p->m > SIZE_MAX / p->n || p->batches > SIZE_MAX / (p->m * p->n) ||
        p->batches * p->m * p->n > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    if (p->k != 0) {
        if (p->a_storage_columns == 0 || p->b_storage_columns == 0 ||
            p->a_storage_rows > SIZE_MAX / p->a_storage_columns ||
            p->b_storage_rows > SIZE_MAX / p->b_storage_columns ||
            !redwood_matrix_span(a_span, p->m, p->k, p->a_row_stride, p->a_col_stride, p->a_storage_rows * p->a_storage_columns) ||
            !redwood_matrix_span(b_span, p->k, p->n, p->b_row_stride, p->b_col_stride, p->b_storage_rows * p->b_storage_columns) ||
            !redwood_payload_size(p->a_storage_rows, p->a_storage_columns, p->a_dtype, &inputs[0]) ||
            !redwood_payload_size(p->b_storage_rows, p->b_storage_columns, p->b_dtype, &inputs[1])) {
            return REDWOOD_ERROR;
        }
    }
    outputs[0] = p->batches * p->m * p->n * bytes;
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus linear_task(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodMatmulTask *task = (const RedwoodMatmulTask *)opaque;
    const RedwoodMatmulParameters *p = task->p;
    size_t tiles = p->n / 64 + (p->n % 64 != 0);
    size_t token = index / tiles;
    size_t batch = token / p->m;
    size_t row = token % p->m;
    size_t first = (index % tiles) * 64;
    size_t last = p->n - first < 64 ? p->n : first + 64;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    for (size_t column = first; column < last; column += 4) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t lanes = last - column < 4 ? last - column : 4;
        size_t b0 = b_base + column * p->b_col_stride;
        size_t b1 = lanes > 1 ? b0 + p->b_col_stride : b0;
        size_t b2 = lanes > 2 ? b1 + p->b_col_stride : b0;
        size_t b3 = lanes > 3 ? b2 + p->b_col_stride : b0;
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        __m256 sum2 = _mm256_setzero_ps();
        __m256 sum3 = _mm256_setzero_ps();
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if (p->k > 32768 && (k & 1023) == 0 &&
                task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 a = redwood_avx2_load8(task->a, a_base + k, p->a_dtype, p->a_storage_rows, p->a_storage_columns);
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(a, redwood_avx2_load8(task->b, b0 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns)));
            sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(a, redwood_avx2_load8(task->b, b1 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns)));
            sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(a, redwood_avx2_load8(task->b, b2 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns)));
            sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(a, redwood_avx2_load8(task->b, b3 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns)));
        }
        float values[] = {redwood_avx2_sum(sum0), redwood_avx2_sum(sum1), redwood_avx2_sum(sum2), redwood_avx2_sum(sum3)};
        for (; k < p->k; ++k) {
            float a = redwood_read_float(task->a, a_base + k, p->a_dtype, p->a_storage_rows, p->a_storage_columns);
            values[0] += a * redwood_read_float(task->b, b0 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns);
            values[1] += a * redwood_read_float(task->b, b1 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns);
            values[2] += a * redwood_read_float(task->b, b2 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns);
            values[3] += a * redwood_read_float(task->b, b3 + k, p->b_dtype, p->b_storage_rows, p->b_storage_columns);
        }
        for (size_t lane = 0; lane < lanes; ++lane) {
            RedwoodValue value = {.f = values[lane]};
            redwood_store(task->output, token * p->n + column + lane, p->out_dtype, value);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodMatmulParameters *p = (const RedwoodMatmulParameters *)parameters;
    RedwoodMatmulTask task = {outputs[0], inputs[0], inputs[1], p, context};
    size_t tiles = p->n / 64 + (p->n % 64 != 0);
    return context->thread_pool->run(context->thread_pool->context, p->batches * p->m * tiles, linear_task, &task);
}

REDWOOD_KERNEL const char *redwood_x86_linear_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _avx2_linear as bind\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(RedwoodMatmulParameters, batches), NULL},
        {"m", "size_t", offsetof(RedwoodMatmulParameters, m), NULL},
        {"n", "size_t", offsetof(RedwoodMatmulParameters, n), NULL},
        {"k", "size_t", offsetof(RedwoodMatmulParameters, k), NULL},
        {"rank", "size_t", offsetof(RedwoodMatmulParameters, rank), NULL},
        {"batch_shape", "size_t", offsetof(RedwoodMatmulParameters, batch_shape), "rank"},
        {"a_batch_strides", "size_t", offsetof(RedwoodMatmulParameters, a_batch_strides), "rank"},
        {"b_batch_strides", "size_t", offsetof(RedwoodMatmulParameters, b_batch_strides), "rank"},
        {"a_row_stride", "size_t", offsetof(RedwoodMatmulParameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(RedwoodMatmulParameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(RedwoodMatmulParameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(RedwoodMatmulParameters, b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(RedwoodMatmulParameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(RedwoodMatmulParameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(RedwoodMatmulParameters, out_dtype), NULL},
        {"a_storage_rows", "size_t", offsetof(RedwoodMatmulParameters, a_storage_rows), NULL},
        {"a_storage_columns", "size_t", offsetof(RedwoodMatmulParameters, a_storage_columns), NULL},
        {"b_storage_rows", "size_t", offsetof(RedwoodMatmulParameters, b_storage_rows), NULL},
        {"b_storage_columns", "size_t", offsetof(RedwoodMatmulParameters, b_storage_columns), NULL}
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodMatmulParameters), REDWOOD_ALIGNOF(RedwoodMatmulParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1, redwood_matmul_requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &capabilities;
}
