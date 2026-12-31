#include "common.h"
#include <immintrin.h>

#define VECTOR __attribute__((target("avx2,f16c")))

typedef struct {
    size_t batches, m, n, k, rank;
    const size_t *batch_shape, *a_batch_strides, *b_batch_strides;
    size_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
    uint32_t a_dtype, b_dtype, out_dtype;
    size_t a_storage_rows, a_storage_columns, b_storage_rows, b_storage_columns;
    uint32_t linear_dtype, bias_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const Parameters *p;
    const RedwoodKernelContext *context;
    float *packed;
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

enum { PANEL_COLUMNS = 16, PANEL_DEPTH = 512, PANEL_LANES = 32 };

static size_t panel_lanes(size_t columns) {
    size_t blocks = columns / PANEL_COLUMNS + (columns % PANEL_COLUMNS != 0);
    return blocks < PANEL_LANES ? blocks : PANEL_LANES;
}

static bool packed_fp32(const Parameters *p) {
    return p->batches == 1 && p->rank == 0 && p->m >= 16 && p->n >= 16 && p->k >= 32 &&
        (p->a_col_stride == 1 || p->a_row_stride == 1) && p->b_row_stride == 1 &&
        p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32 &&
        p->linear_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) || !redwood_float(p->out_dtype)
        || !redwood_float(p->bias_dtype) || !redwood_float(p->linear_dtype)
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
    if (p->n > SIZE_MAX / redwood_itemsize(p->bias_dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = p->n * redwood_itemsize(p->bias_dtype);
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    if (packed_fp32(p)) {
        size_t depth = p->k < PANEL_DEPTH ? p->k : PANEL_DEPTH;
        *scratch = panel_lanes(p->n) * depth * PANEL_COLUMNS * sizeof(float);
    }
    return REDWOOD_OK;
}

VECTOR static inline __attribute__((always_inline)) __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    __m128i bits = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtph_ps(bits);
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

VECTOR static float sum8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

VECTOR static void store(const Task *task, size_t index, size_t column, float value) {
    const Parameters *p = task->p;
    if (p->linear_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32) {
        ((float *)task->output)[index] = value + ((const float *)task->bias)[column];
        return;
    }
    if (p->linear_dtype == REDWOOD_FP16) {
        value = redwood_fp16(redwood_to_fp16(value));
    } else if (p->linear_dtype == REDWOOD_BF16) {
        value = redwood_bf16(redwood_to_bf16(value));
    }
    value += redwood_load(task->bias, column, p->bias_dtype).f;
    RedwoodValue result = {.f = value};
    redwood_store(task->output, index, p->out_dtype, result);
}

__attribute__((target("avx2,fma,f16c")))
static RedwoodStatus bf16_decode(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = p->n / 32 + (p->n % 32 != 0);
    size_t batch = tile / tiles;
    size_t first = tile % tiles * 32;
    size_t end = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides);
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    for (size_t column = first; column < end;) {
        size_t count = end - column >= 8 ? 8 : 1;
        __m256 sums[8] = {0};
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 x = load8(task->input, a_base + k, REDWOOD_BF16);
            size_t weight = b_base + column * p->b_col_stride + k;
            if (count == 8) {
                for (size_t lane = 0; lane < 8; ++lane) {
                    __m256 w = load8(task->weight, weight + lane * p->b_col_stride, REDWOOD_BF16);
                    sums[lane] = _mm256_fmadd_ps(x, w, sums[lane]);
                }
            } else {
                __m256 w = load8(task->weight, weight, REDWOOD_BF16);
                sums[0] = _mm256_fmadd_ps(x, w, sums[0]);
            }
        }
        for (size_t lane = 0; lane < count; ++lane) {
            size_t position = b_base + (column + lane) * p->b_col_stride;
            float value = sum8(sums[lane]);
            for (size_t depth = k; depth < p->k; ++depth) {
                float x = redwood_load(task->input, a_base + depth, REDWOOD_BF16).f;
                float w = redwood_load(task->weight, position + depth, REDWOOD_BF16).f;
                value += x * w;
            }
            store(task, batch * p->n + column + lane, column + lane, value);
        }
        column += count;
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

__attribute__((target("avx2,fma,f16c")))
static inline __attribute__((always_inline)) RedwoodStatus decode_block(const Task *task, size_t tile, uint32_t weight_type) {
    const Parameters *p = task->p;
    size_t first = tile * 32;
    size_t end = p->n - first < 32 ? p->n : first + 32;
    for (size_t column = first; column < end; column += 8) {
        __m256 sums[8] = {0};
        for (size_t begin = 0; begin < p->k; begin += 1024) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t stop = p->k - begin < 1024 ? p->k : begin + 1024;
            for (size_t k = begin; k < stop; k += 8) {
                if (weight_type == REDWOOD_FP32 && !(k % 16) && p->n - column >= 16) {
                    const float *w = (const float *)task->weight + (column + 8) * p->k + k;
                    for (size_t i = 0; i < 8; ++i) {
                        _mm_prefetch((const char *)(w + i * p->k), _MM_HINT_T2);
                    }
                }
                __m256 x = load8(task->input, k, p->a_dtype);
                for (size_t lane = 0; lane < 8; ++lane) {
                    __m256 w = load8(task->weight, (column + lane) * p->k + k, weight_type);
                    sums[lane] = _mm256_fmadd_ps(x, w, sums[lane]);
                }
            }
        }
        for (size_t lane = 0; lane < 8; ++lane) {
            store(task, column + lane, column + lane, sum8(sums[lane]));
        }
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma,f16c")))
static RedwoodStatus decode_tile(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    if (task->p->b_dtype == REDWOOD_FP16) {
        return decode_block(task, tile, REDWOOD_FP16);
    }
    return task->p->b_dtype == REDWOOD_BF16 ? decode_block(task, tile, REDWOOD_BF16)
                                           : decode_block(task, tile, REDWOOD_FP32);
}

__attribute__((target("avx2,fma,f16c")))
static inline __attribute__((always_inline)) RedwoodStatus project_rows(
    const Task *task, size_t row, size_t rows, size_t first, size_t end,
    size_t batch, size_t a_base, size_t b_base, uint32_t input_type, uint32_t weight_type) {
    const Parameters *p = task->p;
    for (size_t column = first; column < end; column += 2) {
        size_t second = column + 1 < end ? column + 1 : column;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 w0 = load8(task->weight, b_base + column * p->b_col_stride + k, weight_type);
            __m256 w1 = load8(task->weight, b_base + second * p->b_col_stride + k, weight_type);
            __m256 x = load8(task->input, a_base + k, input_type);
            a0 = _mm256_fmadd_ps(x, w0, a0);
            a1 = _mm256_fmadd_ps(x, w1, a1);
            if (rows > 1) {
                x = load8(task->input, a_base + p->a_row_stride + k, input_type);
                b0 = _mm256_fmadd_ps(x, w0, b0);
                b1 = _mm256_fmadd_ps(x, w1, b1);
            }
            if (rows > 2) {
                x = load8(task->input, a_base + 2 * p->a_row_stride + k, input_type);
                c0 = _mm256_fmadd_ps(x, w0, c0);
                c1 = _mm256_fmadd_ps(x, w1, c1);
            }
            if (rows > 3) {
                x = load8(task->input, a_base + 3 * p->a_row_stride + k, input_type);
                d0 = _mm256_fmadd_ps(x, w0, d0);
                d1 = _mm256_fmadd_ps(x, w1, d1);
            }
        }
        float sums[4][2] = {{sum8(a0), sum8(a1)}, {sum8(b0), sum8(b1)}, {sum8(c0), sum8(c1)}, {sum8(d0), sum8(d1)}};
        for (; k < p->k; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                float x = redwood_load(task->input, a_base + r * p->a_row_stride + k, input_type).f;
                sums[r][0] += x * redwood_load(task->weight, b_base + column * p->b_col_stride + k, weight_type).f;
                sums[r][1] += x * redwood_load(task->weight, b_base + second * p->b_col_stride + k, weight_type).f;
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            size_t index = (batch * p->m + row + r) * p->n;
            store(task, index + column, column, sums[r][0]);
            if (second != column) {
                store(task, index + second, second, sums[r][1]);
            }
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

__attribute__((target("avx2,fma,f16c")))
static RedwoodStatus fast_dense_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t row_tiles = p->m / 4 + (p->m % 4 != 0);
    size_t column_tiles = p->n / 32 + (p->n % 32 != 0);
    size_t batch = tile / column_tiles / row_tiles;
    size_t row = tile % row_tiles * 4;
    size_t rows = p->m - row < 4 ? p->m - row : 4;
    size_t first = tile / row_tiles % column_tiles * 32, end = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    if (p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_FP32) {
        if (rows == 4 && p->k >= 8 && p->k % 8 == 0) {
            const uint16_t *x = (const uint16_t *)task->input + a_base;
            for (; end - first >= 3; first += 3) {
                const float *w = (const float *)task->weight + b_base + first * p->b_col_stride;
                __m256 sums[4][3] = {0};
                for (size_t k = 0; k < p->k;) {
                    if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
                    size_t stop = p->k - k < 1024 ? p->k : k + 1024;
                    for (; k < stop; k += 8) {
                        __m256 a = _mm256_loadu_ps(w + k);
                        __m256 b = _mm256_loadu_ps(w + p->b_col_stride + k);
                        __m256 c = _mm256_loadu_ps(w + 2 * p->b_col_stride + k);
                        for (size_t i = 0; i < 4; ++i) {
                            __m256 v = load8(x, i * p->a_row_stride + k, REDWOOD_BF16);
                            sums[i][0] = _mm256_fmadd_ps(v, a, sums[i][0]);
                            sums[i][1] = _mm256_fmadd_ps(v, b, sums[i][1]);
                            sums[i][2] = _mm256_fmadd_ps(v, c, sums[i][2]);
                        }
                    }
                }
                for (size_t i = 0; i < 4; ++i) {
                    for (size_t j = 0; j < 3; ++j) {
                        store(task, (batch * p->m + row + i) * p->n + first + j, first + j, sum8(sums[i][j]));
                    }
                }
            }
        }
        if (rows == 4) {
            return project_rows(task, row, 4, first, end, batch, a_base, b_base, REDWOOD_BF16, REDWOOD_FP32);
        }
        if (rows == 1) {
            return project_rows(task, row, 1, first, end, batch, a_base, b_base, REDWOOD_BF16, REDWOOD_FP32);
        }
    }
    if (rows == 4 && p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16) {
        return project_rows(task, row, 4, first, end, batch, a_base, b_base, REDWOOD_BF16, REDWOOD_BF16);
    }
    return project_rows(task, row, rows, first, end, batch, a_base, b_base, p->a_dtype, p->b_dtype);
}

VECTOR static RedwoodStatus project_columns(const Task *task, size_t a_base, size_t b_base, size_t batch, size_t first_row, size_t rows, size_t first, size_t end) {
    const Parameters *p = task->p;
    for (size_t column = first; column < end; column += 8) {
        size_t count = end - column < 8 ? end - column : 8;
        __m256 sums[4];
        for (size_t row = 0; row < rows; ++row) {
            sums[row] = _mm256_setzero_ps();
        }
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t index = b_base + k * p->b_row_stride + column;
            __m256 weight;
            if (count == 8) {
                weight = load8(task->weight, index, p->b_dtype);
            } else {
                float lanes[8] = {0};
                for (size_t lane = 0; lane < count; ++lane) {
                    lanes[lane] = redwood_load(task->weight, index + lane, p->b_dtype).f;
                }
                weight = _mm256_loadu_ps(lanes);
            }
            for (size_t row = 0; row < rows; ++row) {
                __m256 input = _mm256_set1_ps(redwood_load(task->input, a_base + row * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f);
                sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(input, weight));
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            float lanes[8];
            _mm256_storeu_ps(lanes, sums[row]);
            for (size_t lane = 0; lane < count; ++lane) {
                store(task, (batch * p->m + first_row + row) * p->n + column + lane, column + lane, lanes[lane]);
            }
        }
    }
    return REDWOOD_OK;
}

VECTOR static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const size_t tile_rows = 4;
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
        float values[4][2] = {0};
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t row = 0; row < rows; ++row) {
                float input = redwood_load(task->input, a_base + row * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                for (size_t output = 0; output < columns; ++output) {
                    size_t index = b_base + k * p->b_row_stride + (column + output) * p->b_col_stride;
                    values[row][output] += input * redwood_load(task->weight, index, p->b_dtype).f;
                }
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            for (size_t output = 0; output < columns; ++output) {
                size_t index = (batch * p->m + first_row + row) * p->n + column + output;
                store(task, index, column + output, values[row][output]);
            }
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

__attribute__((target("avx2,fma,f16c")))
static void packed_project(const Task *task, const float *weights, size_t first, size_t row,
                           size_t begin, size_t depth) {
    const Parameters *p = task->p;
    size_t rows = p->m - row < 6 ? p->m - row : 6;
    const float *input = (const float *)task->input + row * p->a_row_stride + begin * p->a_col_stride;
    const float *a0 = input;
    const float *a1 = input + (rows > 1 ? p->a_row_stride : 0);
    const float *a2 = input + (rows > 2 ? 2 * p->a_row_stride : 0);
    const float *a3 = input + (rows > 3 ? 3 * p->a_row_stride : 0);
    const float *a4 = input + (rows > 4 ? 4 * p->a_row_stride : 0);
    const float *a5 = input + (rows > 5 ? 5 * p->a_row_stride : 0);
    size_t count = p->n - first < PANEL_COLUMNS ? p->n - first : PANEL_COLUMNS;
    __m256 sums[6][2] = {0};
    if (begin != 0) {
        for (size_t r = 0; r < rows; ++r) {
            const float *output = (const float *)task->output + (row + r) * p->n + first;
            if (count == PANEL_COLUMNS) {
                sums[r][0] = _mm256_loadu_ps(output);
                sums[r][1] = _mm256_loadu_ps(output + 8);
            } else {
                float tail[PANEL_COLUMNS] = {0};
                memcpy(tail, output, count * sizeof(float));
                sums[r][0] = _mm256_loadu_ps(tail);
                sums[r][1] = _mm256_loadu_ps(tail + 8);
            }
        }
    }
    __m256 s00 = sums[0][0], s01 = sums[0][1], s10 = sums[1][0], s11 = sums[1][1];
    __m256 s20 = sums[2][0], s21 = sums[2][1], s30 = sums[3][0], s31 = sums[3][1];
    __m256 s40 = sums[4][0], s41 = sums[4][1], s50 = sums[5][0], s51 = sums[5][1];
    for (size_t k = 0; k < depth; ++k) {
        __m256 w0 = _mm256_loadu_ps(weights + k * 16);
        __m256 w1 = _mm256_loadu_ps(weights + k * 16 + 8);
        __m256 x = _mm256_broadcast_ss(a0 + k * p->a_col_stride);
        s00 = _mm256_fmadd_ps(x, w0, s00);
        s01 = _mm256_fmadd_ps(x, w1, s01);
        x = _mm256_broadcast_ss(a1 + k * p->a_col_stride);
        s10 = _mm256_fmadd_ps(x, w0, s10);
        s11 = _mm256_fmadd_ps(x, w1, s11);
        x = _mm256_broadcast_ss(a2 + k * p->a_col_stride);
        s20 = _mm256_fmadd_ps(x, w0, s20);
        s21 = _mm256_fmadd_ps(x, w1, s21);
        x = _mm256_broadcast_ss(a3 + k * p->a_col_stride);
        s30 = _mm256_fmadd_ps(x, w0, s30);
        s31 = _mm256_fmadd_ps(x, w1, s31);
        x = _mm256_broadcast_ss(a4 + k * p->a_col_stride);
        s40 = _mm256_fmadd_ps(x, w0, s40);
        s41 = _mm256_fmadd_ps(x, w1, s41);
        x = _mm256_broadcast_ss(a5 + k * p->a_col_stride);
        s50 = _mm256_fmadd_ps(x, w0, s50);
        s51 = _mm256_fmadd_ps(x, w1, s51);
    }
    bool last = begin + depth == p->k;
    __m256 bias_low = _mm256_setzero_ps(), bias_high = bias_low;
    if (last) {
        float bias[PANEL_COLUMNS] = {0};
        memcpy(bias, (const float *)task->bias + first, count * sizeof(float));
        bias_low = _mm256_loadu_ps(bias);
        bias_high = _mm256_loadu_ps(bias + 8);
    }
    __m256 results[6][2] = {{s00, s01}, {s10, s11}, {s20, s21}, {s30, s31}, {s40, s41}, {s50, s51}};
    for (size_t r = 0; r < rows; ++r) {
        float *output = (float *)task->output + (row + r) * p->n + first;
        __m256 low = results[r][0], high = results[r][1];
        if (last) {
            low = _mm256_add_ps(low, bias_low);
            high = _mm256_add_ps(high, bias_high);
        }
        if (count == 16) {
            _mm256_storeu_ps(output, low);
            _mm256_storeu_ps(output + 8, high);
        } else {
            float tail[16];
            _mm256_storeu_ps(tail, low);
            _mm256_storeu_ps(tail + 8, high);
            memcpy(output, tail, count * sizeof(float));
        }
    }
}

static RedwoodStatus packed_panels(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t depth_limit = p->k < PANEL_DEPTH ? p->k : PANEL_DEPTH;
    size_t lanes = panel_lanes(p->n);
    size_t blocks = p->n / PANEL_COLUMNS + (p->n % PANEL_COLUMNS != 0);
    float *panel = task->packed + lane * depth_limit * PANEL_COLUMNS;
    const float *weight = task->weight;
    for (size_t block = lane; block < blocks; block += lanes) {
        size_t first = block * PANEL_COLUMNS;
        size_t columns = p->n - first < PANEL_COLUMNS ? p->n - first : PANEL_COLUMNS;
        for (size_t begin = 0; begin < p->k;) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t depth = p->k - begin < depth_limit ? p->k - begin : depth_limit;
            for (size_t k = 0; k < depth; ++k) {
                for (size_t column = 0; column < PANEL_COLUMNS; ++column) {
                    panel[k * PANEL_COLUMNS + column] = column < columns ?
                        weight[(first + column) * p->b_col_stride + begin + k] : 0.0f;
                }
            }
            for (size_t row = 0; row < p->m; row += 6) {
                if (task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                packed_project(task, panel, first, row, begin, depth);
            }
            begin += depth;
        }
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma,f16c")))
static RedwoodStatus narrow_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    size_t first = tile * 4;
    size_t end = task->p->n - first < 4 ? task->p->n : first + 4;
    return project_rows(task, 0, 1, first, end, 0, 0, 0, task->p->a_dtype, task->p->b_dtype);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_bias_fma_f16c(void *const *outputs, const void *const *inputs, void *scratch, const void *parameters, const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_spans[3], output_span[1], scratch_span;
    RedwoodStatus status = requirements(parameters, input_spans, output_span, &scratch_span);
    if (status != REDWOOD_OK || !output_span[0]) {
        return status;
    }
    const Parameters *p = parameters;
    size_t rows = 4;
    size_t count = p->batches * (p->m / rows + (p->m % rows != 0)) * (p->n / 32 + (p->n % 32 != 0));
    Task task = {
        .output = outputs[0], .input = inputs[0], .weight = inputs[1], .bias = inputs[2],
        .p = p, .context = context, .packed = scratch,
    };
    if (p->m == 1 && p->k >= 256 && p->n / 32 < context->thread_pool->worker_count &&
        !p->rank && p->batches == 1 && p->a_col_stride == 1 && p->b_row_stride == 1) {
        size_t tiles = p->n / 4 + (p->n % 4 != 0);
        return context->thread_pool->run(context->thread_pool->context, tiles, narrow_project, &task);
    }
    if (p->batches == 1 && !p->rank && p->m == 1 && p->n % 8 == 0 && p->k % 8 == 0 &&
        p->k >= 64 && p->a_col_stride == 1 && p->b_row_stride == 1 && p->b_col_stride == p->k &&
        ((p->b_dtype == REDWOOD_FP16 && p->a_dtype == REDWOOD_BF16) ||
         (p->b_dtype == REDWOOD_BF16 && p->a_dtype == REDWOOD_BF16) ||
         (p->b_dtype == REDWOOD_FP32 && (p->a_dtype == REDWOOD_BF16 || p->a_dtype == REDWOOD_FP32)))) {
        return context->thread_pool->run(context->thread_pool->context, count, decode_tile, &task);
    }
    if (p->m == 1 && p->n >= 8 && p->k >= 64 &&
        p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
        p->a_col_stride == 1 && p->b_row_stride == 1 && p->b_col_stride == p->k) {
        return context->thread_pool->run(context->thread_pool->context, count, bf16_decode, &task);
    }
    if (packed_fp32(p)) {
        return context->thread_pool->run(context->thread_pool->context, panel_lanes(p->n), packed_panels, &task);
    }
    RedwoodTask run = p->a_col_stride == 1 && p->b_row_stride == 1 ? fast_dense_project : project;
    return context->thread_pool->run(context->thread_pool->context, count, run, &task);
}

REDWOOD_KERNEL const char *redwood_x86_dense_bias_fma_f16c_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _promote\n"
           "def bind(c):\n"
           "    x, weight, bias = c.inputs['x'], c.inputs['weight'], c.inputs['bias']\n"
           "    if bias.shape != weight.shape[:1] or bias.dtype not in {'fp16', 'bf16', 'fp32'} or (bias.strides or _contiguous_strides(bias.shape)) != _contiguous_strides(bias.shape):\n"
           "        raise ValueError('linear bias requires a contiguous channel vector')\n"
           "    result = _linear(c)\n"
           "    result['linear_dtype'] = _DTYPE_IDS[_promote(x.dtype, weight.dtype)]\n"
           "    result['bias_dtype'] = _DTYPE_IDS[bias.dtype]\n"
           "    return result\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight, bias=bias),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_bias_fma_f16c_parameters(void) {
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
        {"linear_dtype", "uint32_t", offsetof(Parameters, linear_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_bias_fma_f16c_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C
    };
    return &caps;
}
