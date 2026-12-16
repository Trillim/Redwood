#include "common.h"
#include <immintrin.h>
#include <math.h>

#define VECTOR __attribute__((target("avx2,f16c")))

typedef struct {
    size_t batches, m, n, k, rank;
    const size_t *batch_shape, *a_batch_strides, *b_batch_strides;
    size_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
    uint32_t a_dtype, b_dtype, out_dtype;
    size_t a_storage_rows, a_storage_columns, b_storage_rows, b_storage_columns;
} Projection;

typedef struct {
    void *output;
    const void *input, *weight, *third;
    const Projection *p;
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

static RedwoodStatus projection_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Projection *p = parameters;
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

VECTOR static float sum8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

VECTOR static void store(const Task *task, size_t index, size_t column, float value, float up) {
    const Projection *p = task->p;
    (void)column;
    if (task->third != NULL) {
        float decay = expf(-fabsf(value));
        float sigmoid = value >= 0 ? 1.0f / (1.0f + decay) : decay / (1.0f + decay);
        value = value * sigmoid * up;
    }
    RedwoodValue result = {.f = value};
    redwood_store(task->output, index, p->out_dtype, result);
}

#define DENSE_FAST __attribute__((target("avx2,fma,f16c")))

DENSE_FAST static inline __attribute__((always_inline)) __m256 fast_load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    __m128i bits = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtph_ps(bits);
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

DENSE_FAST static RedwoodStatus fast_dense_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Projection *p = task->p;
    size_t row_tiles = p->m / 4 + (p->m % 4 != 0);
    size_t column_tiles = p->n / 32 + (p->n % 32 != 0);
    size_t batch = tile / column_tiles / row_tiles;
    size_t row = tile / column_tiles % row_tiles * 4;
    size_t rows = p->m - row < 4 ? p->m - row : 4;
    size_t first = tile % column_tiles * 32, end = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    for (size_t column = first; column < end; column += 2) {
        size_t second = column + 1 < end ? column + 1 : column;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 w0 = fast_load8(task->weight, b_base + column * p->b_col_stride + k, p->b_dtype);
            __m256 w1 = fast_load8(task->weight, b_base + second * p->b_col_stride + k, p->b_dtype);
            __m256 x = fast_load8(task->input, a_base + k, p->a_dtype);
            a0 = _mm256_fmadd_ps(x, w0, a0);
            a1 = _mm256_fmadd_ps(x, w1, a1);
            if (rows > 1) {
                x = fast_load8(task->input, a_base + p->a_row_stride + k, p->a_dtype);
                b0 = _mm256_fmadd_ps(x, w0, b0);
                b1 = _mm256_fmadd_ps(x, w1, b1);
            }
            if (rows > 2) {
                x = fast_load8(task->input, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                c0 = _mm256_fmadd_ps(x, w0, c0);
                c1 = _mm256_fmadd_ps(x, w1, c1);
            }
            if (rows > 3) {
                x = fast_load8(task->input, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                d0 = _mm256_fmadd_ps(x, w0, d0);
                d1 = _mm256_fmadd_ps(x, w1, d1);
            }
        }
        float sums[4][2] = {{sum8(a0), sum8(a1)}, {sum8(b0), sum8(b1)}, {sum8(c0), sum8(c1)}, {sum8(d0), sum8(d1)}};
        for (; k < p->k; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                float x = redwood_load(task->input, a_base + r * p->a_row_stride + k, p->a_dtype).f;
                sums[r][0] += x * redwood_load(task->weight, b_base + column * p->b_col_stride + k, p->b_dtype).f;
                sums[r][1] += x * redwood_load(task->weight, b_base + second * p->b_col_stride + k, p->b_dtype).f;
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            size_t index = (batch * p->m + row + r) * p->n;
            store(task, index + column, column, sums[r][0], 0);
            if (second != column) {
                store(task, index + second, second, sums[r][1], 0);
            }
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

DENSE_FAST static RedwoodStatus fast_glu_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Projection *p = task->p;
    size_t row_tiles = p->m / 2 + (p->m % 2 != 0);
    size_t column_tiles = p->n / 32 + (p->n % 32 != 0);
    size_t batch = tile / column_tiles / row_tiles;
    size_t row = tile / column_tiles % row_tiles * 2;
    size_t rows = p->m - row < 2 ? p->m - row : 2;
    size_t first = tile % column_tiles * 32, end = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    for (size_t column = first; column < end; column += 2) {
        size_t second = column + 1 < end ? column + 1 : column;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t first_weight = b_base + column * p->b_col_stride + k;
            size_t second_weight = b_base + second * p->b_col_stride + k;
            __m256 w0 = fast_load8(task->weight, first_weight, p->b_dtype);
            __m256 w1 = fast_load8(task->weight, second_weight, p->b_dtype);
            __m256 u0 = fast_load8(task->third, first_weight, p->b_dtype);
            __m256 u1 = fast_load8(task->third, second_weight, p->b_dtype);
            __m256 x = fast_load8(task->input, a_base + k, p->a_dtype);
            a0 = _mm256_fmadd_ps(x, w0, a0);
            a1 = _mm256_fmadd_ps(x, w1, a1);
            c0 = _mm256_fmadd_ps(x, u0, c0);
            c1 = _mm256_fmadd_ps(x, u1, c1);
            if (rows > 1) {
                x = fast_load8(task->input, a_base + p->a_row_stride + k, p->a_dtype);
                b0 = _mm256_fmadd_ps(x, w0, b0);
                b1 = _mm256_fmadd_ps(x, w1, b1);
                d0 = _mm256_fmadd_ps(x, u0, d0);
                d1 = _mm256_fmadd_ps(x, u1, d1);
            }
        }
        float gates[2][2] = {{sum8(a0), sum8(a1)}, {sum8(b0), sum8(b1)}};
        float ups[2][2] = {{sum8(c0), sum8(c1)}, {sum8(d0), sum8(d1)}};
        for (; k < p->k; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                float x = redwood_load(task->input, a_base + r * p->a_row_stride + k, p->a_dtype).f;
                size_t first_weight = b_base + column * p->b_col_stride + k;
                size_t second_weight = b_base + second * p->b_col_stride + k;
                gates[r][0] += x * redwood_load(task->weight, first_weight, p->b_dtype).f;
                gates[r][1] += x * redwood_load(task->weight, second_weight, p->b_dtype).f;
                ups[r][0] += x * redwood_load(task->third, first_weight, p->b_dtype).f;
                ups[r][1] += x * redwood_load(task->third, second_weight, p->b_dtype).f;
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            size_t index = (batch * p->m + row + r) * p->n;
            store(task, index + column, column, gates[r][0], ups[r][0]);
            if (second != column) {
                store(task, index + second, second, gates[r][1], ups[r][1]);
            }
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}
DENSE_FAST static RedwoodStatus fast_glu_prefill(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Projection *p = task->p;
    size_t column_tiles = p->n / 32 + (p->n % 32 != 0);
    size_t row = tile / column_tiles * 4;
    size_t rows = p->m - row < 4 ? p->m - row : 4;
    size_t first = tile % column_tiles * 32, end = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = row * p->a_row_stride;
    size_t a1 = rows > 1 ? a_base + p->a_row_stride : a_base;
    size_t a2 = rows > 2 ? a_base + 2 * p->a_row_stride : a_base;
    size_t a3 = rows > 3 ? a_base + 3 * p->a_row_stride : a_base;
    for (size_t column = first; column < end; ++column) {
        __m256 gate0 = _mm256_setzero_ps(), gate1 = gate0, gate2 = gate0, gate3 = gate0;
        __m256 up0 = gate0, up1 = gate0, up2 = gate0, up3 = gate0;
        size_t weight = column * p->b_col_stride;
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 gate = fast_load8(task->weight, weight + k, p->b_dtype);
            __m256 up = fast_load8(task->third, weight + k, p->b_dtype);
            __m256 x = fast_load8(task->input, a_base + k, p->a_dtype);
            gate0 = _mm256_fmadd_ps(x, gate, gate0);
            up0 = _mm256_fmadd_ps(x, up, up0);
            x = fast_load8(task->input, a1 + k, p->a_dtype);
            gate1 = _mm256_fmadd_ps(x, gate, gate1);
            up1 = _mm256_fmadd_ps(x, up, up1);
            x = fast_load8(task->input, a2 + k, p->a_dtype);
            gate2 = _mm256_fmadd_ps(x, gate, gate2);
            up2 = _mm256_fmadd_ps(x, up, up2);
            x = fast_load8(task->input, a3 + k, p->a_dtype);
            gate3 = _mm256_fmadd_ps(x, gate, gate3);
            up3 = _mm256_fmadd_ps(x, up, up3);
        }
        const __m256 gates[] = {gate0, gate1, gate2, gate3}, ups[] = {up0, up1, up2, up3};
        for (size_t r = 0; r < rows; ++r) {
            float gate = sum8(gates[r]), up = sum8(ups[r]);
            size_t input = a_base + r * p->a_row_stride;
            for (size_t depth = k; depth < p->k; ++depth) {
                float x = redwood_load(task->input, input + depth, p->a_dtype).f;
                gate += x * redwood_load(task->weight, weight + depth, p->b_dtype).f;
                up += x * redwood_load(task->third, weight + depth, p->b_dtype).f;
            }
            store(task, (row + r) * p->n + column, column, gate, up);
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

typedef struct {
    size_t rows, input_width, hidden_width, output_width;
    size_t x_row_stride, x_storage_rows, x_storage_columns;
    uint32_t x_dtype, gate_dtype, down_dtype;
} Parameters;

static void projections(const Parameters *p, Projection *gate, Projection *down) {
    *gate = (Projection){
        .batches = 1, .m = p->rows, .n = p->hidden_width, .k = p->input_width,
        .a_row_stride = p->x_row_stride, .a_col_stride = 1,
        .b_row_stride = 1, .b_col_stride = p->input_width,
        .a_dtype = p->x_dtype, .b_dtype = p->gate_dtype, .out_dtype = REDWOOD_FP32,
        .a_storage_rows = p->x_storage_rows, .a_storage_columns = p->x_storage_columns,
        .b_storage_rows = p->hidden_width, .b_storage_columns = p->input_width
    };
    *down = (Projection){
        .batches = 1, .m = p->rows, .n = p->output_width, .k = p->hidden_width,
        .a_row_stride = p->hidden_width, .a_col_stride = 1,
        .b_row_stride = 1, .b_col_stride = p->hidden_width,
        .a_dtype = REDWOOD_FP32, .b_dtype = p->down_dtype, .out_dtype = REDWOOD_FP32,
        .a_storage_rows = p->rows, .a_storage_columns = p->hidden_width,
        .b_storage_rows = p->output_width, .b_storage_columns = p->hidden_width
    };
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = inputs[3] = outputs[0] = *scratch = 0;
    Projection gate, down;
    projections(p, &gate, &down);
    size_t gate_inputs[3], down_inputs[3], hidden[1], unused;
    RedwoodStatus status = projection_requirements(&gate, gate_inputs, hidden, &unused);
    if (status != REDWOOD_OK) {
        return status;
    }
    status = projection_requirements(&down, down_inputs, outputs, &unused);
    if (status != REDWOOD_OK) {
        return status;
    }
    inputs[0] = gate_inputs[0];
    inputs[1] = inputs[2] = gate_inputs[1];
    inputs[3] = down_inputs[1];
    *scratch = hidden[0];
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

static bool use_decode(const Projection *p) {
    return p->m == 1 && p->b_dtype == REDWOOD_FP16 && p->n % 8 == 0 && p->k % 8 == 0;
}

DENSE_FAST static RedwoodStatus decode(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Projection *p = t->p;
    size_t first = tile * 32, end = p->n - first < 32 ? p->n : first + 32;
    for (size_t col = first; col < end; col += 8) {
        float values[2][8] = {0};
        for (size_t pass = 0; pass < (t->third ? 2u : 1u); ++pass) {
            const void *weight = pass ? t->third : t->weight;
            bool prefetch = t->context->thread_pool->worker_count == 1 && p->n - col >= 16;
            __m256 sums[8] = {0};
            for (size_t block = 0; block < p->k; block += 1024) {
                if (t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t last = p->k - block < 1024 ? p->k : block + 1024;
                for (size_t k = block; k < last; k += 8) {
                    if (prefetch && (k & 31) == 0) {
                        for (size_t i = 0; i < 8; ++i) {
                            size_t index = (col + i + 8) * p->b_col_stride + k;
                            _mm_prefetch((const char *)((const uint16_t *)weight + index), _MM_HINT_T2);
                        }
                    }
                    __m256 x = fast_load8(t->input, k, p->a_dtype);
                    for (size_t i = 0; i < 8; ++i) {
                        size_t index = (col + i) * p->b_col_stride + k;
                        sums[i] = _mm256_fmadd_ps(x, fast_load8(weight, index, REDWOOD_FP16), sums[i]);
                    }
                }
            }
            for (size_t i = 0; i < 8; ++i) {
                values[pass][i] = sum8(sums[i]);
            }
        }
        for (size_t i = 0; i < 8; ++i) {
            store(t, col + i, col + i, values[0][i], values[1][i]);
        }
    }
    return REDWOOD_OK;
}

enum { MR = 6, NR = 16, ROWS = 96, COLS = 128, DEPTH = 64 };

static bool use_packed(const Projection *p) {
    return p->m >= 32 && p->n >= 64 && p->n % NR == 0 && p->k >= 128 && p->k % 8 == 0 &&
           p->b_dtype == REDWOOD_FP16 && (p->a_dtype == REDWOOD_BF16 || p->a_dtype == REDWOOD_FP32) &&
           p->out_dtype == REDWOOD_FP32;
}

DENSE_FAST static inline void pack_weights8(const uint16_t *w, size_t stride, float *b) {
    __m256 a[8], t[8];
    for (size_t i = 0; i < 8; ++i) a[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i * stride)));
    for (size_t i = 0; i < 8; i += 2) {
        t[i] = _mm256_unpacklo_ps(a[i], a[i + 1]);
        t[i + 1] = _mm256_unpackhi_ps(a[i], a[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        a[i] = _mm256_shuffle_ps(t[i], t[i + 2], 0x44);
        a[i + 1] = _mm256_shuffle_ps(t[i], t[i + 2], 0xee);
        a[i + 2] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0x44);
        a[i + 3] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0xee);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_ps(b + i * 16, _mm256_permute2f128_ps(a[i], a[i + 4], 0x20));
        _mm256_storeu_ps(b + (i + 4) * 16, _mm256_permute2f128_ps(a[i], a[i + 4], 0x31));
    }
}

// Twelve accumulators keep a 6x16 tile in registers across the reduction.
DENSE_FAST static inline __attribute__((always_inline)) void multiply_tile(
    const float *restrict a, const float *restrict b, float *restrict c, size_t n, size_t k, bool first
) {
    __m256 acc[MR][NR / 8];
    for (size_t i = 0; i < MR; ++i) {
        for (size_t j = 0; j < NR / 8; ++j) {
            acc[i][j] = first ? _mm256_setzero_ps() : _mm256_loadu_ps(c + i * n + j * 8);
        }
    }
    for (size_t t = 0; t < k; ++t) {
        __m256 y[NR / 8];
        for (size_t j = 0; j < NR / 8; ++j) {
            y[j] = _mm256_loadu_ps(b + t * NR + j * 8);
        }
        for (size_t i = 0; i < MR; ++i) {
            __m256 x = _mm256_broadcast_ss(a + i * k + t);
            for (size_t j = 0; j < NR / 8; ++j) {
                acc[i][j] = _mm256_fmadd_ps(x, y[j], acc[i][j]);
            }
        }
    }
    for (size_t i = 0; i < MR; ++i) {
        for (size_t j = 0; j < NR / 8; ++j) {
            _mm256_storeu_ps(c + i * n + j * 8, acc[i][j]);
        }
    }
}

DENSE_FAST static RedwoodStatus packed(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Projection *p = t->p;
    size_t tiles = (p->n + COLS - 1) / COLS;
    size_t row = tile / tiles * ROWS, col = tile % tiles * COLS;
    size_t m = p->m - row < ROWS ? p->m - row : ROWS;
    size_t n = p->n - col < COLS ? p->n - col : COLS;
    float a[ROWS * DEPTH], b[NR * DEPTH], c[ROWS * COLS], up[ROWS * COLS];
    for (size_t start = 0; start < p->k; start += DEPTH) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t k = p->k - start < DEPTH ? p->k - start : DEPTH;
        for (size_t i = 0; i < m; ++i) {
            for (size_t d = 0; d < k; d += 8) {
                __m256 x = fast_load8(t->input, (row + i) * p->a_row_stride + start + d, p->a_dtype);
                _mm256_storeu_ps(a + i * k + d, x);
            }
        }
        for (size_t i = m; i % MR; ++i) memset(a + i * k, 0, k * sizeof(float));
        for (size_t pass = 0; pass < (t->third ? 2u : 1u); ++pass) {
            const uint16_t *weight = pass ? t->third : t->weight;
            float *dest = pass ? up : c;
            for (size_t j = 0; j < n; j += NR) {
                const uint16_t *w = weight + (col + j) * p->b_col_stride + start;
                for (size_t d = 0; d < k; d += 8) {
                    pack_weights8(w + d, p->b_col_stride, b + d * NR);
                    pack_weights8(w + 8 * p->b_col_stride + d, p->b_col_stride, b + d * NR + 8);
                }
                for (size_t i = 0; i < m; i += MR) {
                    multiply_tile(a + i * k, b, dest + i * n + j, n, k, start == 0);
                }
            }
        }
    }
    for (size_t i = 0; i < m; ++i) {
        size_t index = (row + i) * p->n + col;
        if (t->third) {
            for (size_t j = 0; j < n; ++j) {
                store(t, index + j, col + j, c[i * n + j], up[i * n + j]);
            }
            continue;
        }
        memcpy((float *)t->output + index, c + i * n, n * sizeof(float));
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_ffn_fma_f16c(void *const *outputs, const void *const *inputs, void *scratch, const void *parameters, const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t input_spans[4], output_span[1], scratch_span;
    RedwoodStatus status = requirements(p, input_spans, output_span, &scratch_span);
    if (status != REDWOOD_OK || !output_span[0]) {
        return status;
    }
    Projection gate, down;
    projections(p, &gate, &down);
    Task gate_task = {scratch, inputs[0], inputs[1], inputs[2], &gate, context};
    size_t row_tiles = p->rows / 2 + (p->rows % 2 != 0);
    size_t column_tiles = p->hidden_width / 32 + (p->hidden_width % 32 != 0);
    RedwoodTask gate_project = use_decode(&gate) ? decode : fast_glu_project;
    if (use_packed(&gate)) {
        row_tiles = (gate.m + ROWS - 1) / ROWS;
        column_tiles = (gate.n + COLS - 1) / COLS;
        gate_project = packed;
    } else if (p->rows >= 4) {
        row_tiles = p->rows / 4 + (p->rows % 4 != 0);
        gate_project = fast_glu_prefill;
    }
    status = context->thread_pool->run(context->thread_pool->context, row_tiles * column_tiles, gate_project, &gate_task);
    if (status != REDWOOD_OK) {
        return status;
    }
    Task down_task = {outputs[0], scratch, inputs[3], NULL, &down, context};
    if (use_packed(&down)) {
        row_tiles = (down.m + ROWS - 1) / ROWS;
        column_tiles = (down.n + COLS - 1) / COLS;
        return context->thread_pool->run(context->thread_pool->context, row_tiles * column_tiles, packed, &down_task);
    }
    row_tiles = p->rows / 4 + (p->rows % 4 != 0);
    column_tiles = p->output_width / 32 + (p->output_width % 32 != 0);
    RedwoodTask down_project = use_decode(&down) ? decode : fast_dense_project;
    return context->thread_pool->run(context->thread_pool->context, row_tiles * column_tiles, down_project, &down_task);
}
REDWOOD_KERNEL const char *redwood_x86_dense_ffn_fma_f16c_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _constant_expression, _DTYPE_IDS\n"
           "from redwood.compiler.kernels.kernel_dataclasses import _KernelBindingContext\n"
           "from redwood.compiler.passes.infer import _promote\n"
           "def bind(c):\n"
           "    x, gate, up, down = (c.inputs[name] for name in ('x', 'gate', 'up', 'down'))\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or gate.dtype != up.dtype or gate.shape != up.shape or len(gate.shape) != 2 or len(down.shape) != 2 or down.shape[1] != gate.shape[0] or _promote(x.dtype, gate.dtype) != 'fp32' or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('fused FFN requires compatible floating projections to FP32')\n"
           "    for weight in (gate, up, down):\n"
           "        if weight.dtype not in {'fp16', 'bf16', 'fp32'} or (weight.strides or _contiguous_strides(weight.shape)) != _contiguous_strides(weight.shape):\n"
           "            raise ValueError('fused FFN requires canonical floating weights')\n"
           "    base = _linear(_KernelBindingContext({'x': x, 'weight': gate}, c.outputs, c.attrs))\n"
           "    if base['a_col_stride'] != _constant_expression(1):\n"
           "        raise ValueError('fused FFN requires contiguous input channels')\n"
           "    return {'rows': base['m'], 'input_width': base['k'], 'hidden_width': base['n'], 'output_width': down.shape[0], 'x_row_stride': base['a_row_stride'], 'x_storage_rows': base['a_storage_rows'], 'x_storage_columns': base['a_storage_columns'], 'x_dtype': base['a_dtype'], 'gate_dtype': base['b_dtype'], 'down_dtype': _DTYPE_IDS[down.dtype]}\n"
           "def pattern(x: Tensor, gate: Tensor, up: Tensor, down: Tensor, *, up_bias=None, down_bias=None, gate_bias=None, activation=Silu) -> tuple[Tensor, ...]:\n"
           "    if gate is None or up_bias is not None or down_bias is not None or gate_bias is not None or activation is not Silu:\n"
           "        raise ValueError('fused FFN requires an unbiased SiLU gate')\n"
           "    return (FFN(x, up=up, down=down, gate=gate, activation=activation),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_ffn_fma_f16c_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"input_width", "size_t", offsetof(Parameters, input_width), NULL},
        {"hidden_width", "size_t", offsetof(Parameters, hidden_width), NULL},
        {"output_width", "size_t", offsetof(Parameters, output_width), NULL},
        {"x_row_stride", "size_t", offsetof(Parameters, x_row_stride), NULL},
        {"x_storage_rows", "size_t", offsetof(Parameters, x_storage_rows), NULL},
        {"x_storage_columns", "size_t", offsetof(Parameters, x_storage_columns), NULL},
        {"x_dtype", "uint32_t", offsetof(Parameters, x_dtype), NULL},
        {"gate_dtype", "uint32_t", offsetof(Parameters, gate_dtype), NULL},
        {"down_dtype", "uint32_t", offsetof(Parameters, down_dtype), NULL},
    };
    static const size_t input_alignments[] = {1, 1, 1, 1}, output_alignments[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, can_alias, input_alignments, output_alignments, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_ffn_fma_f16c_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C | REDWOOD_CAP_LIBM};
    return &caps;
}
