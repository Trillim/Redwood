#if defined(__linux__) && defined(__x86_64__) && (defined(__clang__) ? __clang_major__ >= 14 : __GNUC__ >= 12)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(ARCH_REQ_XCOMP_PERM) && defined(ARCH_GET_XCOMP_PERM)
#define HAVE_AMX_BF16 1
#endif
#endif
#include "common.h"
#include <cpuid.h>
#include <immintrin.h>
#include <math.h>

#define MODE 0
#define VECTOR __attribute__((target("avx2")))

typedef struct {
    size_t batches, m, n, k, rank;
    const size_t *batch_shape, *a_batch_strides, *b_batch_strides;
    size_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
    uint32_t a_dtype, b_dtype, out_dtype;
    size_t a_storage_rows, a_storage_columns, b_storage_rows, b_storage_columns;
#if MODE != 3
    uint32_t linear_dtype, bias_dtype;
#endif
} Parameters;

enum { TILE_K = 2048, TILE_M = 512, TILE_MIN_M = 128, TILE_N = 64, TILE_LANES = 16 };
enum { TILE_WORKSPACE = TILE_M * TILE_N + TILE_N * TILE_K / 2 };

typedef struct {
    void *output;
    const void *input, *weight, *third;
    const Parameters *p;
    const RedwoodKernelContext *context;
    bool f16c;
    bool fma;
    float *packed;
    size_t lanes, tile_rows;
    bool rejected[TILE_LANES];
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
        p->a_col_stride == 1 && p->b_row_stride == 1 &&
        p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32 &&
        p->linear_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32;
}

#ifdef HAVE_AMX_BF16
static bool tile_shape(const Parameters *p) {
    return p->batches == 1 && !p->rank && p->m >= 32 && p->n >= 32 && p->k >= 256 &&
           p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16;
}

static size_t tile_count(const Parameters *p, size_t rows) {
    return ((p->m + rows - 1) / rows) * ((p->n + TILE_N - 1) / TILE_N);
}
#endif

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) || !redwood_float(p->out_dtype)
#if MODE != 3
        || !redwood_float(p->bias_dtype) || !redwood_float(p->linear_dtype)
#endif
#if MODE == 1 || MODE == 2
        || p->a_dtype != REDWOOD_FP32 || p->out_dtype != REDWOOD_FP32
#endif
#if MODE == 3
        || p->out_dtype != REDWOOD_FP32 || (p->a_dtype == p->b_dtype && p->a_dtype != REDWOOD_FP32)
        || p->rank || p->batches != 1 || p->a_col_stride != 1 || p->b_row_stride != 1 || p->b_col_stride != p->k
#endif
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
#if MODE == 3
    inputs[2] = inputs[1];
#else
    if (p->n > SIZE_MAX / redwood_itemsize(p->bias_dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = p->n * redwood_itemsize(p->bias_dtype);
#endif
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    if (packed_fp32(p)) {
        size_t depth = p->k < PANEL_DEPTH ? p->k : PANEL_DEPTH;
        *scratch = panel_lanes(p->n) * depth * PANEL_COLUMNS * sizeof(float);
    }
#ifdef HAVE_AMX_BF16
    if (tile_shape(p)) {
        // Reserve for the smaller row blocks even when the column count is dynamic.
        size_t tiles = tile_count(p, TILE_MIN_M);
        *scratch = (tiles < TILE_LANES ? tiles : TILE_LANES) * TILE_WORKSPACE * sizeof(float);
    }
#endif
    return REDWOOD_OK;
}

static unsigned optional_features(void) {
    unsigned eax, ebx, ecx, edx;
    return __get_cpuid(1, &eax, &ebx, &ecx, &edx) ? ecx : 0;
}

__attribute__((target("avx2,f16c"))) static __m256 load_half(const uint16_t *source) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)source));
}

VECTOR static inline __attribute__((always_inline)) __m256 load8(const void *data, size_t index, uint32_t dtype, bool f16c) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    const uint16_t *source = (const uint16_t *)data + index;
    if (dtype == REDWOOD_BF16) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)source)), 16));
    }
    if (f16c) {
        return load_half(source);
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
#if MODE == 0
    if (p->linear_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32) {
        ((float *)task->output)[index] = value + ((const float *)task->third)[column];
        return;
    }
#endif
#if MODE == 3
    (void)column;
    value = value / (1.0f + expf(-value)) * up;
#else
    (void)up;
    if (p->linear_dtype == REDWOOD_FP16) {
        value = redwood_fp16(redwood_to_fp16(value));
    } else if (p->linear_dtype == REDWOOD_BF16) {
        value = redwood_bf16(redwood_to_bf16(value));
    }
    value += redwood_load(task->third, column, p->bias_dtype).f;
#if MODE == 1
    value = value / (1.0f + expf(-value));
#elif MODE == 2
    value = value * (0.5f * (1.0f + erff(value * 0.70710678118654752440f)));
#endif
#endif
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

__attribute__((target("avx2,fma")))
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
            __m256 x = load8(task->input, a_base + k, REDWOOD_BF16, false);
            size_t weight = b_base + column * p->b_col_stride + k;
            if (count == 8) {
                for (size_t lane = 0; lane < 8; ++lane) {
                    __m256 w = load8(task->weight, weight + lane * p->b_col_stride, REDWOOD_BF16, false);
                    sums[lane] = _mm256_fmadd_ps(x, w, sums[lane]);
                }
            } else {
                __m256 w = load8(task->weight, weight, REDWOOD_BF16, false);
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
            store(task, batch * p->n + column + lane, column + lane, value, 0);
        }
        column += count;
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

__attribute__((target("avx2,fma")))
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
                __m256 x = load8(task->input, k, p->a_dtype, false);
                for (size_t lane = 0; lane < 8; ++lane) {
                    __m256 w = load8(task->weight, (column + lane) * p->k + k, weight_type, false);
                    sums[lane] = _mm256_fmadd_ps(x, w, sums[lane]);
                }
            }
        }
        for (size_t lane = 0; lane < 8; ++lane) {
            store(task, column + lane, column + lane, sum8(sums[lane]), 0);
        }
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma")))
static RedwoodStatus decode_tile(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    return task->p->b_dtype == REDWOOD_BF16 ? decode_block(task, tile, REDWOOD_BF16)
                                           : decode_block(task, tile, REDWOOD_FP32);
}

DENSE_FAST static inline __attribute__((always_inline)) RedwoodStatus project_rows(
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
            __m256 w0 = fast_load8(task->weight, b_base + column * p->b_col_stride + k, weight_type);
            __m256 w1 = fast_load8(task->weight, b_base + second * p->b_col_stride + k, weight_type);
            __m256 x = fast_load8(task->input, a_base + k, input_type);
            a0 = _mm256_fmadd_ps(x, w0, a0);
            a1 = _mm256_fmadd_ps(x, w1, a1);
            if (rows > 1) {
                x = fast_load8(task->input, a_base + p->a_row_stride + k, input_type);
                b0 = _mm256_fmadd_ps(x, w0, b0);
                b1 = _mm256_fmadd_ps(x, w1, b1);
            }
            if (rows > 2) {
                x = fast_load8(task->input, a_base + 2 * p->a_row_stride + k, input_type);
                c0 = _mm256_fmadd_ps(x, w0, c0);
                c1 = _mm256_fmadd_ps(x, w1, c1);
            }
            if (rows > 3) {
                x = fast_load8(task->input, a_base + 3 * p->a_row_stride + k, input_type);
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
            store(task, index + column, column, sums[r][0], 0);
            if (second != column) {
                store(task, index + second, second, sums[r][1], 0);
            }
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

DENSE_FAST static RedwoodStatus fast_dense_project(void *opaque, size_t tile, size_t worker) {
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
                            __m256 v = fast_load8(x, i * p->a_row_stride + k, REDWOOD_BF16);
                            sums[i][0] = _mm256_fmadd_ps(v, a, sums[i][0]);
                            sums[i][1] = _mm256_fmadd_ps(v, b, sums[i][1]);
                            sums[i][2] = _mm256_fmadd_ps(v, c, sums[i][2]);
                        }
                    }
                }
                for (size_t i = 0; i < 4; ++i) {
                    for (size_t j = 0; j < 3; ++j) {
                        store(task, (batch * p->m + row + i) * p->n + first + j, first + j, sum8(sums[i][j]), 0);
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

#if MODE == 3
DENSE_FAST static RedwoodStatus fast_glu_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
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
#endif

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
                weight = load8(task->weight, index, p->b_dtype, task->f16c);
#if MODE == 3
                up_weight = load8(task->third, index, p->b_dtype, task->f16c);
#endif
            } else {
                float lanes[8] = {0}, up_lanes[8] = {0};
                for (size_t lane = 0; lane < count; ++lane) {
                    lanes[lane] = redwood_load(task->weight, index + lane, p->b_dtype).f;
#if MODE == 3
                    up_lanes[lane] = redwood_load(task->third, index + lane, p->b_dtype).f;
#endif
                }
                weight = _mm256_loadu_ps(lanes);
                up_weight = _mm256_loadu_ps(up_lanes);
            }
            for (size_t row = 0; row < rows; ++row) {
                __m256 input = _mm256_set1_ps(redwood_load(task->input, a_base + row * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f);
                sums[row] = _mm256_add_ps(sums[row], _mm256_mul_ps(input, weight));
#if MODE == 3
                ups[row] = _mm256_add_ps(ups[row], _mm256_mul_ps(input, up_weight));
#else
                (void)up_weight;
#endif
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
    if (task->fma && task->f16c && p->a_col_stride == 1 && p->b_row_stride == 1) {
#if MODE == 3
        if (task->third != NULL) {
            return fast_glu_project(opaque, tile, worker);
        }
#endif
        return fast_dense_project(opaque, tile, worker);
    }
    const size_t tile_rows = MODE == 3 && task->third != NULL ? 2 : 4;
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
#if MODE == 3
                __m256 up_weights[2];
#endif
                for (size_t output = 0; output < columns; ++output) {
                    size_t index = b_base + (column + output) * p->b_col_stride + k;
                    weights[output] = load8(task->weight, index, p->b_dtype, task->f16c);
#if MODE == 3
                    up_weights[output] = load8(task->third, index, p->b_dtype, task->f16c);
#endif
                }
                for (size_t row = 0; row < rows; ++row) {
                    __m256 input = load8(task->input, a_base + row * p->a_row_stride + k, p->a_dtype, task->f16c);
                    for (size_t output = 0; output < columns; ++output) {
                        sums[row][output] = _mm256_add_ps(sums[row][output], _mm256_mul_ps(input, weights[output]));
#if MODE == 3
                        ups[row][output] = _mm256_add_ps(ups[row][output], _mm256_mul_ps(input, up_weights[output]));
#endif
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
#if MODE == 3
                    up_values[row][output] += input * redwood_load(task->third, index, p->b_dtype).f;
#endif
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

__attribute__((target("avx2,fma")))
static void packed_project(const Task *task, const float *weights, size_t first, size_t row,
                           size_t begin, size_t depth) {
    const Parameters *p = task->p;
    size_t rows = p->m - row < 6 ? p->m - row : 6;
    const float *input = (const float *)task->input + row * p->a_row_stride + begin;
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
        __m256 x = _mm256_broadcast_ss(a0 + k);
        s00 = _mm256_fmadd_ps(x, w0, s00);
        s01 = _mm256_fmadd_ps(x, w1, s01);
        x = _mm256_broadcast_ss(a1 + k);
        s10 = _mm256_fmadd_ps(x, w0, s10);
        s11 = _mm256_fmadd_ps(x, w1, s11);
        x = _mm256_broadcast_ss(a2 + k);
        s20 = _mm256_fmadd_ps(x, w0, s20);
        s21 = _mm256_fmadd_ps(x, w1, s21);
        x = _mm256_broadcast_ss(a3 + k);
        s30 = _mm256_fmadd_ps(x, w0, s30);
        s31 = _mm256_fmadd_ps(x, w1, s31);
        x = _mm256_broadcast_ss(a4 + k);
        s40 = _mm256_fmadd_ps(x, w0, s40);
        s41 = _mm256_fmadd_ps(x, w1, s41);
        x = _mm256_broadcast_ss(a5 + k);
        s50 = _mm256_fmadd_ps(x, w0, s50);
        s51 = _mm256_fmadd_ps(x, w1, s51);
    }
    bool last = begin + depth == p->k;
    __m256 bias_low = _mm256_setzero_ps(), bias_high = bias_low;
    if (last) {
        float bias[PANEL_COLUMNS] = {0};
        memcpy(bias, (const float *)task->third + first, count * sizeof(float));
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

#ifdef HAVE_AMX_BF16
// Tile data is an opt-in extended register state on Linux.
static bool tiles_available(void) {
    unsigned a, b, c, d;
    const unsigned features = (1u << 24) | (1u << 22);
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & features) != features) return false;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_OSXSAVE)) return false;
    unsigned long state;
    if (syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &state) != 0) return false;
    return (state & (1ul << 18)) || syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18) == 0;
}

// AMX flushes subnormals. Also reject infinities and NaNs, preserving both signed zeros.
VECTOR static inline __m256i exceptional(__m256i bits) {
    __m256i mag = _mm256_and_si256(bits, _mm256_set1_epi16(0x7fff));
    // Adding 128 wraps exponent 255 to negative.
    __m256i biased = _mm256_add_epi16(mag, _mm256_set1_epi16(128));
    __m256i bad = _mm256_cmpgt_epi16(_mm256_set1_epi16(256), biased);
    return _mm256_and_si256(bad, mag);
}

// A tile row holds the same adjacent pair of BF16 weights from each output column.
VECTOR static inline __attribute__((always_inline)) __m256i transpose_pairs(
    const uint8_t *w, size_t stride, uint8_t *dest, __m256i rejected
) {
    __m256i a[8], b[8];
    for (size_t i = 0; i < 8; ++i)
        a[i] = _mm256_loadu_si256((const __m256i *)(w + i * stride));
    for (size_t i = 0; i < 8; ++i) {
        rejected = _mm256_or_si256(rejected, exceptional(a[i]));
    }
    for (size_t i = 0; i < 8; i += 2) {
        b[i] = _mm256_unpacklo_epi32(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_epi32(a[i], a[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        a[i] = _mm256_unpacklo_epi64(b[i], b[i + 2]);
        a[i + 1] = _mm256_unpackhi_epi64(b[i], b[i + 2]);
        a[i + 2] = _mm256_unpacklo_epi64(b[i + 1], b[i + 3]);
        a[i + 3] = _mm256_unpackhi_epi64(b[i + 1], b[i + 3]);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_si256((__m256i *)(dest + i * 64), _mm256_permute2x128_si256(a[i], a[i + 4], 0x20));
        _mm256_storeu_si256((__m256i *)(dest + (i + 4) * 64), _mm256_permute2x128_si256(a[i], a[i + 4], 0x31));
    }
    return rejected;
}

__attribute__((target("amx-tile,amx-bf16")))
static void tile_panel(const uint8_t *x, size_t stride, const uint8_t *weights, float *out,
                       size_t rows, size_t n, size_t k, size_t depth, const uint8_t *last) {
    static const struct {
        uint8_t palette, reserved[15];
        uint16_t columns[16];
        uint8_t rows[16];
    } config = {1, {0}, {64, 64, 64, 64, 64, 64, 64, 64}, {16, 16, 16, 16, 16, 16, 16, 16}};
    // The eight registers hold a 2 x 2 output tile and two tiles from each input.
    _tile_loadconfig(&config);
    for (size_t i = 0; i < rows; i += 32) {
        const uint8_t *a = rows - i < 32 ? last : x + i * stride;
        for (size_t j = 0; j < n; j += 32) {
            const uint8_t *b = weights + j * k * 2;
            float *c = out + i * n + j;
            if (!depth) {
                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);
            } else {
                _tile_loadd(0, c, n * 4);
                _tile_loadd(1, c + 16, n * 4);
                _tile_loadd(2, c + 16 * n, n * 4);
                _tile_loadd(3, c + 16 * n + 16, n * 4);
            }
            for (size_t t = 0; t < k; t += 32) {
                _tile_loadd(4, a + t * 2, stride);
                _tile_stream_loadd(6, b + t * 32, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_loadd(5, a + 16 * stride + t * 2, stride);
                _tile_dpbf16ps(2, 5, 6);
                _tile_stream_loadd(7, b + t * 32 + k * 32, 64);
                _tile_dpbf16ps(1, 4, 7);
                _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stored(0, c, n * 4);
            _tile_stored(1, c + 16, n * 4);
            _tile_stored(2, c + 16 * n, n * 4);
            _tile_stored(3, c + 16 * n + 16, n * 4);
        }
    }
    _tile_release();
}

VECTOR static RedwoodStatus check_activations(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    Task *task = opaque;
    const Parameters *p = task->p;
    size_t first = p->m * lane / task->lanes;
    size_t end = p->m * (lane + 1) / task->lanes;
    __m256i rejected = _mm256_setzero_si256();
    for (size_t row = first; row < end; ++row) {
        if (!(row % 32) && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const uint8_t *x = (const uint8_t *)task->input + row * p->a_row_stride * 2;
        for (size_t i = 0; i < p->k; i += 16) {
            __m256i bits = _mm256_loadu_si256((const __m256i *)(x + i * 2));
            rejected = _mm256_or_si256(rejected, exceptional(bits));
        }
    }
    task->rejected[lane] = !_mm256_testz_si256(rejected, rejected);
    return REDWOOD_OK;
}

VECTOR static inline __m256i rounded_bf16(__m256 value) {
    __m256i v = _mm256_castps_si256(value);
    __m256i high = _mm256_srli_epi32(v, 16);
    __m256i magnitude = _mm256_and_si256(v, _mm256_set1_epi32(0x7fffffff));
    __m256i nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
    __m256i round = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(high, _mm256_set1_epi32(1)));
    __m256i out = _mm256_srli_epi32(_mm256_add_epi32(v, round), 16);
    return _mm256_blendv_epi8(out, _mm256_or_si256(high, _mm256_set1_epi32(64)), nan);
}

VECTOR static RedwoodStatus tile_block(Task *task, size_t tile, size_t worker, float *c) {
    const Parameters *p = task->p;
    size_t columns = (p->n + TILE_N - 1) / TILE_N;
    size_t row = tile / columns * task->tile_rows, column = tile % columns * TILE_N;
    size_t m = p->m - row < task->tile_rows ? p->m - row : task->tile_rows;
    size_t n = p->n - column < TILE_N ? p->n - column : TILE_N;
    uint8_t *b = (uint8_t *)(c + TILE_M * TILE_N);
    // The final partial tile reuses the last 32 rows. Store only its new suffix.
    const uint8_t *last = (const uint8_t *)task->input + (p->m - 32) * p->a_row_stride * 2;
    for (size_t d = 0; d < p->k; d += TILE_K) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t k = p->k - d < TILE_K ? p->k - d : TILE_K;
        __m256i rejected = _mm256_setzero_si256();
        for (size_t j = 0; j < n; j += 16) {
            const uint8_t *w = (const uint8_t *)task->weight + ((column + j) * p->b_col_stride + d) * 2;
            uint8_t *dst = b + j * k * 2;
            for (size_t t = 0; t < k; t += 16) {
                rejected = transpose_pairs(w + t * 2, p->b_col_stride * 2, dst + t * 32, rejected);
                rejected = transpose_pairs(w + t * 2 + p->b_col_stride * 16, p->b_col_stride * 2,
                                           dst + t * 32 + 32, rejected);
            }
        }
        const uint8_t *a = (const uint8_t *)task->input + (row * p->a_row_stride + d) * 2;
        if (!_mm256_testz_si256(rejected, rejected)) {
            for (size_t i = row; i < row + m; i += 4) {
                for (size_t j = column; j < column + n; j += 32) {
                    RedwoodStatus status = project(task, i / 4 * (p->n / 32) + j / 32, worker);
                    if (status != REDWOOD_OK) return status;
                }
            }
            return REDWOOD_OK;
        }
        tile_panel(a, p->a_row_stride * 2, b, c, m, n, k, d, last + d * 2);
    }
    for (size_t i = 0; i < m; ++i) {
        size_t source = i < m - m % 32 ? i : i + 32 - m % 32;
        if (p->linear_dtype == REDWOOD_BF16 && p->bias_dtype == REDWOOD_BF16 && p->out_dtype == REDWOOD_BF16) {
            for (size_t j = 0; j < n; j += 8) {
                __m256i linear = rounded_bf16(_mm256_loadu_ps(c + source * n + j));
                __m256 value = _mm256_castsi256_ps(_mm256_slli_epi32(linear, 16));
                __m256 bias = load8(task->third, column + j, REDWOOD_BF16, false);
                __m256i result = rounded_bf16(_mm256_add_ps(value, bias));
                __m128i bf = _mm_packus_epi32(_mm256_castsi256_si128(result), _mm256_extracti128_si256(result, 1));
                size_t index = (row + i) * p->n + column + j;
                _mm_storeu_si128((__m128i *)((uint8_t *)task->output + index * 2), bf);
            }
            continue;
        }
        for (size_t j = 0; j < n; ++j)
            store(task, (row + i) * p->n + column + j, column + j, c[source * n + j], 0);
    }
    return REDWOOD_OK;
}

static RedwoodStatus tile_bias(void *opaque, size_t lane, size_t worker) {
    Task *task = opaque;
    float *c = task->packed + lane * TILE_WORKSPACE;
    size_t count = tile_count(task->p, task->tile_rows);
    for (size_t tile = lane; tile < count; tile += task->lanes) {
        RedwoodStatus status = tile_block(task, tile, worker, c);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}
#endif

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_bias(void *const *outputs, const void *const *inputs, void *scratch, const void *parameters, const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_spans[3], output_span[1], scratch_span;
    RedwoodStatus status = requirements(parameters, input_spans, output_span, &scratch_span);
    if (status != REDWOOD_OK || !output_span[0]) {
        return status;
    }
    const Parameters *p = parameters;
    size_t rows = MODE == 3 ? 2 : 4;
    size_t count = p->batches * (p->m / rows + (p->m % rows != 0)) * (p->n / 32 + (p->n % 32 != 0));
    unsigned features = optional_features();
    Task task = {
        .output = outputs[0], .input = inputs[0], .weight = inputs[1], .third = inputs[2],
        .p = p, .context = context, .packed = scratch,
        .f16c = (features & (1u << 29)) != 0, .fma = (features & (1u << 12)) != 0
    };
#ifdef HAVE_AMX_BF16
    if (tile_shape(p) && p->n % 32 == 0 && p->k % 32 == 0 &&
        p->a_col_stride == 1 && p->b_row_stride == 1 && tiles_available()) {
        const RedwoodThreadPool *pool = context->thread_pool;
        // Split narrow outputs by row to keep workers busy.
        task.tile_rows = p->n < 8 * TILE_N ? TILE_MIN_M : TILE_M;
        size_t tiles = tile_count(p, task.tile_rows);
        task.lanes = tiles < TILE_LANES ? tiles : TILE_LANES;
        if (pool->worker_count && pool->worker_count < task.lanes) task.lanes = pool->worker_count;
        status = pool->run(pool->context, task.lanes, check_activations, &task);
        if (status != REDWOOD_OK) return status;
        bool rejected = false;
        for (size_t lane = 0; lane < task.lanes; ++lane) {
            rejected |= task.rejected[lane];
        }
        if (!rejected) {
            return pool->run(pool->context, task.lanes, tile_bias, &task);
        }
    }
#endif
    if (task.fma && p->batches == 1 && !p->rank && p->m == 1 && p->n % 8 == 0 && p->k % 8 == 0 &&
        p->k >= 64 && p->a_col_stride == 1 && p->b_row_stride == 1 && p->b_col_stride == p->k &&
        ((p->b_dtype == REDWOOD_BF16 && p->a_dtype == REDWOOD_BF16) ||
         (task.f16c && p->b_dtype == REDWOOD_FP32 && (p->a_dtype == REDWOOD_BF16 || p->a_dtype == REDWOOD_FP32)))) {
        return context->thread_pool->run(context->thread_pool->context, count, decode_tile, &task);
    }
    if (task.fma && p->m == 1 && p->n >= 8 && p->k >= 64 &&
        p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
        p->a_col_stride == 1 && p->b_row_stride == 1 && p->b_col_stride == p->k) {
        return context->thread_pool->run(context->thread_pool->context, count, bf16_decode, &task);
    }
    if (task.fma && packed_fp32(p)) {
        return context->thread_pool->run(context->thread_pool->context, panel_lanes(p->n), packed_panels, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, count, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_dense_bias_rdl(void) {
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


REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_bias_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_bias_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &caps;
}
