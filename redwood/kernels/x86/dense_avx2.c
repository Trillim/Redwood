#include "common.h"
#include <immintrin.h>
#define WIDE __attribute__((target("avx2,fma")))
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

typedef struct {
    void *output;
    const void *input, *weight;
    const RedwoodMatmulParameters *p;
    const RedwoodKernelContext *context;
    size_t tile_width;
} Task;

enum { MAX_LANES = 16 };
enum { PACK_ROWS = 48, PACK_COLS = 256, PACK_DEPTH = 384 };
typedef struct {
    float packed[PACK_COLS * PACK_DEPTH];
} MixedPanel;

typedef struct {
    const Task *task;
    MixedPanel *panels;
    size_t lanes;
} MixedTask;

static size_t mixed_lanes(const RedwoodMatmulParameters *p) {
    // Reserve for smaller, aligned runtime dimensions even if the bounds are unaligned.
    if (p->m < 32 || p->k < 256 ||
        p->a_dtype != REDWOOD_FP32 || p->b_dtype != REDWOOD_BF16 || p->out_dtype != REDWOOD_FP32)
        return 0;
    return p->n / 32 < MAX_LANES ? p->n / 32 : MAX_LANES;
}

static bool floating(uint32_t dtype) { return dtype == REDWOOD_FP16 || dtype == REDWOOD_BF16 || dtype == REDWOOD_FP32; }
static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodMatmulParameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (p->rank || p->batches != 1 || p->a_col_stride != 1 || p->b_row_stride != 1 || !floating(p->a_dtype) ||
        !floating(p->b_dtype) || !floating(p->out_dtype))
        return REDWOOD_ERROR;
    if (!p->m || !p->n) return REDWOOD_OK;
    if (p->m > SIZE_MAX / p->n || p->m * p->n > SIZE_MAX / redwood_itemsize(p->out_dtype)) return REDWOOD_ERROR;
    size_t rows[] = {p->a_storage_rows, p->b_storage_rows}, columns[] = {p->a_storage_columns, p->b_storage_columns};
    uint32_t types[] = {p->a_dtype, p->b_dtype};
    for (size_t i = 0; i < 2; ++i) {
        if (columns[i] && rows[i] > SIZE_MAX / redwood_itemsize(types[i]) / columns[i]) return REDWOOD_ERROR;
        inputs[i] = rows[i] * columns[i] * redwood_itemsize(types[i]);
    }
    if (p->k) {
        if (p->a_row_stride && p->m - 1 > (SIZE_MAX - p->k) / p->a_row_stride) return REDWOOD_ERROR;
        if (p->b_col_stride && p->n - 1 > (SIZE_MAX - p->k) / p->b_col_stride) return REDWOOD_ERROR;
        if ((p->m - 1) * p->a_row_stride + p->k > rows[0] * columns[0] ||
            (p->n - 1) * p->b_col_stride + p->k > rows[1] * columns[1])
            return REDWOOD_ERROR;
    }
    *scratch = mixed_lanes(p) * sizeof(MixedPanel);
    outputs[0] = p->m * p->n * redwood_itemsize(p->out_dtype);
    return REDWOOD_OK;
}
WIDE static inline __attribute__((always_inline)) __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)data + index);
    __m128i v = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}
WIDE static float sum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_hadd_ps(s, s));
}
static void store(const Task *t, size_t row, size_t col, float x) {
    RedwoodValue value = {.f = x};
    redwood_store(t->output, row * t->p->n + col, t->p->out_dtype, value);
}
WIDE static inline __m256 load_bf16(const uint16_t *data) {
    __m128i bits = _mm_loadu_si128((const __m128i *)data);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

WIDE static inline __attribute__((always_inline)) RedwoodStatus decode_blocks(
    const Task *task, size_t first, size_t end, bool fp32_input
) {
    const RedwoodMatmulParameters *p = task->p;
    const uint16_t *weights = task->weight;
    const size_t width = p->k;
    size_t distance = width;
    if (fp32_input && distance > 1792) distance = 1792;
    for (size_t col = first; col < end; col += 4) {
        __m256 sums[4] = {0};
        const uint16_t *w = weights + col * width;
        for (size_t start = 0; start < width;) {
            if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t stop = width - start < 4096 ? width : start + 4096;
            for (size_t k = start; k < stop; k += 32) {
                // Continue each stream at the corresponding column in the next group.
                size_t ahead = k + distance;
                if (ahead < width || p->n - col >= 8) {
                    if (ahead >= width) ahead += 3 * width;
                    for (size_t i = 0; i < 4; ++i) {
                        _mm_prefetch((const char *)(w + i * width + ahead), _MM_HINT_T2);
                    }
                }
                for (size_t j = 0; j < 32; j += 8) {
                    __m256 x = fp32_input ? _mm256_loadu_ps((const float *)task->input + k + j) :
                        load_bf16((const uint16_t *)task->input + k + j);
                    for (size_t i = 0; i < 4; ++i) {
                        sums[i] = _mm256_fmadd_ps(x, load_bf16(w + i * width + k + j), sums[i]);
                    }
                }
            }
            start = stop;
        }
        for (size_t i = 0; i < 4; ++i) {
            store(task, 0, col + i, sum8(sums[i]));
        }
    }
    return REDWOOD_OK;
}

WIDE static RedwoodStatus decode_bf16(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const RedwoodMatmulParameters *p = task->p;
    size_t first = tile * task->tile_width;
    size_t end = p->n - first < task->tile_width ? p->n : first + task->tile_width;
    bool fp32_input = p->a_dtype == REDWOOD_FP32;
    if (p->k % 32 == 0 && p->n % 4 == 0) {
        return fp32_input ? decode_blocks(task, first, end, true) : decode_blocks(task, first, end, false);
    }
    const uint16_t *weights = task->weight;
    for (size_t column = first; column < end;) {
        size_t count = end - column >= 8 ? 8 : 1;
        __m256 sums[8] = {0};
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 x = fp32_input ? _mm256_loadu_ps((const float *)task->input + k) :
                load_bf16((const uint16_t *)task->input + k);
            const uint16_t *weight = weights + column * p->b_col_stride + k;
            if (count == 8) {
                for (size_t lane = 0; lane < 8; ++lane) {
                    sums[lane] = _mm256_fmadd_ps(x, load_bf16(weight + lane * p->b_col_stride), sums[lane]);
                }
            } else {
                sums[0] = _mm256_fmadd_ps(x, load_bf16(weight), sums[0]);
            }
        }
        for (size_t lane = 0; lane < count; ++lane) {
            size_t weight = (column + lane) * p->b_col_stride;
            float value = sum8(sums[lane]);
            for (size_t depth = k; depth < p->k; ++depth) {
                float x = redwood_load(task->input, depth, p->a_dtype).f;
                float w = redwood_load(weights, weight + depth, REDWOOD_BF16).f;
                value += x * w;
            }
            store(task, 0, column + lane, value);
        }
        column += count;
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

WIDE static inline __attribute__((always_inline)) RedwoodStatus project_rows(
    const Task *t, size_t row, size_t rows, size_t first, size_t end,
    uint32_t input_type, uint32_t weight_type) {
    const RedwoodMatmulParameters *p = t->p;
    for (size_t column = first; column < end; column += 2) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t second = column + 1 < end ? column + 1 : column;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
        size_t k = 0;
        for (; p->k - k >= 8; k += 8) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            __m256 w0 = load8(t->weight, column * p->b_col_stride + k, weight_type),
                   w1 = load8(t->weight, second * p->b_col_stride + k, weight_type);
            __m256 x = load8(t->input, row * p->a_row_stride + k, input_type);
            a0 = _mm256_fmadd_ps(x, w0, a0);
            a1 = _mm256_fmadd_ps(x, w1, a1);
            if (rows > 1) {
                x = load8(t->input, (row + 1) * p->a_row_stride + k, input_type);
                b0 = _mm256_fmadd_ps(x, w0, b0);
                b1 = _mm256_fmadd_ps(x, w1, b1);
            }
            if (rows > 2) {
                x = load8(t->input, (row + 2) * p->a_row_stride + k, input_type);
                c0 = _mm256_fmadd_ps(x, w0, c0);
                c1 = _mm256_fmadd_ps(x, w1, c1);
            }
            if (rows > 3) {
                x = load8(t->input, (row + 3) * p->a_row_stride + k, input_type);
                d0 = _mm256_fmadd_ps(x, w0, d0);
                d1 = _mm256_fmadd_ps(x, w1, d1);
            }
        }
        float sums[4][2] = {{sum8(a0), sum8(a1)}, {sum8(b0), sum8(b1)}, {sum8(c0), sum8(c1)}, {sum8(d0), sum8(d1)}};
        for (; k < p->k; ++k)
            for (size_t r = 0; r < rows; ++r) {
                float x = redwood_load(t->input, (row + r) * p->a_row_stride + k, input_type).f;
                sums[r][0] += x * redwood_load(t->weight, column * p->b_col_stride + k, weight_type).f;
                sums[r][1] += x * redwood_load(t->weight, second * p->b_col_stride + k, weight_type).f;
            }
        for (size_t r = 0; r < rows; ++r) {
            store(t, row + r, column, sums[r][0]);
            if (second != column) store(t, row + r, second, sums[r][1]);
        }
    }
    return REDWOOD_OK;
}

WIDE static RedwoodStatus decode_fp32(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const RedwoodMatmulParameters *p = task->p;
    size_t first = tile * 64;
    size_t end = p->n - first < 64 ? p->n : first + 64;
    size_t column = first;
    for (; end - column >= 8; column += 8) {
        const float *w = (const float *)task->weight + column * p->k;
        __m256 sums[8] = {0};
        for (size_t start = 0; start < p->k; start += 1024) {
            if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t stop = p->k - start < 1024 ? p->k : start + 1024;
            for (size_t k = start; k < stop; k += 16) {
                if (p->n - column >= 16) {
                    for (size_t i = 0; i < 8; ++i) {
                        _mm_prefetch((const char *)(w + (i + 8) * p->k + k), _MM_HINT_T2);
                    }
                }
                for (size_t j = 0; j < 16; j += 8) {
                    __m256 x = load8(task->input, k + j, p->a_dtype);
                    for (size_t i = 0; i < 8; ++i) {
                        sums[i] = _mm256_fmadd_ps(x, _mm256_loadu_ps(w + i * p->k + k + j), sums[i]);
                    }
                }
            }
        }
        for (size_t i = 0; i < 8; ++i) {
            store(task, 0, column + i, sum8(sums[i]));
        }
    }
    return project_rows(task, 0, 1, column, end, p->a_dtype, REDWOOD_FP32);
}

enum { PREFILL_COLUMNS = 48 };

WIDE static RedwoodStatus prefill(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t blocks = p->m / 4 + (p->m % 4 != 0);
    size_t row = tile % blocks * 4;
    size_t first = tile / blocks * PREFILL_COLUMNS;
    size_t end = p->n - first < PREFILL_COLUMNS ? p->n : first + PREFILL_COLUMNS;
    if (p->m - row < 4) {
        return project_rows(t, row, p->m - row, first, end, REDWOOD_FP32, REDWOOD_BF16);
    }

    const float *x = (const float *)t->input + row * p->a_row_stride;
    const uint16_t *weights = t->weight;
    size_t column = first;
    for (; end - column >= 3; column += 3) {
        const uint16_t *w = weights + column * p->b_col_stride;
        // Twelve accumulators, three weight vectors and one activation fill the AVX2 registers.
        __m256 sums[4][3] = {0};
        size_t k = 0;
        while (k < p->k) {
            if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t stop = p->k - k < 1024 ? p->k : k + 1024;
            for (; k < stop; k += 8) {
                __m256 w0 = load_bf16(w + k);
                __m256 w1 = load_bf16(w + p->b_col_stride + k);
                __m256 w2 = load_bf16(w + 2 * p->b_col_stride + k);
                for (size_t i = 0; i < 4; ++i) {
                    __m256 a = _mm256_loadu_ps(x + i * p->a_row_stride + k);
                    sums[i][0] = _mm256_fmadd_ps(a, w0, sums[i][0]);
                    sums[i][1] = _mm256_fmadd_ps(a, w1, sums[i][1]);
                    sums[i][2] = _mm256_fmadd_ps(a, w2, sums[i][2]);
                }
            }
        }
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                size_t index = (row + i) * p->n + column + j;
                redwood_store(t->output, index, REDWOOD_FP32, (RedwoodValue){.f = sum8(sums[i][j])});
            }
        }
    }
    return project_rows(t, row, 4, column, end, REDWOOD_FP32, REDWOOD_BF16);
}

WIDE static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t tiles = p->n / 64 + (p->n % 64 != 0), row = tile / tiles * 4, first = tile % tiles * 64;
    size_t rows = p->m - row < 4 ? p->m - row : 4, end = p->n - first < 64 ? p->n : first + 64;
    if (p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_FP32) {
        if (rows == 4) {
            return project_rows(t, row, 4, first, end, REDWOOD_BF16, REDWOOD_FP32);
        }
        if (rows == 1) {
            return project_rows(t, row, 1, first, end, REDWOOD_BF16, REDWOOD_FP32);
        }
    }
    if (rows == 4 && p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16) {
        return project_rows(t, row, 4, first, end, REDWOOD_BF16, REDWOOD_BF16);
    }
    if (rows == 4 && p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_BF16) {
        return project_rows(t, row, 4, first, end, REDWOOD_FP32, REDWOOD_BF16);
    }
    return project_rows(t, row, rows, first, end, p->a_dtype, p->b_dtype);
}

static RedwoodStatus portable(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t tiles = p->n / 16 + (p->n % 16 != 0), row = tile / tiles, first = tile % tiles * 16,
           end = p->n - first < 16 ? p->n : first + 16;
    for (size_t col = first; col < end; ++col) {
        float value = 0;
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            value += redwood_load(t->input, row * p->a_row_stride + k, p->a_dtype).f *
                     redwood_load(t->weight, col * p->b_col_stride + k, p->b_dtype).f;
        }
        store(t, row, col, value);
    }
    return REDWOOD_OK;
}

// Transpose eight columns into one half of a 16-column FP32 panel.
WIDE static inline void pack_weights8(const uint16_t *w, size_t stride, float *b) {
    __m256 a[8], t[8];
    for (size_t i = 0; i < 8; ++i) a[i] = load_bf16(w + i * stride);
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

WIDE static inline __attribute__((always_inline)) void gemm16(
    const float *x, size_t stride, const float *b, float *out, size_t n, size_t rows,
    size_t length, bool first) {
    __m256 left[6] = {0}, right[6] = {0};
    if (!first) {
        for (size_t i = 0; i < rows; ++i) {
            left[i] = _mm256_loadu_ps(out + i * n);
            right[i] = _mm256_loadu_ps(out + i * n + 8);
        }
    }
    for (size_t k = 0; k < length; ++k) {
        __m256 l = _mm256_loadu_ps(b + 16 * k);
        __m256 r = _mm256_loadu_ps(b + 16 * k + 8);
        for (size_t i = 0; i < rows; ++i) {
            __m256 a = _mm256_broadcast_ss(x + i * stride + k);
            left[i] = _mm256_fmadd_ps(l, a, left[i]);
            right[i] = _mm256_fmadd_ps(r, a, right[i]);
        }
    }
    for (size_t i = 0; i < rows; ++i) {
        _mm256_storeu_ps(out + i * n, left[i]);
        _mm256_storeu_ps(out + i * n + 8, right[i]);
    }
}

WIDE static RedwoodStatus packed_prefill(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const MixedTask *work = opaque;
    const Task *t = work->task;
    const RedwoodMatmulParameters *p = t->p;
    size_t first = p->n / 32 * lane / work->lanes * 32;
    size_t end = p->n / 32 * (lane + 1) / work->lanes * 32;
    float *panel = work->panels[lane].packed;
    for (size_t col = first; col < end; col += PACK_COLS) {
        size_t cols = end - col < PACK_COLS ? end - col : PACK_COLS;
        for (size_t d = 0; d < p->k; d += PACK_DEPTH) {
            size_t length = p->k - d < PACK_DEPTH ? p->k - d : PACK_DEPTH;
            for (size_t j = 0; j < cols; j += 16) {
                if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
                const uint16_t *w = (const uint16_t *)t->weight + (col + j) * p->b_col_stride + d;
                for (size_t k = 0; k < length; k += 8) {
                    float *b = panel + j * length + k * 16;
                    pack_weights8(w + k, p->b_col_stride, b);
                    pack_weights8(w + k + 8 * p->b_col_stride, p->b_col_stride, b + 8);
                }
            }
            for (size_t row = 0; row < p->m; row += PACK_ROWS) {
                size_t rows = p->m - row < PACK_ROWS ? p->m - row : PACK_ROWS;
                for (size_t j = 0; j < cols; j += 16) {
                    if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
                    const float *b = panel + j * length;
                    for (size_t i = 0; i < rows; i += 6) {
                        const float *x = (const float *)t->input + (row + i) * p->a_row_stride + d;
                        float *out = (float *)t->output + (row + i) * p->n + col + j;
                        if (rows - i >= 6)
                            gemm16(x, p->a_row_stride, b, out, p->n, 6, length, d == 0);
                        else
                            gemm16(x, p->a_row_stride, b, out, p->n, rows - i, length, d == 0);
                    }
                }
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_avx2(void *const *outputs, const void *const *inputs, void *scratch,
                                                    const void *parameters, const RedwoodKernelContext *context) {
    const RedwoodMatmulParameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->m || !p->n) return REDWOOD_OK;
    Task task = {outputs[0], inputs[0], inputs[1], p, context, 64};
    if (p->a_dtype == REDWOOD_FP16 || p->b_dtype == REDWOOD_FP16) {
        size_t tiles = p->n / 16 + (p->n % 16 != 0);
        return context->thread_pool->run(context->thread_pool->context, p->m * tiles, portable, &task);
    }
    bool bf16_weight_vector = p->b_dtype == REDWOOD_BF16 && p->b_col_stride == p->k &&
        (p->a_dtype == REDWOOD_BF16 || (p->a_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32));
    if (p->m == 1 && p->n >= 8 && p->k >= 64 && bf16_weight_vector) {
        size_t tiles = p->n / task.tile_width + (p->n % task.tile_width != 0);
        return context->thread_pool->run(context->thread_pool->context, tiles, decode_bf16, &task);
    }
    size_t rows = p->m / 4 + (p->m % 4 != 0), tiles = p->n / 64 + (p->n % 64 != 0);
    if (p->m == 1 && p->k >= 64 && p->k % 16 == 0 && p->b_col_stride == p->k &&
        p->b_dtype == REDWOOD_FP32 && (p->a_dtype == REDWOOD_FP32 || p->a_dtype == REDWOOD_BF16)) {
        return context->thread_pool->run(context->thread_pool->context, tiles, decode_fp32, &task);
    }
    if (p->m > 1 && p->n >= 3 && p->k >= 8 && p->k % 8 == 0 &&
        p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_BF16 && p->out_dtype == REDWOOD_FP32) {
        size_t lanes = mixed_lanes(p);
        if (scratch && lanes && p->k % 64 == 0 && p->n % 32 == 0) {
            const RedwoodThreadPool *pool = context->thread_pool;
            if (pool->worker_count && pool->worker_count < lanes) lanes = pool->worker_count;
            MixedTask work = {&task, scratch, lanes};
            if (p->m >= 192) return pool->run(pool->context, lanes, packed_prefill, &work);
        }
        tiles = p->n / PREFILL_COLUMNS + (p->n % PREFILL_COLUMNS != 0);
        return context->thread_pool->run(context->thread_pool->context, rows * tiles, prefill, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, rows * tiles, project, &task);
}
REDWOOD_KERNEL const char *redwood_x86_dense_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _linear\n"
           "def bind(context):\n"
           "    y = context.outputs[0]\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (*context.inputs.values(), y)):\n"
           "        raise ValueError('requires floating-point tensors')\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous output')\n"
           "    p = _linear(context)\n"
           "    if p['a_col_stride'].value != 1 or p['b_row_stride'].value != 1:\n"
           "        raise ValueError('requires contiguous reduction axes')\n"
           "    return p\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_avx2_parameters(void) {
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
        {"b_storage_columns", "size_t", offsetof(RedwoodMatmulParameters, b_storage_columns), NULL}};
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(RedwoodMatmulParameters),
                                                  REDWOOD_ALIGNOF(RedwoodMatmulParameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  2,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  REDWOOD_ALIGNOF(float)};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM
    };
    return &caps;
}
