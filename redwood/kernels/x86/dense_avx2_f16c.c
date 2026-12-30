#include "common.h"
#include <immintrin.h>
#define FAST __attribute__((target("avx2,fma,f16c")))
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
} Task;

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
    if (p->a_dtype != REDWOOD_FP16 && p->b_dtype != REDWOOD_FP16) return REDWOOD_ERROR;
    outputs[0] = p->m * p->n * redwood_itemsize(p->out_dtype);
    return REDWOOD_OK;
}
FAST static inline __attribute__((always_inline)) __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)data + index);
    __m128i v = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) return _mm256_cvtph_ps(v);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}
FAST static float sum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_hadd_ps(s, s));
}
static void store(const Task *t, size_t row, size_t col, float x) {
    RedwoodValue value = {.f = x};
    redwood_store(t->output, row * t->p->n + col, t->p->out_dtype, value);
}
FAST static inline __attribute__((always_inline)) RedwoodStatus project_rows(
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

FAST static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t tiles = p->n / 64 + (p->n % 64 != 0), row = tile / tiles * 4, first = tile % tiles * 64;
    size_t rows = p->m - row < 4 ? p->m - row : 4, end = p->n - first < 64 ? p->n : first + 64;
    return project_rows(t, row, rows, first, end, p->a_dtype, p->b_dtype);
}

FAST static RedwoodStatus decode(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t first = tile * 32, end = p->n - first < 32 ? p->n : first + 32;
    for (size_t col = first; col < end; col += 8) {
        if (end - col < 8) {
            return project_rows(t, 0, 1, col, end, p->a_dtype, REDWOOD_FP16);
        }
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
                        _mm_prefetch((const char *)((const uint16_t *)t->weight + index), _MM_HINT_T2);
                    }
                }
                __m256 x = load8(t->input, k, p->a_dtype);
                for (size_t i = 0; i < 8; ++i) {
                    size_t index = (col + i) * p->b_col_stride + k;
                    sums[i] = _mm256_fmadd_ps(x, load8(t->weight, index, REDWOOD_FP16), sums[i]);
                }
            }
        }
        for (size_t i = 0; i < 8; ++i) {
            store(t, 0, col + i, sum8(sums[i]));
        }
    }
    return REDWOOD_OK;
}

enum { MR = 6, NR = 16, ROWS = 96, COLS = 128, DEPTH = 64 };

static bool use_packed(const RedwoodMatmulParameters *p) {
    return p->m >= 32 && p->n >= 64 && p->n % NR == 0 && p->k >= 128 && p->k % 8 == 0 &&
           p->b_dtype == REDWOOD_FP16 && (p->a_dtype == REDWOOD_BF16 || p->a_dtype == REDWOOD_FP32) &&
           p->out_dtype == REDWOOD_FP32;
}

FAST static inline void pack_weights8(const uint16_t *w, size_t stride, float *b) {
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
FAST static inline __attribute__((always_inline)) void multiply_tile(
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

FAST static RedwoodStatus packed(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t tiles = (p->n + COLS - 1) / COLS;
    size_t row = tile / tiles * ROWS, col = tile % tiles * COLS;
    size_t m = p->m - row < ROWS ? p->m - row : ROWS;
    size_t n = p->n - col < COLS ? p->n - col : COLS;
    float a[ROWS * DEPTH], b[NR * DEPTH], c[ROWS * COLS];
    for (size_t start = 0; start < p->k; start += DEPTH) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t k = p->k - start < DEPTH ? p->k - start : DEPTH;
        for (size_t i = 0; i < m; ++i) {
            for (size_t d = 0; d < k; d += 8) {
                __m256 x = load8(t->input, (row + i) * p->a_row_stride + start + d, p->a_dtype);
                _mm256_storeu_ps(a + i * k + d, x);
            }
        }
        for (size_t i = m; i % MR; ++i) memset(a + i * k, 0, k * sizeof(float));
        for (size_t j = 0; j < n; j += NR) {
            const uint16_t *w = (const uint16_t *)t->weight + (col + j) * p->b_col_stride + start;
            for (size_t d = 0; d < k; d += 8) {
                pack_weights8(w + d, p->b_col_stride, b + d * NR);
                pack_weights8(w + 8 * p->b_col_stride + d, p->b_col_stride, b + d * NR + 8);
            }
            for (size_t i = 0; i < m; i += MR) {
                multiply_tile(a + i * k, b, c + i * n + j, n, k, start == 0);
            }
        }
    }
    for (size_t i = 0; i < m; ++i) {
        size_t index = (row + i) * p->n + col;
        memcpy((float *)t->output + index, c + i * n, n * sizeof(float));
    }
    return REDWOOD_OK;
}

FAST static RedwoodStatus narrow_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    size_t first = tile * 4;
    size_t end = task->p->n - first < 4 ? task->p->n : first + 4;
    return project_rows(task, 0, 1, first, end, task->p->a_dtype, task->p->b_dtype);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_avx2_f16c(void *const *outputs, const void *const *inputs, void *scratch,
                                                    const void *parameters, const RedwoodKernelContext *context) {
    const RedwoodMatmulParameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->m || !p->n) return REDWOOD_OK;
    (void)scratch;
    Task task = {outputs[0], inputs[0], inputs[1], p, context};
    if (p->m == 1 && p->k >= 256 && p->n / 32 < context->thread_pool->worker_count) {
        size_t tiles = p->n / 4 + (p->n % 4 != 0);
        return context->thread_pool->run(context->thread_pool->context, tiles, narrow_project, &task);
    }
    if (p->m == 1 && p->b_dtype == REDWOOD_FP16 && p->k % 8 == 0 && p->n >= 8) {
        return context->thread_pool->run(context->thread_pool->context, (p->n + 31) / 32, decode, &task);
    }
    if (use_packed(p)) {
        size_t count = ((p->m + ROWS - 1) / ROWS) * ((p->n + COLS - 1) / COLS);
        return context->thread_pool->run(context->thread_pool->context, count, packed, &task);
    }
    size_t rows = p->m / 4 + (p->m % 4 != 0), tiles = p->n / 64 + (p->n % 64 != 0);
    return context->thread_pool->run(context->thread_pool->context, rows * tiles, project, &task);
}
REDWOOD_KERNEL const char *redwood_x86_dense_avx2_f16c_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _linear\n"
           "def bind(context):\n"
           "    if context.inputs['x'].dtype != 'fp16' and context.inputs['weight'].dtype != 'fp16':\n"
           "        raise ValueError('requires an FP16 operand')\n"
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
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_avx2_f16c_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_avx2_f16c_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C | REDWOOD_CAP_LIBM
    };
    return &caps;
}
