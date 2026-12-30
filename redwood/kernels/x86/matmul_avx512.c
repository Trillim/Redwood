#include "common.h"
#include <immintrin.h>
#include <math.h>
#define SIMD __attribute__((target("avx2,fma,avx512f")))

enum { ROWS = 96, COLUMNS = 96, DEPTH = 128, LANES = 32 };
typedef struct {
    float left[ROWS * DEPTH], panel[DEPTH * 32], output[ROWS * COLUMNS];
} Workspace;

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
    Workspace *scratch;
    size_t lanes;
} Task;

static bool extent(size_t base, size_t rows, size_t columns, size_t row_stride, size_t column_stride,
                   size_t capacity) {
    if (!rows || !columns) {
        return true;
    }
    if (row_stride && rows - 1 > (SIZE_MAX - base) / row_stride) {
        return false;
    }
    base += (rows - 1) * row_stride;
    if (column_stride && columns - 1 > (SIZE_MAX - base) / column_stride) {
        return false;
    }
    return base + (columns - 1) * column_stride < capacity;
}
static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodMatmulParameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || p->a_col_stride != 1 ||
        (p->b_col_stride != 1 && (p->b_row_stride != 1 || p->b_col_stride > INT32_MAX / 16)) || !p->k ||
        p->k % 16 || p->n % 32 || !redwood_float(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    if (!p->batches || !p->m || !p->n) {
        return REDWOOD_OK;
    }
    if (p->m > SIZE_MAX / p->n || p->batches > SIZE_MAX / p->m / p->n / redwood_itemsize(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t rows[] = {p->a_storage_rows, p->b_storage_rows},
           columns[] = {p->a_storage_columns, p->b_storage_columns};
    size_t itemsize = redwood_itemsize(p->a_dtype);
    for (size_t i = 0; i < 2; ++i) {
        if (columns[i] && rows[i] > SIZE_MAX / itemsize / columns[i]) {
            return REDWOOD_ERROR;
        }
        inputs[i] = rows[i] * columns[i] * itemsize;
    }
    size_t batches = 1;
    for (size_t i = 0; i < p->rank; ++i) {
        if (!p->batch_shape[i] || batches > SIZE_MAX / p->batch_shape[i]) {
            return REDWOOD_ERROR;
        }
        batches *= p->batch_shape[i];
    }
    size_t a_span, b_span;
    if (batches != p->batches || !redwood_span(p->rank, p->batch_shape, p->a_batch_strides, &a_span) ||
        !redwood_span(p->rank, p->batch_shape, p->b_batch_strides, &b_span)) {
        return REDWOOD_ERROR;
    }
    size_t a_base = a_span ? a_span - 1 : 0, b_base = b_span ? b_span - 1 : 0;
    if (!extent(a_base, p->m, p->k, p->a_row_stride, p->a_col_stride, rows[0] * columns[0]) ||
        !extent(b_base, p->k, p->n, p->b_row_stride, p->b_col_stride, rows[1] * columns[1])) {
        return REDWOOD_ERROR;
    }
    size_t tiles = p->batches * ((p->m + ROWS - 1) / ROWS) * ((p->n + COLUMNS - 1) / COLUMNS);
    *scratch = (tiles < LANES ? tiles : LANES) * sizeof(Workspace);
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    return REDWOOD_OK;
}
SIMD static inline __m512 load16(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm512_loadu_ps((const float *)data + index);
    }
    __m256i v = _mm256_loadu_si256((const __m256i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm512_cvtph_ps(v);
    }
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

SIMD static void store16(void *data, size_t index, uint32_t dtype, __m512 v) {
    if (dtype == REDWOOD_FP32) {
        _mm512_storeu_ps((float *)data + index, v);
        return;
    }
    if (dtype == REDWOOD_FP16) {
        __m256i half = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256((__m256i *)((uint16_t *)data + index), half);
        return;
    }
    __m512i bits = _mm512_castps_si512(v);
    __m512i high = _mm512_srli_epi32(bits, 16);
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_si512(high, _mm512_set1_epi32(1)));
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
    rounded = _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q),
                                    _mm512_or_si512(high, _mm512_set1_epi32(64)));
    _mm256_storeu_si256((__m256i *)((uint16_t *)data + index), _mm512_cvtepi32_epi16(rounded));
}

// Keep a 12 x 32 output tile in registers across the reduction.
SIMD static inline __attribute__((always_inline)) void product(const float *a, const float *b, float *out,
                                                               size_t depth, size_t stride, bool add) {
    __m512 lo[12] = {0}, hi[12] = {0};
    if (add) {
#pragma GCC unroll 12
        for (int i = 0; i < 12; ++i) {
            lo[i] = _mm512_loadu_ps(out + i * stride);
            hi[i] = _mm512_loadu_ps(out + i * stride + 16);
        }
    }
    for (size_t c = 0; c < depth; ++c) {
        __m512 left = _mm512_loadu_ps(b + c * 32), right = _mm512_loadu_ps(b + c * 32 + 16);
#pragma GCC unroll 12
        for (int i = 0; i < 12; ++i) {
            __m512 x = _mm512_set1_ps(a[i * depth + c]);
            lo[i] = _mm512_fmadd_ps(x, left, lo[i]);
            hi[i] = _mm512_fmadd_ps(x, right, hi[i]);
        }
    }
#pragma GCC unroll 12
    for (int i = 0; i < 12; ++i) {
        _mm512_storeu_ps(out + i * stride, lo[i]);
        _mm512_storeu_ps(out + i * stride + 16, hi[i]);
    }
}

SIMD static void transpose(float *panel, const void *matrix, size_t offset, size_t stride, size_t width,
                           uint32_t dtype) {
    __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i indices = _mm512_mullo_epi32(lanes, _mm512_set1_epi32((int)stride));
    for (size_t j = 0; j < 32; j += 16) {
        size_t start = offset + j * stride;
        if (dtype == REDWOOD_FP32) {
            for (size_t c = 0; c < width; ++c) {
                __m512 v = _mm512_i32gather_ps(indices, (const float *)matrix + start + c, 4);
                _mm512_storeu_ps(panel + 32 * c + j, v);
            }
        } else {
            // A gather fetches two consecutive channels from each of 16 rows.
            for (size_t c = 0; c < width; c += 2) {
                __m512i pair = _mm512_i32gather_epi32(indices, (const uint16_t *)matrix + start + c, 2);
                __m512 a, b;
                if (dtype == REDWOOD_FP16) {
                    a = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(pair));
                    b = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(pair, 16)));
                } else {
                    a = _mm512_castsi512_ps(_mm512_slli_epi32(pair, 16));
                    b = _mm512_castsi512_ps(_mm512_and_si512(pair, _mm512_set1_epi32(-65536)));
                }
                _mm512_storeu_ps(panel + c * 32 + j, a);
                _mm512_storeu_ps(panel + (c + 1) * 32 + j, b);
            }
        }
    }
}

SIMD static RedwoodStatus multiply(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    Workspace *w = t->scratch + lane;
    size_t across = (p->n + COLUMNS - 1) / COLUMNS, per_batch = across * ((p->m + ROWS - 1) / ROWS);
    for (size_t tile = lane; tile < p->batches * per_batch; tile += t->lanes) {
        size_t batch = tile / per_batch;
        size_t row = tile % per_batch / across * ROWS, col = tile % across * COLUMNS;
        size_t rows = p->m - row < ROWS ? p->m - row : ROWS;
        size_t cols = p->n - col < COLUMNS ? p->n - col : COLUMNS;
        size_t a = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
        size_t b = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides) + col * p->b_col_stride;
        for (size_t k = 0; k < p->k; k += DEPTH) {
            if (t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t depth = p->k - k < DEPTH ? p->k - k : DEPTH;
            for (size_t r = 0; r < rows; ++r) {
                for (size_t d = 0; d < depth; d += 16) {
                    _mm512_storeu_ps(w->left + r * depth + d,
                                     load16(t->input, a + r * p->a_row_stride + k + d, p->a_dtype));
                }
            }
            if (rows % 12) {
                memset(w->left + rows * depth, 0, (12 - rows % 12) * depth * sizeof(float));
            }
            for (size_t c = 0; c < cols; c += 32) {
                size_t base = b + k * p->b_row_stride + c * p->b_col_stride;
                if (p->b_col_stride == 1) {
                    for (size_t d = 0; d < depth; ++d) {
                        size_t offset = base + d * p->b_row_stride;
                        _mm512_storeu_ps(w->panel + 32 * d, load16(t->weight, offset, p->a_dtype));
                        _mm512_storeu_ps(w->panel + 32 * d + 16, load16(t->weight, offset + 16, p->a_dtype));
                    }
                } else {
                    transpose(w->panel, t->weight, base, p->b_col_stride, depth, p->a_dtype);
                }
                for (size_t r = 0; r < rows; r += 12) {
                    product(w->left + r * depth, w->panel, w->output + r * COLUMNS + c, depth, COLUMNS, k != 0);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            size_t offset = ((batch * p->m + row + r) * p->n + col);
            for (size_t c = 0; c < cols; c += 16) {
                store16(t->output, offset + c, p->out_dtype, _mm512_loadu_ps(w->output + r * COLUMNS + c));
            }
        }
    }
    return REDWOOD_OK;
}

// A dynamic prompt dimension becomes a single row during generation.
SIMD static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t batch = tile / (p->n / 16), col = tile % (p->n / 16) * 16;
    size_t a = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides);
    size_t b = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    for (size_t j = col; j < col + 16; j += 8) {
        __m512 sums[8] = {0};
        for (size_t k = 0; k < p->k; k += 16) {
            if (!(k % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m512 x = load16(t->input, a + k, p->a_dtype);
#pragma GCC unroll 8
            for (size_t r = 0; r < 8; ++r) {
                __m512 w = load16(t->weight, b + (j + r) * p->b_col_stride + k, p->a_dtype);
                sums[r] = _mm512_fmadd_ps(x, w, sums[r]);
            }
        }
        for (size_t r = 0; r < 8; ++r) {
            RedwoodValue value = {.f = _mm512_reduce_add_ps(sums[r])};
            redwood_store(t->output, batch * p->n + j + r, p->out_dtype, value);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_matmul_avx512(void *const *outputs, const void *const *inputs,
                                                       void *scratch, const void *parameters,
                                                       const RedwoodKernelContext *context) {
    const RedwoodMatmulParameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->batches || !p->m || !p->n) {
        return REDWOOD_OK;
    }
    size_t tiles = p->batches * ((p->m + ROWS - 1) / ROWS) * ((p->n + COLUMNS - 1) / COLUMNS);
    size_t lanes = tiles < LANES ? tiles : LANES;
    Task task = {outputs[0], inputs[0], inputs[1], p, context, scratch, lanes};
    if (p->m == 1 && p->b_row_stride == 1) {
        return context->thread_pool->run(context->thread_pool->context, p->batches * (p->n / 16), project, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, lanes, multiply, &task);
}

REDWOOD_KERNEL const char *redwood_x86_matmul_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _matmul\n"
           "\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Matmul(a, b),)\n"
           "\n"
           "def dense(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n"
           "\n"
           "pattern_variants = {dense: ('x', 'weight')}\n"
           "\n"
           "def bind(c):\n"
           "    if 'weight' in c.inputs:\n"
           "        p = _linear(c)\n"
           "        a, b = c.inputs['x'], c.inputs['weight']\n"
           "    else:\n"
           "        p = _matmul(c)\n"
           "        a, b = c.inputs['a'], c.inputs['b']\n"
           "    k, n = p['k'].value, p['n'].value\n"
           "    if a.dtype != b.dtype or a.dtype not in ('fp16','bf16','fp32'):\n"
           "        raise ValueError('requires matching floating inputs')\n"
           "    if not k or not n or k % 16 or n % 32 or p['m'].maximum < 24:\n"
           "        raise ValueError('requires aligned matrix tiles')\n"
           "    if p['a_col_stride'].value != 1 or 1 not in (p['b_row_stride'].value,p['b_col_stride'].value):\n"
           "        raise ValueError('requires contiguous rows or a transposed right matrix')\n"
           "    del p['b_dtype']\n"
           "    return p\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_matmul_avx512_parameters(void) {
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
                                                  64};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_matmul_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F};
    return &capabilities;
}
