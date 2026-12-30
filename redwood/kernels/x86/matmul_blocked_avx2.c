#include "common.h"
#include <immintrin.h>
#define SIMD __attribute__((target("avx2,fma,f16c")))

enum { DIRECT_ROWS = 384, DIRECT_DEPTH = 384 };
enum { ROWS = 96, COLUMNS = 64, DEPTH = 128, LANES = 32 };
typedef struct {
    float left[ROWS * DEPTH], panel[DEPTH * 16], output[ROWS * COLUMNS];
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
    if (!redwood_float(p->a_dtype) || p->a_col_stride != 1 || (p->b_col_stride != 1 && p->b_row_stride != 1) ||
        !p->k || p->k % 8 || p->n % 16 || !redwood_float(p->out_dtype)) {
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

SIMD static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    __m128i v = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtph_ps(v);
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

SIMD static __m256i rounded(__m256 v) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i high = _mm256_srli_epi32(bits, 16);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(32767), _mm256_and_si256(high, _mm256_set1_epi32(1)));
    __m256i result = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    return _mm256_blendv_epi8(result, _mm256_or_si256(high, _mm256_set1_epi32(64)),
                              _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
}

SIMD static __m128i narrow(__m256 v, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    __m256i bits = rounded(v);
    return _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
}

SIMD static void store8(void *data, size_t index, uint32_t dtype, __m256 v) {
    if (dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)data + index, v);
    } else {
        _mm_storeu_si128((__m128i *)((uint16_t *)data + index), narrow(v, dtype));
    }
}

// Keep a 6 x 16 output tile in registers across the reduction.
SIMD static inline __attribute__((always_inline)) void product(const float *a, const float *b, float *out,
                                                               size_t depth, size_t input_stride, size_t stride, bool add) {
    __m256 lo[6] = {0}, hi[6] = {0};
    if (add) {
#pragma GCC unroll 6
        for (int i = 0; i < 6; ++i) {
            lo[i] = _mm256_loadu_ps(out + i * stride);
            hi[i] = _mm256_loadu_ps(out + i * stride + 8);
        }
    }
    for (size_t c = 0; c < depth; ++c) {
        __m256 left = _mm256_loadu_ps(b + c * 16), right = _mm256_loadu_ps(b + c * 16 + 8);
#pragma GCC unroll 6
        for (int i = 0; i < 6; ++i) {
            __m256 x = _mm256_set1_ps(a[i * input_stride + c]);
            lo[i] = _mm256_fmadd_ps(x, left, lo[i]);
            hi[i] = _mm256_fmadd_ps(x, right, hi[i]);
        }
    }
#pragma GCC unroll 6
    for (int i = 0; i < 6; ++i) {
        _mm256_storeu_ps(out + i * stride, lo[i]);
        _mm256_storeu_ps(out + i * stride + 8, hi[i]);
    }
}

// Transpose 8 x 8 blocks while converting the right operand to FP32.
SIMD static void transpose(float *panel, const void *data, size_t base, size_t stride, size_t depth,
                           uint32_t dtype) {
    for (size_t j = 0; j < 16; j += 8) {
        for (size_t c = 0; c < depth; c += 8) {
            __m256 row[8], pair[8], quad[8];
#pragma GCC unroll 8
            for (int i = 0; i < 8; i++) {
                row[i] = load8(data, base + (j + i) * stride + c, dtype);
            }
#pragma GCC unroll 4
            for (int i = 0; i < 8; i += 2) {
                pair[i] = _mm256_unpacklo_ps(row[i], row[i + 1]);
                pair[i + 1] = _mm256_unpackhi_ps(row[i], row[i + 1]);
            }
#pragma GCC unroll 2
            for (int i = 0; i < 8; i += 4) {
                quad[i] = _mm256_shuffle_ps(pair[i], pair[i + 2], 0x44);
                quad[i + 1] = _mm256_shuffle_ps(pair[i], pair[i + 2], 0xee);
                quad[i + 2] = _mm256_shuffle_ps(pair[i + 1], pair[i + 3], 0x44);
                quad[i + 3] = _mm256_shuffle_ps(pair[i + 1], pair[i + 3], 0xee);
            }
#pragma GCC unroll 4
            for (int i = 0; i < 4; i++) {
                _mm256_storeu_ps(panel + (c + i) * 16 + j, _mm256_permute2f128_ps(quad[i], quad[i + 4], 0x20));
                _mm256_storeu_ps(panel + (c + i + 4) * 16 + j, _mm256_permute2f128_ps(quad[i], quad[i + 4], 0x31));
            }
        }
    }
}

// Reuse the left operand and accumulate in the final output when no conversion is needed.
SIMD static RedwoodStatus direct(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const RedwoodMatmulParameters *p = task->p;
    size_t first = tile / (p->n / 16) * DIRECT_ROWS;
    size_t col = tile % (p->n / 16) * 16;
    size_t rows = p->m - first < DIRECT_ROWS ? p->m - first : DIRECT_ROWS;
    _Alignas(32) float panel[DIRECT_DEPTH * 16];
    for (size_t k = 0; k < p->k; k += DIRECT_DEPTH) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t depth = p->k - k < DIRECT_DEPTH ? p->k - k : DIRECT_DEPTH;
        transpose(panel, task->weight, col * p->b_col_stride + k, p->b_col_stride, depth, REDWOOD_FP32);
        size_t r = 0;
        for (; r + 6 <= rows; r += 6) {
            const float *in = (const float *)task->input + (first + r) * p->a_row_stride + k;
            float *out = (float *)task->output + (first + r) * p->n + col;
            product(in, panel, out, depth, p->a_row_stride, p->n, k != 0);
        }
        for (; r < rows; ++r) {
            const float *in = (const float *)task->input + (first + r) * p->a_row_stride + k;
            float *out = (float *)task->output + (first + r) * p->n + col;
            __m256 lo = k ? _mm256_loadu_ps(out) : _mm256_setzero_ps();
            __m256 hi = k ? _mm256_loadu_ps(out + 8) : _mm256_setzero_ps();
            for (size_t i = 0; i < depth; ++i) {
                __m256 x = _mm256_set1_ps(in[i]);
                lo = _mm256_fmadd_ps(x, _mm256_load_ps(panel + 16 * i), lo);
                hi = _mm256_fmadd_ps(x, _mm256_load_ps(panel + 16 * i + 8), hi);
            }
            _mm256_storeu_ps(out, lo);
            _mm256_storeu_ps(out + 8, hi);
        }
    }
    return REDWOOD_OK;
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
                for (size_t d = 0; d < depth; d += 8) {
                    _mm256_storeu_ps(w->left + r * depth + d,
                                     load8(t->input, a + r * p->a_row_stride + k + d, p->a_dtype));
                }
            }
            if (rows % 6) {
                memset(w->left + rows * depth, 0, (6 - rows % 6) * depth * sizeof(float));
            }
            for (size_t c = 0; c < cols; c += 16) {
                size_t base = b + k * p->b_row_stride + c * p->b_col_stride;
                if (p->b_col_stride == 1) {
                    for (size_t d = 0; d < depth; ++d) {
                        size_t offset = base + d * p->b_row_stride;
                        _mm256_storeu_ps(w->panel + 16 * d, load8(t->weight, offset, p->a_dtype));
                        _mm256_storeu_ps(w->panel + 16 * d + 8, load8(t->weight, offset + 8, p->a_dtype));
                    }
                } else {
                    transpose(w->panel, t->weight, base, p->b_col_stride, depth, p->a_dtype);
                }
                for (size_t r = 0; r < rows; r += 6) {
                    product(w->left + r * depth, w->panel, w->output + r * COLUMNS + c, depth, depth, COLUMNS, k != 0);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            size_t offset = ((batch * p->m + row + r) * p->n + col);
            for (size_t c = 0; c < cols; c += 8) {
                store8(t->output, offset + c, p->out_dtype, _mm256_loadu_ps(w->output + r * COLUMNS + c));
            }
        }
    }
    return REDWOOD_OK;
}

// A single input row can use the column vectors directly, without packing a GEMM panel.
SIMD static RedwoodStatus vector_product(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const RedwoodMatmulParameters *p = task->p;
    size_t first = tile * 4;
    __m256 sums[4] = {0};
    for (size_t k = 0; k < p->k; k += 8) {
        if (!(k % 1024) && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 x = load8(task->input, k, p->a_dtype);
        for (size_t i = 0; i < 4; ++i) {
            __m256 w = load8(task->weight, (first + i) * p->b_col_stride + k, p->a_dtype);
            sums[i] = _mm256_fmadd_ps(x, w, sums[i]);
        }
    }
    for (size_t i = 0; i < 4; ++i) {
        __m128 pair = _mm_add_ps(_mm256_castps256_ps128(sums[i]), _mm256_extractf128_ps(sums[i], 1));
        pair = _mm_hadd_ps(pair, pair);
        RedwoodValue value = {.f = _mm_cvtss_f32(_mm_hadd_ps(pair, pair))};
        redwood_store(task->output, first + i, p->out_dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_matmul_blocked_avx2(void *const *outputs, const void *const *inputs,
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
    if (p->m == 1 && p->batches == 1 && p->b_row_stride == 1 && p->k >= 256) {
        return context->thread_pool->run(context->thread_pool->context, p->n / 4, vector_product, &task);
    }
    if (p->batches == 1 && p->m >= 96 && p->b_row_stride == 1 && p->n >= 64 &&
        p->a_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32) {
        size_t panels = ((p->m + DIRECT_ROWS - 1) / DIRECT_ROWS) * (p->n / 16);
        return context->thread_pool->run(context->thread_pool->context, panels, direct, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, lanes, multiply, &task);
}

REDWOOD_KERNEL const char *redwood_x86_matmul_blocked_avx2_rdl(void) {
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
           "    if not k or not n or k % 8 or n % 16 or p['m'].maximum < 24:\n"
           "        raise ValueError('requires aligned matrix tiles')\n"
           "    if 'weight' in c.inputs and a.dtype == c.outputs[0].dtype == 'bf16':\n"
           "        if p['m'].maximum >= 32 and n >= 128 and k >= 256:\n"
           "            raise ValueError('prefer packed BF16 linear for large projections')\n"
           "    if p['a_col_stride'].value != 1 or 1 not in (p['b_row_stride'].value,p['b_col_stride'].value):\n"
           "        raise ValueError('requires contiguous rows or a transposed right matrix')\n"
           "    del p['b_dtype']\n"
           "    return p\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_matmul_blocked_avx2_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_matmul_blocked_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C};
    return &capabilities;
}
