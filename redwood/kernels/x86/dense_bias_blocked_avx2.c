#include "common.h"
#include <immintrin.h>
#define SIMD __attribute__((target("avx2,fma,f16c")))

enum { ROWS = 96, COLUMNS = 64, DEPTH = 128, LANES = 32 };
typedef struct {
    float left[ROWS * DEPTH], panel[DEPTH * 16], output[ROWS * COLUMNS];
} Workspace;

typedef struct {
    size_t rows, width, outputs;
    uint32_t dtype;
} Parameters;

typedef struct {
    uint16_t *output;
    const uint16_t *input, *weight, *bias;
    const Parameters *p;
    const RedwoodKernelContext *context;
    Workspace *scratch;
    size_t lanes;
} Task;

static size_t tasks(const Parameters *p) {
    size_t count = ((p->rows + ROWS - 1) / ROWS) * ((p->outputs + COLUMNS - 1) / COLUMNS);
    return count < LANES ? count : LANES;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((p->dtype != REDWOOD_FP16 && p->dtype != REDWOOD_BF16) || !p->width || p->width % 8 || !p->outputs ||
        p->outputs % 16 || p->outputs > SIZE_MAX / 2 / p->width || p->rows > SIZE_MAX / 2 / p->width ||
        p->rows > SIZE_MAX / 2 / p->outputs) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * 2;
    inputs[1] = p->outputs * p->width * 2;
    inputs[2] = p->outputs * 2;
    outputs[0] = p->rows * p->outputs * 2;
    *scratch = tasks(p) * sizeof(Workspace);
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

// Keep a 6 x 16 output tile in registers across the reduction.
SIMD static inline __attribute__((always_inline)) void product(const float *a, const float *b, float *out,
                                                               size_t depth, size_t stride, bool add) {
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
            __m256 x = _mm256_set1_ps(a[i * depth + c]);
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

SIMD static void store(const Task *t, size_t row, size_t col, size_t rows, size_t cols, const float *values) {
    const Parameters *p = t->p;
    for (size_t c = 0; c < cols; c += 8) {
        __m256 bias = load8(t->bias, col + c, p->dtype);
        for (size_t r = 0; r < rows; r++) {
            // Linear rounds its product to the tensor dtype before adding bias.
            __m128i product_bits = narrow(_mm256_loadu_ps(values + r * COLUMNS + c), p->dtype);
            __m256 value =
                p->dtype == REDWOOD_FP16
                    ? _mm256_cvtph_ps(product_bits)
                    : _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(product_bits), 16));
            __m128i result = narrow(_mm256_add_ps(value, bias), p->dtype);
            _mm_storeu_si128((__m128i *)(t->output + (row + r) * p->outputs + col + c), result);
        }
    }
}

// A dynamic projection can receive a single row during decode. Stream weights without packing.
SIMD static RedwoodStatus decode(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t first = tile * 16;
    float values[16];
    for (size_t i = 0; i < 16; i += 8) {
        __m256 sums[8] = {0};
        for (size_t k = 0; k < p->width; k += 8) {
            if (!(k % 4096) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 x = load8(t->input, k, p->dtype);
            for (size_t j = 0; j < 8; ++j) {
                size_t offset = (first + i + j) * p->width + k;
                sums[j] = _mm256_fmadd_ps(x, load8(t->weight, offset, p->dtype), sums[j]);
            }
        }
        for (size_t j = 0; j < 8; ++j) {
            __m128 halves = _mm_add_ps(_mm256_castps256_ps128(sums[j]), _mm256_extractf128_ps(sums[j], 1));
            halves = _mm_hadd_ps(halves, halves);
            values[i + j] = _mm_cvtss_f32(_mm_hadd_ps(halves, halves));
        }
    }
    store(t, 0, first, 1, 16, values);
    return REDWOOD_OK;
}

SIMD static RedwoodStatus multiply(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    Workspace *w = t->scratch + lane;
    size_t across = (p->outputs + COLUMNS - 1) / COLUMNS, tiles = across * ((p->rows + ROWS - 1) / ROWS);
    for (size_t tile = lane; tile < tiles; tile += t->lanes) {
        size_t row = tile / across * ROWS, col = tile % across * COLUMNS;
        size_t rows = p->rows - row < ROWS ? p->rows - row : ROWS;
        size_t cols = p->outputs - col < COLUMNS ? p->outputs - col : COLUMNS;
        for (size_t k = 0; k < p->width; k += DEPTH) {
            if (t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t depth = p->width - k < DEPTH ? p->width - k : DEPTH;
            for (size_t r = 0; r < rows; r++) {
                const uint16_t *src = t->input + (row + r) * p->width + k;
                for (size_t d = 0; d < depth; d += 8) {
                    _mm256_storeu_ps(w->left + r * depth + d, load8(src, d, p->dtype));
                }
            }
            if (rows % 6) {
                memset(w->left + rows * depth, 0, (6 - rows % 6) * depth * sizeof(float));
            }
            for (size_t c = 0; c < cols; c += 16) {
                transpose(w->panel, t->weight, (col + c) * p->width + k, p->width, depth, p->dtype);
                for (size_t r = 0; r < rows; r += 6) {
                    product(w->left + r * depth, w->panel, w->output + r * COLUMNS + c, depth, COLUMNS, k != 0);
                }
            }
        }
        store(t, row, col, rows, cols, w->output);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_bias_blocked_avx2(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context, scratch, tasks(p)};
    if (p->rows == 1) {
        return context->thread_pool->run(context->thread_pool->context, p->outputs / 16, decode, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, task.lanes, multiply, &task);
}

REDWOOD_KERNEL const char *redwood_x86_dense_bias_blocked_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight, bias=bias),)\n"
           "\n"
           "def bind(c):\n"
           "    x, w, b = c.inputs['x'], c.inputs['weight'], c.inputs['bias']\n"
           "    if len(w.shape) != 2 or not x.shape or x.shape[-1] != w.shape[1] or b.shape != w.shape[:1]:\n"
           "        raise ValueError('requires aligned input, matrix weights and channel bias')\n"
           "    if x.dtype not in ('bf16','fp16') or w.dtype != x.dtype or b.dtype != x.dtype or c.outputs[0].dtype != x.dtype:\n"
           "        raise ValueError('requires matching half or BF16 tensors')\n"
           "    for t in (*c.inputs.values(), c.outputs[0]):\n"
           "        if (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous tensors')\n"
           "    n, k = w.shape\n"
           "    rows = _product(x.shape[:-1])\n"
           "    if (rows.maximum or 0) < 24 or not k.value or k.value % 8 or not n.value or n.value % 16:\n"
           "        raise ValueError('requires aligned matrix tiles')\n"
           "    return dict(rows=rows, width=k, outputs=n, dtype=_native_dtype(x.dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_bias_blocked_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
    };
    static const size_t inputs[] = {2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_bias_blocked_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C};
    return &capabilities;
}
