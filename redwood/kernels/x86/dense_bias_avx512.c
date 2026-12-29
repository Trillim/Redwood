#include "common.h"
#include <immintrin.h>
#include <math.h>
#define SIMD __attribute__((target("avx2,fma,avx512f")))

enum { ROWS = 96, COLUMNS = 96, DEPTH = 128, LANES = 32 };
typedef struct {
    float left[ROWS * DEPTH], panel[DEPTH * 32], output[ROWS * COLUMNS];
} Workspace;

typedef struct {
    size_t rows, width, outputs;
    uint32_t dtype, fp32_io;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    const uint16_t *weight, *bias;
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
    size_t item = p->fp32_io ? sizeof(float) : sizeof(uint16_t);
    if (p->fp32_io > 1 ||
        (p->dtype != REDWOOD_FP16 && p->dtype != REDWOOD_BF16) || !p->width || p->width % 16 ||
        p->width > INT32_MAX / 16 || !p->outputs || p->outputs % 32 || p->outputs > SIZE_MAX / 2 / p->width ||
        p->rows > SIZE_MAX / item / p->width || p->rows > SIZE_MAX / item / p->outputs) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * item;
    inputs[1] = p->outputs * p->width * 2;
    inputs[2] = p->outputs * 2;
    outputs[0] = p->rows * p->outputs * item;
    *scratch = tasks(p) * sizeof(Workspace);
    return REDWOOD_OK;
}

SIMD static __m512 load16(const uint16_t *input, uint32_t dtype) {
    __m256i v = _mm256_loadu_si256((const __m256i *)input);
    return dtype == REDWOOD_FP16 ? _mm512_cvtph_ps(v)
                                 : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

SIMD static __m256i narrow(__m512 v, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    __m512i bits = _mm512_castps_si512(v);
    __m512i high = _mm512_srli_epi32(bits, 16);
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_si512(high, _mm512_set1_epi32(1)));
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
    rounded = _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q),
                                    _mm512_or_si512(high, _mm512_set1_epi32(64)));
    return _mm512_cvtepi32_epi16(rounded);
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

SIMD static void transpose(float *panel, const uint16_t *matrix, size_t stride, size_t width, uint32_t dtype) {
    __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i indices = _mm512_mullo_epi32(lanes, _mm512_set1_epi32((int)stride));
    for (size_t j = 0; j < 32; j += 16) {
        size_t start = j * stride;
        // A gather fetches two consecutive channels from each of 16 rows.
        for (size_t c = 0; c < width; c += 2) {
            __m512i pair = _mm512_i32gather_epi32(indices, matrix + start + c, 2);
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

SIMD static void store(const Task *t, size_t row, size_t col, size_t rows, size_t cols, const float *values) {
    const Parameters *p = t->p;
    for (size_t c = 0; c < cols; c += 16) {
        __m512 bias = load16(t->bias + col + c, p->dtype);
        for (size_t r = 0; r < rows; r++) {
            size_t offset = (row + r) * p->outputs + col + c;
            __m512 sum = _mm512_loadu_ps(values + r * COLUMNS + c);
            if (p->fp32_io) {
                _mm512_storeu_ps((uint8_t *)t->output + offset * sizeof(float), _mm512_add_ps(sum, bias));
                continue;
            }
            // Linear rounds its product to the tensor dtype before adding bias.
            __m256i product_bits = narrow(sum, p->dtype);
            __m512 value =
                p->dtype == REDWOOD_FP16
                    ? _mm512_cvtph_ps(product_bits)
                    : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(product_bits), 16));
            __m256i result = narrow(_mm512_add_ps(value, bias), p->dtype);
            _mm256_storeu_si256((__m256i *)((uint16_t *)t->output + offset), result);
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
        __m512 sums[8] = {0};
        for (size_t k = 0; k < p->width; k += 16) {
            if (!(k % 4096) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m512 x = p->fp32_io ? _mm512_loadu_ps((const float *)t->input + k)
                                  : load16((const uint16_t *)t->input + k, p->dtype);
            for (size_t j = 0; j < 8; ++j) {
                size_t offset = (first + i + j) * p->width + k;
                sums[j] = _mm512_fmadd_ps(x, load16(t->weight + offset, p->dtype), sums[j]);
            }
        }
        for (size_t j = 0; j < 8; ++j) {
            values[i + j] = _mm512_reduce_add_ps(sums[j]);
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
                size_t offset = (row + r) * p->width + k;
                if (p->fp32_io) {
                    memcpy(w->left + r * depth, (const uint8_t *)t->input + offset * sizeof(float), depth * sizeof(float));
                    continue;
                }
                const uint16_t *src = (const uint16_t *)t->input + offset;
                for (size_t d = 0; d < depth; d += 16) {
                    _mm512_storeu_ps(w->left + r * depth + d, load16(src + d, p->dtype));
                }
            }
            if (rows % 12) {
                memset(w->left + rows * depth, 0, (12 - rows % 12) * depth * sizeof(float));
            }
            for (size_t c = 0; c < cols; c += 32) {
                transpose(w->panel, t->weight + (col + c) * p->width + k, p->width, depth, p->dtype);
                for (size_t r = 0; r < rows; r += 12) {
                    product(w->left + r * depth, w->panel, w->output + r * COLUMNS + c, depth, COLUMNS, k != 0);
                }
            }
        }
        store(t, row, col, rows, cols, w->output);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_dense_bias_avx512(void *const *outputs, const void *const *inputs,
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

REDWOOD_KERNEL const char *redwood_x86_dense_bias_avx512_rdl(void) {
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
           "    if w.dtype not in ('bf16','fp16') or b.dtype != w.dtype or x.dtype not in (w.dtype, 'fp32') or c.outputs[0].dtype != x.dtype:\n"
           "        raise ValueError('requires half or BF16 weights and bias with matching or FP32 activations')\n"
           "    for t in (*c.inputs.values(), c.outputs[0]):\n"
           "        if (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous tensors')\n"
           "    n, k = w.shape\n"
           "    rows = _product(x.shape[:-1])\n"
           "    if (rows.maximum or 0) < 24 or not k.value or k.value % 16 or not n.value or n.value % 32:\n"
           "        raise ValueError('requires aligned matrix tiles')\n"
           "    return dict(rows=rows, width=k, outputs=n, dtype=_native_dtype(w.dtype), fp32_io=int(x.dtype == 'fp32'))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_dense_bias_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"fp32_io", "uint32_t", offsetof(Parameters, fp32_io), NULL},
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_dense_bias_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F};
    return &capabilities;
}
