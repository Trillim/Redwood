#include "common.h"
#include <immintrin.h>

#define DOT __attribute__((target("avx2,avx512f,avx512bw,avx512bf16")))
enum { BLOCK_M = 256, BLOCK_N = 256, BLOCK_K = 256, MR = 8, NR = 32, MAX_LANES = 32 };
_Static_assert(BLOCK_M % MR == 0 && BLOCK_N % NR == 0 && BLOCK_K % 16 == 0, "invalid panel size");

typedef struct {
    size_t rows, columns, width;
    uint32_t biased, transposed;
} Parameters;

typedef struct {
    float sums[BLOCK_M * BLOCK_N];
    uint16_t a[BLOCK_M * BLOCK_K], b[BLOCK_N * BLOCK_K];
} Workspace;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *x, *weight, *bias;
    uint16_t *output;
    Workspace *scratch;
    size_t lanes;
} Task;

static size_t lanes(size_t columns) {
    return columns / NR < MAX_LANES ? columns / NR : MAX_LANES;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->rows || !p->columns) return REDWOOD_OK;
    if (p->biased > 1 || p->transposed > 1 || !p->width || p->width % 16 || p->columns % NR ||
        p->rows > SIZE_MAX / p->columns / sizeof(uint16_t) ||
        p->rows > SIZE_MAX / p->width / sizeof(uint16_t) ||
        p->columns > SIZE_MAX / p->width / sizeof(uint16_t)) return REDWOOD_ERROR;
    inputs[0] = p->rows * p->width * sizeof(uint16_t);
    inputs[1] = p->columns * p->width * sizeof(uint16_t);
    inputs[2] = p->biased ? p->columns * sizeof(uint16_t) : inputs[0];
    outputs[0] = p->rows * p->columns * sizeof(uint16_t);
    if (p->rows > 4 || p->transposed) *scratch = lanes(p->columns) * sizeof(Workspace);
    return REDWOOD_OK;
}

// Transpose eight rows of sixteen BF16 values as pairs for VDPBF16PS.
DOT static inline void transpose_pairs(const uint16_t *src, size_t stride, uint16_t *dst, size_t pitch) {
    __m256 a[8], t[8];
    for (size_t i = 0; i < 8; ++i) {
        a[i] = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(src + i * stride)));
    }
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
        __m256 lo = _mm256_permute2f128_ps(a[i], a[i + 4], 0x20);
        __m256 hi = _mm256_permute2f128_ps(a[i], a[i + 4], 0x31);
        _mm256_storeu_si256((__m256i *)(dst + 2 * i * pitch), _mm256_castps_si256(lo));
        _mm256_storeu_si256((__m256i *)(dst + 2 * (i + 4) * pitch), _mm256_castps_si256(hi));
    }
}

DOT static inline void pack(const uint16_t *src, size_t stride, uint16_t *dst, size_t rows, size_t k, size_t batch) {
    for (size_t i = 0; i < rows; i += batch) {
        size_t count = rows - i < batch ? rows - i : batch;
        size_t r = 0;
        for (; r + 8 <= count; r += 8) {
            for (size_t d = 0; d < k; d += 16) {
                transpose_pairs(src + (i + r) * stride + d, stride, dst + i * k + d * batch + 2 * r, batch);
            }
        }
        for (; r < batch; ++r) {
            for (size_t d = 0; d < k; d += 2) {
                uint16_t *pair = dst + i * k + d * batch + 2 * r;
                if (r < count) memcpy(pair, src + (i + r) * stride + d, 4);
                else memset(pair, 0, 4);
            }
        }
    }
}

// Interleave adjacent input channels directly when rows are the innermost axis.
DOT static void pack_transposed(const uint16_t *x, size_t stride, uint16_t *dst, size_t rows, size_t k) {
    for (size_t i = 0; i < rows; i += MR) {
        size_t active = rows - i < MR ? rows - i : MR;
        for (size_t j = 0; j < k; j += 2) {
            const uint16_t *a = x + j * stride + i;
            const uint16_t *b = a + stride;
            uint16_t *pairs = dst + i * k + j * MR;
            if (active == MR) {
                __m128i u = _mm_loadu_si128((const __m128i *)a), v = _mm_loadu_si128((const __m128i *)b);
                _mm_storeu_si128((__m128i *)pairs, _mm_unpacklo_epi16(u, v));
                _mm_storeu_si128((__m128i *)(pairs + 8), _mm_unpackhi_epi16(u, v));
            } else {
                for (size_t r = 0; r < MR; ++r) {
                    pairs[2 * r] = r < active ? a[r] : 0;
                    pairs[2 * r + 1] = r < active ? b[r] : 0;
                }
            }
        }
    }
}

DOT static inline __attribute__((always_inline)) void product(
    const uint16_t *a, const uint16_t *b, float *c, size_t k, size_t n, bool first
) {
    __m512 left[MR] = {0}, right[MR] = {0};
    if (!first) {
        for (size_t i = 0; i < MR; ++i) {
            left[i] = _mm512_loadu_ps(c + i * n);
            right[i] = _mm512_loadu_ps(c + i * n + 16);
        }
    }
    for (size_t j = 0; j < k; j += 2) {
        __m512bh u = (__m512bh)_mm512_loadu_si512(b + j * NR);
        __m512bh v = (__m512bh)_mm512_loadu_si512(b + j * NR + 32);
        for (size_t i = 0; i < MR; ++i) {
            int pair;
            memcpy(&pair, a + j * MR + 2 * i, sizeof(pair));
            __m512bh x = (__m512bh)_mm512_set1_epi32(pair);
            left[i] = _mm512_dpbf16_ps(left[i], u, x);
            right[i] = _mm512_dpbf16_ps(right[i], v, x);
        }
    }
    for (size_t i = 0; i < MR; ++i) {
        _mm512_storeu_ps(c + i * n, left[i]);
        _mm512_storeu_ps(c + i * n + 16, right[i]);
    }
}

// A single activation load serves eight independent weight streams.
DOT static RedwoodStatus direct(const Task *t, size_t first, size_t end) {
    const Parameters *p = t->p;
    for (size_t row = 0; row < p->rows; ++row) {
        const uint16_t *x = t->x + row * p->width;
        for (size_t col = first; col < end; col += 8) {
            const uint16_t *w = t->weight + col * p->width;
            __m512 sums[8] = {0};
            size_t k = 0;
            for (; k + 32 <= p->width; k += 32) {
                if (!(k % 4096) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
                __m512bh a = (__m512bh)_mm512_loadu_si512(x + k);
                for (size_t i = 0; i < 8; ++i) {
                    __m512bh b = (__m512bh)_mm512_loadu_si512(w + p->width * i + k);
                    sums[i] = _mm512_dpbf16_ps(sums[i], a, b);
                }
            }
            for (size_t i = 0; i < 8; ++i) {
                if (k != p->width) {
                    __m512bh a = (__m512bh)_mm512_maskz_loadu_epi32(0xff, x + k);
                    __m512bh b = (__m512bh)_mm512_maskz_loadu_epi32(0xff, w + p->width * i + k);
                    sums[i] = _mm512_dpbf16_ps(sums[i], a, b);
                }
                float value = _mm512_reduce_add_ps(sums[i]);
                if (t->bias) value += redwood_bf16(t->bias[col + i]);
                t->output[row * p->columns + col + i] = redwood_to_bf16(value);
            }
        }
    }
    return REDWOOD_OK;
}

DOT static RedwoodStatus prefill(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    const RedwoodKernelContext *ctx = t->context;
    size_t first = p->columns / NR * lane / t->lanes * NR;
    size_t end = p->columns / NR * (lane + 1) / t->lanes * NR;
    if (p->rows <= 4 && !p->transposed) return direct(t, first, end);
    Workspace *ws = t->scratch + lane;
    for (size_t row = 0; row < p->rows; row += BLOCK_M) {
        size_t m = p->rows - row < BLOCK_M ? p->rows - row : BLOCK_M;
        for (size_t col = first; col < end; col += BLOCK_N) {
            size_t n = end - col < BLOCK_N ? end - col : BLOCK_N;
            for (size_t d = 0; d < p->width; d += BLOCK_K) {
                if (ctx->is_cancelled(ctx->cancellation_context)) return REDWOOD_CANCELLED;
                size_t k = p->width - d < BLOCK_K ? p->width - d : BLOCK_K;
                if (p->transposed) {
                    pack_transposed(t->x + row + d * p->rows, p->rows, ws->a, m, k);
                } else {
                    pack(t->x + row * p->width + d, p->width, ws->a, m, k, MR);
                }
                pack(t->weight + col * p->width + d, p->width, ws->b, n, k, NR);
                for (size_t j = 0; j < n; j += NR) {
                    if (ctx->is_cancelled(ctx->cancellation_context)) return REDWOOD_CANCELLED;
                    for (size_t i = 0; i < m; i += MR) {
                        product(ws->a + i * k, ws->b + j * k, ws->sums + i * n + j, k, n, d == 0);
                    }
                }
            }
            for (size_t i = 0; i < m; ++i) {
                uint16_t *out = t->output + (row + i) * p->columns + col;
                for (size_t j = 0; j < n; ++j) {
                    float value = ws->sums[i * n + j];
                    if (t->bias) value += redwood_bf16(t->bias[col + j]);
                    out[j] = redwood_to_bf16(value);
                }
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_bf16_avx512_bf16(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[3], bytes, workspace;
    RedwoodStatus status = requirements(p, sizes, &bytes, &workspace);
    if (status != REDWOOD_OK || !bytes) return status;
    if (workspace && !scratch) return REDWOOD_ERROR;
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t count = lanes(p->columns);
    size_t workers = pool->worker_count;
    // Avoid repacking activation panels for many narrow column slices.
    if (!workers) return REDWOOD_ERROR;
    if (p->rows > 4 && workers < count) {
        size_t blocks = 1 + (p->columns - 1) / BLOCK_N;
        size_t waves = 1 + (blocks - 1) / workers;
        if (waves <= count / workers) count = waves * workers;
    }
    Task task = {p, context, inputs[0], inputs[1], p->biased ? inputs[2] : NULL, outputs[0], scratch, count};
    return pool->run(pool->context, count, prefill, &task);
}

REDWOOD_KERNEL const char *redwood_x86_linear_bf16_avx512_bf16_rdl(void) {
    return "from redwood.rdl import Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n"
           "def biased(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight, bias=bias),)\n"
           "physical_inputs = ('x', 'weight', 'x')\n"
           "pattern_variants = {biased: ('x', 'weight', 'bias')}\n"
           "def bind(context):\n"
           "    x, w, y = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if any(t.dtype != 'bf16' for t in (x, w, y)):\n"
           "        raise ValueError('requires BF16 activations, weights and output')\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous output')\n"
           "    if (w.strides or _contiguous_strides(w.shape)) != _contiguous_strides(w.shape) or _storage_shape(w) != w.shape:\n"
           "        raise ValueError('requires contiguous complete weights')\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    transposed = strides != _contiguous_strides(x.shape)\n"
           "    if transposed and (len(strides) != 2 or strides[0].value != 1 or strides[1] != x.shape[0]):\n"
           "        raise ValueError('requires complete matrix rows or columns')\n"
           "    if _storage_shape(x) != (x.shape[::-1] if transposed else x.shape):\n"
           "        raise ValueError('requires a complete input matrix')\n"
           "    bias = context.inputs.get('bias')\n"
           "    if bias is not None and (bias.dtype != 'bf16' or bias.shape != w.shape[:1] or\n"
           "                             bias.strides and bias.strides != _contiguous_strides(bias.shape)):\n"
           "        raise ValueError('requires a contiguous BF16 channel bias')\n"
           "    if len(w.shape) != 2 or len(x.shape) != 2 or x.shape[1] != w.shape[1] or y.shape != (x.shape[0], w.shape[0]):\n"
           "        raise ValueError('requires matching matrices')\n"
           "    n, k = (dim.value for dim in w.shape)\n"
           "    if n is None or k is None or (4 < (x.maximum_shape[0] or 0) < 32):\n"
           "        raise ValueError('requires short vectors or a prefill matrix with fixed weights')\n"
           "    if n < 128 or n % 32 or k < 128 or k % 16:\n"
           "        raise ValueError('requires aligned projections')\n"
           "    p = _linear(context)\n"
           "    return dict(rows=p['m'], columns=p['n'], width=p['k'], biased=int(bias is not None), transposed=int(transposed))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_bf16_avx512_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"biased", "uint32_t", offsetof(Parameters, biased), NULL},
        {"transposed", "uint32_t", offsetof(Parameters, transposed), NULL},
    };
    static const size_t inputs[] = {2, 2, 2};
    static const size_t outputs[] = {REDWOOD_ALIGNOF(uint16_t)};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1,
        requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(Workspace)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_bf16_avx512_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_AVX512_BF16
    };
    return &caps;
}
