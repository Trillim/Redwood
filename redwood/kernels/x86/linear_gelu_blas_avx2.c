#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,fma,f16c")))
enum { ROWS = 192, COLS = 128, DEPTH = 512, LANES = 32 };
enum { MR = 6, NR = 16, KC = 384, MC = 512 };

typedef struct {
    size_t rows, width, channels;
    uint32_t apply_gelu, weight_dtype;
} Parameters;

typedef struct {
    const float *input, *bias;
    const void *weight;
    float *output, *scratch;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (p->apply_gelu > 1 || !p->width || !p->channels || p->width % 8 || p->channels % 8 ||
        p->width > INT32_MAX || p->channels > INT32_MAX ||
        p->rows > SIZE_MAX / p->width / sizeof(float) || p->rows > SIZE_MAX / p->channels / sizeof(float) ||
        p->channels > SIZE_MAX / p->width / sizeof(float) ||
        (p->weight_dtype != REDWOOD_FP32 && p->weight_dtype != REDWOOD_FP16)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->channels * p->width * redwood_itemsize(p->weight_dtype);
    inputs[2] = p->channels * sizeof(float);
    outputs[0] = p->rows * p->channels * sizeof(float);
    if (p->rows && p->channels % NR && p->weight_dtype == REDWOOD_FP16) {
        *scratch = LANES * COLS * DEPTH * sizeof(float);
    }
    return REDWOOD_OK;
}

SIMD static inline __m256 gelu(__m256 x) {
    // Approximate erfc(z) with the inverse sixteenth power of a polynomial.
    __m256 z = _mm256_mul_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x), _mm256_set1_ps(0.7071067811865476f));
    __m256 a = _mm256_set1_ps(0.0000430638f);
    a = _mm256_fmadd_ps(a, z, _mm256_set1_ps(0.0002765672f));
    a = _mm256_fmadd_ps(a, z, _mm256_set1_ps(0.0001520143f));
    a = _mm256_fmadd_ps(a, z, _mm256_set1_ps(0.0092705272f));
    a = _mm256_fmadd_ps(a, z, _mm256_set1_ps(0.0422820123f));
    a = _mm256_fmadd_ps(a, z, _mm256_set1_ps(0.0705230784f));
    __m256 one = _mm256_set1_ps(1.0f);
    a = _mm256_div_ps(one, _mm256_fmadd_ps(a, z, one));
    a = _mm256_mul_ps(a, a);
    a = _mm256_mul_ps(a, a);
    a = _mm256_mul_ps(a, a);
    a = _mm256_mul_ps(a, a);
    __m256 t = _mm256_mul_ps(_mm256_set1_ps(0.5f), a);
    return _mm256_mul_ps(x, _mm256_blendv_ps(_mm256_sub_ps(one, t), t, x));
}

SIMD static inline void transpose8(const Task *task, size_t offset, size_t stride, float *dest, size_t nr) {
    __m256 a[8], b[8];
    for (size_t i = 0; i < 8; ++i) {
        size_t index = offset + i * stride;
        if (task->p->weight_dtype == REDWOOD_FP16) {
            const uint16_t *source = (const uint16_t *)task->weight + index;
            a[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)source));
        } else {
            a[i] = _mm256_loadu_ps((const float *)task->weight + index);
        }
    }
    for (size_t i = 0; i < 8; i += 2) {
        b[i] = _mm256_unpacklo_ps(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_ps(a[i], a[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        a[i] = _mm256_shuffle_ps(b[i], b[i + 2], 0x44);
        a[i + 1] = _mm256_shuffle_ps(b[i], b[i + 2], 0xee);
        a[i + 2] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0x44);
        a[i + 3] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0xee);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_ps(dest + i * nr, _mm256_permute2f128_ps(a[i], a[i + 4], 0x20));
        _mm256_storeu_ps(dest + (i + 4) * nr, _mm256_permute2f128_ps(a[i], a[i + 4], 0x31));
    }
}

SIMD static RedwoodStatus direct(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t n = p->channels, k = p->width;
    size_t first = tile / (n / NR) * MC;
    size_t rows = p->rows - first < MC ? p->rows - first : MC;
    size_t col = tile % (n / NR) * NR;
    _Alignas(32) float panel[NR * KC];
    for (size_t start = 0; start < k; start += KC) {
        size_t depth = k - start < KC ? k - start : KC;
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t i = 0; i < depth; i += 8) {
            for (size_t j = 0; j < NR; j += 8) {
                transpose8(t, (col + j) * k + start + i, k, panel + i * NR + j, NR);
            }
        }
        for (size_t row = 0; row < rows; row += MR) {
            size_t count = rows - row < MR ? rows - row : MR;
            const float *x = t->input + (first + row) * k + start;
            float *out = t->output + (first + row) * n + col;
            __m256 acc[MR][NR / 8];
            const float *input[MR];
#pragma GCC unroll 8
            for (size_t r = 0; r < MR; ++r) {
                input[r] = x + (r < count ? r : 0) * k;
#pragma GCC unroll 4
                for (size_t j = 0; j < NR / 8; ++j) {
                    acc[r][j] = start && r < count ? _mm256_loadu_ps(out + r * n + j * 8) : _mm256_setzero_ps();
                }
            }
            for (size_t i = 0; i < depth; ++i) {
                __m256 w[NR / 8];
#pragma GCC unroll 4
                for (size_t j = 0; j < NR / 8; ++j) {
                    w[j] = _mm256_load_ps(panel + i * NR + 8 * j);
                }
#pragma GCC unroll 8
                for (size_t r = 0; r < MR; ++r) {
                    __m256 v = _mm256_set1_ps(input[r][i]);
#pragma GCC unroll 4
                    for (size_t j = 0; j < NR / 8; ++j) {
                        acc[r][j] = _mm256_fmadd_ps(v, w[j], acc[r][j]);
                    }
                }
            }
#pragma GCC unroll 8
            for (size_t r = 0; r < MR; ++r) {
                if (r < count) {
#pragma GCC unroll 4
                    for (size_t j = 0; j < NR / 8; ++j) {
                        __m256 y = acc[r][j];
                        if (start + depth == k) {
                            y = _mm256_add_ps(y, _mm256_loadu_ps(t->bias + col + j * 8));
                            if (p->apply_gelu) {
                                y = gelu(y);
                            }
                        }
                        _mm256_storeu_ps(out + r * n + 8 * j, y);
                    }
                }
            }
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus project(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    const RedwoodBlas *blas = redwood_blas(t->ctx);
    size_t n = p->channels, k = p->width;
    size_t columns = (n + COLS - 1) / COLS;
    size_t tiles = ((p->rows + ROWS - 1) / ROWS) * columns;
    for (size_t tile = lane; tile < tiles; tile += LANES) {
        size_t row = tile / columns * ROWS, col = tile % columns * COLS;
        size_t m = p->rows - row < ROWS ? p->rows - row : ROWS;
        size_t c = n - col < COLS ? n - col : COLS;
        float *out = t->output + row * n + col;
        for (size_t start = 0; start < k; start += DEPTH) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t depth = k - start < DEPTH ? k - start : DEPTH;
            const float *weight;
            int stride;
            if (p->weight_dtype == REDWOOD_FP16) {
                float *packed = t->scratch + lane * COLS * DEPTH;
                const uint16_t *source = (const uint16_t *)t->weight + col * k + start;
                for (size_t i = 0; i < c; ++i) {
                    for (size_t j = 0; j < depth; j += 8) {
                        __m128i v = _mm_loadu_si128((const __m128i *)(source + i * k + j));
                        _mm256_storeu_ps(packed + i * depth + j, _mm256_cvtph_ps(v));
                    }
                }
                weight = packed;
                stride = (int)depth;
            } else {
                weight = (const float *)t->weight + col * k + start;
                stride = (int)k;
            }
            blas->sgemm(101, 111, 112, (int)m, (int)c, (int)depth, 1, t->input + row * k + start, (int)k,
                        weight, stride, start ? 1 : 0, out, (int)n);
        }
        for (size_t i = 0; i < m; ++i) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t j = 0; j < c; j += 8) {
                __m256 v = _mm256_loadu_ps(out + i * n + j);
                __m256 bias = _mm256_loadu_ps(t->bias + col + j);
                v = _mm256_add_ps(v, bias);
                _mm256_storeu_ps(out + i * n + j, p->apply_gelu ? gelu(v) : v);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_gelu_blas_avx2(void *const *outputs, const void *const *inputs,
                                                               void *scratch, const void *parameters,
                                                               const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task t = {inputs[0], inputs[2], inputs[1], outputs[0], scratch, parameters, context};
    if (!t.p->rows) {
        return REDWOOD_OK;
    }
    if (t.p->channels % NR == 0) {
        size_t tasks = (t.p->rows + MC - 1) / MC * (t.p->channels / NR);
        return context->thread_pool->run(context->thread_pool->context, tasks, direct, &t);
    }
    return redwood_run_blas(context, LANES, project, &t);
}

REDWOOD_KERNEL const char *redwood_x86_linear_gelu_blas_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, approximate: str = 'none') -> tuple[Tensor, ...]:\n"
           "    if approximate != 'none':\n"
           "        raise ValueError('requires erf GELU')\n"
           "    return (Gelu(Linear(x, weight, bias=bias)),)\n"
           "\n"
           "def plain(activations: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(activations, weight, bias=bias),)\n"
           "\n"
           "pattern_variants = {plain: ('activations', 'weight', 'bias')}\n"
           "\n"
           "def bind(c):\n"
           "    fused = 'x' in c.inputs\n"
           "    x = c.inputs['x' if fused else 'activations']\n"
           "    w, b = c.inputs['weight'], c.inputs['bias']\n"
           "    y = c.outputs[0]\n"
           "    if c.attrs.get('approximate', 'none') != 'none':\n"
           "        raise ValueError('requires erf GELU')\n"
           "    if x.dtype != 'fp32' or b.dtype != 'fp32' or y.dtype != 'fp32' or w.dtype not in ('fp16', 'fp32'):\n"
           "        raise ValueError('requires FP32 activations and bias with FP16 or FP32 weights')\n"
           "    for t in (x, w, b, y):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous tensors')\n"
           "    if len(x.shape) < 2 or len(w.shape) != 2 or x.shape[-1] != w.shape[1]:\n"
           "        raise ValueError('incompatible matrix shapes')\n"
           "    if b.shape != w.shape[:1] or y.shape != (*x.shape[:-1], w.shape[0]):\n"
           "        raise ValueError('invalid projection shape')\n"
           "    rows = _product(x.shape[:-1])\n"
           "    channels, width = (dim.value for dim in w.shape)\n"
           "    if not channels or not width or channels < 256 or width < 64:\n"
           "        raise ValueError('requires static projection widths')\n"
           "    if not fused and width < 1024 and (w.dtype != 'fp16' or (rows.maximum or 0) < 256):\n"
           "        raise ValueError('requires a wide reduction for a plain projection')\n"
           "    minimum = 2**23 if fused and w.dtype == 'fp32' else 2**26\n"
           "    if (rows.maximum or 0) < 32 or rows.maximum * width * channels < minimum:\n"
           "        raise ValueError('requires a large projection')\n"
           "    if width % 8 or channels % 8:\n"
           "        raise ValueError('requires vector-aligned projection widths')\n"
           "    return dict(rows=rows, width=width, channels=channels, weight_dtype=_DTYPE_IDS[w.dtype], apply_gelu=int(fused))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_gelu_blas_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"apply_gelu", "uint32_t", offsetof(Parameters, apply_gelu), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1, requirements, NULL, inputs, outputs, 64};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_gelu_blas_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C |
                                                 REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
