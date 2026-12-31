#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t rows, width, channels;
    float eps;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *input, *weight, *bias, *residual, *scale, *offset;
    float *output, *normalized;
} Task;

#define VEC __attribute__((target("avx512f,avx2,fma")))

static bool wide(const Parameters *p) {
    return p->rows > 512 && p->width >= 384 && p->channels >= 384 && !(p->channels % 48);
}

VEC static inline void transpose8(const float *weight, size_t stride, float *dest, size_t nr) {
    __m256 a[8], b[8];
    for (size_t i = 0; i < 8; ++i) {
        a[i] = _mm256_loadu_ps(weight + i * stride);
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

// Both register tiles use the same workspace. The wider tile reduces input reloads on large projections.
VEC static inline __attribute__((always_inline)) RedwoodStatus products(
    const Task *task, const float *input, const float *weights, float *output, size_t m, size_t n, size_t k,
    size_t col, const float *bias, const float *residual, int nr, int mr, size_t kr
) {
    _Alignas(64) float panel[32 * 384];
    for (size_t start = 0; start < k; start += kr) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t depth = k - start < kr ? k - start : kr;
        if (depth % 16 == 0) {
            for (int c = 0; c < nr; c += 16) {
                for (size_t i = 0; i < depth; i += 16) {
                    __m512 tile[4][4];
#pragma GCC unroll 4
                    for (size_t g = 0; g < 4; ++g) {
                        const float *p = weights + (col + c + 4 * g) * k + start + i;
                        __m512 a = _mm512_loadu_ps(p), b = _mm512_loadu_ps(p + k);
                        __m512 d = _mm512_loadu_ps(p + 2 * k), e = _mm512_loadu_ps(p + 3 * k);
                        __m512 ab0 = _mm512_unpacklo_ps(a, b), ab1 = _mm512_unpackhi_ps(a, b);
                        __m512 de0 = _mm512_unpacklo_ps(d, e), de1 = _mm512_unpackhi_ps(d, e);
                        tile[g][0] = _mm512_shuffle_ps(ab0, de0, 0x44);
                        tile[g][1] = _mm512_shuffle_ps(ab0, de0, 0xee);
                        tile[g][2] = _mm512_shuffle_ps(ab1, de1, 0x44);
                        tile[g][3] = _mm512_shuffle_ps(ab1, de1, 0xee);
                    }
#pragma GCC unroll 4
                    for (size_t t = 0; t < 4; ++t) {
                        __m512 a = _mm512_shuffle_f32x4(tile[0][t], tile[1][t], 0x44);
                        __m512 b = _mm512_shuffle_f32x4(tile[2][t], tile[3][t], 0x44);
                        __m512 d = _mm512_shuffle_f32x4(tile[0][t], tile[1][t], 0xee);
                        __m512 e = _mm512_shuffle_f32x4(tile[2][t], tile[3][t], 0xee);
                        float *out = panel + nr * (i + t) + c;
                        _mm512_storeu_ps(out, _mm512_shuffle_f32x4(a, b, 0x88));
                        _mm512_storeu_ps(out + 4 * nr, _mm512_shuffle_f32x4(a, b, 0xdd));
                        _mm512_storeu_ps(out + 8 * nr, _mm512_shuffle_f32x4(d, e, 0x88));
                        _mm512_storeu_ps(out + 12 * nr, _mm512_shuffle_f32x4(d, e, 0xdd));
                    }
                }
            }
        } else {
            for (size_t i = 0; i < depth; i += 8) {
                for (int c = 0; c < nr; c += 8) {
                    transpose8(weights + (col + c) * k + start + i, k, panel + i * nr + c, nr);
                }
            }
        }
        for (size_t row = 0; row < m; row += mr) {
            size_t count = m - row < (size_t)mr ? m - row : (size_t)mr;
            float *out = output + row * n + col;
            const float *x = input + row * k + start;
            __m512 sum[12][3];
#pragma clang loop unroll(full)
            for (int r = 0; r < mr; r++) {
#pragma clang loop unroll(full)
                for (int j = 0; j < nr / 16; j++) {
                    sum[r][j] =
                        start && (size_t)r < count ? _mm512_loadu_ps(out + r * n + 16 * j) : _mm512_setzero_ps();
                }
            }
            const float *src[12];
#pragma clang loop unroll(full)
            for (int r = 0; r < mr; r++) {
                src[r] = x + ((size_t)r < count ? r : 0) * k;
            }
#pragma clang loop unroll_count(2)
            for (size_t i = 0; i < depth; i++) {
                __m512 w[3];
#pragma clang loop unroll(full)
                for (int j = 0; j < nr / 16; j++) {
                    w[j] = _mm512_load_ps(panel + i * nr + 16 * j);
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < mr; r++) {
                    __m512 a = _mm512_set1_ps(src[r][i]);
#pragma clang loop unroll(full)
                    for (int j = 0; j < nr / 16; j++) {
                        sum[r][j] = _mm512_fmadd_ps(a, w[j], sum[r][j]);
                    }
                }
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < mr; r++) {
                if ((size_t)r < count) {
#pragma clang loop unroll(full)
                    for (int j = 0; j < nr / 16; j++) {
                        __m512 v = sum[r][j];
                        if (start + depth == k) {
                            size_t c = col + 16 * j;
                            v = _mm512_add_ps(v, _mm512_loadu_ps(bias + c));
                            v = _mm512_add_ps(v, _mm512_loadu_ps(residual + (row + r) * n + c));
                        }
                        _mm512_storeu_ps(out + r * n + 16 * j, v);
                    }
                }
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus requirements(const void *params, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = params;
    if (!isfinite(p->eps) || p->eps < 0 || p->rows > 8192 || !p->channels || p->channels % 32 || p->width % 8 || p->width < 64 ||
        p->width > 4096 || p->channels > 16384) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->channels * p->width * sizeof(float);
    inputs[2] = p->channels * sizeof(float);
    outputs[0] = p->rows * p->channels * sizeof(float);
    inputs[3] = outputs[1] = outputs[0];
    inputs[4] = inputs[5] = inputs[2];
    *scratch = 0;
    return REDWOOD_OK;
}

VEC static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    if (t->context->is_cancelled(t->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = t->p;
    bool large = wide(p);
    size_t nr = large ? 48 : 32, mb = large ? 192 : 384;
    size_t col = (index % (p->channels / nr)) * nr;
    size_t row = index / (p->channels / nr) * mb;
    size_t rows = p->rows - row < mb ? p->rows - row : mb;
    const float *residual = t->residual + row * p->channels;
    const float *x = t->input + row * p->width;
    float *out = t->output + row * p->channels;
    if (large) {
        return products(t, x, t->weight, out, rows, p->channels, p->width, col, t->bias, residual, 48, 8, 256);
    }
    return products(t, x, t->weight, out, rows, p->channels, p->width, col, t->bias, residual, 32, 12, 384);
}

VEC static RedwoodStatus normalize(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t n = t->p->channels;
    size_t first = 8 * index;
    for (size_t i = first; i < first + 8 && i < t->p->rows; ++i) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        const float *src = t->output + i * n;
        float *dst = t->normalized + i * n;
        __m512 sum = _mm512_setzero_ps();
        for (size_t j = 0; j < n; j += 16) sum = _mm512_add_ps(sum, _mm512_loadu_ps(src + j));
        __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(sum) / (float)n);
        __m512 squares = _mm512_setzero_ps();
        for (size_t j = 0; j < n; j += 16) {
            __m512 x = _mm512_sub_ps(_mm512_loadu_ps(src + j), mean);
            squares = _mm512_fmadd_ps(x, x, squares);
        }
        float variance = _mm512_reduce_add_ps(squares) / (float)n;
        __m512 inv = _mm512_set1_ps(1.0f / sqrtf(variance + t->p->eps));
        for (size_t j = 0; j < n; j += 16) {
            __m512 centered = _mm512_sub_ps(_mm512_loadu_ps(src + j), mean);
            __m512 x = _mm512_mul_ps(centered, inv);
            _mm512_storeu_ps(dst + j, _mm512_fmadd_ps(x, _mm512_loadu_ps(t->scale + j), _mm512_loadu_ps(t->offset + j)));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_residual_norm_avx512(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->rows) {
        return REDWOOD_OK;
    }
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], outputs[0], outputs[1]};
    bool large = wide(p);
    size_t nr = large ? 48 : 32, mb = large ? 192 : 384;
    size_t tiles = ((p->rows + mb - 1) / mb) * (p->channels / nr);
    const RedwoodThreadPool *pool = context->thread_pool;
    RedwoodStatus status = pool->run(pool->context, tiles, project, &task);
    if (status != REDWOOD_OK) return status;
    return pool->run(pool->context, (p->rows + 7) / 8, normalize, &task);
}

REDWOOD_KERNEL const char *redwood_x86_linear_residual_norm_avx512_rdl(void) {
    return "from redwood.rdl import Linear, ResidualLayerNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, residual: Tensor, scale: Tensor, offset: Tensor,\n"
           "            *, eps: float = 1e-5, axes: tuple[int, ...] = (-1,)) -> tuple[Tensor, Tensor]:\n"
           "    update = Linear(x, weight, bias=bias)\n"
           "    return ResidualLayerNorm(residual, update, weight=scale, bias=offset, eps=eps, axes=axes)\n"
           "\n"
           "def bind(c):\n"
           "    x, w, b, r, scale, offset = (c.inputs[k] for k in ('x', 'weight', 'bias', 'residual', 'scale', 'offset'))\n"
           "    if c.attrs.get('axes', (-1,)) != (-1,):\n"
           "        raise ValueError('requires normalization over the channel axis')\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous FP32')\n"
           "    if len(w.shape) != 2 or not x.shape or w.shape[1] != x.shape[-1]:\n"
           "        raise ValueError('invalid projection')\n"
           "    if any(t.shape != w.shape[:1] for t in (b, scale, offset)):\n"
           "        raise ValueError('expected a bias, scale and offset per channel')\n"
           "    if r.shape != (*x.shape[:-1], *b.shape) or any(t.shape != r.shape for t in c.outputs):\n"
           "        raise ValueError('requires matching skip and projection shapes')\n"
           "    rows = _product(x.shape[:-1])\n"
           "    n, k = (d.value for d in w.shape)\n"
           "    if not n or not 64 <= n <= 16384 or n % 32 or not k or not 64 <= k <= 4096 or k % 8:\n"
           "        raise ValueError('requires aligned projections')\n"
           "    if not 32 <= (rows.maximum or 0) <= 8192:\n"
           "        raise ValueError('requires bounded projection rows')\n"
           "    return dict(rows=rows, width=k, channels=n, eps=c.attrs.get('eps', 1e-5))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_residual_norm_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 6, 2, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_residual_norm_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_LIBM};
    return &caps;
}
