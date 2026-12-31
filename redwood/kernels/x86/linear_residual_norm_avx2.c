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

#define VEC __attribute__((target("avx2,fma")))

enum { MR = 6, NR = 16, KC = 384, MC = 512 };

static RedwoodStatus requirements(const void *params, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = params;
    if (!isfinite(p->eps) || p->eps < 0 || p->rows > 8192 || p->channels < 64 || p->channels % NR || p->width % 8 || p->width < 64 ||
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

VEC static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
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
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t i = 0; i < depth; i += 8) {
            for (size_t j = 0; j < NR; j += 8) {
                transpose8(t->weight + (col + j) * k + start + i, k, panel + i * NR + j, NR);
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
                            const float *skip = t->residual + (first + row + r) * n + col + j * 8;
                            y = _mm256_add_ps(y, _mm256_loadu_ps(skip));
                        }
                        _mm256_storeu_ps(out + r * n + 8 * j, y);
                    }
                }
            }
        }
    }
    return REDWOOD_OK;
}

VEC static inline float total(__m256 values) {
    __m128 pair = _mm_add_ps(_mm256_castps256_ps128(values), _mm256_extractf128_ps(values, 1));
    pair = _mm_hadd_ps(pair, pair);
    return _mm_cvtss_f32(_mm_hadd_ps(pair, pair));
}

VEC static RedwoodStatus normalize(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t n = t->p->channels;
    size_t first = 8 * index;
    for (size_t i = first; i < first + 8 && i < t->p->rows; ++i) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const float *src = t->output + i * n;
        float *dst = t->normalized + i * n;
        __m256 sum = _mm256_setzero_ps();
        for (size_t j = 0; j < n; j += 8) {
            sum = _mm256_add_ps(sum, _mm256_loadu_ps(src + j));
        }
        __m256 mean = _mm256_set1_ps(total(sum) / (float)n);
        __m256 squares = _mm256_setzero_ps();
        for (size_t j = 0; j < n; j += 8) {
            __m256 x = _mm256_sub_ps(_mm256_loadu_ps(src + j), mean);
            squares = _mm256_fmadd_ps(x, x, squares);
        }
        float variance = total(squares) / (float)n;
        __m256 inv = _mm256_set1_ps(1.0f / sqrtf(variance + t->p->eps));
        for (size_t j = 0; j < n; j += 8) {
            __m256 centered = _mm256_sub_ps(_mm256_loadu_ps(src + j), mean);
            __m256 x = _mm256_mul_ps(centered, inv);
            _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(x, _mm256_loadu_ps(t->scale + j), _mm256_loadu_ps(t->offset + j)));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_residual_norm_avx2(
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
    size_t tiles = ((p->rows + MC - 1) / MC) * (p->channels / NR);
    const RedwoodThreadPool *pool = context->thread_pool;
    RedwoodStatus status = pool->run(pool->context, tiles, project, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, (p->rows + 7) / 8, normalize, &task);
}

REDWOOD_KERNEL const char *redwood_x86_linear_residual_norm_avx2_rdl(void) {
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
           "    if not n or not 64 <= n <= 16384 or n % 16 or not k or not 64 <= k <= 4096 or k % 8:\n"
           "        raise ValueError('requires aligned projections')\n"
           "    if not 32 <= (rows.maximum or 0) <= 8192:\n"
           "        raise ValueError('requires bounded projection rows')\n"
           "    return dict(rows=rows, width=k, channels=n, eps=c.attrs.get('eps', 1e-5))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_residual_norm_avx2_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_residual_norm_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM};
    return &caps;
}
