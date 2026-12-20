#include "common.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    size_t rows, depth, width, heads;
} Parameters;

typedef struct {
    float *output, *weights;
    const void *const *in;
    const RedwoodKernelContext *ctx;
    const Parameters *p;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->rows || !p->depth || !p->width || !p->heads || p->rows > 8192 || p->depth > 8192 || p->width > 32768 ||
        p->heads > 128 || p->heads * p->rows * p->depth > 67108864) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->heads * p->rows * p->depth * sizeof(float);
    inputs[1] = p->heads * p->depth * p->width * sizeof(float);
    outputs[0] = p->heads * p->rows * p->width * sizeof(float);
    *scratch = inputs[0];
    return REDWOOD_OK;
}

#define SIMD __attribute__((target("avx2,fma")))
SIMD static float maximum8(__m256 x) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
}
SIMD static float sum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55)));
}

SIMD static __m256 exponential(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-104), x);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)), _MM_FROUND_TO_NEAREST_INT);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(2.1219444e-4f), r);
    __m256 p = _mm256_set1_ps(1.f / 5040);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 720));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1));
    // Split the exponent to retain subnormal results.
    __m256i biased = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(151));
    __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_fmadd_ps(p, r, _mm256_set1_ps(1)), factor),
                         _mm256_set1_ps(0x1p-24f));
}

SIMD static float normalize(float *x, size_t n) {
    __m256 max = _mm256_set1_ps(-INFINITY);
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        max = _mm256_max_ps(max, _mm256_loadu_ps(x + j));
    }
    float peak = maximum8(max);
    for (; j < n; ++j) {
        peak = fmaxf(peak, x[j]);
    }
    if (peak == -INFINITY) {
        memset(x, 0, n * sizeof(float));
        return 0;
    }
    __m256 sum = _mm256_setzero_ps();
    for (j = 0; j + 8 <= n; j += 8) {
        __m256 v = exponential(_mm256_sub_ps(_mm256_loadu_ps(x + j), _mm256_set1_ps(peak)));
        _mm256_storeu_ps(x + j, v);
        sum = _mm256_add_ps(sum, v);
    }
    float total = sum8(sum);
    for (; j < n; ++j) {
        x[j] = expf(x[j] - peak);
        total += x[j];
    }
    return total > 0 ? 1.f / total : 1;
}

SIMD static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodBlas *blas = redwood_blas(t->ctx);
    const Parameters *p = t->p;
    const size_t blocks = (p->rows + 127) / 128;
    size_t head = tile / blocks, first = (tile % blocks) * 128;
    size_t count = p->rows - first < 128 ? p->rows - first : 128;
    size_t row = head * p->rows + first, k = p->depth, n = p->width;
    float *weights = t->weights + row * k;
    for (size_t i = 0; i < count; ++i) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float *w = weights + i * k;
        memcpy(w, (const float *)t->in[0] + (row + i) * k, k * sizeof(float));
        float inv = normalize(w, k);
        for (size_t j = 0; j < k; ++j) {
            w[j] *= inv;
        }
    }
    const float *v = (const float *)t->in[1] + head * k * n;
    for (size_t col = 0; col < n; col += 512) {
        size_t width = n - col < 512 ? n - col : 512;
        for (size_t start = 0; start < k; start += 1024) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t len = k - start < 1024 ? k - start : 1024;
            blas->sgemm(101, 111, 111, (int)count, (int)width, (int)len, 1, weights + start, (int)k,
                        v + start * n + col, (int)n, start ? 1 : 0, t->output + row * n + col, (int)n);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_softmax_matmul_blas_avx2(void *const *outputs, const void *const *inputs,
                                                                  void *scratch, const void *parameters,
                                                                  const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task t = {outputs[0], scratch, inputs, context, p};
    return redwood_run_blas(context, p->heads * ((p->rows + 127) / 128), compute, &t);
}

REDWOOD_KERNEL const char *redwood_x86_softmax_matmul_blas_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def require(x, shape):\n"
           "    if (\n"
           "        x.dtype != 'fp32'\n"
           "        or tuple(d.value for d in x.shape) != shape\n"
           "        or (x.strides and x.strides != _contiguous_strides(x.shape))\n"
           "    ):\n"
           "        raise ValueError('expected static contiguous FP32')\n"
           "\n"
           "\n"
           "def pattern(scores: Tensor, values: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Matmul(Softmax(scores), values),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, y = c.inputs['scores'], c.inputs['values']\n"
           "    dims = tuple(d.value for d in x.shape)\n"
           "    if len(dims) not in (2, 3) or len(y.shape) != len(dims):\n"
           "        raise ValueError('expected matrix or batched matrix')\n"
           "    h, m, k = (1, *dims) if len(dims) == 2 else dims\n"
           "    n = y.shape[-1].value\n"
           "    if (\n"
           "        not all((h, m, k, n))\n"
           "        or h > 128\n"
           "        or m > 8192\n"
           "        or k > 8192\n"
           "        or n > 32768\n"
           "        or h * m * k > 67108864\n"
           "        or m < 12\n"
           "    ):\n"
           "        raise ValueError('unsupported attention tile bounds')\n"
           "    require(x, dims)\n"
           "    require(y, (*dims[:-2], k, n))\n"
           "    return dict(rows=m, depth=k, width=n, heads=h)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_softmax_matmul_blas_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"depth", "size_t", offsetof(Parameters, depth), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 2, 1, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_softmax_matmul_blas_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_PLATFORM_BLAS | REDWOOD_CAP_LIBM | REDWOOD_CAP_X86_AVX2 |
                                                 REDWOOD_CAP_X86_FMA};
    return &caps;
}
