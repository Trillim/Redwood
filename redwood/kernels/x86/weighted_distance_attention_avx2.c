#include "common.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    size_t rows, length, width, depth;
} Parameters;

typedef struct {
    float *output, *shrink, *weights;
    const void *const *in;
    const RedwoodKernelContext *ctx;
    const Parameters *p;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->rows || p->rows > 4096 || !p->length || p->length > 65536 || p->rows * p->length > 67108864 ||
        !p->width || p->width > 16384 || !p->depth || p->depth > 512 || p->depth % 8) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = p->rows * p->depth * sizeof(float);
    inputs[2] = p->length * p->depth * sizeof(float);
    inputs[3] = p->length * sizeof(float);
    inputs[4] = p->length * p->width * sizeof(float);
    outputs[0] = p->rows * p->width * sizeof(float);
    outputs[1] = p->rows * sizeof(float);
    *scratch = p->rows * p->length * sizeof(float);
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
    size_t row = tile * 16;
    size_t count = t->p->rows - row < 16 ? t->p->rows - row : 16;
    int length = (int)t->p->length, depth = (int)t->p->depth;
    const float *keys = t->in[2], *shrink = t->in[3];
    float *weights = t->weights + row * length;
    for (size_t i = 0; i < count; ++i) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const float *q = (const float *)t->in[0] + (row + i) * depth;
        const float *sel = (const float *)t->in[1] + (row + i) * depth;
        float *w = weights + i * length;
        __m256 norm = _mm256_setzero_ps();
        for (int k = 0; k < depth; k += 8) {
            __m256 x = _mm256_loadu_ps(q + k);
            norm = _mm256_fmadd_ps(_mm256_mul_ps(x, x), _mm256_loadu_ps(sel + k), norm);
        }
        float square = sum8(norm);
        for (int j = 0; j < length; ++j) {
            if (!(j % 1024) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 a = _mm256_setzero_ps(), b = a;

            for (int k = 0; k < depth; k += 8) {
                __m256 v = _mm256_loadu_ps(keys + j * depth + k);
                __m256 x = _mm256_loadu_ps(q + k);
                __m256 f = _mm256_loadu_ps(sel + k);
                a = _mm256_fmadd_ps(_mm256_mul_ps(f, x), v, a);
                b = _mm256_fmadd_ps(_mm256_mul_ps(v, v), f, b);
            }
            float dist = 2 * sum8(a) - sum8(b) - square;
            w[j] = dist * shrink[j] * 0.125f;
        }
        float inv = normalize(w, length);
        for (int j = 0; j < length; ++j) {
            w[j] *= inv;
        }
        __m256 total = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= length; j += 8) {
            total = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(shrink + j), total);
        }
        float sum = sum8(total);
        for (; j < length; ++j) {
            sum += w[j] * shrink[j];
        }
        t->shrink[row + i] = sum;
    }
    return REDWOOD_OK;
}

static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodBlas *blas = redwood_blas(t->ctx);
    size_t cols = (t->p->width + 127) / 128;
    size_t row = tile / cols * 128, col = tile % cols * 128;
    size_t stride = t->p->width, length = t->p->length;
    int width = stride - col < 128 ? (int)(stride - col) : 128;
    int rows = t->p->rows - row < 128 ? (int)(t->p->rows - row) : 128;
    for (size_t depth = 0; depth < length; depth += 768) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int span = length - depth < 768 ? (int)(length - depth) : 768;
        blas->sgemm(101, 111, 111, rows, width, span, 1, t->weights + row * length + depth, (int)length,
                    (const float *)t->in[4] + depth * stride + col, (int)stride, depth ? 1 : 0,
                    t->output + row * stride + col, (int)stride);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_weighted_distance_attention_avx2(void *const *outputs,
                                                                          const void *const *inputs, void *scratch,
                                                                          const void *parameters,
                                                                          const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task t = {outputs[0], outputs[1], scratch, inputs, context, p};
    const RedwoodThreadPool *pool = context->thread_pool;
    RedwoodStatus status = pool->run(pool->context, (p->rows + 15) / 16, compute, &t);
    if (status != REDWOOD_OK) {
        return status;
    }
    return redwood_run_blas(context, ((p->width + 127) / 128) * ((p->rows + 127) / 128), project, &t);
}

REDWOOD_KERNEL const char *redwood_x86_weighted_distance_attention_avx2_rdl(void) {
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
           "def pattern(\n"
           "    key: Tensor, selection: Tensor, keys: Tensor, shrink: Tensor, values: Tensor\n"
           ") -> tuple[Tensor, ...]:\n"
           "    cross = Mul(Matmul(Mul(key, selection), Permute(keys, (1, 0))), 2.0)\n"
           "    a = Matmul(selection, Permute(Mul(keys, keys), (1, 0)))\n"
           "    b = Sum(Mul(selection, Mul(key, key)), axes=(1,), keepdims=True)\n"
           "    scores = Mul(Mul(Sub(Sub(cross, a), b), Permute(shrink, (1, 0))), 0.125)\n"
           "    weights = Softmax(scores)\n"
           "    return Matmul(weights, values), Matmul(weights, shrink)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    key, sel, keys, shrink, values = (\n"
           "        c.inputs[n] for n in ('key', 'selection', 'keys', 'shrink', 'values')\n"
           "    )\n"
           "    m, d = (v.value for v in key.shape)\n"
           "    n, w = (v.value for v in values.shape)\n"
           "    if (\n"
           "        not all((m, n, w, d))\n"
           "        or m > 4096\n"
           "        or n > 65536\n"
           "        or m * n > 67108864\n"
           "        or w > 16384\n"
           "        or d > 512\n"
           "        or d % 8\n"
           "    ):\n"
           "        raise ValueError('expected aligned bounded matrices')\n"
           "    for t, shape in (\n"
           "        (key, (m, d)),\n"
           "        (sel, (m, d)),\n"
           "        (keys, (n, d)),\n"
           "        (shrink, (n, 1)),\n"
           "        (values, (n, w)),\n"
           "    ):\n"
           "        require(t, shape)\n"
           "    return dict(rows=m, length=n, width=w, depth=d)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_weighted_distance_attention_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"depth", "size_t", offsetof(Parameters, depth), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 5, 2, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_weighted_distance_attention_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_PLATFORM_BLAS | REDWOOD_CAP_LIBM | REDWOOD_CAP_X86_AVX2 |
                                                 REDWOOD_CAP_X86_FMA};
    return &caps;
}
