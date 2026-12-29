#include "common.h"
#include <math.h>
#include <immintrin.h>
#define REDWOOD_AVX2 __attribute__((target("avx2")))

REDWOOD_AVX2 static inline __m256 madd8(__m256 a, __m256 b, __m256 c) {
    return _mm256_add_ps(a, _mm256_mul_ps(b, c));
}

REDWOOD_AVX2 static inline __m256 maddn8(__m256 a, __m256 b, float c) {
    return _mm256_add_ps(a, _mm256_mul_ps(b, _mm256_set1_ps(c)));
}

REDWOOD_AVX2 static inline __m256 muln8(__m256 a, float b) {
    return _mm256_mul_ps(a, _mm256_set1_ps(b));
}

typedef struct {
    size_t rows;
    size_t width;
    float eps;
    float weight_offset;
    uint32_t silu;
} Parameters;

typedef struct {
    float *output;
    const float *input;
    const float *weight;
    const float *gate;
    const Parameters *p;
    size_t grain;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > SIZE_MAX / sizeof(float) ||
        p->rows > SIZE_MAX / sizeof(float) / p->width ||
        !isfinite(p->eps) || p->eps < 0.0f || p->silu > 1) {
        return REDWOOD_ERROR;
    }
    inputs[1] = p->width * sizeof(float);
    inputs[0] = inputs[2] = outputs[0] = p->rows * inputs[1];
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && (input == 0 || input == 2);
}

REDWOOD_AVX2 static __m256 exp_reduced8(__m256 x) {
    /* Cody-Waite reduction leaves |r| <= log(2)/2 for the degree-seven series. */
    __m256 integer = _mm256_round_ps(muln8(x, 1.4426950408889634f), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i power = _mm256_cvttps_epi32(integer);
    __m256 r = maddn8(x, integer, -0.693145751953125f);
    r = maddn8(r, integer, -1.428606765330187e-6f);
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = madd8(_mm256_set1_ps(1.0f / 720.0f), p, r);
    p = madd8(_mm256_set1_ps(1.0f / 120.0f), p, r);
    p = madd8(_mm256_set1_ps(1.0f / 24.0f), p, r);
    p = madd8(_mm256_set1_ps(1.0f / 6.0f), p, r);
    p = madd8(_mm256_set1_ps(0.5f), p, r);
    p = madd8(_mm256_set1_ps(1.0f), p, r);
    p = madd8(_mm256_set1_ps(1.0f), p, r);
    __m256i exponent = _mm256_slli_epi32(_mm256_add_epi32(power, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(exponent));
}

REDWOOD_AVX2 static __m256 exp8(__m256 x) {
    if (_mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_NGE_UQ))) {
        float lanes[8];
        _mm256_storeu_ps(lanes, x);
        for (size_t lane = 0; lane < 8; ++lane) {
            lanes[lane] = expf(lanes[lane]);
        }
        return _mm256_loadu_ps(lanes);
    }
    return exp_reduced8(x);
}

REDWOOD_AVX2 static __m256 sigmoid8(__m256 value) {
    __m256 e = exp8(_mm256_or_ps(value, _mm256_set1_ps(-0.0f)));
    __m256 numerator = _mm256_blendv_ps(_mm256_set1_ps(1.0f), e, value);
    return _mm256_div_ps(numerator, _mm256_add_ps(e, _mm256_set1_ps(1.0f)));
}

REDWOOD_AVX2 static RedwoodStatus normalize_gate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    if (t->context->is_cancelled(t->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t width = p->width;
    size_t begin = tile * t->grain;
    size_t end = begin + t->grain;
    if (end > p->rows) end = p->rows;
    for (size_t row = begin; row < end; ++row) {
        const float *x = t->input + row * width;
        const float *gate = t->gate + row * width;
        float *output = t->output + row * width;
        size_t i = 0;
        __m256 accum = _mm256_setzero_ps();
        for (; i + 8 <= width; i += 8) {
            if (i && !(i % 4096) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 v = _mm256_loadu_ps(x + i);
            accum = madd8(accum, v, v);
        }
        __m128 pair = _mm_add_ps(_mm256_castps256_ps128(accum), _mm256_extractf128_ps(accum, 1));
        pair = _mm_add_ps(pair, _mm_movehl_ps(pair, pair));
        float sum = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
        for (; i < width; ++i) {
            sum += x[i] * x[i];
        }
        float inverse = 1.0f / sqrtf(sum / (float)width + p->eps);
        for (i = 0; i + 8 <= width; i += 8) {
            if (i && !(i % 4096) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 w = _mm256_add_ps(_mm256_loadu_ps(t->weight + i), _mm256_set1_ps(p->weight_offset));
            __m256 value = _mm256_mul_ps(muln8(_mm256_loadu_ps(x + i), inverse), w);
            __m256 g = _mm256_loadu_ps(gate + i);
            __m256 scale = sigmoid8(g);
            if (p->silu) scale = _mm256_mul_ps(scale, g);
            _mm256_storeu_ps(output + i, _mm256_mul_ps(value, scale));
        }
        for (; i < width; ++i) {
            float e = expf(-fabsf(gate[i]));
            float scale = (gate[i] >= 0.0f ? 1.0f : e) / (1.0f + e);
            if (p->silu) scale *= gate[i];
            output[i] = (x[i] * inverse) * (t->weight[i] + p->weight_offset) * scale;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_rmsnorm_gate_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t grain = 1 + 2047 / p->width;
    size_t tiles = p->rows / grain + (p->rows % grain != 0);
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, grain, context};
    if (tiles <= 1) {
        return normalize_gate(&task, 0, 0);
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, normalize_gate, &task);
}

REDWOOD_KERNEL const char *redwood_x86_rmsnorm_gate_avx2_rdl(void) {
    return "from redwood.rdl import Mul, Reshape, RMSNorm, Sigmoid, Silu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "physical_inputs = ('x', 'weight', 'gate')\n"
           "def bind(c):\n"
           "    silu = 'silu_gate' in c.inputs\n"
           "    x, w, g = c.inputs['x'], c.inputs['weight'], c.inputs['silu_gate' if silu else 'gate']\n"
           "    if not x.shape or w.shape != x.shape[-1:] or g.shape != c.outputs[0].shape:\n"
           "        raise ValueError('gated RMSNorm requires channel weights and an unbroadcast gate')\n"
           "    if _product(x.shape) != _product(g.shape) or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('gated RMSNorm requires matching element counts and FP32 output')\n"
           "    for t in (x, w, g, c.outputs[0]):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('gated RMSNorm requires contiguous FP32 tensors')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], silu=int(silu),\n"
           "                eps=float(c.attrs.get('eps', 1e-6)), weight_offset=float(c.attrs.get('weight_offset', 0.0)))\n"
           "def pattern(x: Tensor, weight: Tensor, gate: Tensor, *, eps: float, weight_offset: float = 0.0) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset)\n"
           "    return (Mul(y, Sigmoid(gate)),)\n"
           "def merged(x: Tensor, weight: Tensor, gate: Tensor, *, shape: tuple) -> tuple[Tensor, ...]:\n"
           "    y = Reshape(RMSNorm(x, weight=weight), shape)\n"
           "    return (Mul(y, Sigmoid(gate)),)\n"
           "def swish(x: Tensor, weight: Tensor, silu_gate: Tensor, *, eps: float, weight_offset: float = 0.0) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset)\n"
           "    return (Mul(y, Silu(silu_gate)),)\n"
           "pattern_variants = {merged: physical_inputs, swish: ('x', 'weight', 'silu_gate')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_rmsnorm_gate_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL},
        {"silu", "uint32_t", offsetof(Parameters, silu), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_rmsnorm_gate_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &caps;
}
