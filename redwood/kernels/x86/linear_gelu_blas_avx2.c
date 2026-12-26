#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,fma,f16c")))
enum { ROWS = 192, COLS = 128, DEPTH = 512, LANES = 32 };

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
    if (p->rows && p->weight_dtype == REDWOOD_FP16) {
        *scratch = LANES * COLS * DEPTH * sizeof(float);
    }
    return REDWOOD_OK;
}

SIMD static __m256 exp_negative(__m256 x) {
    __m256 original = x;
    x = _mm256_max_ps(_mm256_set1_ps(-104.0f), _mm256_min_ps(x, _mm256_setzero_ps()));
    __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.4426950408889634f), _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(0.00021219444005469058f), r);
    // Range reduction bounds |r| by ln(2)/2 for this Taylor polynomial.
    __m256 value = _mm256_set1_ps(1.0f / 5040.0f);
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 720.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 120.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 24.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 6.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(0.5f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f));
    __m256i exponent = _mm256_cvttps_epi32(n);
    __m256i low = _mm256_min_epi32(_mm256_add_epi32(exponent, _mm256_set1_epi32(126)), _mm256_setzero_si256());
    __m256i high = _mm256_sub_epi32(exponent, low);
    __m256 main_scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(high, _mm256_set1_epi32(127)), 23));
    __m256 tail_scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(low, _mm256_set1_epi32(127)), 23));
    value = _mm256_mul_ps(_mm256_mul_ps(value, main_scale), tail_scale);
    return _mm256_blendv_ps(value, original, _mm256_cmp_ps(original, original, _CMP_UNORD_Q));
}

SIMD static inline __m256 gelu(__m256 x) {
    __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    __m256 z = _mm256_mul_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x), _mm256_set1_ps(0.7071067811865476f));
    __m256 u =
        _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(z, _mm256_set1_ps(0.3275911f), _mm256_set1_ps(1.0f)));
    // Approximate erf with a polynomial in 1/(1 + 0.3275911*abs(x)).
    __m256 value = _mm256_set1_ps(1.061405429f);
    value = _mm256_fmadd_ps(value, u, _mm256_set1_ps(-1.453152027f));
    value = _mm256_fmadd_ps(value, u, _mm256_set1_ps(1.421413741f));
    value = _mm256_fmadd_ps(value, u, _mm256_set1_ps(-0.284496736f));
    value = _mm256_fmadd_ps(value, u, _mm256_set1_ps(0.254829592f));
    __m256 exponent = exp_negative(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(z, z)));
    value = _mm256_fnmadd_ps(_mm256_mul_ps(value, u), exponent, _mm256_set1_ps(1.0f));
    value = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_xor_ps(value, sign));
    return _mm256_mul_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.5f)), value);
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
           "    if not fused and width < 1024:\n"
           "        raise ValueError('requires a wide reduction for a plain projection')\n"
           "    if (rows.maximum or 0) < 32 or rows.maximum * width * channels < 2**26:\n"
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
