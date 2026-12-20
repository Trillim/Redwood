#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma")))

typedef struct {
    size_t rows, width, prefix;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

SIMD static __m256 load8(const uint16_t *src) {
    __m128i bits = _mm_loadu_si128((const __m128i *)src);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

SIMD static __m256i rounded(__m256 v) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i high = _mm256_srli_epi32(bits, 16);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(32767), _mm256_and_si256(high, _mm256_set1_epi32(1)));
    __m256i result = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    return _mm256_blendv_epi8(result, _mm256_or_si256(high, _mm256_set1_epi32(64)),
                              _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width > 16384 || p->prefix >= p->width || p->rows > 65536 || p->width % 8 ||
        p->prefix % 8 || !p->prefix) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->prefix * 2;
    inputs[1] = p->rows * (2 * p->width + p->prefix) * 2;
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * 4;
    *scratch = 0;
    return REDWOOD_OK;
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
    // Split the exponent to retain subnormals until BF16 rounding.
    __m256i biased = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(151));
    __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_fmadd_ps(p, r, _mm256_set1_ps(1)), factor),
                         _mm256_set1_ps(0x1p-24f));
}

SIMD static __m256 bf(__m256 v) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(rounded(v), 16));
}

SIMD static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    int prefix = (int)t->p->prefix, width = (int)t->p->width;
    const uint16_t *src = (const uint16_t *)t->in[1] + row * (2 * width + prefix) + 3 * prefix;
    float temp[16384];
    __m256 high = _mm256_set1_ps(1e-5f);
    const __m256 one = _mm256_set1_ps(1);
    const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);
    for (int j = 0; j < width; j += 8) {
        if (!(j % 1024) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 v;
        if (j < prefix) {
            v = load8((const uint16_t *)t->in[0] + row * prefix + j);
        } else {
            __m256 a = load8(src + (j - prefix));
            __m256 b = load8(src + (j - prefix) + width - prefix);
            __m256 negative =
                _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(a), _mm256_set1_epi32(INT32_MIN)));
            // The positive branch starts with a floating literal and divides in FP32.
            __m256 e = bf(exponential(negative));
            __m256 den = bf(_mm256_add_ps(one, e));
            __m256 num = _mm256_blendv_ps(one, e, a);
            __m256 ratio = _mm256_div_ps(num, den);
            __m256 sigmoid = _mm256_blendv_ps(ratio, bf(ratio), a);
            v = _mm256_mul_ps(_mm256_mul_ps(a, sigmoid), b);
            v = bf(v);
        }
        __m256 mag = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(v), magnitude));
        if (_mm256_movemask_ps(_mm256_cmp_ps(mag, _mm256_set1_ps(INFINITY), _CMP_NLT_UQ))) {
            return REDWOOD_ERROR;
        }
        high = _mm256_max_ps(high, mag);
        _mm256_storeu_ps(temp + j, v);
    }
    __m128 peak = _mm_max_ps(_mm256_castps256_ps128(high), _mm256_extractf128_ps(high, 1));
    peak = _mm_max_ps(peak, _mm_movehl_ps(peak, peak));
    float scale = 127.f / _mm_cvtss_f32(_mm_max_ss(peak, _mm_shuffle_ps(peak, peak, 0x55)));
    ((float *)t->out[1])[row] = scale;
    for (int j = 0; j < width; j += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(temp + j), _mm256_set1_ps(scale));
        __m256i codes = _mm256_cvttps_epi32(_mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m128i pairs = _mm_packs_epi32(_mm256_castsi256_si128(codes), _mm256_extracti128_si256(codes, 1));
        _mm_storel_epi64((__m128i *)((int8_t *)t->out[0] + row * width + j), _mm_packs_epi16(pairs, pairs));
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_concat_swiglu_quantize_avx2(void *const *outputs,
                                                                     const void *const *inputs, void *scratch,
                                                                     const void *parameters,
                                                                     const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    Task task = {outputs, inputs, p, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->rows, compute, &task);
}

REDWOOD_KERNEL const char *redwood_x86_concat_swiglu_quantize_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(attention: Tensor, projected: Tensor) -> tuple[Tensor, ...]:\n"
           "    mlp = Cast(SwiGLU(Slice(projected, axis=1, start=Mul(Dim(attention, 1), 3), rank=2)), 'bf16')\n"
           "    joined = Concat((attention, mlp), axis=1, rank=2)\n"
           "    return QuantizeInt8(Reshape(Reshape(joined, (-1,)), (Dim(projected, 0), -1)))\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    a, p = c.inputs['attention'], c.inputs['projected']\n"
           "    for v in (a, p):\n"
           "        if (\n"
           "            len(v.shape) != 2\n"
           "            or not v.shape[1].value\n"
           "            or v.shape[0] != p.shape[0]\n"
           "            or v.dtype != 'bf16'\n"
           "            or v.strides\n"
           "            and v.strides != _contiguous_strides(v.shape)\n"
           "        ):\n"
           "            raise ValueError('requires matching contiguous BF16 rows')\n"
           "    prefix = a.shape[1].value\n"
           "    tail = p.shape[1].value - 3 * prefix\n"
           "    if tail <= 0 or tail % 16 or prefix % 8 or prefix + tail // 2 > 16384 or p.maximum_shape[0] > 65536:\n"
           "        raise ValueError('expected aligned QKV and gated projection')\n"
           "    return dict(rows=p.shape[0], width=prefix + tail // 2, prefix=prefix)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_concat_swiglu_quantize_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
    };
    static const size_t inputs[] = {8, 8}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  2,
                                                  2,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_concat_swiglu_quantize_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,

                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
