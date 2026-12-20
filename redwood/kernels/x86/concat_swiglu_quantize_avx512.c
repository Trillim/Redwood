#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma,avx512f,avx512bw")))

typedef struct {
    size_t rows, width, prefix;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

SIMD static __m512 load16(const uint16_t *src) {
    __m256i bits = _mm256_loadu_si256((const __m256i *)src);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}

SIMD static __m512i rounded(__m512 v) {
    __m512i bits = _mm512_castps_si512(v);
    __m512i high = _mm512_srli_epi32(bits, 16);
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_epi32(high, _mm512_set1_epi32(1)));
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
    return _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q),
                                 _mm512_or_epi32(high, _mm512_set1_epi32(64)));
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width > 16384 || p->prefix >= p->width || p->rows > 65536 || p->width % 16 ||
        p->prefix % 16 || !p->prefix) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->prefix * 2;
    inputs[1] = p->rows * (2 * p->width + p->prefix) * 2;
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

SIMD static __m512 exponential(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-104), x);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504089f)), _MM_FROUND_TO_NEAREST_INT);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fmadd_ps(n, _mm512_set1_ps(2.1219444e-4f), r);
    __m512 p = _mm512_set1_ps(1.f / 5040);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 720));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 120));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 24));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1));
    return _mm512_scalef_ps(_mm512_fmadd_ps(p, r, _mm512_set1_ps(1)), n);
}

SIMD static __m512 bf(__m512 v) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(rounded(v), 16));
}

SIMD static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    int prefix = (int)t->p->prefix, width = (int)t->p->width;
    const uint16_t *src = (const uint16_t *)t->in[1] + row * (2 * width + prefix) + 3 * prefix;
    float temp[16384];
    __m512 high = _mm512_set1_ps(1e-5f);
    const __m512 one = _mm512_set1_ps(1);
    const __m512i magnitude = _mm512_set1_epi32(0x7fffffff);
    for (int j = 0; j < width; j += 16) {
        if (!(j % 1024) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m512 v;
        if (j < prefix) {
            v = load16((const uint16_t *)t->in[0] + row * prefix + j);
        } else {
            __m512 a = load16(src + (j - prefix));
            __m512 b = load16(src + (j - prefix) + width - prefix);
            __m512 negative =
                _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(a), _mm512_set1_epi32(INT32_MIN)));
            // The positive branch starts with a floating literal and divides in FP32.
            __m512 e = bf(exponential(negative));
            __m512 den = bf(_mm512_add_ps(one, e));
            __m512 num = _mm512_mask_mov_ps(one, _mm512_cmp_ps_mask(a, _mm512_setzero_ps(), _CMP_LT_OQ), e);
            __m512 ratio = _mm512_div_ps(num, den);
            __m512 sigmoid =
                _mm512_mask_mov_ps(ratio, _mm512_cmp_ps_mask(a, _mm512_setzero_ps(), _CMP_LT_OQ), bf(ratio));
            v = _mm512_mul_ps(_mm512_mul_ps(a, sigmoid), b);
            v = bf(v);
        }
        __m512 mag = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), magnitude));
        if (_mm512_cmp_ps_mask(mag, _mm512_set1_ps(INFINITY), _CMP_NLT_UQ)) {
            return REDWOOD_ERROR;
        }
        high = _mm512_max_ps(high, mag);
        _mm512_storeu_ps(temp + j, v);
    }
    float scale = 127.f / _mm512_reduce_max_ps(high);
    ((float *)t->out[1])[row] = scale;
    for (int j = 0; j < width; j += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(temp + j), _mm512_set1_ps(scale));
        __m512i codes = _mm512_cvt_roundps_epi32(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm512_mask_cvtepi32_storeu_epi8((int8_t *)t->out[0] + row * width + j, 0xffff, codes);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_concat_swiglu_quantize_avx512(void *const *outputs,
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

REDWOOD_KERNEL const char *redwood_x86_concat_swiglu_quantize_avx512_rdl(void) {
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
           "    if tail <= 0 or tail % 32 or prefix % 16 or prefix + tail // 2 > 16384 or p.maximum_shape[0] > 65536:\n"
           "        raise ValueError('expected aligned QKV and gated projection')\n"
           "    return dict(rows=p.shape[0], width=prefix + tail // 2, prefix=prefix)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_concat_swiglu_quantize_avx512_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_concat_swiglu_quantize_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW |
                                                 REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
