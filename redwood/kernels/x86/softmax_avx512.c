#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx512f,avx512bw,avx512vl,fma")))
enum { LANES = 32 };
typedef struct {
    size_t rows, width;
    uint32_t dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    float *scratch;
    size_t lanes;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->dtype) || !p->width || p->rows > SIZE_MAX / sizeof(float) / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->rows * p->width * redwood_itemsize(p->dtype);
    *scratch = (p->rows < LANES ? p->rows : LANES) * p->width * sizeof(float);
    return REDWOOD_OK;
}

SIMD static __m512 exp_negative(__m512 x) {
    __m512 original = x;
    x = _mm512_max_ps(_mm512_set1_ps(-104.0f), _mm512_min_ps(x, _mm512_setzero_ps()));
    __m512 n = _mm512_floor_ps(_mm512_fmadd_ps(x, _mm512_set1_ps(1.4426950408889634f), _mm512_set1_ps(0.5f)));
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fmadd_ps(n, _mm512_set1_ps(0.00021219444005469058f), r);
    // Range reduction bounds |r| by ln(2)/2 for this Taylor polynomial.
    __m512 value = _mm512_set1_ps(1.0f / 5040.0f);
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 720.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 120.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 24.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 6.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(0.5f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f));
    value = _mm512_scalef_ps(value, n);
    return _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(original, original, _CMP_UNORD_Q), original);
}

SIMD static __mmask16 active(size_t count) {
    return count >= 16 ? 0xffff : (1u << count) - 1;
}
SIMD static __m512 load(const Task *t, size_t pos, __mmask16 mask) {
    if (t->p->dtype == REDWOOD_FP32) {
        return _mm512_maskz_loadu_ps(mask, (const float *)t->input + pos);
    }
    __m256i v = _mm256_maskz_loadu_epi16(mask, (const uint16_t *)t->input + pos);
    if (t->p->dtype == REDWOOD_FP16) {
        return _mm512_cvtph_ps(v);
    }
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

SIMD static __m512 rounded(__m512 v, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return v;
    }
    if (dtype == REDWOOD_FP16) {
        return _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    __m512i bits = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    __m512i biased = _mm512_add_epi32(bits, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    biased = _mm512_mask_mov_epi32(biased, _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q),
                                   _mm512_or_si512(bits, _mm512_set1_epi32(0x400000)));
    return _mm512_castsi512_ps(_mm512_and_si512(biased, _mm512_set1_epi32(-65536)));
}

SIMD static RedwoodStatus softmax(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    float *scratch = t->scratch + lane * p->width;
    for (size_t row = lane; row < p->rows; row += t->lanes) {
        size_t base = row * p->width;
        __m512 peak = _mm512_set1_ps(-INFINITY);
        bool unordered = false;
        for (size_t c = 0; c < p->width; c += 16) {
            if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __mmask16 valid = active(p->width - c);
            __m512 v = load(t, base + c, valid);
            unordered |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q) != 0;
            peak = _mm512_mask_max_ps(peak, valid, peak, v);
        }
        float maximum = _mm512_reduce_max_ps(peak);
        if (unordered) {
            maximum = -INFINITY;
            for (size_t c = 0; c < p->width; ++c) {
                if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float x = redwood_load(t->input, base + c, p->dtype).f;
                maximum = maximum >= x ? maximum : x;
            }
        }
        if (maximum == -INFINITY) {
            maximum = 0;
        }
        __m512 sum = _mm512_setzero_ps();
        for (size_t c = 0; c < p->width; c += 16) {
            if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __mmask16 valid = active(p->width - c);
            __m512 d = rounded(_mm512_sub_ps(load(t, base + c, valid), _mm512_set1_ps(maximum)), p->dtype);
            __m512 num = rounded(exp_negative(d), p->dtype);
            _mm512_mask_storeu_ps(scratch + c, valid, num);
            sum = _mm512_mask_add_ps(sum, valid, sum, num);
        }
        float total = _mm512_cvtss_f32(rounded(_mm512_set1_ps(_mm512_reduce_add_ps(sum)), p->dtype));
        __m512 den = _mm512_set1_ps(total > 0 ? total : 1);
        for (size_t c = 0; c < p->width; c += 16) {
            if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __mmask16 valid = active(p->width - c);
            __m512 v = _mm512_div_ps(_mm512_maskz_loadu_ps(valid, scratch + c), den);
            if (p->dtype == REDWOOD_FP32) {
                _mm512_mask_storeu_ps((float *)t->output + base + c, valid, v);
            } else {
                __m256i out =
                    p->dtype == REDWOOD_FP16
                        ? _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
                        : _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(rounded(v, p->dtype)), 16));
                _mm256_mask_storeu_epi16((uint16_t *)t->output + base + c, valid, out);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_normalize_softmax_avx512(void *const *outputs, const void *const *inputs,
                                                                  void *scratch, const void *parameters,
                                                                  const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    size_t lanes = p->rows < LANES ? p->rows : LANES;
    Task task = {outputs[0], inputs[0], scratch, lanes, p, context};
    return lanes == 1 ? softmax(&task, 0, 0)
                      : context->thread_pool->run(context->thread_pool->context, lanes, softmax, &task);
}

REDWOOD_KERNEL const char *redwood_x86_normalize_softmax_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    axis = context.attrs.get('axis', -1)\n"
           "    if not x.shape or not isinstance(axis, int) or axis % len(x.shape) != len(x.shape) - 1:\n"
           "        raise ValueError('Softmax requires the final axis')\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype != x.dtype or output.shape != x.shape:\n"
           "        raise ValueError('Softmax requires matching floating input and output')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('Softmax requires contiguous input')\n"
           "    return {'rows': _product(x.shape[:-1]), 'width': x.shape[-1], 'dtype': _native_dtype(x.dtype)}\n"
           "def pattern(x: Tensor, *, axis: int = -1) -> tuple[Tensor, ...]:\n"
           "    return (Softmax(x, axis=axis),)\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_normalize_softmax_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {{"rows", "size_t", offsetof(Parameters, rows), NULL},
                                              {"width", "size_t", offsetof(Parameters, width), NULL},
                                              {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}};
    static const size_t inputs[] = {1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  3,
                                                  fields,
                                                  1,
                                                  1,
                                                  requirements,
                                                  can_alias,
                                                  inputs,
                                                  outputs,
                                                  4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_normalize_softmax_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW |
                                                 REDWOOD_CAP_X86_AVX512VL | REDWOOD_CAP_X86_FMA};
    return &caps;
}
