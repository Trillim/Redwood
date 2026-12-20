#include "common.h"
#include <math.h>
#include <float.h>
#include <immintrin.h>

#define AVX512 __attribute__((target("avx512f,avx512bw,avx512vl")))

typedef struct {
    size_t tokens;
    size_t width;
    uint32_t input_dtype;
} QuantizeParameters;

typedef struct {
    int8_t *codes;
    float *scales;
    const void *input;
    const QuantizeParameters *parameters;
    const RedwoodKernelContext *context;
} QuantizeTask;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const QuantizeParameters *p = parameters;
    inputs[0] = outputs[0] = outputs[1] = *scratch = 0;
    size_t bytes = redwood_itemsize(p->input_dtype);
    if (!redwood_float(p->input_dtype) || (p->tokens && !p->width) || p->tokens > SIZE_MAX / sizeof(float) ||
        (p->width && p->tokens > SIZE_MAX / bytes / p->width)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width * bytes;
    outputs[0] = p->tokens * p->width;
    outputs[1] = p->tokens * sizeof(float);
    return REDWOOD_OK;
}

AVX512 static __m512 load16(const QuantizeTask *t, size_t offset, size_t count) {
    uint32_t dtype = t->parameters->input_dtype;
    __mmask16 mask = count >= 16 ? 0xffff : (1u << count) - 1;
    if (dtype == REDWOOD_FP32) {
        return _mm512_maskz_loadu_ps(mask, (const float *)t->input + offset);
    }
    __m256i bits = _mm256_maskz_loadu_epi16(mask, (const uint16_t *)t->input + offset);
    if (dtype == REDWOOD_FP16) {
        return _mm512_cvtph_ps(bits);
    }
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}

AVX512 static RedwoodStatus quantize(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const QuantizeTask *t = opaque;
    size_t width = t->parameters->width, start = row * width;
    __m512i peak = _mm512_castps_si512(_mm512_set1_ps(1e-5f));
    __m512i high = peak;
    const __m512i mask = _mm512_set1_epi32(0x7fffffff);
    size_t j = 0;
    for (; width - j >= 32; j += 32) {
        if (!(j % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m512i a = _mm512_castps_si512(load16(t, start + j, 16));
        __m512i b = _mm512_castps_si512(load16(t, start + j + 16, 16));
        peak = _mm512_max_epi32(peak, _mm512_and_si512(a, mask));
        high = _mm512_max_epi32(high, _mm512_and_si512(b, mask));
    }
    peak = _mm512_max_epi32(peak, high);
    for (; j < width; j += 16) {
        __m512i a = _mm512_castps_si512(load16(t, start + j, width - j));
        peak = _mm512_max_epi32(peak, _mm512_and_si512(a, mask));
    }
    // Integer ordering of magnitudes keeps all NaNs and infinities above finite values.
    int32_t bits = _mm512_reduce_max_epi32(peak);
    if (bits >= 0x7f800000) {
        return REDWOOD_ERROR;
    }
    float maximum;
    memcpy(&maximum, &bits, sizeof(maximum));
    float scale = 127.f / maximum;
    t->scales[row] = scale;
    __m512 multiplier = _mm512_set1_ps(scale);
    j = 0;
    for (; width - j >= 32; j += 32) {
        if (!(j % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m512 a = _mm512_mul_ps(load16(t, start + j, 16), multiplier);
        __m512 b = _mm512_mul_ps(load16(t, start + j + 16, 16), multiplier);
        __m512i lo = _mm512_cvt_roundps_epi32(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512i hi = _mm512_cvt_roundps_epi32(b, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(t->codes + start + j), _mm512_cvtepi32_epi8(lo));
        _mm_storeu_si128((__m128i *)(t->codes + start + j + 16), _mm512_cvtepi32_epi8(hi));
    }
    for (; j < width; j += 16) {
        __m512 v = _mm512_mul_ps(load16(t, start + j, width - j), multiplier);
        __m512i codes = _mm512_cvt_roundps_epi32(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __mmask16 valid = width - j >= 16 ? 0xffff : (1u << (width - j)) - 1;
        _mm512_mask_cvtepi32_storeu_epi8(t->codes + start + j, valid, codes);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_quantize_int8_avx512(void *const *outputs, const void *const *inputs,
                                                              void *scratch, const void *parameters,
                                                              const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const QuantizeParameters *p = parameters;
    QuantizeTask task = {outputs[0], outputs[1], inputs[0], p, context};
    return p->tokens == 1 ? quantize(&task, 0, 0)
                          : context->thread_pool->run(context->thread_pool->context, p->tokens, quantize, &task);
}

REDWOOD_KERNEL const char *redwood_x86_quantize_int8_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _quantize_int8 as bind\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(x)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_quantize_int8_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(QuantizeParameters, tokens), NULL},
        {"width", "size_t", offsetof(QuantizeParameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(QuantizeParameters, input_dtype), NULL}};
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1, 4};
    static const RedwoodParameterSchema schema = {sizeof(QuantizeParameters),
                                                  REDWOOD_ALIGNOF(QuantizeParameters),
                                                  3,
                                                  fields,
                                                  1,
                                                  2,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_quantize_int8_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_AVX512VL};
    return &capabilities;
}
