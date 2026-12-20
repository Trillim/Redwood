#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,f16c")))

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

SIMD static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    __m128i v = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtph_ps(v);
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

SIMD static __m256i quantize8(__m256 values, __m256 scale) {
    __m256 x = _mm256_mul_ps(values, scale);
    return _mm256_cvttps_epi32(_mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

SIMD static RedwoodStatus quantize(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const QuantizeTask *t = opaque;
    const QuantizeParameters *p = t->parameters;
    const size_t start = row * p->width;
    uint32_t dtype = p->input_dtype;
    const __m256i mask = _mm256_set1_epi32(0x7fffffff);
    __m256i max0 = _mm256_castps_si256(_mm256_set1_ps(1e-5f)), max1 = max0;
    size_t c = 0;
    // Clearing the sign makes integer max propagate nonfinite inputs.
    for (; p->width - c >= 16; c += 16) {
        if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256i x = _mm256_castps_si256(load8(t->input, start + c, dtype));
        __m256i y = _mm256_castps_si256(load8(t->input, start + c + 8, dtype));
        max0 = _mm256_max_epi32(max0, _mm256_and_si256(x, mask));
        max1 = _mm256_max_epi32(max1, _mm256_and_si256(y, mask));
    }
    max0 = _mm256_max_epi32(max0, max1);
    if (p->width - c >= 8) {
        __m256i x = _mm256_castps_si256(load8(t->input, start + c, dtype));
        max0 = _mm256_max_epi32(max0, _mm256_and_si256(x, mask));
        c += 8;
    }
    __m256 tail = _mm256_setzero_ps();
    if (c < p->width) {
        float values[8] = {0};
        for (size_t i = 0; i < p->width - c; i++) {
            values[i] = redwood_load(t->input, start + c + i, dtype).f;
        }
        tail = _mm256_loadu_ps(values);
        max0 = _mm256_max_epi32(max0, _mm256_and_si256(_mm256_castps_si256(tail), mask));
    }
    __m128i peak = _mm_max_epi32(_mm256_castsi256_si128(max0), _mm256_extracti128_si256(max0, 1));
    peak = _mm_max_epi32(peak, _mm_srli_si128(peak, 8));
    peak = _mm_max_epi32(peak, _mm_srli_si128(peak, 4));
    if (_mm_cvtsi128_si32(peak) >= 0x7f800000) {
        return REDWOOD_ERROR;
    }
    t->scales[row] = 127.f / _mm_cvtss_f32(_mm_castsi128_ps(peak));
    __m256 scale = _mm256_set1_ps(t->scales[row]);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    int8_t *dst = t->codes + start;
    c = 0;
    for (; p->width - c >= 32; c += 32) {
        if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256i a = quantize8(load8(t->input, start + c, dtype), scale);
        __m256i b = quantize8(load8(t->input, start + c + 8, dtype), scale);
        __m256i d = quantize8(load8(t->input, start + c + 16, dtype), scale);
        __m256i e = quantize8(load8(t->input, start + c + 24, dtype), scale);
        __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(d, e));
        _mm256_storeu_si256((__m256i *)(dst + c), _mm256_permutevar8x32_epi32(packed, order));
    }
    for (; c < p->width; c += 8) {
        size_t n = p->width - c;
        __m256i q = quantize8(n < 8 ? tail : load8(t->input, start + c, dtype), scale);
        __m128i pairs = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        __m128i packed = _mm_packs_epi16(pairs, pairs);
        memcpy(dst + c, &packed, n < 8 ? n : 8);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_quantize_int8_avx2_f16c(void *const *outputs, const void *const *inputs,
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

REDWOOD_KERNEL const char *redwood_x86_quantize_int8_avx2_f16c_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _quantize_int8 as bind\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(x)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_quantize_int8_avx2_f16c_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_quantize_int8_avx2_f16c_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_F16C};
    return &capabilities;
}
