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

REDWOOD_AVX2 static inline __m256 abs8(__m256 a) {
    return _mm256_and_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
}

REDWOOD_AVX2 static inline __m256 neg8(__m256 a) {
    return _mm256_xor_ps(a, _mm256_set1_ps(-0.0f));
}

REDWOOD_AVX2 static inline __m256 select8(__m256i m, __m256 a, __m256 b) {
    return _mm256_blendv_ps(b, a, _mm256_castsi256_ps(m));
}

REDWOOD_AVX2 static inline __m256i ge8(__m256 a, __m256 b) {
    return _mm256_castps_si256(_mm256_cmp_ps(a,b,_CMP_GE_OQ));
}

REDWOOD_AVX2 static inline __m256i le8(__m256 a, __m256 b) {
    return _mm256_castps_si256(_mm256_cmp_ps(a,b,_CMP_LE_OQ));
}

REDWOOD_AVX2 static inline uint32_t all8(__m256i a) {
    return _mm256_testc_si256(a,_mm256_set1_epi32(-1)) ? UINT32_MAX : 0;
}

REDWOOD_AVX2 static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)data + index);
    __m128i raw = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    __m256i bits = _mm256_cvtepu16_epi32(raw);
    if (dtype == REDWOOD_BF16) return _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
    __m256i magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
    __m256i exponent = _mm256_and_si256(bits, _mm256_set1_epi32(0x7c00));
    __m256 normal = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(magnitude, 13), _mm256_set1_epi32(0x38000000)));
    __m256 subnormal = _mm256_mul_ps(_mm256_cvtepi32_ps(magnitude), _mm256_set1_ps(0x1p-24f));
    __m256 special = _mm256_castsi256_ps(_mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x3ff)), 13), _mm256_set1_epi32(0x7f800000)));
    __m256 value = _mm256_blendv_ps(normal, subnormal, _mm256_castsi256_ps(_mm256_cmpeq_epi32(exponent, _mm256_setzero_si256())));
    value = _mm256_blendv_ps(value, special, _mm256_castsi256_ps(_mm256_cmpeq_epi32(exponent, _mm256_set1_epi32(0x7c00))));
    return _mm256_xor_ps(value, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x8000)), 16)));
}

REDWOOD_AVX2 static inline __m256 round_bf16_8(__m256 value) {
    __m256i bits = _mm256_castps_si256(value);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff),
        _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1)));
    return _mm256_castsi256_ps(_mm256_and_si256(_mm256_add_epi32(bits, bias), _mm256_set1_epi32(0xffff0000)));
}

REDWOOD_AVX2 static inline __m256 round_fp16_positive8(__m256 value) {
    __m256i bits = _mm256_castps_si256(value);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0xfff),
        _mm256_and_si256(_mm256_srli_epi32(bits, 13), _mm256_set1_epi32(1)));
    __m256 normal = _mm256_castsi256_ps(_mm256_and_si256(_mm256_add_epi32(bits, bias), _mm256_set1_epi32(0xffffe000)));
    __m256 small = _mm256_cmp_ps(value, _mm256_set1_ps(0x1p-14f), _CMP_LT_OQ);
    if (_mm256_movemask_ps(small)) {
        __m256 scaled = _mm256_mul_ps(value, _mm256_set1_ps(0x1p24f));
        __m256 rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 subnormal = _mm256_mul_ps(rounded, _mm256_set1_ps(0x1p-24f));
        normal = _mm256_blendv_ps(normal, subnormal, small);
    }
    return normal;
}

REDWOOD_AVX2 static inline __m256 round8(__m256 value, uint32_t dtype) {
    return dtype == REDWOOD_BF16 ? round_bf16_8(value) : round_fp16_positive8(value);
}

typedef struct {
    size_t count;
    uint32_t dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

REDWOOD_AVX2 static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->dtype) || p->count > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * redwood_itemsize(p->dtype);
    outputs[0] = p->count * redwood_itemsize(REDWOOD_FP32);
    return REDWOOD_OK;
}

REDWOOD_AVX2 static float round_dtype(float value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    return value;
}

REDWOOD_AVX2 static float sigmoid(float value, uint32_t dtype) {
    float e = round_dtype(expf(-fabsf(value)), dtype);
    float denominator = round_dtype(e + 1.0f, dtype);
    return value >= 0.0f ? 1.0f / denominator : round_dtype(e / denominator, dtype);
}

REDWOOD_AVX2 static __m256 exp_reduced8(__m256 x) {
    /* Cody-Waite reduction leaves |r| <= log(2)/2 for the degree-seven series. */
    __m256i power = _mm256_cvtps_epi32(muln8(x, 1.4426950408889634f));
    __m256 integer = _mm256_cvtepi32_ps(power);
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
    if (all8(_mm256_and_si256(ge8(x, _mm256_set1_ps(-87.0f)),
                              le8(x, _mm256_set1_ps(0.0f)))) != UINT32_MAX) {
        float lanes[8];
        _mm256_storeu_ps(lanes, x);
        for (size_t lane = 0; lane < 8; ++lane) {
            lanes[lane] = expf(lanes[lane]);
        }
        return _mm256_loadu_ps(lanes);
    }
    return exp_reduced8(x);
}

REDWOOD_AVX2 static __m256 sigmoid_fp32_8(__m256 value) {
    __m256 e = exp8(neg8(abs8(value)));
    __m256 denominator = _mm256_add_ps(e, _mm256_set1_ps(1.0f));
    __m256 positive = _mm256_div_ps(_mm256_set1_ps(1.0f), denominator);
    __m256 negative = _mm256_div_ps(e, denominator);
    return select8(ge8(value, _mm256_setzero_ps()), positive, negative);
}

REDWOOD_AVX2 static __m256 sigmoid8(__m256 value, uint32_t dtype) {
    __m256 x = neg8(abs8(value));
    if ((_mm_getcsr() & 0xffc0) != 0x1f80) {
        float lanes[8];
        _mm256_storeu_ps(lanes, value);
        for (size_t lane = 0; lane < 8; ++lane) {
            lanes[lane] = sigmoid(lanes[lane], dtype);
        }
        return _mm256_loadu_ps(lanes);
    }

    __m256 exponential = dtype == REDWOOD_FP16 ?
        exp_reduced8(_mm256_max_ps(x, _mm256_set1_ps(-18.0f))) : exp8(x);
    unsigned refine = 0;
    {
        /* Resolve expf rounding near a reduced-precision midpoint. */
        __m256i bits = _mm256_castps_si256(exponential);
        __m256i margin = _mm256_set1_epi32(8);
        __m256 near;
        if (dtype == REDWOOD_BF16) {
            __m256i low = _mm256_and_si256(bits, _mm256_set1_epi32(0xffff));
            __m256i distance = _mm256_abs_epi32(_mm256_sub_epi32(low, _mm256_set1_epi32(0x8000)));
            near = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(65), distance));
        } else {
            __m256 lo = round8(_mm256_castsi256_ps(_mm256_sub_epi32(bits, margin)), dtype);
            __m256 hi = round8(_mm256_castsi256_ps(_mm256_add_epi32(bits, margin)), dtype);
            near = _mm256_cmp_ps(lo, hi, _CMP_NEQ_OQ);
        }
        __m256 normal = _mm256_cmp_ps(x, _mm256_set1_ps(dtype == REDWOOD_FP16 ? -18.0f : -87.0f), _CMP_GE_OQ);
        near = _mm256_and_ps(near, normal);
        refine = (unsigned)_mm256_movemask_ps(_mm256_or_ps(near, _mm256_cmp_ps(value, value, _CMP_UNORD_Q)));
    }
    __m256 e = round8(exponential, dtype);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 denominator = round8(_mm256_add_ps(e, one), dtype);
    __m256i positive = ge8(value, _mm256_setzero_ps());
    __m256 quotient = _mm256_div_ps(select8(positive, one, e), denominator);
    __m256 result = select8(positive, quotient, round8(quotient, dtype));
    if (refine) {
        float input[8], output[8];
        _mm256_storeu_ps(input, value);
        _mm256_storeu_ps(output, result);
        for (size_t lane = 0; lane < 8; ++lane) {
            if (refine & (1u << lane)) {
                output[lane] = sigmoid(input[lane], dtype);
            }
        }
        result = _mm256_loadu_ps(output);
    }
    return result;
}

REDWOOD_AVX2 static RedwoodStatus activate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    size_t i = begin;
    for (; end - i >= 8; i += 8) {
        __m256 input = load8(task->input, i, p->dtype);
        __m256 result = p->dtype == REDWOOD_FP32 ? sigmoid_fp32_8(input) : sigmoid8(input, p->dtype);
        _mm256_storeu_ps((float *)task->output + i, result);
    }
    for (; i < end; ++i) {
        ((float *)task->output)[i] = sigmoid(redwood_load(task->input, i, p->dtype).f, p->dtype);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_activation_sigmoid_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs[0], inputs[0], p, context};
    size_t tiles = p->count / 1024 + (p->count % 1024 != 0);
    if (tiles == 1) {
        return activate(&task, 0, 0);
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, activate, &task);
}

REDWOOD_KERNEL const char *redwood_x86_activation_sigmoid_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype != 'fp32' or output.shape != x.shape:\n"
           "        raise ValueError('Sigmoid requires native floating tensors')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('Sigmoid requires contiguous input')\n"
           "    return {'count': _product(x.shape), 'dtype': _native_dtype(x.dtype)}\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Sigmoid(x),)\n";
}

REDWOOD_AVX2 static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_activation_sigmoid_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}
    };
    static const size_t inputs[] = {1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 1, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_activation_sigmoid_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &caps;
}
