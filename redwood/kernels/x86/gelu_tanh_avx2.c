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

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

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

REDWOOD_AVX2 static inline void store8(void *data, size_t index, uint32_t dtype, __m256 value) {
    if (dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)data + index, value);
        return;
    }
    __m256i bits = _mm256_castps_si256(value);
    __m256i upper = _mm256_srli_epi32(bits, 16);
    __m256i absolute = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    __m256i nan = _mm256_cmpgt_epi32(absolute, _mm256_set1_epi32(0x7f800000));
    __m256i rounded;
    if (dtype == REDWOOD_BF16) {
        __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(upper, _mm256_set1_epi32(1)));
        rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
        rounded = _mm256_blendv_epi8(rounded, _mm256_or_si256(upper, _mm256_set1_epi32(0x40)), nan);
    } else {
        __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0xfff), _mm256_and_si256(_mm256_srli_epi32(absolute, 13), _mm256_set1_epi32(1)));
        rounded = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_add_epi32(absolute, bias), 13), _mm256_set1_epi32(112 << 10));
        rounded = _mm256_min_epi32(rounded, _mm256_set1_epi32(0x7c00));
        __m256 small = _mm256_mul_ps(_mm256_castsi256_ps(absolute), _mm256_set1_ps(0x1p24f));
        __m256i subnormal = _mm256_cvttps_epi32(_mm256_round_ps(small, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        rounded = _mm256_blendv_epi8(rounded, subnormal, _mm256_cmpgt_epi32(_mm256_set1_epi32(0x38800000), absolute));
        __m256i payload = _mm256_or_si256(_mm256_srli_epi32(absolute, 13), _mm256_set1_epi32(0x200));
        payload = _mm256_and_si256(payload, _mm256_set1_epi32(0x3ff));
        rounded = _mm256_blendv_epi8(rounded, _mm256_or_si256(payload, _mm256_set1_epi32(0x7c00)), nan);
        rounded = _mm256_or_si256(rounded, _mm256_and_si256(upper, _mm256_set1_epi32(0x8000)));
    }
    _mm_storeu_si128((__m128i *)((uint16_t *)data + index), _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1)));
}

REDWOOD_AVX2 static __m256 round8(__m256 value, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return value;
    uint16_t bits[16];
    store8(bits, 0, dtype, value);
    return load8(bits, 0, dtype);
}

// Sixteen consecutive BF16 exponents cover magnitudes in [2^-12, 16).
enum { FIRST_MAGNITUDE = 0x3980, MAGNITUDES = 16 * 128 };

typedef struct {
    size_t count;
    uint32_t input_dtype;
    uint32_t output_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *table;
} Task;

REDWOOD_AVX2 static float round_dtype(float value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    return value;
}

REDWOOD_AVX2 static float gelu_tanh(float x, uint32_t dtype) {
    float square = round_dtype(x * x, dtype);
    float cube = round_dtype(square * x, dtype);
    float correction = round_dtype(cube * round_dtype(0.044715f, dtype), dtype);
    float sum = round_dtype(x + correction, dtype);
    float argument = round_dtype(sum * round_dtype(0.7978845608028654f, dtype), dtype);
    float scaled = round_dtype(argument * 2.0f, dtype);
    float e = round_dtype(expf(-fabsf(scaled)), dtype);
    float denominator = round_dtype(e + 1.0f, dtype);
    float probability = scaled >= 0.0f ? 1.0f / denominator : round_dtype(e / denominator, dtype);
    float cdf = probability * 2.0f - 1.0f;
    float half = round_dtype(x * 0.5f, dtype);
    return half * (cdf + 1.0f);
}

REDWOOD_AVX2 static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        p->count > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * redwood_itemsize(p->input_dtype);
    outputs[0] = p->count * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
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

REDWOOD_AVX2 static __m256 gelu_tanh8(__m256 x, uint32_t dtype) {
    __m256 square = round8(_mm256_mul_ps(x, x), dtype);
    __m256 cube = round8(_mm256_mul_ps(square, x), dtype);
    __m256 correction = round8(muln8(cube, round_dtype(0.044715f, dtype)), dtype);
    __m256 sum = round8(_mm256_add_ps(x, correction), dtype);
    __m256 argument = round8(muln8(sum, round_dtype(0.7978845608028654f, dtype)), dtype);
    __m256 scaled = round8(muln8(argument, 2.0f), dtype);
    __m256 e = round8(exp8(neg8(abs8(scaled))), dtype);
    __m256 denominator = round8(_mm256_add_ps(e, _mm256_set1_ps(1.0f)), dtype);
    __m256 positive = _mm256_div_ps(_mm256_set1_ps(1.0f), denominator);
    __m256 negative = round8(_mm256_div_ps(e, denominator), dtype);
    __m256 probability = select8(ge8(scaled, _mm256_set1_ps(0.0f)), positive, negative);
    __m256 cdf = _mm256_sub_ps(muln8(probability, 2.0f), _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(round8(muln8(x, 0.5f), dtype), _mm256_add_ps(cdf, _mm256_set1_ps(1.0f)));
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
        if (task->table) {
            const uint16_t *input = task->input;
            __m128i raw = _mm_loadu_si128((const __m128i *)(input + i));
            __m256i bits = _mm256_cvtepu16_epi32(raw);
            __m256i mag = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
            __m256i index = _mm256_sub_epi32(mag, _mm256_set1_epi32(FIRST_MAGNITUDE));
            if (_mm256_testz_si256(index, _mm256_set1_epi32(-MAGNITUDES))) {
                __m256i sign = _mm256_srli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x8000)), 4);
                __m256 value = _mm256_i32gather_ps(task->table, _mm256_or_si256(index, sign), 4);
                _mm256_storeu_ps((float *)task->output + i, value);
                continue;
            }
        }
        __m256 input = load8(task->input, i, p->input_dtype);
        store8(task->output, i, p->output_dtype, gelu_tanh8(input, p->input_dtype));
    }
    for (; i < end; ++i) {
        float input = redwood_load(task->input, i, p->input_dtype).f;
        RedwoodValue value = {.f = gelu_tanh(input, p->input_dtype)};
        redwood_store(task->output, i, p->output_dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (parameters == NULL) {
        return output == 0 && input == 0;
    }
    const Parameters *p = parameters;
    return output == 0 && input == 0 && p->input_dtype == p->output_dtype;
}

REDWOOD_AVX2 static RedwoodStatus lookup_tiles(Task *task, size_t tiles) {
    float table[2 * MAGNITUDES];
    __m256i offsets = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (int i = 0; i < MAGNITUDES; i += 8) {
        __m256i bits = _mm256_add_epi32(offsets, _mm256_set1_epi32(FIRST_MAGNITUDE + i));
        __m256 x = _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
        _mm256_storeu_ps(table + i, gelu_tanh8(x, REDWOOD_BF16));
        _mm256_storeu_ps(table + i + MAGNITUDES, gelu_tanh8(neg8(x), REDWOOD_BF16));
    }
    task->table = table;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    return pool->run(pool->context, tiles, activate, task);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_gelu_tanh_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (p->count == 0) {
        return REDWOOD_OK;
    }
    Task task = {outputs[0], inputs[0], p, context, NULL};
    size_t tiles = p->count / 1024 + (p->count % 1024 != 0);
    if (p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_FP32 && p->count >= 256 * 1024 &&
        (_mm_getcsr() & 0xffc0) == 0x1f80) {
        return lookup_tiles(&task, tiles);
    }
    if (tiles == 1) {
        return activate(&task, 0, 0);
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, activate, &task);
}

REDWOOD_KERNEL const char *redwood_x86_gelu_tanh_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _native_dtype\n"
           "def bind(c):\n"
           "    x, output = c.inputs['x'], c.outputs[0]\n"
           "    if c.attrs.get('approximate', 'tanh') != 'tanh' or x.shape != output.shape:\n"
           "        raise ValueError('tanh GELU requires matching tensor shapes')\n"
           "    for value in (x, output):\n"
           "        if value.dtype not in {'fp16', 'bf16', 'fp32'} or (value.strides or _contiguous_strides(value.shape)) != _contiguous_strides(value.shape):\n"
           "            raise ValueError('tanh GELU requires contiguous native floating tensors')\n"
           "    return dict(count=_product(x.shape), input_dtype=_native_dtype(x.dtype), output_dtype=_native_dtype(output.dtype))\n"
           "def pattern(x: Tensor, *, approximate: str = 'tanh', dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    y = Gelu(x, approximate=approximate)\n"
           "    return (y if dtype is None else Cast(y, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_gelu_tanh_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_gelu_tanh_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &caps;
}
