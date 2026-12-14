#include "common.h"
#include <immintrin.h>
#include <math.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#define SIMD __attribute__((target("avx2")))

typedef struct {
    size_t tokens, heads, dim, axes, pairs;
    const size_t *axis;
    const float *frequencies;
    size_t input_stride, token_stride, axis_stride;
    uint32_t position_dtype;
} MRopeParameters;

typedef struct {
    uint16_t *output;
    const uint16_t *input;
    const void *positions;
    float *angles;
    const MRopeParameters *parameters;
    const RedwoodKernelContext *context;
} MRopeTask;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const MRopeParameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!p->pairs || p->pairs > p->dim / 2 || !p->axes ||
        (p->position_dtype != REDWOOD_INT32 && p->position_dtype != REDWOOD_INT64 && p->position_dtype != REDWOOD_FP32)) {
        return REDWOOD_ERROR;
    }
    if (!p->tokens || !p->heads) return REDWOOD_OK;
    size_t shape[] = {p->tokens, p->axes}, strides[] = {p->token_stride, p->axis_stride};
    size_t span, bytes = redwood_itemsize(p->position_dtype);
    if (!redwood_span(2, shape, strides, &span) || span > SIZE_MAX / bytes ||
        p->tokens > SIZE_MAX / sizeof(uint16_t) / p->dim / p->heads ||
        p->tokens > SIZE_MAX / sizeof(float) / 2 / p->pairs) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->pairs; ++i) {
        if (p->axis[i] >= p->axes) return REDWOOD_ERROR;
    }
    size_t width = p->heads * p->dim;
    if (p->tokens > 1 && p->input_stride && p->input_stride != width) return REDWOOD_ERROR;
    inputs[0] = (p->input_stride ? p->tokens : 1) * width * sizeof(uint16_t);
    outputs[0] = p->tokens * width * sizeof(uint16_t);
    inputs[1] = span * bytes;
    *scratch = p->tokens * 2 * p->pairs * sizeof(float);
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const MRopeParameters *p = parameters;
    return p && output == 0 && input == 0 && (p->input_stride || p->tokens <= 1);
}

SIMD static inline __m256 load8(const uint16_t *input) {
    __m128i bits = _mm_loadu_si128((const __m128i *)input);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

SIMD static inline void store8(uint16_t *output, __m256 value) {
    __m256i bits = _mm256_castps_si256(value);
    __m256i high = _mm256_srli_epi32(bits, 16);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(high, _mm256_set1_epi32(1)));
    __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    __m256i nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff)),
                                     _mm256_set1_epi32(0x7f800000));
    rounded = _mm256_blendv_epi8(rounded, _mm256_or_si256(high, _mm256_set1_epi32(64)), nan);
    _mm_storeu_si128((__m128i *)output,
        _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1)));
}

SIMD static RedwoodStatus rotate(void *opaque, size_t token, size_t worker) {
    (void)worker;
    const MRopeTask *task = opaque;
    const MRopeParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t pairs = p->pairs;
    float *cosines = task->angles + token * 2 * pairs;
    float *sines = cosines + pairs;
    for (size_t i = 0; i < pairs; ++i) {
        if ((i & 127) == 0 && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t index = token * p->token_stride + p->axis[i] * p->axis_stride;
        RedwoodValue raw = redwood_load(task->positions, index, p->position_dtype);
        float position = p->position_dtype == REDWOOD_FP32 ? raw.f : (float)raw.i;
        float angle = position * p->frequencies[i];
        cosines[i] = cosf(angle);
        sines[i] = sinf(angle);
    }
    for (size_t head = 0; head < p->heads; ++head) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        const uint16_t *input = task->input + token * p->input_stride + head * p->dim;
        uint16_t *output = task->output + (token * p->heads + head) * p->dim;
        size_t i = 0;
        for (; pairs - i >= 8; i += 8) {
            if (i && (i & 1023) == 0 && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            __m256 a = load8(input + i), b = load8(input + pairs + i);
            __m256 c = _mm256_loadu_ps(cosines + i), s = _mm256_loadu_ps(sines + i);
            store8(output + i, _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)));
            store8(output + pairs + i, _mm256_add_ps(_mm256_mul_ps(b, c), _mm256_mul_ps(a, s)));
        }
        for (; i < pairs; ++i) {
            float a = redwood_bf16(input[i]), b = redwood_bf16(input[pairs + i]);
            output[i] = redwood_to_bf16(a * cosines[i] - b * sines[i]);
            output[pairs + i] = redwood_to_bf16(b * cosines[i] + a * sines[i]);
        }
        for (size_t j = pairs * 2; j < p->dim; ++j) {
            if ((j & 1023) == 0 && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            output[j] = redwood_to_bf16(redwood_bf16(input[j]));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_bf16_mrope_avx2(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const MRopeParameters *p = parameters;
    if (!p->heads || !p->tokens) return REDWOOD_OK;
    MRopeTask task = {outputs[0], inputs[0], inputs[1], scratch, p, context};
    if (p->tokens == 1) return rotate(&task, 0, 0);
    return context->thread_pool->run(context->thread_pool->context, p->tokens, rotate, &task);
}

REDWOOD_KERNEL const char *redwood_x86_bf16_mrope_avx2_rdl(void) {
    return "import math\n"
           "import numpy as np\n"
           "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _broadcast_strides, _native_dtype\n"
           "physical_inputs = ('x', 'positions')\n"
           "def metadata(dim, sections, theta, interleaved):\n"
           "    pairs, axes = dim // 2, len(sections)\n"
           "    if interleaved:\n"
           "        axis = np.zeros(pairs, dtype=np.int64)\n"
           "        for i, n in enumerate(sections[1:], 1):\n"
           "            axis[i:n * axes:axes] = i\n"
           "    else:\n"
           "        axis = np.repeat(np.arange(axes, dtype=np.int64), sections)\n"
           "    frequencies = np.exp(np.arange(pairs, dtype=np.float32) * np.float32(-2 * math.log(theta) / dim))\n"
           "    return axis, frequencies\n"
           "def pattern(x: Tensor, positions: Tensor, *, dim: int, sections: tuple[int, ...], theta: float = 10000.0, interleaved_frequencies: bool = True, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    # Match the constant frequencies produced when the compiler folds the exponential.\n"
           "    axis, frequencies = metadata(dim, sections, theta, interleaved_frequencies)\n"
           "    selected = Gather(Permute(positions, (1, 0)), indices=Reshape(Constant(axis), (-1, 1)))\n"
           "    phases = Mul(Permute(selected, (1, 0)), Constant(frequencies))\n"
           "    angles = Reshape(phases, (Dim(positions, 0), 1, dim // 2))\n"
           "    return (RotaryFromAngles(x, angles, dim=dim, dtype=dtype),)\n"
           "def bind(context):\n"
           "    x, pos = context.inputs['x'], context.inputs['positions']\n"
           "    if len(x.shape) != 3 or x.dtype != 'bf16' or context.outputs[0].dtype != 'bf16':\n"
           "        raise ValueError('MRope requires BF16 activations [tokens, heads, channels]')\n"
           "    strides = _contiguous_strides(x.shape)\n"
           "    if (x.strides or strides) != strides or len(pos.shape) != 2 or pos.dtype not in ('int32', 'int64', 'fp32'):\n"
           "        raise ValueError('MRope requires contiguous activations and rank-two positions')\n"
           "    dim, sections = context.attrs['dim'], context.attrs['sections']\n"
           "    theta = context.attrs.get('theta', 10000.0)\n"
           "    if dim <= 0 or dim % 2 or not math.isfinite(theta) or theta <= 0:\n"
           "        raise ValueError('invalid MRope dimension or theta')\n"
           "    pairs, axes = dim // 2, len(sections)\n"
           "    if sum(sections) != pairs or any(n < 0 for n in sections) or pos.shape[1].op != 'const' or pos.shape[1].value < axes:\n"
           "        raise ValueError('invalid MRope sections or position axes')\n"
           "    axis, frequencies = metadata(dim, sections, theta, context.attrs.get('interleaved_frequencies', True))\n"
           "    ps = pos.strides or _contiguous_strides(pos.shape)\n"
           "    tokens = context.outputs[0].shape[:1]\n"
           "    return dict(tokens=tokens[0], heads=x.shape[1], dim=x.shape[2], axes=axes, pairs=pairs,\n"
           "                axis=tuple(map(int, axis)), frequencies=tuple(map(float, frequencies)),\n"
           "                input_stride=_broadcast_strides(x.shape[:1], tokens, strides[:1])[0],\n"
           "                token_stride=_broadcast_strides(pos.shape[:1], tokens, ps[:1])[0],\n"
           "                axis_stride=ps[1], position_dtype=_native_dtype(pos.dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_bf16_mrope_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(MRopeParameters, tokens), NULL},
        {"heads", "size_t", offsetof(MRopeParameters, heads), NULL},
        {"dim", "size_t", offsetof(MRopeParameters, dim), NULL},
        {"axes", "size_t", offsetof(MRopeParameters, axes), NULL},
        {"pairs", "size_t", offsetof(MRopeParameters, pairs), NULL},
        {"axis", "size_t", offsetof(MRopeParameters, axis), "pairs"},
        {"frequencies", "float", offsetof(MRopeParameters, frequencies), "pairs"},
        {"input_stride", "size_t", offsetof(MRopeParameters, input_stride), NULL},
        {"token_stride", "size_t", offsetof(MRopeParameters, token_stride), NULL},
        {"axis_stride", "size_t", offsetof(MRopeParameters, axis_stride), NULL},
        {"position_dtype", "uint32_t", offsetof(MRopeParameters, position_dtype), NULL},
    };
    static const size_t inputs[] = {2, 1}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(MRopeParameters), REDWOOD_ALIGNOF(MRopeParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, REDWOOD_ALIGNOF(float)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_bf16_mrope_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &capabilities;
}
