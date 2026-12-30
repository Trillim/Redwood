#include "common.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    size_t tokens, heads, dim, axes, pairs;
    size_t token_stride, head_stride, position_stride, axis_stride;
    const size_t *sections;
    const float *frequencies;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *input;
    const int32_t *positions;
    uint16_t *output;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    *scratch = inputs[0] = inputs[1] = outputs[0] = 0;
    if (!p->axes || p->axes > 32 || !p->dim || p->dim > 1024 || p->dim % 16 || p->pairs != p->dim / 2) {
        return REDWOOD_ERROR;
    }
    size_t width = 0;
    for (size_t i = 0; i < p->axes; ++i) {
        size_t section = p->sections[i];
        if (!section || section % 2 || section > p->dim - width) return REDWOOD_ERROR;
        width += section;
    }
    if (width != p->dim) return REDWOOD_ERROR;
    if (!p->tokens || !p->heads) return REDWOOD_OK;
    size_t sizes[] = {p->tokens, p->heads, p->dim};
    size_t strides[] = {p->token_stride, p->head_stride, 1};
    size_t shape[] = {p->tokens, p->axes};
    size_t offsets[] = {p->position_stride, p->axis_stride};
    size_t span, positions;
    if (!redwood_span(3, sizes, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        !redwood_span(2, shape, offsets, &positions) || positions > SIZE_MAX / sizeof(int32_t) ||
        p->heads > SIZE_MAX / p->tokens / p->dim / sizeof(uint16_t)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[1] = positions * sizeof(int32_t);
    outputs[0] = p->tokens * p->heads * p->dim * sizeof(uint16_t);
    return REDWOOD_OK;
}

__attribute__((target("avx512f,avx512bw")))
static RedwoodStatus rotate(void *opaque, size_t token, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    float cosine[1024], sine[1024];
    size_t offset = 0;
    for (size_t axis = 0; axis < p->axes; ++axis) {
        float position = (float)t->positions[token * p->position_stride + axis * p->axis_stride];
        for (size_t j = 0; j < p->sections[axis]; j += 2, offset += 2) {
            if (!(j % 128) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            float angle = position * p->frequencies[offset / 2];
            cosine[offset] = cosine[offset + 1] = cosf(angle);
            sine[offset + 1] = sinf(angle);
            sine[offset] = -sine[offset + 1];
        }
    }
    for (size_t h = 0; h < p->heads; ++h) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        const float *src = t->input + token * p->token_stride + h * p->head_stride;
        uint16_t *dst = t->output + (token * p->heads + h) * p->dim;
        for (size_t j = 0; j < p->dim; j += 16) {
            __m512 x = _mm512_loadu_ps(src + j);
            __m512 y = _mm512_add_ps(_mm512_mul_ps(x, _mm512_loadu_ps(cosine + j)),
                                     _mm512_mul_ps(_mm512_permute_ps(x, 0xb1), _mm512_loadu_ps(sine + j)));
            __m512i bits = _mm512_castps_si512(y);
            __m512i high = _mm512_srli_epi32(bits, 16);
            __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_epi32(high, _mm512_set1_epi32(1)));
            __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
            rounded = _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(y, y, _CMP_UNORD_Q),
                                            _mm512_or_epi32(high, _mm512_set1_epi32(64)));
            _mm512_mask_cvtepi32_storeu_epi16(dst + j, 0xffff, rounded);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_axial_rotary_avx512(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->heads) return REDWOOD_OK;
    Task task = {p, context, inputs[0], inputs[1], outputs[0]};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->tokens, rotate, &task);
}

REDWOOD_KERNEL const char *redwood_x86_axial_rotary_avx512_rdl(void) {
    return "from redwood.rdl import AxialRotary, DType, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _broadcast_strides\n"
           "import math\n"
           "import numpy as np\n"
           "physical_inputs = ('x', 'positions')\n"
           "def pattern(x: Tensor, positions: Tensor, *, sections: tuple[int, ...], theta: float = 10000.0, interleaved: bool = True, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (AxialRotary(x, positions, sections=sections, theta=theta, interleaved=interleaved, dtype=dtype),)\n"
           "def bind(context):\n"
           "    x, positions = context.inputs['x'], context.inputs['positions']\n"
           "    if x.dtype != 'fp32' or context.outputs[0].dtype != 'bf16' or positions.dtype != 'int32' or len(x.shape) != 3 or len(positions.shape) != 2:\n"
           "        raise ValueError('AxialRotary requires FP32 activations with BF16 output and INT32 positions')\n"
           "    sections = context.attrs['sections']\n"
           "    theta = context.attrs.get('theta', 10000.0)\n"
           "    interleaved = context.attrs.get('interleaved', True)\n"
           "    if not isinstance(sections, tuple) or not 1 <= len(sections) <= 32 or any(not isinstance(d, int) or d <= 0 or d % 2 for d in sections) or sum(sections) > 1024 or sum(sections) % 16 or x.shape[2].value != sum(sections):\n"
           "        raise ValueError('AxialRotary requires complete even sections and width divisible by 16, at most 1024')\n"
           "    if not isinstance(theta, (int, float)) or not math.isfinite(theta) or theta <= 0 or interleaved is not True:\n"
           "        raise ValueError('invalid AxialRotary frequency attributes')\n"
           "    if positions.shape[1].op != 'const' or positions.shape[1].value < len(sections):\n"
           "        raise ValueError('AxialRotary positions have too few axes')\n"
           "    ps = positions.strides or _contiguous_strides(positions.shape)\n"
           "    frequencies = tuple(float(value) for d in sections for value in np.exp(np.arange(d // 2, dtype=np.float32) * np.float32(-2.0 * math.log(theta) / d)))\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    if strides[2].value != 1:\n"
           "        raise ValueError('rotary channels must be contiguous')\n"
           "    return dict(tokens=x.shape[0], heads=x.shape[1], dim=x.shape[2], axes=len(sections), pairs=sum(sections)//2,\n"
           "                token_stride=strides[0], head_stride=strides[1],\n"
           "                position_stride=_broadcast_strides((positions.shape[0],), (x.shape[0],), (ps[0],))[0],\n"
           "                axis_stride=ps[1], sections=sections, frequencies=frequencies)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_axial_rotary_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"dim", "size_t", offsetof(Parameters, dim), NULL},
        {"axes", "size_t", offsetof(Parameters, axes), NULL},
        {"pairs", "size_t", offsetof(Parameters, pairs), NULL},
        {"token_stride", "size_t", offsetof(Parameters, token_stride), NULL},
        {"head_stride", "size_t", offsetof(Parameters, head_stride), NULL},
        {"position_stride", "size_t", offsetof(Parameters, position_stride), NULL},
        {"axis_stride", "size_t", offsetof(Parameters, axis_stride), NULL},
        {"sections", "size_t", offsetof(Parameters, sections), "axes"},
        {"frequencies", "float", offsetof(Parameters, frequencies), "pairs"},
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_axial_rotary_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_LIBM
    };
    return &capabilities;
}
