typedef struct {
    unsigned int heads, dim, pairs;
    unsigned int head_stride, token_stride, channel_stride, angle_stride, angle_pair_stride;
    unsigned int angle_dtype, input_dtype, output_dtype, interleaved;
    float amplitude;
} RotaryLayout;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

static inline float read_float(device const uchar *x, uint index, uint dtype) {
    if (dtype == 11) return reinterpret_cast<device const float *>(x)[index];
    ushort bits = reinterpret_cast<device const ushort *>(x)[index];
    return dtype == 10 ? as_type<float>(uint(bits) << 16) : float(as_type<half>(bits));
}

static inline void store_float(device uchar *output, uint index, uint dtype, float value) {
    if (dtype == 11) {
        reinterpret_cast<device float *>(output)[index] = value;
    } else if (dtype == 10) {
        uint bits = as_type<uint>(value);
        uint rounded = (bits & 0x7fffffffu) > 0x7f800000u
            ? bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
        reinterpret_cast<device ushort *>(output)[index] = ushort(rounded >> 16);
    } else {
        reinterpret_cast<device half *>(output)[index] = half(value);
    }
}

kernel void rotate_pairs(
    device const uchar *x [[buffer(0)]],
    device const uchar *angles [[buffer(1)]],
    device uchar *output [[buffer(2)]],
    constant RotaryLayout &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint pair = gid.x, head = gid.y, token = gid.z;
    uint base = token * p.token_stride + head * p.head_stride;
    uint out = (token * p.heads + head) * p.dim;
    if (pair >= p.pairs) {
        for (uint i = 2 * pair; i < min(p.dim, 2 * pair + 2); ++i) {
            float value = read_float(x, base + i * p.channel_stride, p.input_dtype);
            store_float(output, out + i, p.output_dtype, value);
        }
        return;
    }
    uint a = p.interleaved ? pair * 2 : pair;
    uint b = p.interleaved ? a + 1 : a + p.pairs;
    float angle = read_float(angles, token * p.angle_stride + pair * p.angle_pair_stride, p.angle_dtype);
    float cosine, sine = precise::sincos(angle, cosine);
    cosine *= p.amplitude;
    sine *= p.amplitude;
    float first = read_float(x, base + a * p.channel_stride, p.input_dtype);
    float second = read_float(x, base + b * p.channel_stride, p.input_dtype);
    store_float(output, out + a, p.output_dtype, first * cosine - second * sine);
    store_float(output, out + b, p.output_dtype, second * cosine + first * sine);
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_rotary_angles);

typedef struct {
    size_t heads, tokens, dim, rotary_dim, rank;
    const size_t *strides;
    size_t angle_stride, angle_pair_stride;
    uint32_t angle_dtype, input_dtype, output_dtype, interleaved;
    float amplitude;
} RedwoodRotaryParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const RedwoodRotaryParameters *p = parameters;
    size_t shape[] = {p->heads, p->tokens, p->dim};
    size_t angle_shape[] = {p->tokens, p->rotary_dim / 2};
    size_t angle_strides[] = {p->angle_stride, p->angle_pair_stride};
    size_t span, angles;
    if (p->rank != 3 || !p->rotary_dim || p->rotary_dim % 2 || p->rotary_dim > p->dim ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        !redwood_float(p->angle_dtype) || p->interleaved > 1 ||
        p->dim > UINT32_MAX - 1 || p->heads > UINT32_MAX || p->tokens > UINT32_MAX ||
        p->heads * p->tokens > UINT32_MAX / p->dim ||
        !redwood_span(3, shape, p->strides, &span) || span > UINT32_MAX ||
        !redwood_span(2, angle_shape, angle_strides, &angles) || angles > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = angles * redwood_itemsize(p->angle_dtype);
    outputs[0] = p->tokens * p->heads * p->dim * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (output || input) return false;
    const RedwoodRotaryParameters *p = parameters;
    return !p || (p->input_dtype == p->output_dtype && p->strides[2] == 1 &&
                  (p->heads <= 1 || p->strides[0] == p->dim) &&
                  (p->tokens <= 1 || p->strides[1] == p->heads * p->dim));
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rotary_angles(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const RedwoodRotaryParameters *p = parameters;
    RotaryLayout layout = {
        p->heads, p->dim, p->rotary_dim / 2,
        p->strides[0], p->strides[1], p->strides[2], p->angle_stride, p->angle_pair_stride,
        p->angle_dtype, p->input_dtype, p->output_dtype, p->interleaved, p->amplitude
    };
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    size_t width = outputs[0] == inputs[0] ? p->rotary_dim : p->dim;
    const RedwoodMetalGrid grid = {{(width + 1) / 2, p->heads, p->tokens}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rotary_angles, "rotate_pairs", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rotary_angles_rdl(void) {
    return "from redwood.rdl import DType, RotaryFromAngles, Tensor\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype\n"
           "def pattern(x: Tensor, angles: Tensor, *, dim: int, interleaved: bool = False,\n"
           "            amplitude: float = 1.0, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (RotaryFromAngles(x, angles, dim=dim, interleaved=interleaved, amplitude=amplitude, dtype=dtype),)\n"
           "def bind(c):\n"
           "    x, a = c.inputs['x'], c.inputs['angles']\n"
           "    dim = c.attrs['dim']\n"
           "    if len(x.shape) != 3 or len(a.shape) != 3 or a.shape[1].value != 1 or a.shape[2].value != dim // 2:\n"
           "        raise ValueError('RotaryFromAngles requires one angle per token and channel pair')\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    az = a.strides or _contiguous_strides(a.shape)\n"
           "    step = _broadcast_strides(a.shape[:1], x.shape[:1], az[:1])[0]\n"
           "    return dict(heads=x.shape[1], tokens=x.shape[0], dim=x.shape[2], rotary_dim=dim, rank=3,\n"
           "                strides=(xs[1], xs[0], xs[2]), angle_stride=step, angle_pair_stride=az[2],\n"
           "                angle_dtype=_native_dtype(a.dtype), input_dtype=_native_dtype(x.dtype),\n"
           "                output_dtype=_native_dtype(c.outputs[0].dtype), interleaved=int(c.attrs['interleaved']),\n"
           "                amplitude=float(c.attrs['amplitude']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rotary_angles_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(RedwoodRotaryParameters, heads), NULL},
        {"tokens", "size_t", offsetof(RedwoodRotaryParameters, tokens), NULL},
        {"dim", "size_t", offsetof(RedwoodRotaryParameters, dim), NULL},
        {"rotary_dim", "size_t", offsetof(RedwoodRotaryParameters, rotary_dim), NULL},
        {"rank", "size_t", offsetof(RedwoodRotaryParameters, rank), NULL},
        {"strides", "size_t", offsetof(RedwoodRotaryParameters, strides), "rank"},
        {"angle_stride", "size_t", offsetof(RedwoodRotaryParameters, angle_stride), NULL},
        {"angle_pair_stride", "size_t", offsetof(RedwoodRotaryParameters, angle_pair_stride), NULL},
        {"angle_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, angle_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, output_dtype), NULL},
        {"interleaved", "uint32_t", offsetof(RedwoodRotaryParameters, interleaved), NULL},
        {"amplitude", "float", offsetof(RedwoodRotaryParameters, amplitude), NULL}
    };
    static const size_t inputs[] = {2, 2};
    static const size_t outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodRotaryParameters), REDWOOD_ALIGNOF(RedwoodRotaryParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rotary_angles_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
