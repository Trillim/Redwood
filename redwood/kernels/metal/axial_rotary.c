typedef struct {
    unsigned int heads, dim, pairs;
    unsigned int head_stride, token_stride, channel_stride, position_stride;
    unsigned int axis_stride, position_dtype, input_dtype, output_dtype, interleaved;
    unsigned int end[32];
} RotaryLayout;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

static inline float read_float(device const uchar *x, uint index, uint dtype) {
    if (dtype == 11) return reinterpret_cast<device const float *>(x)[index];
    ushort bits = reinterpret_cast<device const ushort *>(x)[index];
    return dtype == 10 ? as_type<float>(uint(bits) << 16) : float(as_type<half>(bits));
}

static inline float read_position(device const uchar *x, uint index, uint dtype) {
    switch (dtype) {
        case 0: case 2: return float(x[index]);
        case 1: return float(as_type<char>(x[index]));
        case 3: return float(reinterpret_cast<device const short *>(x)[index]);
        case 4: return float(reinterpret_cast<device const ushort *>(x)[index]);
        case 5: return float(reinterpret_cast<device const int *>(x)[index]);
        case 6: return float(reinterpret_cast<device const uint *>(x)[index]);
        case 7: return float(reinterpret_cast<device const long *>(x)[index]);
        case 8: return float(reinterpret_cast<device const ulong *>(x)[index]);
        default: return read_float(x, index, dtype);
    }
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
    device const uchar *positions [[buffer(1)]],
    constant float *frequencies [[buffer(2)]],
    device uchar *output [[buffer(3)]],
    constant RotaryLayout &p [[buffer(4)]],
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
    uint axis = 0;
    while (pair >= p.end[axis]) ++axis;
    uint start = axis ? p.end[axis - 1] : 0;
    uint a = p.interleaved ? pair * 2 : start + pair;
    uint b = p.interleaved ? a + 1 : p.end[axis] + pair;
    uint position_index = token * p.position_stride + axis * p.axis_stride;
    float position = read_position(positions, position_index, p.position_dtype);
    float cosine, sine = precise::sincos(position * frequencies[pair], cosine);
    float first = read_float(x, base + a * p.channel_stride, p.input_dtype);
    float second = read_float(x, base + b * p.channel_stride, p.input_dtype);
    store_float(output, out + a, p.output_dtype, first * cosine - second * sine);
    store_float(output, out + b, p.output_dtype, second * cosine + first * sine);
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_axial_rotary);

typedef struct {
    size_t heads, tokens, dim, rotary_dim, rank;
    const size_t *strides;
    size_t position_stride, axis_stride, axis_count;
    const uint32_t *sections;
    size_t pairs;
    const float *frequencies;
    uint32_t position_dtype, input_dtype, output_dtype, interleaved;
} RedwoodRotaryParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const RedwoodRotaryParameters *p = parameters;
    size_t shape[] = {p->heads, p->tokens, p->dim};
    size_t span, positions;
    size_t position_shape[] = {p->tokens, p->axis_count};
    size_t position_strides[] = {p->position_stride, p->axis_stride};
    if (!p->axis_count || p->axis_count > 32 || p->pairs > 1024 ||
        p->rotary_dim != p->pairs * 2) return REDWOOD_ERROR;
    size_t total = 0;
    for (size_t i = 0; i < p->axis_count; ++i) {
        if (!p->sections[i] || p->sections[i] % 2) return REDWOOD_ERROR;
        total += p->sections[i];
    }
    if (total != p->rotary_dim) return REDWOOD_ERROR;
    if (p->rank != 3 || !p->rotary_dim || p->rotary_dim % 2 || p->rotary_dim > p->dim ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        !redwood_itemsize(p->position_dtype) || p->interleaved > 1 ||
        p->dim > UINT32_MAX - 1 || p->heads > UINT32_MAX || p->tokens > UINT32_MAX ||
        p->heads * p->tokens > UINT32_MAX / p->dim ||
        !redwood_span(3, shape, p->strides, &span) || span > UINT32_MAX ||
        !redwood_span(2, position_shape, position_strides, &positions) || positions > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = positions * redwood_itemsize(p->position_dtype);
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

REDWOOD_KERNEL RedwoodStatus redwood_metal_axial_rotary(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const RedwoodRotaryParameters *p = parameters;
    RotaryLayout layout = {
        p->heads, p->dim, p->rotary_dim / 2,
        p->strides[0], p->strides[1], p->strides[2], p->position_stride,
        p->axis_stride, p->position_dtype, p->input_dtype, p->output_dtype, p->interleaved, {0}
    };
    uint32_t end = 0;
    for (size_t i = 0; i < p->axis_count; ++i) {
        end += p->sections[i] / 2;
        layout.end[i] = end;
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {p->frequencies, p->pairs * sizeof(float)},
        {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    size_t width = outputs[0] == inputs[0] ? p->rotary_dim : p->dim;
    const RedwoodMetalGrid grid = {{(width + 1) / 2, p->heads, p->tokens}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_axial_rotary, "rotate_pairs", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_axial_rotary_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype\n"
           "import math\n"
           "import numpy as np\n"
           "\n"
           "def _frequency(dim, theta):\n"
           "    return np.exp(np.arange(dim // 2, dtype=np.float32) * np.float32(-2.0 * math.log(theta) / dim))\n"
           "def pattern(x: Tensor, positions: Tensor, *, sections: tuple[int, ...], theta: float = 10000.0,\n"
           "            interleaved: bool = True, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    if not 1 <= len(sections) <= 32 or any(d <= 0 or d % 2 for d in sections) or sum(sections) > 2048:\n"
           "        raise ValueError('AxialRotary requires positive even sections totaling at most 2048')\n"
           "    pieces, offset = [], 0\n"
           "    for axis, dim in enumerate(sections):\n"
           "        part = Slice(x, axis=2, start=offset, stop=offset + dim, rank=3)\n"
           "        position = Take(positions, Constant(axis), axis=1, rank=2, index_rank=0)\n"
           "        freq = Constant(_frequency(dim, theta), dtype='fp32')\n"
           "        pieces.append(Rotary(part, position, dim=dim, theta=theta, interleaved=interleaved, frequencies=freq))\n"
           "        offset += dim\n"
           "    pieces.append(Slice(x, axis=2, start=offset, rank=3))\n"
           "    return (Cast(Concat(tuple(pieces), axis=2, rank=3), dtype),)\n"
           "\n"
           "def bind(c):\n"
           "    x, pos = c.inputs['x'], c.inputs['positions']\n"
           "    sections, theta = c.attrs['sections'], c.attrs['theta']\n"
           "    if len(x.shape) != 3 or len(pos.shape) != 2 or not pos.shape[1].value or pos.shape[1].value < len(sections):\n"
           "        raise ValueError('requires [tokens, heads, channels] and [tokens, axes]')\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    ps = pos.strides or _contiguous_strides(pos.shape)\n"
           "    step = _broadcast_strides(pos.shape[:1], x.shape[:1], ps[:1])[0]\n"
           "    frequencies = tuple(float(f) for d in sections for f in _frequency(d, theta))\n"
           "    return dict(heads=x.shape[1], tokens=x.shape[0], dim=x.shape[2], rotary_dim=sum(sections), rank=3,\n"
           "                strides=(xs[1], xs[0], xs[2]), position_stride=step, axis_stride=ps[1],\n"
           "                axis_count=len(sections), sections=sections, pairs=len(frequencies), frequencies=frequencies,\n"
           "                position_dtype=_native_dtype(pos.dtype), input_dtype=_native_dtype(x.dtype),\n"
           "                output_dtype=_native_dtype(c.outputs[0].dtype), interleaved=int(c.attrs['interleaved']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_axial_rotary_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(RedwoodRotaryParameters, heads), NULL},
        {"tokens", "size_t", offsetof(RedwoodRotaryParameters, tokens), NULL},
        {"dim", "size_t", offsetof(RedwoodRotaryParameters, dim), NULL},
        {"rotary_dim", "size_t", offsetof(RedwoodRotaryParameters, rotary_dim), NULL},
        {"rank", "size_t", offsetof(RedwoodRotaryParameters, rank), NULL},
        {"strides", "size_t", offsetof(RedwoodRotaryParameters, strides), "rank"},
        {"position_stride", "size_t", offsetof(RedwoodRotaryParameters, position_stride), NULL},
        {"axis_stride", "size_t", offsetof(RedwoodRotaryParameters, axis_stride), NULL},
        {"axis_count", "size_t", offsetof(RedwoodRotaryParameters, axis_count), NULL},
        {"sections", "uint32_t", offsetof(RedwoodRotaryParameters, sections), "axis_count"},
        {"pairs", "size_t", offsetof(RedwoodRotaryParameters, pairs), NULL},
        {"frequencies", "float", offsetof(RedwoodRotaryParameters, frequencies), "pairs"},
        {"position_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, position_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, output_dtype), NULL},
        {"interleaved", "uint32_t", offsetof(RedwoodRotaryParameters, interleaved), NULL},
    };
    static const size_t inputs[] = {2, 1};
    static const size_t outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodRotaryParameters), REDWOOD_ALIGNOF(RedwoodRotaryParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_axial_rotary_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
