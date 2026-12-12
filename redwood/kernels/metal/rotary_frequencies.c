typedef struct {
    unsigned int heads, dim, pairs;
    unsigned int head_stride, token_stride, channel_stride, position_stride;
    unsigned int axis_stride, position_dtype, input_dtype, output_dtype, interleaved;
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
    device const float *frequencies [[buffer(2)]],
    device uchar *output [[buffer(3)]],
    constant RotaryLayout &p [[buffer(4)]],
    constant uint *axes [[buffer(5)]],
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
    uint position_index = token * p.position_stride;
    if (p.axis_stride) position_index += axes[pair] * p.axis_stride;
    float position = read_position(positions, position_index, p.position_dtype);
    float cosine, sine = precise::sincos(position * frequencies[pair], cosine);
    cosine *= p.amplitude;
    sine *= p.amplitude;
    float first = read_float(x, base + a * p.channel_stride, p.input_dtype);
    float second = read_float(x, base + b * p.channel_stride, p.input_dtype);
    store_float(output, out + a, p.output_dtype, first * cosine - second * sine);
    store_float(output, out + b, p.output_dtype, second * cosine + first * sine);
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_rotary_frequencies);

typedef struct {
    size_t heads, tokens, dim, rotary_dim, rank;
    const size_t *strides;
    size_t position_stride, axis_stride, axis_count;
    const uint32_t *axes;
    uint32_t position_dtype, input_dtype, output_dtype, interleaved;
    float amplitude;
} RedwoodRotaryParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const RedwoodRotaryParameters *p = parameters;
    size_t shape[] = {p->heads, p->tokens, p->dim};
    size_t span, positions;
    size_t position_shape[] = {p->tokens, 1};
    size_t position_strides[] = {p->position_stride, p->axis_stride};
    if (p->axis_count > 1024 || (p->axis_count && p->axis_count != p->rotary_dim / 2) ||
        (p->axis_stride && !p->axis_count)) return REDWOOD_ERROR;
    for (size_t i = 0; i < p->axis_count; ++i) {
        if (p->axes[i] >= position_shape[1]) position_shape[1] = (size_t)p->axes[i] + 1;
    }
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
    inputs[2] = p->rotary_dim / 2 * sizeof(float);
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

REDWOOD_KERNEL RedwoodStatus redwood_metal_rotary_frequencies(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const RedwoodRotaryParameters *p = parameters;
    RotaryLayout layout = {
        p->heads, p->dim, p->rotary_dim / 2,
        p->strides[0], p->strides[1], p->strides[2], p->position_stride,
        p->axis_stride, p->position_dtype, p->input_dtype, p->output_dtype, p->interleaved, p->amplitude
    };
    const uint32_t zero = 0;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0},
        {outputs[0], 0}, {&layout, sizeof(layout)},
        {p->axis_count ? p->axes : &zero, p->axis_count ? p->axis_count * sizeof(uint32_t) : sizeof(zero)}
    };
    size_t width = outputs[0] == inputs[0] ? p->rotary_dim : p->dim;
    const RedwoodMetalGrid grid = {{(width + 1) / 2, p->heads, p->tokens}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rotary_frequencies, "rotate_pairs", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rotary_frequencies_rdl(void) {
    return "from redwood.rdl import *\n"
           "import numpy as np\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype\n"
           "physical_inputs = (\"x\", \"positions\", \"frequencies\")\n"
           "def _axes(sections, interleaved):\n"
           "    if not interleaved:\n"
           "        return np.repeat(np.arange(len(sections), dtype=np.int64), sections)\n"
           "    axes = np.zeros(sum(sections), dtype=np.int64)\n"
           "    for axis, section in enumerate(sections[1:], 1):\n"
           "        axes[axis : section * len(sections) : len(sections)] = axis\n"
           "    return axes\n"
           "def pattern(x: Tensor, positions: Tensor, frequencies: Tensor, *, dim: int,\n"
           "            theta: float = 10000.0, interleaved: bool = False, amplitude: float = 1.0,\n"
           "            sections: tuple[int, ...] = (), interleaved_frequencies: bool = True,\n"
           "            dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    if sections:\n"
           "        axes = _axes(sections, interleaved_frequencies)\n"
           "        index = Constant(axes.reshape(-1, 1), dtype='int64')\n"
           "        selected = Permute(Gather(Permute(positions, (1, 0)), indices=index), (1, 0))\n"
           "        angles = Reshape(Mul(selected, frequencies), (Dim(positions, 0), 1, dim // 2))\n"
           "        return (RotaryFromAngles(x, angles, dim=dim, interleaved=interleaved, amplitude=amplitude, dtype=dtype),)\n"
           "    return (Rotary(x, positions, dim=dim, theta=theta, frequencies=frequencies,\n"
           "                   interleaved=interleaved, amplitude=amplitude, dtype=dtype),)\n"
           "\n"
           "def bind(c):\n"
           "    x, pos, freq = (c.inputs[k] for k in physical_inputs)\n"
           "    dim, sections = c.attrs['dim'], c.attrs['sections']\n"
           "    if len(x.shape) != 3 or len(pos.shape) != (2 if sections else 1):\n"
           "        raise ValueError('Rotary expects [tokens, heads, channels] and per-token positions')\n"
           "    if freq.dtype != 'fp32' or len(freq.shape) != 1 or freq.shape[0].value != dim // 2:\n"
           "        raise ValueError('Rotary requires one FP32 frequency per pair')\n"
           "    if freq.strides and freq.strides[0].value != 1:\n"
           "        raise ValueError('Rotary requires contiguous frequencies')\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    ps = pos.strides or _contiguous_strides(pos.shape)\n"
           "    step = _broadcast_strides(pos.shape[:1], x.shape[:1], ps[:1])[0]\n"
           "    axes = ()\n"
           "    if sections:\n"
           "        if not pos.shape[1].value or pos.shape[1].value < len(sections) or sum(sections) != dim // 2:\n"
           "            raise ValueError('invalid multidimensional rotary partition')\n"
           "        axes = tuple(map(int, _axes(sections, c.attrs['interleaved_frequencies'])))\n"
           "    return dict(heads=x.shape[1], tokens=x.shape[0], dim=x.shape[2], rotary_dim=dim, rank=3,\n"
           "                strides=(xs[1], xs[0], xs[2]), position_stride=step, axis_stride=ps[1] if sections else 0,\n"
           "                axis_count=len(axes), axes=axes, position_dtype=_native_dtype(pos.dtype),\n"
           "                input_dtype=_native_dtype(x.dtype), output_dtype=_native_dtype(c.outputs[0].dtype),\n"
           "                interleaved=int(c.attrs['interleaved']), amplitude=float(c.attrs['amplitude']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rotary_frequencies_parameters(void) {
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
        {"axes", "uint32_t", offsetof(RedwoodRotaryParameters, axes), "axis_count"},
        {"position_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, position_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, output_dtype), NULL},
        {"interleaved", "uint32_t", offsetof(RedwoodRotaryParameters, interleaved), NULL},
        {"amplitude", "float", offsetof(RedwoodRotaryParameters, amplitude), NULL}
    };
    static const size_t inputs[] = {2, 1, 4};
    static const size_t outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodRotaryParameters), REDWOOD_ALIGNOF(RedwoodRotaryParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 3, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rotary_frequencies_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
