typedef struct {
    unsigned int heads, dim, pairs;
    unsigned int head_stride, token_stride, channel_stride, position_stride, axis_stride;
    unsigned int position_dtype, input_dtype, output_dtype, weight_dtype, interleaved;
    float amplitude, eps, weight_offset;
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

static inline float normalized(
    device const uchar *x, device const uchar *weight, uint base, uint i,
    float denominator, thread const RotaryLayout &p
) {
    float value = read_float(x, base + i * p.channel_stride, p.input_dtype);
    value = value / denominator * (read_float(weight, i, p.weight_dtype) + p.weight_offset);
    if (p.output_dtype == 11) return value;
    if (p.output_dtype == 9) return float(half(value));
    uint bits = as_type<uint>(value);
    uint rounded = (bits & 0x7fffffffu) > 0x7f800000u
        ? bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(rounded & 0xffff0000u);
}

template<bool bf16, bool fp16 = false>
kernel void normalize_and_rotate(
    device const uchar *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const uchar *positions [[buffer(2)]],
    device const float *frequencies [[buffer(3)]],
    device uchar *output [[buffer(4)]],
    constant RotaryLayout &layout [[buffer(5)]],
    constant uint *axes [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    RotaryLayout p = layout;
    if (bf16) p.input_dtype = p.weight_dtype = p.output_dtype = 10;
    if (fp16) {
        p.input_dtype = p.output_dtype = 9;
        p.weight_dtype = 11;
    }
    uint lane = gid.x, head = gid.y, token = gid.z;
    uint base = token * p.token_stride + head * p.head_stride;
    uint out = (token * p.heads + head) * p.dim;
    float sum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32) {
        float value = read_float(x, base + i * p.channel_stride, p.input_dtype);
        sum += value * value;
    }
    float denominator = sqrt(simd_sum(sum) / float(p.dim) + p.eps);
    for (uint pair = lane; pair < p.pairs; pair += 32) {
        uint a = p.interleaved ? pair * 2 : pair;
        uint b = p.interleaved ? a + 1 : a + p.pairs;
        uint index = token * p.position_stride;
        if (p.axis_stride) index += axes[pair] * p.axis_stride;
        float position = read_position(positions, index, p.position_dtype);
        float cosine, sine = precise::sincos(position * frequencies[pair], cosine);
        cosine *= p.amplitude;
        sine *= p.amplitude;
        float first = normalized(x, weight, base, a, denominator, p);
        float second = normalized(x, weight, base, b, denominator, p);
        store_float(output, out + a, p.output_dtype, first * cosine - second * sine);
        store_float(output, out + b, p.output_dtype, second * cosine + first * sine);
    }
    for (uint i = 2 * p.pairs + lane; i < p.dim; i += 32) {
        float value = normalized(x, weight, base, i, denominator, p);
        store_float(output, out + i, p.output_dtype, value);
    }
}

template [[host_name("normalize_and_rotate")]] kernel decltype(normalize_and_rotate<false>) normalize_and_rotate<false>;
template [[host_name("rotate_fp16")]] kernel decltype(normalize_and_rotate<false, true>) normalize_and_rotate<false, true>;
template [[host_name("rotate_bf16")]] kernel decltype(normalize_and_rotate<true>) normalize_and_rotate<true>;

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_rmsnorm_rotary);

typedef struct {
    size_t heads, tokens, dim, rotary_dim, rank;
    const size_t *strides;
    size_t position_stride, axis_stride, axis_count;
    const uint32_t *axes;
    uint32_t position_dtype, input_dtype, output_dtype, weight_dtype, interleaved;
    float amplitude, eps, weight_offset;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    size_t shape[] = {p->heads, p->tokens, p->dim};
    size_t span, positions;
    size_t position_shape[] = {p->tokens, 1};
    size_t position_strides[] = {p->position_stride, p->axis_stride};
    if (p->axis_count > 1024 || (p->axis_count && (!p->axes || p->axis_count != p->rotary_dim / 2)) ||
        (p->axis_stride && !p->axis_count)) return REDWOOD_ERROR;
    for (size_t i = 0; i < p->axis_count; ++i) {
        if (p->axes[i] >= position_shape[1]) position_shape[1] = (size_t)p->axes[i] + 1;
    }
    if (p->rank != 3 || !p->rotary_dim || p->rotary_dim % 2 || p->rotary_dim > p->dim ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        !redwood_float(p->weight_dtype) || !isfinite(p->eps) || p->eps < 0.0f ||
        !isfinite(p->amplitude) || !isfinite(p->weight_offset) ||
        !redwood_itemsize(p->position_dtype) || p->interleaved > 1 ||
        p->dim > UINT32_MAX - 32 || p->heads > UINT32_MAX || p->tokens > UINT32_MAX ||
        p->heads * p->tokens > UINT32_MAX / p->dim ||
        !redwood_span(3, shape, p->strides, &span) || span > UINT32_MAX ||
        !redwood_span(2, position_shape, position_strides, &positions) || positions > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = p->dim * redwood_itemsize(p->weight_dtype);
    inputs[2] = positions * redwood_itemsize(p->position_dtype);
    inputs[3] = p->rotary_dim / 2 * sizeof(float);
    outputs[0] = p->tokens * p->heads * p->dim * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || (p->rank == 3 && p->strides && p->input_dtype == p->output_dtype &&
           p->strides[2] == 1 && (p->heads <= 1 || p->strides[0] == p->dim) &&
           (p->tokens <= 1 || p->strides[1] == p->heads * p->dim)));
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rmsnorm_rotary(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    RotaryLayout layout = {
        p->heads, p->dim, p->rotary_dim / 2,
        p->strides[0], p->strides[1], p->strides[2], p->position_stride, p->axis_stride,
        p->position_dtype, p->input_dtype, p->output_dtype, p->weight_dtype, p->interleaved,
        p->amplitude, p->eps, p->weight_offset
    };
    const uint32_t zero = 0;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {&layout, sizeof(layout)},
        {p->axis_count ? p->axes : &zero, p->axis_count ? p->axis_count * sizeof(uint32_t) : sizeof(zero)}
    };
    // Each SIMD group reduces one head and rotates disjoint pairs of its channels.
    const RedwoodMetalGrid grid = {{32, p->heads, p->tokens}, {32, 4, 1}};
    const char *entry = p->input_dtype == REDWOOD_BF16 && p->weight_dtype == REDWOOD_BF16 &&
        p->output_dtype == REDWOOD_BF16 ? "rotate_bf16" : "normalize_and_rotate";
    if (p->input_dtype == REDWOOD_FP16 && p->weight_dtype == REDWOOD_FP32 &&
        p->output_dtype == REDWOOD_FP16) entry = "rotate_fp16";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm_rotary, entry, bindings, grid);
}

// Require eps so matching captures the inner normalization attributes. Rotary supplies dim.
REDWOOD_KERNEL const char *redwood_metal_rmsnorm_rotary_rdl(void) {
    return "import math\n"
           "import numpy as np\n"
           "from redwood.rdl import Constant, Dim, DType, Gather, Mul, Permute, Reshape, RMSNorm, Rotary, RotaryFromAngles, Tensor\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype\n"
           "physical_inputs = ('x', 'weight', 'positions', 'frequency')\n"
           "def _axes(sections, interleaved):\n"
           "    if not interleaved:\n"
           "        return np.repeat(np.arange(len(sections), dtype=np.int64), sections)\n"
           "    axes = np.zeros(sum(sections), dtype=np.int64)\n"
           "    for axis, section in enumerate(sections[1:], 1):\n"
           "        axes[axis : section * len(sections) : len(sections)] = axis\n"
           "    return axes\n"
           "def _amplitude(amplitude, factor, attention_factor):\n"
           "    if factor is None:\n"
           "        return amplitude\n"
           "    return 0.1 * math.log(factor) + 1 if attention_factor is None else attention_factor\n"
           "def bind(c):\n"
           "    x, w, pos, f = (c.inputs[k] for k in physical_inputs)\n"
           "    dim, sections = c.attrs['dim'], c.attrs['sections']\n"
           "    if len(x.shape) != 3 or len(pos.shape) != (2 if sections else 1):\n"
           "        raise ValueError('Rotary requires [tokens, heads, channels] and per-token positions')\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (x, w, c.outputs[0])):\n"
           "        raise ValueError('expected floating tensors')\n"
           "    if w.shape != x.shape[-1:]:\n"
           "        raise ValueError('RMSNorm requires a matching channel vector')\n"
           "    if f.dtype != 'fp32' or len(f.shape) != 1 or f.shape[0].value != dim // 2:\n"
           "        raise ValueError('Rotary needs one FP32 frequency per pair')\n"
           "    for v in (w, f, c.outputs[0]):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('weights, frequencies and output must be contiguous')\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    ps = pos.strides or _contiguous_strides(pos.shape)\n"
           "    step = _broadcast_strides(pos.shape[:1], x.shape[:1], ps[:1])[0]\n"
           "    axes = ()\n"
           "    if sections:\n"
           "        if not pos.shape[1].value or pos.shape[1].value < len(sections) or sum(sections) != dim // 2 or dim > 2048:\n"
           "            raise ValueError('invalid multidimensional rotary partition')\n"
           "        axes = tuple(map(int, _axes(sections, c.attrs['interleaved_frequencies'])))\n"
           "    amp = _amplitude(c.attrs['amplitude'], c.attrs['factor'], c.attrs['attention_factor'])\n"
           "    return dict(heads=x.shape[1], tokens=x.shape[0], dim=x.shape[2], rotary_dim=dim, rank=3,\n"
           "                strides=(xs[1], xs[0], xs[2]), position_stride=step, axis_stride=ps[1] if sections else 0,\n"
           "                axis_count=len(axes), axes=axes, position_dtype=_native_dtype(pos.dtype),\n"
           "                input_dtype=_native_dtype(x.dtype), output_dtype=_native_dtype(c.outputs[0].dtype),\n"
           "                interleaved=int(c.attrs['interleaved']), amplitude=float(amp), weight_dtype=_native_dtype(w.dtype),\n"
           "                eps=float(c.attrs['eps']), weight_offset=float(c.attrs['weight_offset']))\n"
           "def pattern(x: Tensor, weight: Tensor, positions: Tensor, frequency: Tensor, *, eps: float, dim: int = 0,\n"
           "            theta: float = 10000.0, interleaved: bool = False, amplitude: float = 1.0,\n"
           "            factor: float | None = None, attention_factor: float | None = None,\n"
           "            sections: tuple[int, ...] = (), interleaved_frequencies: bool = True,\n"
           "            dtype: DType = 'fp32', weight_offset: float = 0.0) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "    amplitude = _amplitude(amplitude, factor, attention_factor)\n"
           "    if sections:\n"
           "        axes = _axes(sections, interleaved_frequencies)\n"
           "        index = Constant(axes.reshape(-1, 1), dtype='int64')\n"
           "        selected = Permute(Gather(Permute(positions, (1, 0)), indices=index), (1, 0))\n"
           "        angles = Reshape(Mul(selected, frequency), (Dim(positions, 0), 1, dim // 2))\n"
           "        return (RotaryFromAngles(y, angles, dim=dim, interleaved=interleaved, amplitude=amplitude, dtype=dtype),)\n"
           "    return (Rotary(y, positions, dim=dim, theta=theta, frequencies=frequency,\n"
           "                   interleaved=interleaved, amplitude=amplitude, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rmsnorm_rotary_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"dim", "size_t", offsetof(Parameters, dim), NULL},
        {"rotary_dim", "size_t", offsetof(Parameters, rotary_dim), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"strides", "size_t", offsetof(Parameters, strides), "rank"},
        {"position_stride", "size_t", offsetof(Parameters, position_stride), NULL},
        {"axis_stride", "size_t", offsetof(Parameters, axis_stride), NULL},
        {"axis_count", "size_t", offsetof(Parameters, axis_count), NULL},
        {"axes", "uint32_t", offsetof(Parameters, axes), "axis_count"},
        {"position_dtype", "uint32_t", offsetof(Parameters, position_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"interleaved", "uint32_t", offsetof(Parameters, interleaved), NULL},
        {"amplitude", "float", offsetof(Parameters, amplitude), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {4, 4, 8, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rmsnorm_rotary_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
