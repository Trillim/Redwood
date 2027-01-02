typedef struct {
    unsigned int tokens, channels, taps;
    unsigned int token_stride, channel_stride, weight_stride, tap_stride;
    unsigned int input_dtype, weight_dtype, state_dtype, output_dtype, silu_dtype;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { FP16 = 9, BF16, FP32 };

static inline float load(device const ushort *data, uint index, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[index];
    return dtype == FP16 ? float(as_type<half>(data[index])) : as_type<float>(uint(data[index]) << 16);
}

static inline ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    return (bits & 0x7fffffffu) > 0x7f800000u ? ushort((bits >> 16) | 64)
        : ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline float rounded(float value, uint dtype) {
    return dtype == FP16 ? float(half(value)) : as_type<float>(uint(bf16(value)) << 16);
}

static inline float silu(float value, uint dtype) {
    if (dtype == FP32) {
        float e = precise::exp(-abs(value));
        return value * precise::divide(value >= 0.0f ? 1.0f : e, e + 1.0f);
    }
    float x = rounded(value, dtype);
    float e = rounded(exp(-abs(x)), dtype);
    float denominator = rounded(e + 1.0f, dtype);
    return x * (x >= 0.0f ? 1.0f / denominator : rounded(e / denominator, dtype));
}

static inline void store(device ushort *data, uint index, float value, uint dtype) {
    if (dtype == FP32) {
        reinterpret_cast<device float *>(data)[index] = value;
    } else if (dtype == FP16) {
        data[index] = as_type<ushort>(half(value));
    } else {
        data[index] = bf16(value);
    }
}

kernel void step(
    device const ushort *x [[buffer(0)]], device const ushort *weight [[buffer(1)]],
    device const ushort *previous [[buffer(2)]], device ushort *result [[buffer(3)]],
    device ushort *next [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    uint history = p.taps - 1, base = c * history;
    float sum = 0;
    for (uint k = 0; k < history; ++k) {
        float a = load(previous, base + k, p.state_dtype);
        float b = load(weight, c * p.weight_stride + k * p.tap_stride, p.weight_dtype);
        sum += a * b;
        if (k) store(next, base + k - 1, a, p.state_dtype);
    }
    float current = load(x, c * p.channel_stride, p.input_dtype);
    float last = load(weight, c * p.weight_stride + history * p.tap_stride, p.weight_dtype);
    sum += current * last;
    store(result, c, p.silu_dtype ? silu(sum, p.silu_dtype) : sum, p.output_dtype);
    store(next, base + history - 1, current, p.state_dtype);
}

static inline float sample(
    device const ushort *x, device const ushort *previous, constant Parameters &p, uint c, uint t
) {
    uint history = p.taps - 1;
    if (t < history) return load(previous, c * history + t, p.state_dtype);
    return load(x, (t - history) * p.token_stride + c * p.channel_stride, p.input_dtype);
}

template<bool update>
kernel void convolve(
    device const ushort *x [[buffer(0)]], device const ushort *weight [[buffer(1)]],
    device const ushort *previous [[buffer(2)]], device ushort *result [[buffer(3)]],
    device ushort *next [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]
) {
    // Read adjacent channels and write adjacent positions without materializing the concatenation.
    threadgroup float tile[32][33];
    uint c = group.x * 32 + tid.x, start = group.y * 32 + tid.y * 8;
    if (c < p.channels) {
        float sums[8] = {};
        for (uint k = 0; k < p.taps; ++k) {
            float w = load(weight, c * p.weight_stride + k * p.tap_stride, p.weight_dtype);
            for (uint i = 0; i < 8; ++i) {
                if (start + i < p.tokens) sums[i] += sample(x, previous, p, c, start + i + k) * w;
            }
        }
        for (uint i = 0; i < 8; ++i) {
            if (!p.silu_dtype) {
                tile[tid.y * 8 + i][tid.x] = sums[i];
            } else if (start + i < p.tokens) {
                reinterpret_cast<device float *>(result)[(start + i) * p.channels + c] =
                    silu(sums[i], p.silu_dtype);
            }
        }
        if (update && !start) {
            for (uint i = 0; i < p.taps - 1; ++i) {
                float tail = sample(x, previous, p, c, p.tokens + i);
                store(next, c * (p.taps - 1) + i, tail, p.state_dtype);
            }
        }
    }
    if (p.silu_dtype) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = group.y * 32 + tid.x;
    if (t < p.tokens) {
        for (uint i = tid.y; i < 32; i += 4) {
            uint channel = group.x * 32 + i;
            if (channel < p.channels) {
                store(result, channel * p.tokens + t, tile[tid.x][i], p.output_dtype);
            }
        }
    }
}

template [[host_name("prefill")]] kernel decltype(convolve<true>) convolve<true>;
template [[host_name("prefill_in_place")]] kernel decltype(convolve<false>) convolve<false>;

// All prefill tiles must finish reading history before it can be shifted in place.
kernel void advance(
    device const ushort *x [[buffer(0)]], device ushort *state [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], uint c [[thread_position_in_grid]]
) {
    uint history = p.taps - 1;
    for (uint i = 0; i < history; ++i) {
        float tail = sample(x, state, p, c, p.tokens + i);
        store(state, c * history + i, tail, p.state_dtype);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_causal_conv);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->channels || p->taps < 2 || !p->tokens || p->tokens > UINT32_MAX - p->taps ||
        p->channels > UINT32_MAX / p->tokens || p->channels > UINT32_MAX / (p->taps - 1) ||
        !redwood_float(p->input_dtype) || !redwood_float(p->weight_dtype) ||
        !redwood_float(p->state_dtype) || !redwood_float(p->output_dtype) ||
        (p->state_dtype != REDWOOD_FP32 && p->state_dtype != p->input_dtype) ||
        (p->silu_dtype && (p->output_dtype != REDWOOD_FP32 || !redwood_float(p->silu_dtype)))) {
        return REDWOOD_ERROR;
    }
    size_t x_shape[] = {p->tokens, p->channels}, w_shape[] = {p->channels, p->taps};
    size_t xs[] = {p->token_stride, p->channel_stride}, ws[] = {p->weight_stride, p->tap_stride};
    size_t x, w;
    if (!redwood_span(2, x_shape, xs, &x) || !redwood_span(2, w_shape, ws, &w) ||
        x > UINT32_MAX || w > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = x * redwood_itemsize(p->input_dtype);
    inputs[1] = w * redwood_itemsize(p->weight_dtype);
    inputs[2] = outputs[1] = (size_t)p->channels * (p->taps - 1) * redwood_itemsize(p->state_dtype);
    outputs[0] = (size_t)p->tokens * p->channels * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 2;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_causal_conv(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    if (p->tokens == 1) {
        const RedwoodMetalGrid grid = {{p->channels, 1, 1}, {0, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_causal_conv, "step", bindings, grid);
    }
    const RedwoodMetalGrid grid = {
        {((p->channels + 31ULL) / 32) * 32, ((p->tokens + 31ULL) / 32) * 4, 1},
        {32, 4, 1}
    };
    if (inputs[2] != outputs[1]) {
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_causal_conv, "prefill", bindings, grid);
    }
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(
        context, redwood_metal_causal_conv, "prefill_in_place", bindings, grid
    );
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding tail[] = {{inputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid channels = {{p->channels, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_causal_conv, "advance", tail, channels);
}

REDWOOD_KERNEL const char *redwood_metal_causal_conv_rdl(void) {
    return "from redwood.rdl import Cast, CausalConvSilu, Concat, Conv, DType, Mul, Permute, Reshape, Sigmoid, Slice, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "def pattern(x: Tensor, weight: Tensor, previous: Tensor, *, kernel: tuple, groups: int,\n"
           "            dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    if len(kernel) != 1 or kernel[0] < 2:\n"
           "        raise ValueError('causal convolution requires history')\n"
           "    if dtype == 'fp32':\n"
           "        return CausalConvSilu(x, weight, previous, kernel=kernel, groups=groups)\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    if dtype:\n"
           "        gate = Cast(Permute(result, (1, 0)), dtype)\n"
           "        result = Mul(Cast(gate, 'fp32'), Sigmoid(gate))\n"
           "    tail = Slice(sequence, axis=1, start=-(kernel[0] - 1), rank=2)\n"
           "    return result, tail\n"
           "def activated(x: Tensor, weight: Tensor, previous: Tensor, *, kernel: tuple, groups: int, dtype: DType = 'fp32'):\n"
           "    return pattern(x, weight, previous, kernel=kernel, groups=groups, dtype=dtype)\n"
           "def fixed(x: Tensor, weight: Tensor, previous: Tensor, *, kernel: tuple, groups: int, dtype: DType = 'fp32'):\n"
           "    y, tail = pattern(x, weight, previous, kernel=kernel, groups=groups, dtype=dtype)\n"
           "    return y, Reshape(tail, (groups, kernel[0] - 1))\n"
           "pattern_variants = {fixed: ('x', 'weight', 'previous'), activated: ('x', 'weight', 'previous')}\n"
           "def bind(c):\n"
           "    x, w, previous = (c.inputs[k] for k in ('x', 'weight', 'previous'))\n"
           "    result, tail = c.outputs\n"
           "    groups, taps = c.attrs['groups'], c.attrs['kernel'][0]\n"
           "    if (len(x.shape) != 2 or x.shape[1].value != groups or\n"
           "        tuple(d.value for d in w.shape) != (groups, 1, taps) or\n"
           "        tuple(d.value for d in previous.shape) != (groups, taps - 1)):\n"
           "        raise ValueError('expected depthwise weights and a matching history matrix')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (previous, result, tail)):\n"
           "        raise ValueError('expected contiguous history and outputs')\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (x, w, previous, result)) or tail.dtype != previous.dtype:\n"
           "        raise ValueError('expected floating activations, weights and history')\n"
           "    activation = c.attrs.get('dtype')\n"
           "    if activation and previous.dtype == w.dtype != 'fp32' and activation != previous.dtype:\n"
           "        raise ValueError('expected a single rounding step before SiLU')\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    ws = w.strides or _contiguous_strides(w.shape)\n"
           "    return dict(tokens=x.shape[0], channels=groups, taps=taps, token_stride=xs[0],\n"
           "                channel_stride=xs[1], weight_stride=ws[0], tap_stride=ws[2],\n"
           "                input_dtype=_DTYPE_IDS[x.dtype], weight_dtype=_DTYPE_IDS[w.dtype],\n"
           "                state_dtype=_DTYPE_IDS[previous.dtype], output_dtype=_DTYPE_IDS[result.dtype],\n"
           "                silu_dtype=_DTYPE_IDS.get(activation, 0))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_causal_conv_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "uint32_t", offsetof(Parameters, tokens), NULL},
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"taps", "uint32_t", offsetof(Parameters, taps), NULL},
        {"token_stride", "uint32_t", offsetof(Parameters, token_stride), NULL},
        {"channel_stride", "uint32_t", offsetof(Parameters, channel_stride), NULL},
        {"weight_stride", "uint32_t", offsetof(Parameters, weight_stride), NULL},
        {"tap_stride", "uint32_t", offsetof(Parameters, tap_stride), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"state_dtype", "uint32_t", offsetof(Parameters, state_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"silu_dtype", "uint32_t", offsetof(Parameters, silu_dtype), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 2, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_causal_conv_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
