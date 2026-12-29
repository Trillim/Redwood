typedef struct {
    unsigned int tokens, channels, taps, dtype, weight_dtype;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { FP16 = 9, BF16, FP32 };

static inline float load(device const ushort *data, uint i, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[i];
    return dtype == FP16 ? float(as_type<half>(data[i])) : as_type<float>(uint(data[i]) << 16);
}

static inline ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    return (bits & 0x7fffffffu) > 0x7f800000u ? ushort((bits >> 16) | 64)
        : ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline float rounded(float value, uint dtype) {
    if (dtype == FP32) return value;
    return dtype == FP16 ? float(half(value)) : as_type<float>(uint(bf16(value)) << 16);
}

static inline void store(device ushort *out, uint i, float value, uint dtype) {
    if (dtype == FP32) reinterpret_cast<device float *>(out)[i] = value;
    else out[i] = dtype == FP16 ? as_type<ushort>(half(value)) : bf16(value);
}

kernel void gated(
    device const ushort *mixed [[buffer(0)]], device const ushort *weight [[buffer(1)]],
    device const ushort *previous [[buffer(2)]], device ushort *result [[buffer(3)]],
    device ushort *next [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint c = pos.x, t = pos.y, history = p.taps - 1;
    uint base = t * 3 * p.channels + c;
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
        uint index = t + k;
        float x;
        if (index < history) {
            x = load(previous, c * history + index, p.dtype);
        } else {
            uint i = (index - history) * 3 * p.channels + c;
            x = rounded(load(mixed, i, p.dtype) * load(mixed, i + 2 * p.channels, p.dtype), p.dtype);
        }
        sum += x * load(weight, c * p.taps + k, p.weight_dtype);
        // The last output window also contains the complete next history.
        if (t + 1 == p.tokens && k) store(next, c * history + k - 1, x, p.dtype);
    }
    float gate = load(mixed, base + p.channels, p.dtype);
    store(result, t * p.channels + c, gate * rounded(sum, p.dtype), p.dtype);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gated_causal_conv);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->tokens || !p->channels || p->taps < 2 || p->taps > 32 ||
        p->channels > UINT32_MAX / 3 / p->tokens || p->channels > UINT32_MAX / p->taps ||
        !redwood_float(p->dtype) || !redwood_float(p->weight_dtype)) {
        return REDWOOD_ERROR;
    }
    outputs[0] = (size_t)p->tokens * p->channels * redwood_itemsize(p->dtype);
    inputs[0] = 3 * outputs[0];
    inputs[1] = (size_t)p->channels * p->taps * redwood_itemsize(p->weight_dtype);
    inputs[2] = outputs[1] = (size_t)p->channels * (p->taps - 1) * redwood_itemsize(p->dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_causal_conv(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->channels, p->tokens, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_causal_conv, "gated", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gated_causal_conv_rdl(void) {
    return "from redwood.rdl import Cast, Concat, Conv, DType, Mul, Permute, Slice, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "def pattern(mixed: Tensor, weight: Tensor, previous: Tensor, *, groups: int,\n"
           "            kernel: tuple = (3,), dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    if len(kernel) != 1 or not 2 <= kernel[0] <= 32:\n"
           "        raise ValueError('expected a short causal filter')\n"
           "    b = Slice(mixed, axis=1, stop=groups, rank=2)\n"
           "    c = Slice(mixed, axis=1, start=groups, stop=2*groups, rank=2)\n"
           "    x = Slice(mixed, axis=1, start=2*groups, rank=2)\n"
           "    sequence = Concat((previous, Permute(Mul(b, x), (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    tail = Slice(sequence, axis=1, start=1-kernel[0], rank=2)\n"
           "    return Mul(c, Cast(Permute(result, (1, 0)), dtype)), tail\n"
           "def bind(c):\n"
           "    x, w, history = (c.inputs[k] for k in ('mixed', 'weight', 'previous'))\n"
           "    channels, taps = c.attrs['groups'], c.attrs.get('kernel', (3,))[0]\n"
           "    if (len(x.shape) != 2 or x.shape[1].value != 3*channels or\n"
           "        tuple(d.value for d in w.shape) != (channels, 1, taps) or\n"
           "        tuple(d.value for d in history.shape) != (channels, taps-1)):\n"
           "        raise ValueError('expected depthwise weights with matching gates and history')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, w, history, *c.outputs)):\n"
           "        raise ValueError('requires contiguous tensors')\n"
           "    if (x.dtype not in ('fp16', 'bf16', 'fp32') or w.dtype not in (x.dtype, 'fp32') or\n"
           "        x.dtype != c.attrs.get('dtype', 'bf16') or any(t.dtype != x.dtype for t in (history, *c.outputs))):\n"
           "        raise ValueError('requires matching gate and state precision')\n"
           "    return dict(tokens=x.shape[0], channels=channels, taps=taps, dtype=_DTYPE_IDS[x.dtype],\n"
           "                weight_dtype=_DTYPE_IDS[w.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_causal_conv_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "uint32_t", offsetof(Parameters, tokens), NULL},
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"taps", "uint32_t", offsetof(Parameters, taps), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 2, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_causal_conv_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
