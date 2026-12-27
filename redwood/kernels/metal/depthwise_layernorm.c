#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    unsigned int height, width, channels, taps;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)

static inline float4 channel_sum(float4 value, uint c, uint channels, threadgroup float4 *partials) {
    float4 subtotal = simd_sum(value);
    if (channels == 32) return subtotal;
    uint lane = c % 32;
    if (lane == 0) partials[c / 32] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < channels / 32 ? partials[lane] : float4(0));
}

// Each group computes four overlapping output pixels and reduces across the channels in place.
template <uint K>
kernel void depthwise(
    device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]], device const float *scale [[buffer(3)]],
    device const float *offset [[buffer(4)]], device float *y [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint c [[thread_index_in_threadgroup]]
) {
    uint left = group.y * 2, top = group.z * 2;
    float4 sum = 0;
    float row[K + 1] = {};
    for (uint j = 0; j <= K; ++j) {
        uint r = top + j - K / 2;
        float prev[K + 1];
        for (uint i = 0; i <= K; ++i) {
            uint col = left + i - K / 2;
            prev[i] = row[i];
            row[i] = r < p.height && col < p.width ? x[(r * p.width + col) * p.channels + c] : 0;
        }
        if (!j) continue;
        for (uint i = 0; i < K; ++i) {
            uint col = left + i - K / 2;
            float w = weight[(c * K + j - 1) * K + i];
            if (r - 1 < p.height) {
                if (col < p.width) sum.x = fma(prev[i], w, sum.x);
                if (col + 1 < p.width) sum.y = fma(prev[i + 1], w, sum.y);
            }
            if (r < p.height) {
                if (col < p.width) sum.z = fma(row[i], w, sum.z);
                if (col + 1 < p.width) sum.w = fma(row[i + 1], w, sum.w);
            }
        }
    }
    threadgroup float4 totals[32], squares[32];
    sum += bias[c];
    sum -= channel_sum(sum, c, p.channels, totals) / float(p.channels);
    float4 variance = channel_sum(sum * sum, c, p.channels, squares) / float(p.channels);
    float4 result = sum / sqrt(variance + p.eps) * scale[c] + offset[c];
    for (uint i = 0; i < 4; ++i) {
        uint r = top + i / 2, col = left + i % 2;
        if (r < p.height && col < p.width) y[(r * p.width + col) * p.channels + c] = result[i];
    }
}

template [[host_name("depthwise3")]] kernel decltype(depthwise<3>) depthwise<3>;
template [[host_name("depthwise5")]] kernel decltype(depthwise<5>) depthwise<5>;
template [[host_name("depthwise7")]] kernel decltype(depthwise<7>) depthwise<7>;

#else
REDWOOD_METAL_LIBRARY(redwood_metal_depthwise_layernorm);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->height || !p->width || !p->channels || p->channels % 32 || p->channels > 1024 ||
        p->height > UINT32_MAX / p->width / p->channels || !isfinite(p->eps) || p->eps < 0 ||
        (p->taps != 3 && p->taps != 5 && p->taps != 7)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = (size_t)p->height * p->width * p->channels * sizeof(float);
    inputs[1] = p->channels * p->taps * p->taps * sizeof(float);
    inputs[2] = inputs[3] = inputs[4] = p->channels * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_depthwise_layernorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {
        {p->channels, (p->width + 1) / 2, (p->height + 1) / 2}, {p->channels, 1, 1}
    };
    const char *name = p->taps == 3 ? "depthwise3" : p->taps == 5 ? "depthwise5" : "depthwise7";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_depthwise_layernorm, name, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_depthwise_layernorm_rdl(void) {
    return "from redwood.rdl import Conv, LayerNorm, Permute, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, offset: Tensor, *,\n"
           "            kernel: tuple[int, ...], padding: int, groups: int, eps: float) -> tuple[Tensor, ...]:\n"
           "    y = Conv(Permute(x, (2, 0, 1)), weight, bias=bias, kernel=kernel, padding=padding, groups=groups)\n"
           "    return (LayerNorm(Permute(y, (1, 2, 0)), weight=scale, bias=offset, eps=eps),)\n"
           "def bind(c):\n"
           "    x, w = c.inputs['x'], c.inputs['weight']\n"
           "    if len(x.shape) != 3 or c.outputs[0].shape != x.shape:\n"
           "        raise ValueError('requires HWC images of the same shape')\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32')\n"
           "    channels = x.shape[2].value\n"
           "    kernel = c.attrs['kernel']\n"
           "    if not channels or channels > 1024 or channels % 32 or c.attrs['groups'] != channels:\n"
           "        raise ValueError('requires depthwise groups of 32 aligned channels')\n"
           "    if kernel not in ((3, 3), (5, 5), (7, 7)) or c.attrs['padding'] != kernel[0] // 2:\n"
           "        raise ValueError('requires odd square filters with same padding')\n"
           "    if tuple(d.value for d in w.shape) != (channels, 1, *kernel):\n"
           "        raise ValueError('requires one filter per input channel')\n"
           "    if any(c.inputs[k].shape != x.shape[-1:] for k in ('bias', 'scale', 'offset')):\n"
           "        raise ValueError('requires one coefficient per channel')\n"
           "    return dict(height=x.shape[0], width=x.shape[1], channels=channels, kernel=kernel[0], eps=c.attrs['eps'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_depthwise_layernorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"height", "uint32_t", offsetof(Parameters, height), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"kernel", "uint32_t", offsetof(Parameters, taps), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 5, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_depthwise_layernorm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
