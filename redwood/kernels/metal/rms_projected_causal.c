typedef struct {
    unsigned int channels, width, taps;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void project(
    device const float *x [[buffer(0)]], device const float *matrix [[buffer(1)]],
    device const float *weight [[buffer(2)]], device const float *bias [[buffer(3)]],
    device const float *previous [[buffer(4)]], device float *out [[buffer(5)]],
    device float *gate [[buffer(6)]], device float *tail [[buffer(7)]],
    device const float *norm [[buffer(8)]], constant Parameters &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]],
    uint3 shape [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Stage one normalized row per threadgroup, keeping the RMS reduction order.
    threadgroup float totals[4];
    threadgroup float4 values[256];
    uint threads = shape.x;
    float squares = 0.0f;
    for (uint i = tid; i < p.width; i += threads) squares += x[i] * x[i];
    squares = simd_sum(squares);
    if (threads > 32) {
        if (!lane) totals[tid / 32] = squares;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        squares = simd_sum(lane < 4 ? totals[lane] : 0.0f);
    }
    float scale = sqrt(squares / float(p.width) + p.eps);
    for (uint i = tid; i < p.width / 4; i += threads) {
        float4 v = *reinterpret_cast<device const packed_float4 *>(x + i * 4);
        float4 w = *reinterpret_cast<device const packed_float4 *>(norm + i * 4);
        values[i] = (v / scale) * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d = (group.x * threads + tid) / 32;
    if (d >= 2 * p.channels) return;
    matrix += d * p.width;
    float sum = 0.0f;
    for (uint i = lane; i < p.width / 4; i += 32) {
        float4 w = *reinterpret_cast<device const packed_float4 *>(matrix + i * 4);
        sum += dot(values[i], w);
    }
    float current = simd_sum(sum);
    if (lane) return;
    if (d >= p.channels) {
        float e = exp(-abs(current));
        gate[d - p.channels] = current * precise::divide(current >= 0.0f ? 1.0f : e, 1.0f + e);
        return;
    }
    uint history = p.taps - 1;
    previous += d * history;
    tail += d * history;
    weight += d * p.taps;
    float acc = 0.0f;
    for (uint k = 0; k < history; ++k) {
        float v = previous[k];
        acc += v * weight[k];
        if (k) tail[k - 1] = v;
    }
    tail[history - 1] = current;
    float v = (acc + current * weight[history]) + bias[d];
    float e = exp(-abs(v));
    out[d] = v * (v >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_rms_projected_causal);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->channels || !p->width || p->taps < 2 || p->taps > 32 ||
        p->width > 1024 || p->width % 4 || !isfinite(p->eps) || p->eps < 0 ||
        p->channels > (UINT32_MAX - 128) / 64 ||
        p->channels > UINT32_MAX / 2 / p->width) return REDWOOD_ERROR;
    inputs[0] = inputs[5] = p->width * sizeof(float);
    inputs[1] = 2 * p->channels * inputs[0];
    inputs[2] = p->channels * p->taps * sizeof(float);
    inputs[3] = outputs[0] = outputs[1] = p->channels * sizeof(float);
    inputs[4] = outputs[2] = p->channels * (p->taps - 1) * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 2 && input == 4;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rms_projected_causal(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {inputs[4], 0}, {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0}, {inputs[5], 0}, {p, sizeof(*p)}
    };
    size_t threads = p->width <= 256 ? 32 : 128;
    size_t work = ((64 * p->channels + threads - 1) / threads) * threads;
    const RedwoodMetalGrid grid = {{work, 1, 1}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rms_projected_causal, "project", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rms_projected_causal_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'matrix', 'weight', 'bias', 'previous', 'norm')\n"
           "def pattern(x: Tensor, norm: Tensor, matrix: Tensor, weight: Tensor, bias: Tensor, previous: Tensor, *,\n"
           "                     groups: int, kernel: tuple, eps: float) -> tuple[Tensor, Tensor, Tensor]:\n"
           "    z = Linear(RMSNorm(x, weight=norm, eps=eps), matrix)\n"
           "    mixed = Slice(z, axis=1, stop=groups, rank=2)\n"
           "    gate = Silu(Slice(z, axis=1, start=groups, rank=2))\n"
           "    sequence = Concat((previous, Permute(mixed, (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    tail = Slice(sequence, axis=1, start=1-kernel[0], rank=2)\n"
           "    return Silu(Add(Permute(result, (1, 0)), bias)), gate, tail\n"
           "def bind(ctx):\n"
           "    x, matrix, weight, bias, history, norm = (ctx.inputs[name] for name in physical_inputs)\n"
           "    channels, kernel = ctx.attrs['groups'], ctx.attrs['kernel']\n"
           "    if channels <= 0 or len(kernel) != 1 or not 2 <= kernel[0] <= 32:\n"
           "        raise ValueError('requires a short depthwise filter')\n"
           "    width = x.shape[-1].value if len(x.shape) == 2 else None\n"
           "    if not width or width % 4 or width > 1024:\n"
           "        raise ValueError('requires 4-aligned projection width up to 1024')\n"
           "    taps = kernel[0]\n"
           "    tail = (channels, taps-1)\n"
           "    shapes = ((1, width), (width,), (2*channels, width), (channels, 1, taps), (channels,), tail)\n"
           "    for t, shape in zip((x, norm, matrix, weight, bias, history), shapes, strict=True):\n"
           "        if tuple(i.value for i in t.shape) != shape:\n"
           "            raise ValueError('incompatible projected causal convolution dimensions')\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 operands')\n"
           "    if any(t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape) for t in ctx.outputs):\n"
           "        raise ValueError(\"requires contiguous FP32 outputs\")\n"
           "    return dict(channels=channels, width=width, taps=taps, eps=ctx.attrs[\"eps\"])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rms_projected_causal_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"taps", "uint32_t", offsetof(Parameters, taps), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4}, outputs[] = {4, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields,
        6, 3, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rms_projected_causal_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
