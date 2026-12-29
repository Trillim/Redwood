typedef struct {
    unsigned int channels, rank, width;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void update(
    device const float *x [[buffer(0)]], device const float *gates [[buffer(1)]],
    device const float *proj [[buffer(2)]], device const float *weight [[buffer(3)]],
    device const float *bias [[buffer(4)]], device const float *a [[buffer(5)]],
    device const float *skip [[buffer(6)]], device const float *state [[buffer(7)]],
    device float *output [[buffer(8)]], device float *next_state [[buffer(9)]],
    constant Parameters &p [[buffer(10)]], uint2 pos [[thread_position_in_grid]]
) {
    // Each SIMD group projects the timestep and updates one channel of recurrent state.
    uint lane = pos.x, channel = pos.y;
    weight += channel * p.rank;
    float sum = 0.0f;
    for (uint i = lane * 4; i + 3 < p.rank; i += 128) {
        float4 w = *reinterpret_cast<device const packed_float4 *>(weight + i);
        float4 v = *reinterpret_cast<device const packed_float4 *>(proj + i);
        sum += dot(v, w);
    }
    uint tail = (p.rank & ~3u) + lane;
    if (tail < p.rank) sum += proj[tail] * weight[tail];
    float raw = simd_sum(sum) + bias[channel];
    float dt = max(raw, 0.0f) + log(1.0f + exp(-abs(raw)));
    float input = x[channel], term = 0.0f;
    if (lane < p.width) {
        uint i = channel * p.width + lane;
        float s = state[i] * precise::exp(dt * a[i]) + (dt * input) * proj[p.rank + lane];
        next_state[i] = s;
        term = s * proj[p.rank + p.width + lane];
    }
    float y = simd_sum(term);
    if (!lane) output[channel] = (y + input * skip[channel]) * gates[channel];
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_selective_update);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->channels || !p->rank || !p->width || p->width > 32 || p->rank > UINT32_MAX - 128 ||
        p->channels > UINT32_MAX / p->rank ||
        p->channels > UINT32_MAX / p->width) return REDWOOD_ERROR;
    inputs[0] = inputs[4] = inputs[6] = outputs[0] = p->channels * sizeof(float);
    inputs[1] = inputs[0];
    inputs[2] = (p->rank + 2 * p->width) * sizeof(float);
    inputs[3] = p->rank * inputs[0];
    inputs[5] = inputs[7] = outputs[1] = p->width * inputs[0];
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 7;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_selective_update(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {inputs[4], 0}, {inputs[5], 0}, {inputs[6], 0}, {inputs[7], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{32, p->channels, 1}, {32, 4, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_selective_update, "update", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_selective_update_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'gate', 'proj', 'weight', 'bias', 'a', 'skip', 'state')\n"
           "def pattern(x: Tensor, gate: Tensor, proj: Tensor, weight: Tensor, bias: Tensor,\n"
           "                     a: Tensor, skip: Tensor, state: Tensor, *,\n"
           "                     channels: int, rank: int, width: int) -> tuple[Tensor, Tensor]:\n"
           "    low = Slice(proj, axis=1, stop=rank, rank=2)\n"
           "    b = Slice(proj, axis=1, start=rank, stop=rank + width, rank=2)\n"
           "    c = Slice(proj, axis=1, start=rank + width, rank=2)\n"
           "    dt = Softplus(Linear(low, weight, bias=bias))\n"
           "    dt = Reshape(dt, (-1, 1))\n"
           "    update = Mul(Mul(dt, Reshape(x, (-1, 1))), b)\n"
           "    state = Add(Mul(state, Exp(Mul(dt, a))), update)\n"
           "    value = Add(Sum(Mul(state, c), axes=(-1,)), Mul(Reshape(x, (-1,)), skip))\n"
           "    return Mul(gate, Reshape(value, (1, -1))), state\n"
           "def bind(ctx):\n"
           "    x, gate, proj, w, bias, a, skip, state = (ctx.inputs[name] for name in physical_inputs)\n"
           "    value, next_state = ctx.outputs\n"
           "    d, r, n = (ctx.attrs[k] for k in ('channels', 'rank', 'width'))\n"
           "    if d <= 0 or r <= 0 or not 1 <= n <= 32:\n"
           "        raise ValueError('requires positive dimensions and up to 32 states')\n"
           "    shapes = ((1, d), (1, d), (1, r+2*n), (d, r), (d,), (d, n), (d,), (d, n), (1, d), (d, n))\n"
           "    for t, shape in zip((x, gate, proj, w, bias, a, skip, state, value, next_state), shapes, strict=True):\n"
           "        if tuple(i.value for i in t.shape) != shape:\n"
           "            raise ValueError('incompatible packed selective update dimensions')\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 operands')\n"
           "    return dict(channels=d, rank=r, width=n)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_selective_update_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"rank", "uint32_t", offsetof(Parameters, rank), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        8, 2, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_selective_update_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
