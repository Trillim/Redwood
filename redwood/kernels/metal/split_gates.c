typedef struct {
    unsigned int rows, width, split;
    float scale, gain;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void activate(
    device const float *x [[buffer(0)]], device float *left [[buffer(1)]],
    device float *right [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    uint row = index / p.width;
    uint col = index % p.width;
    float z = x[index] * p.scale;
    float e = exp(-abs(z));
    float sigmoid = z >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
    if (col < p.split) {
        left[row * p.split + col] = z * sigmoid;
    } else {
        right[row * (p.width - p.split) + col - p.split] = p.gain * sigmoid;
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_split_gates);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->split || p->split >= p->width || !isfinite(p->scale) || !isfinite(p->gain) ||
        p->rows > UINT32_MAX / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    outputs[0] = p->rows * p->split * sizeof(float);
    outputs[1] = inputs[0] - outputs[0];
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_split_gates(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    RedwoodMetalGrid grid = {{p->rows * p->width, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_split_gates, "activate", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_split_gates_rdl(void) {
    return "from redwood.rdl import Tensor, Mul, Silu, Sigmoid, Slice\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, *, split: int, scale: float, gain: float):\n"
           "    left = Slice(x, axis=1, stop=split, rank=2)\n"
           "    right = Slice(x, axis=1, start=split, rank=2)\n"
           "    return Silu(Mul(left, scale)), Mul(Sigmoid(Mul(right, scale)), gain)\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    split = c.attrs['split']\n"
           "    if len(x.shape) != 2 or not x.shape[1].value or not 0 < split < x.shape[1].value:\n"
           "        raise ValueError('requires two nonempty column ranges')\n"
           "    for t in (x, *c.outputs):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 tensors')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], split=split, scale=c.attrs['scale'], gain=c.attrs['gain'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_split_gates_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"split", "uint32_t", offsetof(Parameters, split), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL},
        {"gain", "float", offsetof(Parameters, gain), NULL}
    };
    static const size_t inputs[] = {4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 1, 2,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_split_gates_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
