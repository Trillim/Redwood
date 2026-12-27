typedef struct {
    unsigned int rows, width;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
kernel void residual(
    device const float *x [[buffer(0)]], device const float *update [[buffer(1)]],
    device const float *gate [[buffer(2)]], device float *out [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], uint i [[thread_position_in_grid]]
) {
    float z = gate[i / p.width];
    float e = exp(-abs(z));
    float weight = z >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
    out[i] = x[i] + update[i] * weight;
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gated_residual);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->rows > UINT32_MAX / p->width) return REDWOOD_ERROR;
    inputs[0] = inputs[1] = outputs[0] = p->rows * p->width * sizeof(float);
    inputs[2] = p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_residual(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->rows * p->width, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_residual, "residual", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gated_residual_rdl(void) {
    return "from redwood.rdl import Add, Mul, Sigmoid, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, update: Tensor, gate: Tensor):\n"
           "    return (Add(x, Mul(update, Sigmoid(gate))),)\n"
           "def bind(c):\n"
           "    x, y, g = (c.inputs[name] for name in ('x', 'update', 'gate'))\n"
           "    if (len(x.shape) != 2 or x.shape != y.shape or len(g.shape) != 2 or\n"
           "            g.shape[0] != x.shape[0] or g.shape[1].value != 1):\n"
           "        raise ValueError('requires matching matrices and a scalar gate per row')\n"
           "    for t in (x, y, g, *c.outputs):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 tensors')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_residual_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 3, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_residual_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
