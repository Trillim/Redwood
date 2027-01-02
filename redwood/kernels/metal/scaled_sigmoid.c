typedef struct {
    unsigned int rows;
    unsigned int heads;
    unsigned int width;
    float factor;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void scaled_sigmoid(
    device const float *x [[buffer(0)]], device const float *scale [[buffer(1)]],
    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint i = pos.y * p.width + pos.x;
    float z = x[i] * scale[pos.y % p.heads];
    float e = exp(-abs(z));
    out[i] = precise::divide(z >= 0 ? 1.0f : e, 1.0f + e) * p.factor;
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_scaled_sigmoid);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || !p->width || !isfinite(p->factor) || p->rows > UINT32_MAX / p->width / p->heads)
        return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->rows * p->heads * p->width * sizeof(float);
    inputs[1] = p->heads * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_scaled_sigmoid(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->width, p->rows * p->heads, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_scaled_sigmoid, "scaled_sigmoid", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_scaled_sigmoid_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def ScaledSigmoid(x: Tensor, scale: Tensor, *, factor: float):\n"
           "    return Mul(Sigmoid(Mul(x, scale)), factor)\n"
           "\n"
           "def pattern(x: Tensor, scale: Tensor, *, factor: float):\n"
           "    return (ScaledSigmoid(x, scale, factor=factor),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    x, scale = c.inputs['x'], c.inputs['scale']\n"
           "    rows, heads, width = x.shape\n"
           "    if (len(scale.shape) != 2 or scale.shape[0] != heads or scale.shape[1].value != 1 or\n"
           "        c.outputs[0].shape != x.shape):\n"
           "        raise ValueError('expected a scalar for each head')\n"
           "    return dict(rows=rows, heads=heads, width=width, factor=c.attrs['factor'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_scaled_sigmoid_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"heads", "uint32_t", offsetof(Parameters, heads), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"factor", "float", offsetof(Parameters, factor), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_scaled_sigmoid_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
