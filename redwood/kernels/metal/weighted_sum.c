typedef struct {
    unsigned int rows, groups, width, gated;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void combine(
    device const float *x [[buffer(0)]], device const float *weights [[buffer(1)]],
    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    uint base = i / p.width * p.groups;
    uint col = i % p.width;
    float sum = 0;
    for (uint j = 0; j < p.groups; ++j) {
        uint offset = (base + j) * p.width + col;
        float w;
        if (p.gated) {
            float z = weights[offset];
            float e = exp(-abs(z));
            w = z >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
        } else {
            w = weights[base + j];
        }
        sum += w * x[offset];
    }
    out[i] = p.gated ? sum / p.groups : sum;
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_weighted_sum);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->gated > 1 || !p->groups || p->groups > 64 || !p->width ||
        p->rows > UINT32_MAX / p->groups / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->groups * p->width * sizeof(float);
    inputs[1] = p->gated ? inputs[0] : p->rows * p->groups * sizeof(float);
    outputs[0] = p->rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_weighted_sum(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    RedwoodMetalGrid grid = {{p->rows * p->width, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_weighted_sum, "combine", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_weighted_sum_rdl(void) {
    return "from redwood.rdl import Tensor, Sum, Mean, Mul, Sigmoid\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, weights: Tensor):\n"
           "    return (Sum(Mul(x, weights), axes=(1,)),)\n"
           "def gated(x: Tensor, gate: Tensor):\n"
           "    return (Mean(Mul(x, Sigmoid(gate)), axes=(1,)),)\n"
           "pattern_variants = {gated: ('x', 'gate')}\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    gate = 'gate' in c.inputs\n"
           "    w = c.inputs['gate' if gate else 'weights']\n"
           "    if len(x.shape) != 3 or len(w.shape) != 3 or x.shape[:2] != w.shape[:2]:\n"
           "        raise ValueError('requires matching rank-three operands')\n"
           "    if not x.maximum_shape[1] or x.maximum_shape[1] > 64 or not x.maximum_shape[2]:\n"
           "        raise ValueError('requires up to 64 nonempty groups')\n"
           "    if (w.shape != x.shape if gate else w.shape[2].value != 1):\n"
           "        raise ValueError('expected full gates or one scalar per group')\n"
           "    for t in (x, w, *c.outputs):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 tensors')\n"
           "    return dict(rows=x.shape[0], groups=x.shape[1], width=x.shape[2], gated=int(gate))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_weighted_sum_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"groups", "uint32_t", offsetof(Parameters, groups), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"gated", "uint32_t", offsetof(Parameters, gated), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 2, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_weighted_sum_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
