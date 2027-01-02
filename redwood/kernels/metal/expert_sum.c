typedef struct {
    unsigned int rows;
    unsigned int groups;
    unsigned int width;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void expert_sum(
    device const float *values [[buffer(0)]], device const float *prob [[buffer(1)]],
    device const float *shared [[buffer(2)]], device float *out [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]
) {
    uint base = pos.y * p.groups;
    float sum = 0;
    for (uint j = 0; j < p.groups; ++j) {
        sum += values[(base + j) * p.width + pos.x] * prob[base + j];
    }
    uint dst = pos.y * p.width + pos.x;
    out[dst] = sum + shared[dst];
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_expert_sum);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->groups || !p->width || p->rows > UINT32_MAX / p->width / p->groups) return REDWOOD_ERROR;
    inputs[0] = p->rows * p->groups * p->width * sizeof(float);
    inputs[1] = p->rows * p->groups * sizeof(float);
    inputs[2] = outputs[0] = p->rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_expert_sum(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->width, p->rows, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_expert_sum, "expert_sum", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_expert_sum_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def ExpertSum(values: Tensor, prob: Tensor, shared: Tensor):\n"
           "    return Add(Sum(Mul(values, prob), axes=(1,)), shared)\n"
           "\n"
           "def pattern(values: Tensor, prob: Tensor, shared: Tensor):\n"
           "    return (ExpertSum(values, prob, shared),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    v, prob, x = (c.inputs[n] for n in ('values', 'prob', 'shared'))\n"
           "    rows, groups, width = v.shape\n"
           "    if (x.shape != (rows, width) or prob.shape[:2] != (rows, groups) or\n"
           "        len(prob.shape) != 3 or prob.shape[2].value != 1 or c.outputs[0].shape != x.shape):\n"
           "        raise ValueError('expected one score per expert and one residual per row')\n"
           "    return dict(rows=rows, groups=groups, width=width)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_expert_sum_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"groups", "uint32_t", offsetof(Parameters, groups), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_expert_sum_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
