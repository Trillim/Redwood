typedef struct {
    unsigned int rows, groups, width;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void normalize(
    device const float *x [[buffer(0)]], device const float *gate [[buffer(1)]],
    device const float *value [[buffer(2)]], device const float *weight [[buffer(3)]],
    device float *residual [[buffer(4)]], device float *normalized [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint base = row * p.width;
    uint source = row / p.groups * p.width;
    uint scale = row % p.groups * p.width;
    float multiplier = gate[row];
    float sum = 0;
    for (uint i = tid; i < p.width; i += 256) {
        float y = x[base + i] + multiplier * value[source + i];
        residual[base + i] = y;
        sum += y * y;
    }
    threadgroup float partial[8];
    sum = simd_sum(sum);
    uint lane = tid % 32;
    if (!lane) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    float denominator = sqrt(total / float(p.width) + p.eps);
    for (uint i = tid; i < p.width; i += 256) {
        normalized[base + i] = residual[base + i] / denominator * weight[scale + i];
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gated_residual_rmsnorm);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!isfinite(p->eps) || p->eps < 0 || !p->groups || p->width < 256 || p->width > 65536 ||
        p->groups > UINT32_MAX / p->width || p->rows > UINT32_MAX / p->groups / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = outputs[1] = p->rows * p->groups * p->width * sizeof(float);
    inputs[1] = p->rows * p->groups * sizeof(float);
    inputs[2] = p->rows * p->width * sizeof(float);
    inputs[3] = p->groups * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_residual_rmsnorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    RedwoodMetalGrid grid = {{p->rows * p->groups * 256, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_residual_rmsnorm, "normalize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gated_residual_rmsnorm_rdl(void) {
    return "from redwood.rdl import Mul, ResidualRMSNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, gate: Tensor, value: Tensor, weight: Tensor, *, eps: float = 1e-6):\n"
           "    residual, normalized = ResidualRMSNorm(x, Mul(gate, value), eps=eps)\n"
           "    return residual, Mul(normalized, weight)\n"
           "def bind(c):\n"
           "    x, gate, value, weight = (c.inputs[name] for name in ('x', 'gate', 'value', 'weight'))\n"
           "    rows, groups, width = x.shape\n"
           "    if any(len(t.shape) != 3 for t in (gate, value, weight)):\n"
           "        raise ValueError('requires rank-three operands')\n"
           "    if gate.shape[:2] != (rows, groups) or gate.shape[2].value != 1:\n"
           "        raise ValueError('requires one gate per row and group')\n"
           "    if value.shape[0] != rows or value.shape[1].value != 1 or value.shape[2] != width:\n"
           "        raise ValueError('requires shared updates across groups')\n"
           "    if weight.shape[0].value != 1 or weight.shape[1:] != (groups, width):\n"
           "        raise ValueError('requires group-specific normalization weights')\n"
           "    for t in (x, gate, value, weight, *c.outputs):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 tensors')\n"
           "    return dict(rows=rows, groups=groups, width=width, eps=c.attrs['eps'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_residual_rmsnorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"groups", "uint32_t", offsetof(Parameters, groups), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 4, 2,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_residual_rmsnorm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
