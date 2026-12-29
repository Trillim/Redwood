#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, width;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void normalize(
    device const float *x [[buffer(0)]], device const float *message [[buffer(1)]],
    device bfloat *pair [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    auto input = (group.x ? message : x) + group.y * p.width;
    auto output = pair + (2 * group.y + group.x) * p.width;
    threadgroup float partial[8];
    float sum = 0;
    for (uint i = tid; i < p.width; i += 256) {
        float v = input[i];
        sum += v * v;
    }
    sum = simd_sum(sum);
    if (!lane) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 8 ? partial[lane] : 0.0f);
    float denominator = sqrt(sum / float(p.width) + 1e-6f);
    for (uint i = tid; i < p.width; i += 256) {
        output[i] = bfloat(input[i] / denominator);
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_rmsnorm_pair);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX / 2 || p->rows > UINT32_MAX / (2 * p->width)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = outputs[0] = p->rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rmsnorm_pair(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{512, p->rows, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm_pair, "normalize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rmsnorm_pair_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def RMSNormPair(x: Tensor, message: Tensor) -> Tensor:\n"
           "    pair = Concat((RMSNorm(x), RMSNorm(message)), axis=1, rank=2)\n"
           "    return Cast(pair, 'bf16')\n"
           "def pattern(x: Tensor, message: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (RMSNormPair(x, message),)\n"
           "def bind(c):\n"
           "    x, message = c.inputs['x'], c.inputs['message']\n"
           "    if len(x.shape) != 2 or x.shape != message.shape or c.outputs[0].dtype != 'bf16':\n"
           "        raise ValueError('expected matching matrices')\n"
           "    out = c.outputs[0]\n"
           "    if out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('expected contiguous BF16 output')\n"
           "    for t in (x, message):\n"
           "        if t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 matrices')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rmsnorm_pair_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rmsnorm_pair_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
