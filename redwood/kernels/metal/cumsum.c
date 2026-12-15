#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void scan(
    device const float *input [[buffer(0)]], device float *output [[buffer(1)]],
    constant uint &width [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partials[8];
    float total = 0;
    for (uint i = 0; i < width; i += 256) {
        float value = i + tid < width ? input[i + tid] : 0;
        float prefix = simd_prefix_inclusive_sum(value);
        if (lane == 31) partials[simd] = prefix;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = simd_prefix_inclusive_sum(lane < 8 ? partials[lane] : 0.0f);
        float before = simd_shuffle(sum, ushort((simd - 1) & 31));
        if (i + tid < width) output[i + tid] = total + (simd ? before : 0) + prefix;
        total += simd_shuffle(sum, 7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_cumsum);

typedef struct {
    size_t width;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->width > UINT32_MAX - 255) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_cumsum(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->width) return REDWOOD_OK;
    const uint32_t width = p->width;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {&width, sizeof(width)}
    };
    const RedwoodMetalGrid grid = {{256, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_cumsum, "scan", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_cumsum_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x',)\n"
           "\n"
           "def pattern(x: Tensor, *, rank: int) -> tuple[Tensor, ...]:\n"
           "    if rank != 1:\n"
           "        raise ValueError('CumSum requires rank one')\n"
           "    return (CumSum(x, rank=rank),)\n"
           "\n"
           "def bind(context):\n"
           "    x = context.inputs['x']\n"
           "    output, = context.outputs\n"
           "    if (x.dtype != 'fp32' or len(x.shape) != 1 or x.strides != _contiguous_strides(x.shape) or\n"
           "            output.dtype != x.dtype or len(output.shape) != 1):\n"
           "        raise ValueError('CumSum requires matching contiguous FP32 vectors')\n"
           "    return {'width': x.shape[0]}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_cumsum_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t alignments[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 1, 1,
        requirements, NULL, alignments, alignments, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_cumsum_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
