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

kernel void unit(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]],
                 constant Parameters &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                 ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[8];
    uint n = p.width / 4;
    float sum = 0;
    for (uint i = tid; i < n; i += 256) {
        float4 v = x[row * n + i];
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (!lane) {
        sums[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float length = max(sqrt(simd_sum(lane < 8 ? sums[lane] : 0.f)), 1.e-12f);
    for (uint i = tid; i < n; i += 256) {
        y[row * n + i] = x[row * n + i] / length;
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_l2_normalize_fp32);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->rows || !p->width || p->width % 4 || p->width > 65536 || p->rows > 16384) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->rows * p->width * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_l2_normalize_fp32(void *const *outputs, const void *const *inputs,
                                                             void *scratch, const void *parameters,
                                                             const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->rows * 256, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_l2_normalize_fp32, "unit", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_l2_normalize_fp32_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    length = Maximum(Sqrt(Sum(Mul(x, x), axes=(2,), keepdims=True)), 1e-12)\n"
           "    return (Div(x, length),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    for x in ctx.inputs.values():\n"
           "        if x.dtype != 'fp32' or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32')\n"
           "    x = ctx.inputs['x']\n"
           "    b, c, n = (i.value for i in x.shape)\n"
           "    if not b or not c or not n or n % 4 or b * c > 16384 or n > 65536:\n"
           "        raise ValueError('requires complete rows of float4')\n"
           "    return dict(rows=b * c, width=n)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_l2_normalize_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {16}, outputs[] = {16};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 1, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_l2_normalize_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
