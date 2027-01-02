typedef struct {
    unsigned int rows;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

// Keep the entire transition matrix in registers through alternating row/column scaling.
kernel void balance(
    device const packed_float4 *input [[buffer(0)]],
    device packed_float4 *output [[buffer(1)]],
    uint row [[thread_position_in_grid]]
) {
    float4 a[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        float4 x = input[4 * row + i];
        a[i] = precise::exp(x - max(max(x.x, x.y), max(x.z, x.w)));
    }
    for (uint step = 0; step < 20; ++step) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            float4 x = a[i];
            a[i] = x / (x.x + x.y + x.z + x.w + 1e-6f);
            if (!step) a[i] += 1e-6f;
        }
        float4 sum = a[0] + a[1] + a[2] + a[3] + 1e-6f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) a[i] /= sum;
    }
    for (uint i = 0; i < 4; ++i) output[4 * row + i] = a[i];
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_sinkhorn);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->rows > UINT32_MAX / 16) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->rows * 16 * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_sinkhorn(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {outputs[0], 0}};
    const RedwoodMetalGrid grid = {{p->rows, 1, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_sinkhorn, "balance", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_sinkhorn_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(z: Tensor) -> tuple[Tensor, ...]:\n"
           "    def divide(a, axis):\n"
           "        return Div(a, Add(Sum(a, axes=(axis,), keepdims=True), 1e-6))\n"
           "    p = Exp(Sub(z, Max(z, axes=(2,), keepdims=True)))\n"
           "    p = divide(Add(divide(p, 2), 1e-6), 1)\n"
           "    for _ in range(19):\n"
           "        p = divide(divide(p, 2), 1)\n"
           "    return (p,)\n"
           "\n"
           "def bind(ctx):\n"
           "    z = ctx.inputs['z']\n"
           "    if len(z.shape) != 3 or tuple(d.value for d in z.shape[1:]) != (4, 4):\n"
           "        raise ValueError('expected a batch of 4x4 matrices')\n"
           "    for x in (z, *ctx.outputs):\n"
           "        if x.dtype != 'fp32' or x.shape != z.shape or x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32 matrices')\n"
           "    return dict(rows=z.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_sinkhorn_parameters(void) {
    static const RedwoodParameter fields[] = {{"rows", "uint32_t", offsetof(Parameters, rows), NULL}};
    static const size_t align[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 1, 1, requirements, NULL, align, align, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_sinkhorn_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
