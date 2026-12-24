typedef struct {
    unsigned int length, width, block;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void pool(
    device const float *x [[buffer(0)]], device float *out [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]
) {
    uint start = gid.y * p.block;
    float total = 0;
    for (uint i = 0; i < p.block; ++i) {
        uint row = min(start + i, p.length - 1);
        total += x[row * p.width + gid.x];
    }
    out[gid.y * p.width + gid.x] = total / float(p.block);
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_block_mean);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->block || p->block > 256 || !p->width || p->length > UINT32_MAX / p->width ||
        p->length > UINT32_MAX - p->block) return REDWOOD_ERROR;
    inputs[0] = p->length * p->width * sizeof(float);
    outputs[0] = (p->length + p->block - 1) / p->block * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_block_mean(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->length) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->width, (p->length + p->block - 1) / p->block, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_block_mean, "pool", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_block_mean_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, *, block: int) -> tuple[Tensor, ...]:\n"
           "    length = Dim(x, 0)\n"
           "    count = FloorDiv(Add(length, block - 1), block)\n"
           "    starts = Mul(Iota(count), block)\n"
           "    ids = Add(Reshape(starts, (-1, 1)), Iota(block))\n"
           "    clamped = Minimum(ids, Sub(length, 1))\n"
           "    rows = Gather(x, indices=Reshape(clamped, (-1, block, 1)))\n"
           "    return (Mean(rows, axes=(1,), keepdims=True),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    block = ctx.attrs['block']\n"
           "    if (len(x.shape) != 2 or x.dtype != 'fp32' or not 1 <= block <= 256 or\n"
           "            x.strides and x.strides != _contiguous_strides(x.shape)):\n"
           "        raise ValueError('expected a contiguous FP32 matrix with bounded pooling blocks')\n"
           "    return dict(length=x.shape[0], width=x.shape[1], block=block)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_block_mean_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"length", "uint32_t", offsetof(Parameters, length), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"block", "uint32_t", offsetof(Parameters, block), NULL}
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_block_mean_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
