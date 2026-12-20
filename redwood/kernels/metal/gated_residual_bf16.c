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

#pragma clang fp contract(off)
kernel void residual(device const bfloat4 *x [[buffer(0)]], device const bfloat4 *update [[buffer(1)]],
                     device const bfloat4 *gate [[buffer(2)]], device bfloat4 *out [[buffer(3)]],
                     constant Parameters &p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
    uint i = pos.y * (p.width / 4) + pos.x;
    bfloat4 product = bfloat4(float4(update[i]) * float4(gate[pos.x]));
    out[i] = bfloat4(float4(x[i]) + float4(product));
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_gated_residual_bf16);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 4 || p->width > 8192 || p->rows > UINT32_MAX / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = outputs[0] = p->rows * p->width * 2;
    inputs[2] = p->width * 2;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_residual_bf16(void *const *outputs, const void *const *inputs,
                                                               void *scratch, const void *parameters,
                                                               const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->width / 4, p->rows, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_residual_bf16, "residual", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gated_residual_bf16_rdl(void) {
    return "from redwood.rdl import Add, Mul, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, update: Tensor, gate: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(x, Mul(update, gate)),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, y, g = (c.inputs[n] for n in ('x', 'update', 'gate'))\n"
           "    if (\n"
           "        len(x.shape) != 2\n"
           "        or x.shape != y.shape\n"
           "        or not x.shape[1].value\n"
           "        or x.shape[1].value % 4\n"
           "        or x.shape[1].value > 8192\n"
           "        or g.shape != x.shape[1:]\n"
           "    ):\n"
           "        raise ValueError('requires matching residual and an aligned gate')\n"
           "    for t in (x, y, g, c.outputs[0]):\n"
           "        if t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous BF16')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_residual_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {8, 8, 8}, outputs[] = {8};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_residual_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
