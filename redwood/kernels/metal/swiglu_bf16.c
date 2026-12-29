#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off) reassociate(off)
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    size_t stride;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void apply(
    device const bfloat4 *input [[buffer(0)]],
    device bfloat4 *output [[buffer(1)]],
    constant Parameters &p [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]
) {
    size_t index = pos.y * (p.stride / 4) + pos.x;
    float4 gate = float4(input[index]);
    float4 up = float4(input[index + p.width / 4]);
    // Sigmoid's negative quotient rounds to BF16 before promotion to FP32.
    float4 e = float4(bfloat4(exp(-abs(gate))));
    float4 d = float4(bfloat4(1.f + e));
    float4 sig = select(float4(bfloat4(precise::divide(e, d))), precise::divide(float4(1), d), gate >= 0.f);
    output[pos.y * (p.width / 4) + pos.x] = bfloat4((gate * sig) * up);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_swiglu_bf16);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->rows > UINT32_MAX || !p->width || p->width > UINT32_MAX || p->width % 4 ||
        p->stride < 2 * p->width || p->stride % 4) {
        return REDWOOD_ERROR;
    }
    const size_t shape[] = {p->rows, 2 * p->width};
    const size_t strides[] = {p->stride, 1};
    size_t count;
    if (!redwood_span(2, shape, strides, &count) || count > SIZE_MAX / sizeof(uint16_t)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = count * sizeof(uint16_t);
    outputs[0] = p->rows * p->width * sizeof(uint16_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_swiglu_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->width / 4, p->rows, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_swiglu_bf16, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_swiglu_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Cast(SwiGLU(x), 'bf16'),)\n"
           "def bind(c):\n"
           "    x, out = c.inputs['x'], c.outputs[0]\n"
           "    if len(x.shape) != 2 or x.dtype != 'bf16':\n"
           "        raise ValueError('requires a BF16 matrix')\n"
           "    if out.dtype != 'bf16' or (out.strides and out.strides != _contiguous_strides(out.shape)):\n"
           "        raise ValueError('requires contiguous BF16 output')\n"
           "    width = x.shape[1].value\n"
           "    row, col = x.strides or _contiguous_strides(x.shape)\n"
           "    if not width or width % 8 or col.value != 1 or not row.value or row.value < width or row.value % 4:\n"
           "        raise ValueError('requires aligned gate and up rows')\n"
           "    return dict(rows=x.shape[0], width=width // 2, stride=row)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_swiglu_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"stride", "size_t", offsetof(Parameters, stride), NULL},
    };
    static const size_t inputs[] = {8}, outputs[] = {8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_swiglu_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
