#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off) contract(off)
#else
#include "common.h"
#endif

typedef struct {
    size_t count;
    float gate_cap, up_cap;
} Parameters;

#if defined(__METAL_VERSION__)

static float sigmoid(float x) {
    float e = exp(-abs(x));
    return (x >= 0.0f ? 1.0f : e) / (1.0f + e);
}

static float softcap(float x, float cap) {
    // Match the sigmoid expansion of Tanh.
    return (2.0f * sigmoid(2.0f * precise::divide(x, cap)) - 1.0f) * cap;
}

kernel void apply(
    device const packed_ushort2 *input [[buffer(0)]],
    device ushort *output [[buffer(1)]],
    constant Parameters &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    float2 x = as_type<float2>(uint2(input[i]) << 16);
    float value = (softcap(x.x, p.gate_cap) * sigmoid(x.x)) * softcap(x.y, p.up_cap);
    uint bits = as_type<uint>(value);
    output[i] = (bits & 0x7fffffffu) > 0x7f800000u ? ushort((bits >> 16) | 64)
        : ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_softcapped_swiglu);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX || !isfinite(p->gate_cap) || !p->gate_cap ||
        !isfinite(p->up_cap) || !p->up_cap) return REDWOOD_ERROR;
    inputs[0] = p->count * 2 * sizeof(uint16_t);
    outputs[0] = p->count * sizeof(uint16_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_softcapped_swiglu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_softcapped_swiglu, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_softcapped_swiglu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def softcap(x: Tensor, cap: float) -> Tensor:\n"
           "    return Mul(Tanh(Div(x, cap)), cap)\n"
           "\n"
           "\n"
           "@Construct\n"
           "def SoftcappedSwiGLU(x: Tensor, *, gate_cap: float, up_cap: float) -> Tensor:\n"
           "    gate = Cast(Slice(x, axis=2, start=0, step=2, rank=3), \"fp32\")\n"
           "    up = Cast(Slice(x, axis=2, start=1, step=2, rank=3), \"fp32\")\n"
           "    hidden = Mul(Mul(softcap(gate, gate_cap), Sigmoid(gate)), softcap(up, up_cap))\n"
           "    return Cast(hidden, \"bf16\")\n"
           "def pattern(x: Tensor, *, gate_cap: float, up_cap: float) -> tuple[Tensor, ...]:\n"
           "    return (SoftcappedSwiGLU(x, gate_cap=gate_cap, up_cap=up_cap),)\n"
           "def bind(c):\n"
           "    x, out = c.inputs['x'], c.outputs[0]\n"
           "    if len(x.shape) != 3 or x.dtype != 'bf16' or out.dtype != 'bf16':\n"
           "        raise ValueError('expected interleaved BF16 projections')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, out)):\n"
           "        raise ValueError('expected contiguous projections and output')\n"
           "    if not x.shape[-1].value or x.shape[-1].value % 2:\n"
           "        raise ValueError('expected gate and up pairs')\n"
           "    return dict(count=_product(out.shape), gate_cap=c.attrs['gate_cap'], up_cap=c.attrs['up_cap'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_softcapped_swiglu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"gate_cap", "float", offsetof(Parameters, gate_cap), NULL},
        {"up_cap", "float", offsetof(Parameters, up_cap), NULL},
    };
    static const size_t inputs[] = {2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_softcapped_swiglu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
