typedef struct {
    unsigned int count;
    float low;
    float high;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void bounded_swiglu(
    device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    float x = gate[i] <= p.high ? gate[i] : p.high;
    float y = up[i] >= p.low ? min(up[i], p.high) : p.low;
    float e = exp(-abs(x));
    float prob = precise::divide(x >= 0.0f ? 1.0f : e, 1.0f + e);
    out[i] = (x * prob) * y;
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_bounded_swiglu);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!isfinite(p->low) || !isfinite(p->high) || p->low > p->high) return REDWOOD_ERROR;
    inputs[0] = inputs[1] = outputs[0] = p->count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_bounded_swiglu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_bounded_swiglu, "bounded_swiglu", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_bounded_swiglu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "\n"
           "@Construct\n"
           "def BoundedSwiGLU(gate: Tensor, up: Tensor, *, low: float, high: float) -> Tensor:\n"
           "    return Mul(Silu(Minimum(gate, high)), Clip(up, low, high))\n"
           "\n"
           "def pattern(gate: Tensor, up: Tensor, *, low: float, high: float):\n"
           "    return (BoundedSwiGLU(gate, up, low=low, high=high),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    x, y = c.inputs['gate'], c.inputs['up']\n"
           "    if x.shape != y.shape or x.shape != c.outputs[0].shape or c.attrs['low'] > c.attrs['high']:\n"
           "        raise ValueError('expected matching shapes and ordered bounds')\n"
           "    return dict(count=_product(x.shape), low=c.attrs['low'], high=c.attrs['high'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_bounded_swiglu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "uint32_t", offsetof(Parameters, count), NULL},
        {"low", "float", offsetof(Parameters, low), NULL},
        {"high", "float", offsetof(Parameters, high), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_bounded_swiglu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
