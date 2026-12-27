#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void activate(
    device const float *x [[buffer(0)]], device const float *alpha [[buffer(1)]],
    device float *output [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    float value = x[i];
    output[i] = value >= 0.0f ? value : (precise::exp(value) - 1.0f) * alpha[0];
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_elu_fp32);

typedef struct {
    size_t count;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->count * sizeof(float);
    inputs[1] = sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_elu_fp32(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}};
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_elu_fp32, "activate", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_elu_fp32_rdl(void) {
    return "from redwood.rdl import Add, Compare, Exp, Mul, Select, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "\n"
           "def pattern(x: Tensor, alpha: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Select(Compare(x, 0, predicate='ge'), x, Mul(Add(Exp(x), -1), alpha)),)\n"
           "\n"
           "def bind(context):\n"
           "    x, alpha = context.inputs['x'], context.inputs['alpha']\n"
           "    output, = context.outputs\n"
           "    if alpha.shape or alpha.dtype != 'fp32' or output.shape != x.shape:\n"
           "        raise ValueError('expected scalar FP32 alpha and matching shapes')\n"
           "    for t in (x, output):\n"
           "        if t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 activations')\n"
           "    return {'count': _product(x.shape)}\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_elu_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 2, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_elu_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
