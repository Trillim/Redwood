#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void stable_softplus(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    float x = input[i];
    if (x < -87.0f) {
        // Metal flushes subnormals. Round exp(x) in units of 2^-149 instead.
        constexpr float scale = 0x1.6a5beap+10f; // exp(-96) * 2^149
        output[i] = as_type<float>(uint(rint(precise::exp(x + 96.0f) * scale)));
        return;
    }
    float e = precise::exp(-abs(x));
    float shifted = 1.0f + e;
    // In [1, 2] each ULP is 2^-23. Keep fast math from cancelling (1 + e) - 1.
    uint steps = as_type<uint>(shifted) - as_type<uint>(1.0f);
    float fraction = float(steps) * 0x1p-23f;
    float tail = steps ? precise::divide(precise::log(shifted) * e, fraction) : e;
    output[i] = max(x, 0.0f) + tail;
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_stable_softplus);

typedef struct {
    size_t count;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_stable_softplus(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {outputs[0], 0}};
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_stable_softplus, "stable_softplus", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_stable_softplus_rdl(void) {
    return "from redwood.rdl import Abs, Add, Compare, Div, Exp, Log, Maximum, Mul, Select, Sub, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    e = Exp(Mul(Abs(x), -1))\n"
           "    shifted = Add(e, 1)\n"
           "    fraction = Sub(shifted, 1)\n"
           "    rounded = Compare(fraction, 0, predicate='eq')\n"
           "    corrected = Div(Mul(Log(shifted), e), Select(rounded, 1.0, fraction))\n"
           "    return (Add(Maximum(x, 0), Select(rounded, e, corrected)),)\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    if x.dtype != 'fp32' or output.dtype != 'fp32' or x.shape != output.shape:\n"
           "        raise ValueError('Stable Softplus requires FP32 tensors')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('Stable Softplus requires contiguous input')\n"
           "    return {'count': _product(x.shape)}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_stable_softplus_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL}
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 1, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_stable_softplus_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
