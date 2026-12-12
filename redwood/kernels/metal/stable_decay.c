#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t count;
    size_t channels;
    unsigned int dtype;
} Parameters;

#if defined(__METAL_VERSION__)

static inline float stable_softplus(float x) {
    if (x < -87.0f) {
        // Metal flushes subnormals. Round exp(x) in units of 2^-149 instead.
        constexpr float scale = 0x1.6a5beap+10f; // exp(-96) * 2^149
        return as_type<float>(uint(rint(precise::exp(x + 96.0f) * scale)));
    }
    float e = precise::exp(-abs(x));
    float shifted = 1.0f + e;
    // In [1, 2] each ULP is 2^-23. Keep fast math from cancelling (1 + e) - 1.
    uint steps = as_type<uint>(shifted) - as_type<uint>(1.0f);
    float fraction = float(steps) * 0x1p-23f;
    float tail = steps ? precise::divide(precise::log(shifted) * e, fraction) : e;
    return max(x, 0.0f) + tail;
}

static inline float multiply(float a, float b) {
    // Lift subnormal inputs by 2^24 before the GPU can flush them to zero.
    uint ax = as_type<uint>(a) & 0x7fffffff, bx = as_type<uint>(b) & 0x7fffffff;
    if (ax && ax < 0x800000) return copysign(float(ax) * 0x1p-125f, a) * (b * 0x1p-24f);
    if (bx && bx < 0x800000) return copysign(float(bx) * 0x1p-125f, b) * (a * 0x1p-24f);
    return a * b;
}

kernel void stable_decay(
    device const float *scale [[buffer(0)]],
    device const ushort *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Parameters &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    enum { FP16 = 9, BF16, FP32 };
    float x = p.dtype == FP32 ? reinterpret_cast<device const float *>(input)[i]
            : p.dtype == BF16 ? as_type<float>(uint(input[i]) << 16) : float(as_type<half>(input[i]));
    output[i] = multiply(scale[i % uint(p.channels)], stable_softplus(x));
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_stable_decay);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX || !p->channels || p->channels > UINT32_MAX
        || p->count % p->channels || !redwood_float(p->dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->channels * sizeof(float);
    inputs[1] = p->count * redwood_itemsize(p->dtype);
    outputs[0] = p->count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_stable_decay(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_stable_decay, "stable_decay", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_stable_decay_rdl(void) {
    return "from redwood.rdl import Abs, Add, Cast, Compare, Div, Exp, Log, Maximum, Mul, Select, Sub, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def pattern(scale: Tensor, x: Tensor) -> tuple[Tensor, ...]:\n"
           "    value = Cast(x, 'fp32')\n"
           "    e = Exp(Mul(Abs(value), -1))\n"
           "    shifted = Add(e, 1)\n"
           "    fraction = Sub(shifted, 1)\n"
           "    rounded = Compare(fraction, 0, predicate='eq')\n"
           "    corrected = Div(Mul(Log(shifted), e), Select(rounded, 1.0, fraction))\n"
           "    return (Mul(scale, Add(Maximum(value, 0), Select(rounded, e, corrected))),)\n"
           "def bind(context):\n"
           "    scale, x, output = context.inputs['scale'], context.inputs['x'], context.outputs[0]\n"
           "    if not x.shape or scale.shape != x.shape[-1:] or output.shape != x.shape:\n"
           "        raise ValueError('Decay expects one scale per channel')\n"
           "    if x.dtype not in ('fp16', 'bf16', 'fp32') or scale.dtype != 'fp32' or output.dtype != 'fp32':\n"
           "        raise ValueError('Decay expects floating input with FP32 scale and output')\n"
           "    for tensor in (scale, x, output):\n"
           "        if tensor.strides and tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('Decay requires contiguous tensors')\n"
           "    return dict(count=_product(x.shape), channels=x.shape[-1], dtype=_native_dtype(x.dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_stable_decay_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}
    };
    static const size_t inputs[] = {4, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 2, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_stable_decay_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
