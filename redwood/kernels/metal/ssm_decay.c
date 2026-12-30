#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t count;
    size_t channels;
    unsigned int scale_dtype;
    unsigned int input_dtype;
    unsigned int bias_dtype;
    unsigned int output_dtype;
    unsigned int use_log_scale;
} Parameters;

#if defined(__METAL_VERSION__)

enum { FP16 = 9, BF16, FP32 };

static inline float load(device const ushort *data, size_t index, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[index];
    if (dtype == FP16) return float(as_type<half>(data[index]));
    return as_type<float>(uint(data[index]) << 16);
}

static inline ushort to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static inline float rounded(float x, uint dtype) {
    if (dtype == BF16) return as_type<float>(uint(to_bf16(x)) << 16);
    return dtype == FP16 ? float(half(x)) : x;
}

static inline void store(device ushort *data, size_t index, float x, uint dtype) {
    if (dtype == FP32) {
        reinterpret_cast<device float *>(data)[index] = x;
    } else {
        data[index] = dtype == BF16 ? to_bf16(x) : as_type<ushort>(half(x));
    }
}

kernel void decay(
    device const ushort *scales [[buffer(0)]],
    device const ushort *input [[buffer(1)]],
    device const ushort *bias [[buffer(2)]],
    device ushort *output [[buffer(3)]],
    constant Parameters &p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    uint channel = i % uint(p.channels);
    uint dtype = p.input_dtype == p.bias_dtype ? p.input_dtype : FP32;
    float scale = load(scales, channel, p.scale_dtype);
    if (p.use_log_scale) scale = -rounded(precise::exp(scale), p.scale_dtype);
    float x = rounded(load(input, i, p.input_dtype) + load(bias, channel, p.bias_dtype), dtype);
    float e = rounded(precise::exp(-abs(x)), dtype);
    float tail = rounded(precise::log(rounded(e + 1.0f, dtype)), dtype);
    float value = rounded(max(x, 0.0f) + tail, dtype);
    store(output, i, scale * value, p.output_dtype);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_ssm_decay);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX || !p->channels || p->channels > UINT32_MAX || p->count % p->channels
        || !redwood_float(p->scale_dtype) || !redwood_float(p->input_dtype)
        || !redwood_float(p->bias_dtype) || !redwood_float(p->output_dtype) || p->use_log_scale > 1) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->channels * redwood_itemsize(p->scale_dtype);
    inputs[1] = p->count * redwood_itemsize(p->input_dtype);
    inputs[2] = p->channels * redwood_itemsize(p->bias_dtype);
    outputs[0] = p->count * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_ssm_decay(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_ssm_decay, "decay", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_ssm_decay_rdl(void) {
    return "from redwood.rdl import Add, Cast, Exp, Mul, Softplus, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def pattern(log_scale: Tensor, x: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(Mul(Exp(log_scale), -1), Softplus(Add(x, bias))),)\n"
           "def scaled(scale: Tensor, x: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(scale, Softplus(Add(x, bias))),)\n"
           "def promoted(scale: Tensor, value: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(scale, Softplus(Add(Cast(value, 'fp32'), bias))),)\n"
           "pattern_variants = {scaled: ('scale', 'x', 'bias'), promoted: ('scale', 'value', 'bias')}\n"
           "def bind(context):\n"
           "    use_log_scale = 'log_scale' in context.inputs\n"
           "    scale = context.inputs['log_scale' if use_log_scale else 'scale']\n"
           "    x = context.inputs['value' if 'value' in context.inputs else 'x']\n"
           "    bias = context.inputs['bias']\n"
           "    if 'value' in context.inputs and bias.dtype != 'fp32':\n"
           "        raise ValueError('Promoted decay requires FP32 bias')\n"
           "    output = context.outputs[0]\n"
           "    if not x.shape or scale.shape != x.shape[-1:] or bias.shape != scale.shape or output.shape != x.shape:\n"
           "        raise ValueError('Decay expects one scale and bias per channel')\n"
           "    for tensor in (scale, x, bias, output):\n"
           "        if tensor.dtype not in ('fp16', 'bf16', 'fp32') or tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('Decay requires contiguous floating tensors')\n"
           "    return dict(count=_product(x.shape), channels=x.shape[-1], scale_dtype=_native_dtype(scale.dtype),\n"
           "                input_dtype=_native_dtype(x.dtype), bias_dtype=_native_dtype(bias.dtype),\n"
           "                output_dtype=_native_dtype(output.dtype), use_log_scale=int(use_log_scale))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_ssm_decay_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"scale_dtype", "uint32_t", offsetof(Parameters, scale_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"use_log_scale", "uint32_t", offsetof(Parameters, use_log_scale), NULL}
    };
    static const size_t inputs[] = {2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_ssm_decay_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
