#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t count;
    unsigned int input_dtype;
    unsigned int output_dtype;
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

static inline float error_function(float x) {
    // Abramowitz and Stegun 7.1.26.
    float t = 1.0f / (1.0f + 0.3275911f * abs(x));
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
               - 0.284496736f) * t + 0.254829592f) * t;
    return copysign(1.0f - p * exp(-x * x), x);
}

kernel void apply(
    device const ushort *input [[buffer(0)]],
    device ushort *output [[buffer(1)]],
    constant Parameters &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    float x = load(input, i, p.input_dtype);
    float value;
    if (p.input_dtype == FP16) {
        half argument = half(x) * half(0.7071067812f);
        half cdf = half(error_function(float(argument)));
        value = float((half(x) * 0.5h) * (cdf + 1.0h));
    } else {
        value = (x * 0.5f) * (1.0f + error_function(x * 0.7071067812f));
        if (p.input_dtype == BF16 && p.output_dtype == FP16) value = rounded(value, BF16);
    }
    store(output, i, value, p.output_dtype);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_gelu);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX || !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * redwood_itemsize(p->input_dtype);
    outputs[0] = p->count * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || p->input_dtype == p->output_dtype);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gelu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gelu, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gelu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _DTYPE_IDS\n"
           "def bind(c):\n"
           "    x, output = c.inputs['x'], c.outputs[0]\n"
           "    if c.attrs.get('approximate', 'none') != 'none' or x.shape != output.shape:\n"
           "        raise ValueError('fused GELU requires the erf definition and matching shapes')\n"
           "    for value in (*c.inputs.values(), *c.outputs):\n"
           "        if value.dtype not in {'fp16', 'bf16', 'fp32'} or (value.strides or _contiguous_strides(value.shape)) != _contiguous_strides(value.shape):\n"
           "            raise ValueError('kernel requires contiguous floating tensors')\n"
           "    return {'count': _product(x.shape), 'input_dtype': _DTYPE_IDS[x.dtype], 'output_dtype': _DTYPE_IDS[output.dtype]}\n"
           "def pattern(x: Tensor, *, approximate: str = 'none', dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (Gelu(x, approximate=approximate) if dtype is None else Cast(Gelu(x, approximate=approximate), dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gelu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gelu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
