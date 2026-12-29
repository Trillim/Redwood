#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t count;
    unsigned int dtype, bf16_output, value_dtype;
} Parameters;

#if defined(__METAL_VERSION__)

enum { FP16 = 9, BF16, FP32 };

static inline float load(device const ushort *data, size_t index, uint dtype) {
    // The same schema accepts 16-bit views that only guarantee two-byte alignment.
    if (dtype == FP32) {
        auto words = reinterpret_cast<device const packed_ushort2 *>(data);
        return as_type<float>(ushort2(words[index]));
    }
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

static inline float sigmoid(float x, uint dtype) {
    float e = rounded(exp(-abs(x)), dtype);
    float denominator = rounded(e + 1.0f, dtype);
    return x >= 0.0f ? 1.0f / denominator : rounded(e / denominator, dtype);
}

kernel void apply(
    device const ushort *input [[buffer(0)]],
    device const ushort *value [[buffer(1)]],
    device ushort *output [[buffer(2)]],
    constant Parameters &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    float x = load(input, i, p.dtype);
    float gate = sigmoid(x, p.dtype);
    float y = p.value_dtype ? load(value, i, p.value_dtype) * gate : gate;
    if (p.bf16_output) output[i] = to_bf16(y);
    else reinterpret_cast<device packed_ushort2 *>(output)[i] = as_type<ushort2>(y);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_sigmoid);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX || !redwood_float(p->dtype) || p->bf16_output > 1 ||
        (p->value_dtype && !redwood_float(p->value_dtype))) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * redwood_itemsize(p->dtype);
    inputs[1] = p->value_dtype ? p->count * redwood_itemsize(p->value_dtype) : inputs[0];
    outputs[0] = p->count * (p->bf16_output ? sizeof(uint16_t) : sizeof(float));
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return p && output == 0 && input == 0 &&
           p->dtype == (p->bf16_output ? REDWOOD_BF16 : REDWOOD_FP32);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_sigmoid(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_sigmoid, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_sigmoid_rdl(void) {
    return "from redwood.rdl import Cast, Mul, Sigmoid, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype not in {'bf16', 'fp32'} or output.shape != x.shape:\n"
           "        raise ValueError('Sigmoid requires native floating tensors')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, output)):\n"
           "        raise ValueError('Sigmoid requires contiguous tensors')\n"
           "    value = context.inputs.get('value')\n"
           "    if value is not None and (value.dtype not in ('fp16', 'bf16', 'fp32') or value.shape != x.shape or\n"
           "            (value.strides and value.strides != _contiguous_strides(value.shape))):\n"
           "        raise ValueError('Sigmoid gate requires an equal contiguous value tensor')\n"
           "    return dict(count=_product(x.shape), dtype=_native_dtype(x.dtype), bf16_output=int(output.dtype == 'bf16'),\n"
           "                value_dtype=_native_dtype(value.dtype) if value is not None else 0)\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Sigmoid(x),)\n"
           "def gated(x: Tensor, value: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(Cast(value, 'fp32'), Sigmoid(x)),)\n"
           "def gated_fp32(x: Tensor, value: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(value, Sigmoid(x)),)\n"
           "def gated_bf16(x: Tensor, value: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Cast(Mul(Cast(value, 'fp32'), Sigmoid(x)), 'bf16'),)\n"
           "physical_inputs = ('x', 'x')\n"
           "pattern_variants = {gated: ('x', 'value'), gated_fp32: ('x', 'value'), gated_bf16: ('x', 'value')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_sigmoid_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"bf16_output", "uint32_t", offsetof(Parameters, bf16_output), NULL},
        {"value_dtype", "uint32_t", offsetof(Parameters, value_dtype), NULL}
    };
    static const size_t inputs[] = {2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_sigmoid_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
