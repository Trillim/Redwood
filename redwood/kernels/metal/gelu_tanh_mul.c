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

static inline float sigmoid(float x, uint dtype) {
    float e = rounded(exp(-abs(x)), dtype);
    float denominator = rounded(e + 1.0f, dtype);
    return x >= 0.0f ? 1.0f / denominator : rounded(e / denominator, dtype);
}

static inline float gelu(float x, uint dtype) {
    float square = rounded(x * x, dtype);
    float cube = rounded(square * x, dtype);
    float correction = rounded(cube * rounded(0.044715f, dtype), dtype);
    float argument = rounded(rounded(x + correction, dtype) * rounded(0.7978845608f, dtype), dtype);
    float scaled = rounded(2.0f * argument, dtype);
    return x * sigmoid(scaled, dtype);
}

kernel void apply(
    device const ushort *a [[buffer(0)]],
    device const ushort *b [[buffer(1)]],
    device ushort *output [[buffer(2)]],
    constant Parameters &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    float gate = load(b, i, p.input_dtype);
    float up = load(a, i, p.input_dtype);
    float value = gelu(gate, p.input_dtype);
    store(output, i, value * up, p.output_dtype);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_gelu_tanh_mul);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->count > UINT32_MAX || !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = p->count * redwood_itemsize(p->input_dtype);
    outputs[0] = p->count * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input < 2 && (!p || p->input_dtype == p->output_dtype);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gelu_tanh_mul(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gelu_tanh_mul, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gelu_tanh_mul_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _product, _contiguous_strides, _DTYPE_IDS\n"
           "def bind(c):\n"
           "    a, b, output = c.inputs['a'], c.inputs['b'], c.outputs[0]\n"
           "    if a.shape != output.shape or b.shape != output.shape or a.dtype != b.dtype:\n"
           "        raise ValueError('gate activation requires matching floating inputs')\n"
           "    for t in (a, b, output):\n"
           "        if t.dtype not in ('fp16', 'bf16', 'fp32') or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('gate activation requires contiguous floating tensors')\n"
           "    return dict(count=_product(output.shape), input_dtype=_DTYPE_IDS[a.dtype], output_dtype=_DTYPE_IDS[output.dtype])\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(a, Gelu(b, approximate='tanh')),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gelu_tanh_mul_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gelu_tanh_mul_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
