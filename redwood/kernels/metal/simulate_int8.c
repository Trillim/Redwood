typedef struct {
    unsigned int width;
    unsigned int dtype;
} QuantizeLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { FP16 = 9, BF16, FP32 };

static inline float load_value(device const uchar *x, size_t index, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(x)[index];
    if (dtype == BF16) return as_type<float>(uint(reinterpret_cast<device const ushort *>(x)[index]) << 16);
    return float(reinterpret_cast<device const half *>(x)[index]);
}

kernel void simulate_int8(
    device const uchar *x [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant QuantizeLayout &p [[buffer(2)]],
    device atomic_uint *error [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    size_t start = size_t(row) * p.width;
    float maximum = 1e-5f;
    for (uint i = lane; i < p.width; i += 32) {
        float value = load_value(x, start + i, p.dtype);
        if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
        }
        maximum = max(maximum, abs(value));
    }
    float scale = precise::divide(127.0f, simd_max(maximum));
    for (uint i = lane; i < p.width; i += 32) {
        float value = load_value(x, start + i, p.dtype) * scale;
        float code = rint(clamp(value, -127.0f, 127.0f));
        output[start + i] = precise::divide(code, scale);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_simulate_int8);

typedef struct {
    size_t tokens;
    size_t width;
    uint32_t input_dtype;
} QuantizeParameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const QuantizeParameters *p = parameters;
    if (!redwood_float(p->input_dtype) || (p->tokens && !p->width)
        || p->width > UINT32_MAX - 31 || p->tokens > UINT32_MAX / 32) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width * redwood_itemsize(p->input_dtype);
    outputs[0] = p->tokens * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_simulate_int8(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const QuantizeParameters *p = parameters;
    const QuantizeLayout layout = {(uint32_t)p->width, p->input_dtype};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}, {NULL, 0}
    };
    const RedwoodMetalGrid grid = {{p->tokens * 32, 1, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_simulate_int8, "simulate_int8", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_simulate_int8_rdl(void) {
    return "from redwood.rdl import Cast, Div, QuantizeInt8, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    codes, scale = QuantizeInt8(x)\n"
           "    return (Div(Cast(codes, 'fp32'), scale),)\n"
           "def bind(context):\n"
           "    x, y = context.inputs['x'], context.outputs[0]\n"
           "    if not x.shape or x.dtype not in ('fp16', 'bf16', 'fp32') or y.dtype != 'fp32' or y.shape != x.shape:\n"
           "        raise ValueError('Expected floating rows and matching FP32 output')\n"
           "    for t in (x, y):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('Expected contiguous rows')\n"
           "    return dict(tokens=_product(x.shape[:-1]), width=x.shape[-1], input_dtype=_native_dtype(x.dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_simulate_int8_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(QuantizeParameters, tokens), NULL},
        {"width", "size_t", offsetof(QuantizeParameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(QuantizeParameters, input_dtype), NULL}
    };
    static const size_t inputs[] = {4};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(QuantizeParameters), REDWOOD_ALIGNOF(QuantizeParameters),
        3, fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_simulate_int8_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
