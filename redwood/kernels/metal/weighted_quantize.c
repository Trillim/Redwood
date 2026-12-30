#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    unsigned int input_dtype;
    unsigned int weight_dtype;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)

enum { BF16 = 10, FP32 };

static inline float load(device const ushort *data, size_t index, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[index];
    return as_type<float>(uint(data[index]) << 16);
}

kernel void weighted_quantize(
    device const ushort *input [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device char *codes [[buffer(2)]],
    device float *scales [[buffer(3)]],
    constant Parameters &p [[buffer(4)]],
    device atomic_uint *error [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    #pragma clang fp reassociate(off) contract(off)
    threadgroup float sums[16];
    threadgroup float peaks[16];
    size_t start = group.y * p.width;
    float peak = 1e-5f;
    float sum = 0.0f;
    for (size_t i = tid; i < p.width; i += 512) {
        float x = load(input, start + i, p.input_dtype);
        float value = x * load(weight, i, p.weight_dtype);
        if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
        }
        peak = max(peak, abs(value));
        sum = fma(x, x, sum);
    }
    peak = simd_max(peak);
    sum = simd_sum(sum);
    if (tid % 32 == 0) {
        peaks[tid / 32] = peak;
        sums[tid / 32] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = precise::divide(127.0f, simd_max(peaks[tid % 16]));
    if (tid < 32) {
        sum = simd_sum(tid < 16 ? sums[tid] : 0.0f);
        if (!tid) scales[group.y] = scale * precise::sqrt(precise::divide(sum, float(p.width)) + p.eps);
    }
    for (size_t i = tid; i < p.width; i += 512) {
        float value = load(input, start + i, p.input_dtype) * load(weight, i, p.weight_dtype);
        codes[start + i] = char(rint(clamp(value * scale, -127.0f, 127.0f)));
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_weighted_quantize);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX / p->width ||
        (p->input_dtype != REDWOOD_BF16 && p->input_dtype != REDWOOD_FP32) ||
        (p->weight_dtype != REDWOOD_BF16 && p->weight_dtype != REDWOOD_FP32) ||
        !isfinite(p->eps) || p->eps < 0.0f) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * redwood_itemsize(p->input_dtype);
    inputs[1] = p->width * redwood_itemsize(p->weight_dtype);
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_weighted_quantize(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}, {NULL, 0}
    };
    const RedwoodMetalGrid grid = {{512, p->rows, 1}, {512, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_weighted_quantize, "weighted_quantize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_weighted_quantize_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _rmsnorm_quantize, _contiguous_strides\n"
           "def bind(c):\n"
           "    weight = c.inputs['weight']\n"
           "    if weight.strides and weight.strides != _contiguous_strides(weight.shape):\n"
           "        raise ValueError('RMSNorm quantization requires contiguous weights')\n"
           "    fields = _rmsnorm_quantize(c)\n"
           "    return {k: fields[k] for k in ('rows', 'width', 'input_dtype', 'weight_dtype', 'eps')}\n"
           "def pattern(x: Tensor, weight: Tensor, *, eps: float) -> tuple[Tensor, ...]:\n"
           "    v = Cast(x, \"fp32\")\n"
           "    codes, scale = QuantizeInt8(Mul(v, Cast(weight, \"fp32\")))\n"
           "    rms = Sqrt(Add(Mean(Mul(v, v), axes=(-1,), keepdims=True), eps))\n"
           "    return codes, Mul(scale, rms)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_weighted_quantize_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
    };
    static const size_t inputs[] = {2, 2}, outputs[] = {1, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 2, 2,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_weighted_quantize_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
