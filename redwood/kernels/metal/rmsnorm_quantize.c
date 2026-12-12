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
    unsigned int output_dtype;
    float eps;
    float weight_offset;
} Parameters;

#if defined(__METAL_VERSION__)

enum { BF16 = 10, FP32 };

static inline float load(device const ushort *data, size_t index, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[index];
    return as_type<float>(uint(data[index]) << 16);
}

static inline ushort to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static inline float rounded(float x, uint dtype) {
    if (dtype == BF16) return as_type<float>(uint(to_bf16(x)) << 16);
    return x;
}

static inline float normalize(
    device const ushort *input, device const ushort *weight, size_t start, size_t i,
    float inverse, constant Parameters &p
) {
    float x = load(input, start + i, p.input_dtype);
    float w = load(weight, i, p.weight_dtype) + p.weight_offset;
    return rounded((x * inverse) * w, p.output_dtype);
}

template <uint dtype>
static inline float partial_sum(device const ushort *input, size_t start, size_t full, uint tid) {
    float partial = 0.0f;
    // Issue independent loads before the dependent FMA chain.
    constexpr uint batch = 64;
    size_t i = 0;
    for (; i + 8 * batch <= full; i += 8 * batch) {
        float values[batch];
        #pragma unroll
        for (uint j = 0; j < batch; ++j) {
            values[j] = load(input, start + i + tid + j * 8, dtype);
        }
        #pragma unroll
        for (uint j = 0; j < batch; ++j) {
            partial = fma(values[j], values[j], partial);
        }
    }
    for (i += tid; i < full; i += 8) {
        float x = load(input, start + i, dtype);
        partial = fma(x, x, partial);
    }
    return partial;
}

kernel void normalize_and_quantize(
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
    threadgroup float inverse;
    threadgroup float maxima[16];
    size_t start = group.y * p.width;

    // Match redwood_scalar_rmsnorm_quantize's eight accumulators and ordered tail.
    if (tid < 32) {
        size_t full = p.width & ~size_t(7);
        float partial = 0.0f;
        if (tid < 8) {
            partial = p.input_dtype == BF16
                ? partial_sum<BF16>(input, start, full, tid)
                : partial_sum<FP32>(input, start, full, tid);
        }
        float sum = 0.0f;
        for (uint i = 0; i < 8; ++i) sum += simd_broadcast(partial, i);
        if (tid == 0) {
            for (size_t i = full; i < p.width; ++i) {
                float x = load(input, start + i, p.input_dtype);
                sum = fma(x, x, sum);
            }
            float mean = precise::divide(sum, float(p.width));
            inverse = precise::divide(1.0f, precise::sqrt(mean + p.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maximum = 1e-5f;
    for (size_t i = tid; i < p.width; i += 512) {
        float value = normalize(input, weight, start, i, inverse, p);
        if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
        }
        maximum = max(maximum, abs(value));
    }
    maximum = simd_max(maximum);
    if (tid % 32 == 0) maxima[tid / 32] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = precise::divide(127.0f, simd_max(maxima[tid % 16]));
    if (!tid) scales[group.y] = scale;
    for (size_t i = tid; i < p.width; i += 512) {
        float value = normalize(input, weight, start, i, inverse, p) * scale;
        codes[start + i] = char(rint(clamp(value, -127.0f, 127.0f)));
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_rmsnorm_quantize);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX / p->width ||
        (p->input_dtype != REDWOOD_BF16 && p->input_dtype != REDWOOD_FP32) ||
        (p->weight_dtype != REDWOOD_BF16 && p->weight_dtype != REDWOOD_FP32) ||
        (p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP32) ||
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

REDWOOD_KERNEL RedwoodStatus redwood_metal_rmsnorm_quantize(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}, {NULL, 0}
    };
    const RedwoodMetalGrid grid = {{512, p->rows, 1}, {512, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm_quantize, "normalize_and_quantize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rmsnorm_quantize_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _rmsnorm_quantize, _contiguous_strides\n"
           "def bind(c):\n"
           "    weight = c.inputs['weight']\n"
           "    if weight.strides and weight.strides != _contiguous_strides(weight.shape):\n"
           "        raise ValueError('RMSNorm quantization requires contiguous weights')\n"
           "    return _rmsnorm_quantize(c)\n"
           "def pattern(x: Tensor, weight: Tensor, *, eps: float, weight_offset: float = 0.0, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rmsnorm_quantize_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {2, 2}, outputs[] = {1, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 2, 2,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rmsnorm_quantize_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
