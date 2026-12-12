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
    unsigned int bias_dtype;
    unsigned int output_dtype;
    float eps;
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

static inline float row_sum(float value, uint tid, uint threads, threadgroup float *totals) {
    float part = simd_sum(value);
    if (threads == 32) return part;
    uint lane = tid % 32;
    if (!lane) totals[tid / 32] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < threads / 32 ? totals[lane] : 0.0f);
}

kernel void normalize(
    device const ushort *input [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device const ushort *bias [[buffer(2)]],
    device ushort *output [[buffer(3)]],
    constant Parameters &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group_size [[threads_per_threadgroup]]
) {
    uint threads = group_size.x;
    size_t offset = group.y * p.width;
    threadgroup float sums[8];
    float total = 0.0f;
    for (size_t i = tid; i < p.width; i += threads) {
        total += load(input, offset + i, p.input_dtype);
    }
    float mean = rounded(row_sum(total, tid, threads, sums), p.input_dtype) / float(p.width);

    threadgroup float squares[8];
    float sum = 0.0f;
    for (size_t i = tid; i < p.width; i += threads) {
        float x = load(input, offset + i, p.input_dtype) - mean;
        sum += x * x;
    }
    sum = row_sum(sum, tid, threads, squares);
    float denominator = sqrt(sum / float(p.width) + p.eps);
    for (size_t i = tid; i < p.width; i += threads) {
        float x = load(input, offset + i, p.input_dtype) - mean;
        float value = x / denominator;
        value *= load(weight, i, p.weight_dtype);
        value += load(bias, i, p.bias_dtype);
        store(output, offset + i, value, p.output_dtype);
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_layernorm);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX / p->width ||
        !isfinite(p->eps) || p->eps < 0.0f ||
        !redwood_float(p->input_dtype) || !redwood_float(p->weight_dtype) ||
        !redwood_float(p->bias_dtype) || !redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * redwood_itemsize(p->input_dtype);
    inputs[1] = p->width * redwood_itemsize(p->weight_dtype);
    inputs[2] = p->width * redwood_itemsize(p->bias_dtype);
    outputs[0] = p->rows * p->width * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || p->input_dtype == p->output_dtype);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_layernorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    size_t threads = p->width <= 256 ? 32 : p->width <= 1024 ? 128 : 256;
    const RedwoodMetalGrid grid = {{threads, p->rows, 1}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_layernorm, "normalize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_layernorm_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _rmsnorm\n"
           "def bind(c):\n"
           "    x, bias = c.inputs['x'], c.inputs['bias']\n"
           "    if c.attrs.get('axes', (-1,)) != (-1,) or bias.shape != x.shape[-1:]:\n"
           "        raise ValueError('LayerNorm requires a matching channel bias and final axis')\n"
           "    for value in (*c.inputs.values(), *c.outputs):\n"
           "        if value.dtype not in {'fp16', 'bf16', 'fp32'} or (value.strides or _contiguous_strides(value.shape)) != _contiguous_strides(value.shape):\n"
           "            raise ValueError('kernel requires contiguous floating tensors')\n"
           "    p = _rmsnorm(c)\n"
           "    return {key: value for key, value in p.items() if key not in {'storage_rows', 'storage_columns', 'weight_offset'}} | {'bias_dtype': _DTYPE_IDS[bias.dtype]}\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, axes: tuple[int, ...] = (-1,), eps: float = 1e-5, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (LayerNorm(x, weight=weight, bias=bias, axes=axes, eps=eps) if dtype is None else Cast(LayerNorm(x, weight=weight, bias=bias, axes=axes, eps=eps), dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_layernorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_layernorm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
