#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    size_t row_stride;
    size_t column_stride;
    unsigned int input_dtype;
    unsigned int weight_dtype;
    unsigned int output_dtype;
    unsigned int residual;
    float eps;
    float weight_offset;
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

static inline float4 read_bf16(device const ushort *x, uint i) {
    ushort4 value = reinterpret_cast<device const packed_ushort4 *>(x)[i];
    return as_type<float4>(uint4(value) << 16);
}

static inline ushort4 round_vector(float4 x) {
    uint4 bits = as_type<uint4>(x);
    uint4 rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    return ushort4(select(rounded, bits | 0x400000u, (bits & 0x7fffffffu) > 0x7f800000u) >> 16);
}

// Keep the activations live across the reduction.
kernel void vector_norm(
    device const ushort *x [[buffer(0)]], device const ushort *weight [[buffer(1)]],
    device const ushort *residual [[buffer(2)]],
    device ushort *output [[buffer(3)]], constant Parameters &p [[buffer(4)]],
    uint2 row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 workers [[threads_per_threadgroup]]
) {
    x += size_t(row.y) * p.row_stride;
    output += size_t(row.y) * p.width;
    threadgroup float partials[32];
    float4 v = 0, w = 0;
    if (tid < p.width / 4) {
        v = read_bf16(x, tid);
        w = p.weight_dtype == FP32 ? float4(reinterpret_cast<device const packed_float4 *>(weight)[tid])
                                   : p.weight_dtype == FP16 ? float4(reinterpret_cast<device const packed_half4 *>(weight)[tid])
                                   : read_bf16(weight, tid);
    }
    float sum = row_sum(dot(v, v), tid, workers.x, partials);
    if (tid < p.width / 4) {
        float4 y = v / sqrt(sum / float(p.width) + p.eps) * (w + p.weight_offset);
        if (p.residual) {
            float4 r = read_bf16(residual + size_t(row.y) * p.width, tid);
            y = r + as_type<float4>(uint4(round_vector(y)) << 16);
        }
        reinterpret_cast<device packed_ushort4 *>(output)[tid] = round_vector(y);
    }
}

// Two vectors per lane cover wider rows without rereading the input.
kernel void norm_half(
    device const half *x [[buffer(0)]], device const packed_float4 *weight [[buffer(1)]],
    device half *output [[buffer(3)]], constant Parameters &p [[buffer(4)]],
    uint2 row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint2 workers [[threads_per_threadgroup]]
) {
    auto src = reinterpret_cast<device const packed_half4 *>(x + size_t(row.y) * p.row_stride);
    auto dst = reinterpret_cast<device packed_half4 *>(output + size_t(row.y) * p.width);
    uint width = uint(p.width) / 4;
    float4 values[2], weights[2];
    threadgroup float partials[32];
    float sum = 0;
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        uint i = tid + workers.x * j;
        values[j] = i < width ? float4(src[i]) : float4(0);
        weights[j] = i < width ? float4(weight[i]) : float4(0);
        sum += dot(values[j], values[j]);
    }
    float scale = sqrt(row_sum(sum, tid, workers.x, partials) / float(p.width) + p.eps);
    #pragma unroll
    for (uint j = 0; j < 2; ++j) {
        uint i = tid + workers.x * j;
        if (i < width) dst[i] = half4(values[j] / scale * (weights[j] + p.weight_offset));
    }
}

// Nonzero dtype selects contiguous rows with BF16 weights and output.
template<uint dtype = 0, typename Index = size_t>
kernel void normalize(
    device const ushort *input [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device const ushort *residual [[buffer(2)]],
    device ushort *output [[buffer(3)]],
    constant Parameters &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group_size [[threads_per_threadgroup]]
) {
    uint threads = group_size.x;
    Index offset = group.y * Index(p.width);
    size_t start = group.y * p.row_stride;
    threadgroup float squares[8];
    float sum = 0.0f;
    for (Index i = tid; i < p.width; i += threads) {
        Index index = dtype ? offset + i : start + i * p.column_stride;
        float x = load(input, index, dtype ? dtype : p.input_dtype);
        sum += x * x;
    }
    sum = row_sum(sum, tid, threads, squares);
    float denominator = sqrt(sum / float(p.width) + p.eps);
    for (Index i = tid; i < p.width; i += threads) {
        Index index = dtype ? offset + i : start + i * p.column_stride;
        float x = load(input, index, dtype ? dtype : p.input_dtype);
        float value = x / denominator;
        value *= load(weight, i, dtype ? BF16 : p.weight_dtype) + p.weight_offset;
        if (!dtype && p.residual) {
            // The graph rounds RMSNorm to BF16 before adding the residual.
            value = load(residual, offset + i, BF16) + as_type<float>(uint(to_bf16(value)) << 16);
        }
        store(output, offset + i, value, dtype ? BF16 : p.output_dtype);
    }
}

template [[host_name("normalize")]] kernel decltype(normalize<>) normalize<>;
template [[host_name("norm_bf16")]] kernel decltype(normalize<BF16, uint>) normalize<BF16, uint>;
template [[host_name("norm_mixed")]] kernel decltype(normalize<FP32, uint>) normalize<FP32, uint>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_rmsnorm);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX / p->width ||
        !isfinite(p->eps) || p->eps < 0.0f || !isfinite(p->weight_offset) || p->residual > 1 ||
        !redwood_float(p->input_dtype) || !redwood_float(p->weight_dtype) ||
        !redwood_float(p->output_dtype) || (p->residual && p->output_dtype != REDWOOD_BF16)) {
        return REDWOOD_ERROR;
    }
    const size_t shape[] = {p->rows, p->width};
    const size_t strides[] = {p->row_stride, p->column_stride};
    size_t span;
    if (!redwood_span(2, shape, strides, &span) || span > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = p->width * redwood_itemsize(p->weight_dtype);
    outputs[0] = p->rows * p->width * redwood_itemsize(p->output_dtype);
    inputs[2] = p->residual ? outputs[0] : inputs[1];
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || (p->input_dtype == p->output_dtype &&
           p->column_stride == 1 && p->row_stride == p->width));
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rmsnorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    if (p->width <= 8192 && p->width % 4 == 0 && p->column_stride == 1 &&
        p->input_dtype == REDWOOD_FP16 && p->output_dtype == REDWOOD_FP16 && p->weight_dtype == REDWOOD_FP32) {
        size_t group = (p->width + 255) / 256 * 32;
        const RedwoodMetalGrid grid = {{group, p->rows, 1}, {group, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm, "norm_half", bindings, grid);
    }
    if (p->width <= 4096 && p->width % 4 == 0 &&
        p->column_stride == 1 && p->input_dtype == REDWOOD_BF16 &&
        p->output_dtype == REDWOOD_BF16 &&
        (p->weight_dtype == REDWOOD_BF16 || p->weight_dtype == REDWOOD_FP16 || p->weight_dtype == REDWOOD_FP32)) {
        size_t group = (p->width + 127) / 128 * 32;
        const RedwoodMetalGrid grid = {{group, p->rows, 1}, {group, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm, "vector_norm", bindings, grid);
    }
    size_t threads = p->width <= 256 ? 32 : p->width <= 1024 ? 128 : 256;
    const RedwoodMetalGrid grid = {{threads, p->rows, 1}, {threads, 1, 1}};
    const char *entry = "normalize";
    if (!p->residual && p->width <= UINT32_MAX - threads && p->input_dtype != REDWOOD_FP16 &&
        p->weight_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 &&
        p->row_stride == p->width && p->column_stride == 1) {
        entry = p->input_dtype == REDWOOD_FP32 ? "norm_mixed" : "norm_bf16";
    }
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rmsnorm_rdl(void) {
    return "from redwood.rdl import Add, DType, RMSNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _expression\n"
           "def bind(c):\n"
           "    x, weight, output = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    if not x.shape or weight.shape != x.shape[-1:] or x.shape != output.shape:\n"
           "        raise ValueError('RMSNorm requires a matching channel vector')\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (x, weight, output)):\n"
           "        raise ValueError('RMSNorm requires floating tensors')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (weight, output)):\n"
           "        raise ValueError('RMSNorm requires contiguous weights and output')\n"
           "    residual = c.inputs.get('residual')\n"
           "    if residual is not None and (residual.dtype != 'bf16' or residual.shape != x.shape or\n"
           "            (residual.strides and residual.strides != _contiguous_strides(residual.shape))):\n"
           "        raise ValueError('RMSNorm requires a contiguous BF16 residual with matching shape')\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    axes = [(d, s) for d, s in zip(x.shape[:-1], strides[:-1]) if d.op != 'const' or d.value != 1]\n"
           "    row_stride = axes[-1][1] if axes else x.shape[-1]\n"
           "    expected = row_stride\n"
           "    for dimension, stride in reversed(axes):\n"
           "        if stride != expected:\n"
           "            raise ValueError('RMSNorm rows must flatten regularly')\n"
           "        expected = _expression('mul', expected, dimension)\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], row_stride=row_stride,\n"
           "                column_stride=strides[-1], input_dtype=_DTYPE_IDS[x.dtype],\n"
           "                weight_dtype=_DTYPE_IDS[weight.dtype], output_dtype=_DTYPE_IDS[output.dtype],\n"
           "                residual=int(residual is not None),\n"
           "                eps=float(c.attrs.get('eps', 1e-6)), weight_offset=float(c.attrs.get('weight_offset', 0.0)))\n"
           "def pattern(x: Tensor, weight: Tensor, *, eps: float = 1e-6, weight_offset: float = 0.0, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype),)\n"
           "def with_residual(x: Tensor, weight: Tensor, residual: Tensor, *, eps: float,\n"
           "                  weight_offset: float = 0.0) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype='bf16')\n"
           "    return (Add(residual, y),)\n"
           "physical_inputs = ('x', 'weight', 'weight')\n"
           "pattern_variants = {with_residual: ('x', 'weight', 'residual')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rmsnorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"row_stride", "size_t", offsetof(Parameters, row_stride), NULL},
        {"column_stride", "size_t", offsetof(Parameters, column_stride), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"residual", "uint32_t", offsetof(Parameters, residual), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rmsnorm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
