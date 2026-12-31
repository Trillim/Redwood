typedef struct {
    unsigned int rows, width, x_type, residual_type, sum_type, weight_type, output_type, centered;
    float eps, weight_offset;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

enum { FP16 = 9, BF16, FP32 };

static inline float load(device const ushort *data, uint i, uint type) {
    if (type == FP32) return reinterpret_cast<device const float *>(data)[i];
    if (type == FP16) return float(as_type<half>(data[i]));
    return as_type<float>(uint(data[i]) << 16);
}

static inline float store(device ushort *data, uint i, uint type, float value) {
    if (type == FP32) {
        reinterpret_cast<device float *>(data)[i] = value;
        return value;
    }
    if (type == FP16) {
        half rounded = half(value);
        data[i] = as_type<ushort>(rounded);
        return float(rounded);
    }
    uint bits = as_type<uint>(value);
    ushort rounded = (bits & 0x7fffffffu) > 0x7f800000u
        ? ushort((bits >> 16) | 64)
        : ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
    data[i] = rounded;
    return as_type<float>(uint(rounded) << 16);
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
template<uint count>
kernel void vector_norm(
    device const ushort *x [[buffer(0)]], device const ushort *residual [[buffer(1)]],
    device const ushort *weight [[buffer(2)]], device ushort *updated [[buffer(4)]],
    device ushort *output [[buffer(5)]], constant Parameters &p [[buffer(6)]],
    uint2 row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 workers [[threads_per_threadgroup]]
) {
    size_t base = size_t(row.y) * p.width;
    x += base;
    residual += base;
    updated += base;
    output += base * (p.output_type == FP32 ? 2 : 1);
    threadgroup float partials[32];
    float4 v[count] = {}, w[count] = {};
    float sum = 0;
    for (uint k = 0; k < count; ++k) {
        uint i = tid + k * workers.x;
        if (i >= p.width / 4) break;
        ushort4 rounded = round_vector(read_bf16(x, i) + read_bf16(residual, i));
        reinterpret_cast<device packed_ushort4 *>(updated)[i] = rounded;
        v[k] = as_type<float4>(uint4(rounded) << 16);
        w[k] = p.weight_type == FP32 ? float4(reinterpret_cast<device const packed_float4 *>(weight)[i])
                                      : read_bf16(weight, i);
        sum += dot(v[k], v[k]);
    }
    sum = row_sum(sum, tid, workers.x, partials);
    for (uint k = 0; k < count; ++k) {
        uint i = tid + k * workers.x;
        if (i >= p.width / 4) break;
        float4 y = v[k] / sqrt(sum / float(p.width) + p.eps) * (w[k] + p.weight_offset);
        if (p.output_type == FP32) {
            reinterpret_cast<device packed_float4 *>(output)[i] = y;
        } else {
            reinterpret_cast<device packed_ushort4 *>(output)[i] = round_vector(y);
        }
    }
}

template [[host_name("vector_norm")]] kernel decltype(vector_norm<1>) vector_norm<1>;
template [[host_name("wide_norm")]] kernel decltype(vector_norm<2>) vector_norm<2>;

// One SIMD group keeps both reductions and the residual in registers.
kernel void layer_f32(
    device const float *x [[buffer(0)]], device const float *residual [[buffer(1)]],
    device const float *weight [[buffer(2)]], device const float *bias [[buffer(3)]],
    device float *updated [[buffer(4)]], device float *normalized [[buffer(5)]],
    constant Parameters &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint base = group.y * p.width + lane;
    uint count = p.width / 32;
    float y[8];
    float sum = 0;
    for (uint i = 0; i < count; ++i) {
        uint j = base + i * 32;
        y[i] = x[j] + residual[j];
        updated[j] = y[i];
        sum += y[i];
    }
    float mean = simd_sum(sum) / float(p.width);
    float squares = 0;
    for (uint i = 0; i < count; ++i) {
        y[i] -= mean;
        squares += y[i] * y[i];
    }
    float denominator = sqrt(simd_sum(squares) / float(p.width) + p.eps);
    for (uint i = 0; i < count; ++i) {
        uint j = i * 32;
        normalized[base + j] = y[i] / denominator * weight[lane + j] + bias[lane + j];
    }
}

kernel void residual_norm(
    device const ushort *x [[buffer(0)]],
    device const ushort *residual [[buffer(1)]],
    device const ushort *weight [[buffer(2)]],
    device const ushort *bias [[buffer(3)]],
    device ushort *updated [[buffer(4)]],
    device ushort *normalized [[buffer(5)]],
    constant Parameters &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]]
) {
    uint base = group.y * p.width;
    float sum = 0.0f;
    for (uint i = tid; i < p.width; i += size.x) {
        uint j = base + i;
        float value = load(x, j, p.x_type) + load(residual, j, p.residual_type);
        // The norm must consume the same rounded residual that the next layer reads.
        float y = store(updated, j, p.sum_type, value);
        sum += p.centered ? y : y * y;
    }
    float mean = 0.0f;
    threadgroup float means[8], squares[8];
    if (p.centered) {
        mean = row_sum(sum, tid, size.x, means) / float(p.width);
        sum = 0.0f;
        for (uint i = tid; i < p.width; i += size.x) {
            float y = load(updated, base + i, p.sum_type) - mean;
            sum += y * y;
        }
    }
    float variance = row_sum(sum, tid, size.x, squares) / float(p.width);
    float denominator = sqrt(variance + p.eps);
    for (uint i = tid; i < p.width; i += size.x) {
        float y = (load(updated, base + i, p.sum_type) - mean) / denominator;
        y *= load(weight, i, p.weight_type) + p.weight_offset;
        if (p.centered) y += load(bias, i, p.weight_type);
        store(normalized, base + i, p.output_type, y);
    }
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_residual_norm);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX - 256 || p->rows > UINT32_MAX / p->width ||
        !redwood_float(p->x_type) || !redwood_float(p->residual_type) ||
        !redwood_float(p->sum_type) || !redwood_float(p->weight_type) ||
        !redwood_float(p->output_type) || p->centered > 1 ||
        !isfinite(p->eps) || p->eps < 0 || !isfinite(p->weight_offset)) return REDWOOD_ERROR;
    size_t count = (size_t)p->rows * p->width;
    inputs[0] = count * redwood_itemsize(p->x_type);
    inputs[1] = count * redwood_itemsize(p->residual_type);
    inputs[2] = inputs[3] = p->width * redwood_itemsize(p->weight_type);
    outputs[0] = count * redwood_itemsize(p->sum_type);
    outputs[1] = count * redwood_itemsize(p->output_type);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    if (output > 1 || input > 1) return false;
    if (!p) return true;
    return (output ? p->output_type : p->sum_type) == (input ? p->residual_type : p->x_type);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_residual_norm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    if (p->width <= 256 && p->width % 32 == 0 && p->centered && !p->weight_offset && p->x_type == REDWOOD_FP32 && p->residual_type == REDWOOD_FP32 &&
        p->sum_type == REDWOOD_FP32 && p->weight_type == REDWOOD_FP32 && p->output_type == REDWOOD_FP32) {
        const RedwoodMetalGrid grid = {{32, p->rows, 1}, {32, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_residual_norm, "layer_f32", bindings, grid);
    }
    if (p->width <= 8192 && p->width % 4 == 0 &&
        !p->centered && p->x_type == REDWOOD_BF16 && p->residual_type == REDWOOD_BF16 &&
        p->sum_type == REDWOOD_BF16 && (p->output_type == REDWOOD_BF16 || p->output_type == REDWOOD_FP32) &&
        (p->weight_type == REDWOOD_BF16 || p->weight_type == REDWOOD_FP32)) {
        size_t block = p->width <= 4096 ? 128 : 256;
        size_t group = (p->width + block - 1) / block * 32;
        const char *name = p->width <= 4096 ? "vector_norm" : "wide_norm";
        const RedwoodMetalGrid grid = {{group, p->rows, 1}, {group, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_residual_norm, name, bindings, grid);
    }
    size_t threads = p->width <= 256 ? 32 : p->width <= 1024 ? 128 : 256;
    const RedwoodMetalGrid grid = {{threads, p->rows, 1}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_residual_norm, "residual_norm", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_residual_norm_rdl(void) {
    return "from redwood.rdl import DType, ResidualLayerNorm, ResidualRMSNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _DTYPE_IDS\n"
           "def pattern(x: Tensor, residual: Tensor, weight: Tensor, *, eps: float = 1e-6,\n"
           "            weight_offset: float = 0.0, dtype: DType | None = None):\n"
           "    return ResidualRMSNorm(x, residual, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "def layer(x: Tensor, residual: Tensor, weight: Tensor, bias: Tensor, *, eps: float = 1e-5):\n"
           "    return ResidualLayerNorm(x, residual, weight=weight, bias=bias, eps=eps)\n"
           "physical_inputs = ('x', 'residual', 'weight', 'weight')\n"
           "pattern_variants = {layer: ('x', 'residual', 'weight', 'bias')}\n"
           "def bind(c):\n"
           "    x, r, w = (c.inputs[k] for k in ('x', 'residual', 'weight'))\n"
           "    b = c.inputs.get('bias')\n"
           "    y, z = c.outputs\n"
           "    if not x.shape or any(v.shape != x.shape for v in (r, y, z)) or w.shape != x.shape[-1:]:\n"
           "        raise ValueError('requires matching rows and a channel vector')\n"
           "    if b is not None and (b.shape != w.shape or b.dtype != w.dtype):\n"
           "        raise ValueError('requires matching scale and bias')\n"
           "    for v in (*c.inputs.values(), y, z):\n"
           "        if v.dtype not in ('bf16', 'fp16', 'fp32') or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('requires contiguous floating point tensors')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], x_type=_DTYPE_IDS[x.dtype],\n"
           "                residual_type=_DTYPE_IDS[r.dtype], sum_type=_DTYPE_IDS[y.dtype],\n"
           "                weight_type=_DTYPE_IDS[w.dtype], output_type=_DTYPE_IDS[z.dtype], centered=int(b is not None),\n"
           "                eps=c.attrs['eps'], weight_offset=c.attrs.get('weight_offset', 0.0))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_residual_norm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"x_type", "uint32_t", offsetof(Parameters, x_type), NULL},
        {"residual_type", "uint32_t", offsetof(Parameters, residual_type), NULL},
        {"sum_type", "uint32_t", offsetof(Parameters, sum_type), NULL},
        {"weight_type", "uint32_t", offsetof(Parameters, weight_type), NULL},
        {"output_type", "uint32_t", offsetof(Parameters, output_type), NULL},
        {"centered", "uint32_t", offsetof(Parameters, centered), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 2, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_residual_norm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
