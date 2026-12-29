typedef struct {
    unsigned int tokens, width, outputs, groups;
    unsigned int input_type, output_type, binary, matrix_scale, residual;
} Projection;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static float load(device const uchar *p, size_t i, uint type) {
    if (type == 0) return reinterpret_cast<device const half *>(p)[i];
    if (type == 1) return as_type<float>(uint(reinterpret_cast<device const ushort *>(p)[i]) << 16);
    return reinterpret_cast<device const float *>(p)[i];
}

static float4 load4(device const uchar *p, size_t i, uint type) {
    if (type == 0) return float4(reinterpret_cast<device const packed_half4 *>(p)[i]);
    if (type == 1) {
        ushort4 bits = reinterpret_cast<device const packed_ushort4 *>(p)[i];
        return as_type<float4>(uint4(bits) << 16);
    }
    return reinterpret_cast<device const packed_float4 *>(p)[i];
}

static ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffff) > 0x7f800000) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

static void store(
    device uchar *out, device const uchar *residual, size_t i, constant Projection &p, float value
) {
    // The graph casts the projection before the residual addition.
    if (p.output_type == 0) {
        half result = half(value);
        if (p.residual) result = half(load(residual, i, 0) + float(result));
        reinterpret_cast<device half *>(out)[i] = result;
    } else if (p.output_type == 1) {
        ushort result = bf16(value);
        if (p.residual) result = bf16(load(residual, i, 1) + as_type<float>(uint(result) << 16));
        reinterpret_cast<device ushort *>(out)[i] = result;
    } else {
        reinterpret_cast<device float *>(out)[i] = value;
    }
}

static float scale(device const ushort *scales, size_t block, constant Projection &p) {
    if (p.matrix_scale) return *reinterpret_cast<device const float *>(scales);
    return as_type<float>(uint(scales[block]) << 16);
}

static float4 ternary(uint4 bits, uint shift) {
    uint4 codes = (bits >> shift) & 3;
    return select(float4(codes) - 1.0f, float4(NAN), codes == 3);
}

static float4 binary(uint bits) {
    return float4((uint4(bits) >> uint4(7, 6, 5, 4)) & 1) * 2.0f - 1.0f;
}

// Flipping the low bit maps 00/01/10 to 01/00/11. Placed at the top
// of a half these are exactly +2, 0 and -2. Decode two symbols per shift.
template <uint Type>
static float4 signed_values(uchar4 bits, uint shift) {
    uint word = as_type<uint>(bits) ^ 0x55555555;
    uint even = (word << (14 - shift)) & 0xc000c000;
    uint odd = (word << (6 - shift)) & 0xc000c000;
    half4 values = half4(as_type<half2>(even), as_type<half2>(odd)).xzyw;
    // Only FP16 activations have enough FP32 headroom to normalize after the dot product.
    return float4(Type == 0 ? values : values * -0.5h);
}

// Each byte contains four ternary symbols spaced 32 positions apart.
template <uint Type, bool Binary, bool Matrix>
static float4 project_grouped(
    device const uchar *input, device const uchar *weight,
    constant Projection &p, uint n, uint row, uint lane
) {
    constexpr bool grouped = !Binary && !Matrix;
    constexpr uint bytes = Binary ? 16 : 32;
    uint lanes = grouped && p.width >= 4096 ? 64 : 32;
    constexpr uint columns = grouped ? 2 : 1;
    auto scales = reinterpret_cast<device const ushort *>(weight + size_t(p.outputs) * p.groups * bytes);
    float gamma = Matrix ? *reinterpret_cast<device const float *>(scales) : 1.0f;
    if (!Matrix) scales += size_t(n) * p.groups;
    weight += size_t(n) * p.groups * bytes;
    uint4 invalid(0);
    float4 result(0);
    for (uint part = lane; part < p.width / 16; part += lanes) {
        size_t src = size_t(row) * (p.width / 4)
                   + (Binary ? part * 4 : (part / 8) * 32 + part % 8);
        constexpr uint stride = Binary ? 1 : 8;
        float4 a = load4(input, src, Type);
        float4 b = load4(input, src + stride, Type);
        float4 c = load4(input, src + 2 * stride, Type);
        float4 d = load4(input, src + 3 * stride, Type);
        if (Binary) {
            float total = dot(a + b + c + d, float4(1));
            float factor = as_type<float>(uint(scales[part / 8]) << 16);
            constexpr float4 high(1.0f / 64, 1.0f / 32, 1.0f / 16, 1.0f / 8);
            constexpr float4 low(1.0f / 4, 1.0f / 2, 1.0f, 2.0f);
            const uint4 upper(128, 64, 32, 16), lower(8, 4, 2, 1);
            uint bits = reinterpret_cast<device const ushort *>(weight)[part];
            float sum = dot(a * high, float4(uint4(bits) & upper))
                      + dot(b * low, float4(uint4(bits) & lower))
                      + dot(c * high, float4(uint4(bits >> 8) & upper))
                      + dot(d * low, float4(uint4(bits >> 8) & lower));
            result.x += (sum - total) * factor;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < columns; ++j) {
                // An incomplete output tile repeats the last valid row.
                uint delta = min(j, p.outputs - n - 1) * p.groups;
                auto packed = reinterpret_cast<device const uchar4 *>(weight);
                uchar4 bits = packed[delta * 8 + part];
                uint word = as_type<uint>(bits);
                invalid[j] |= word & (word >> 1);
                float factor = Matrix ? gamma : as_type<float>(uint(scales[delta + part / 8]) << 16);
                float sum = dot(a, signed_values<Type>(bits, 6)) + dot(b, signed_values<Type>(bits, 4))
                          + dot(c, signed_values<Type>(bits, 2)) + dot(d, signed_values<Type>(bits, 0));
                result[j] += (Type == 0 ? sum * -0.5f : sum) * factor;
            }
        }
    }
    // A packed 11 symbol is reserved. Check all codes once per dot product.
    return select(result, float4(NAN), (invalid & 0x55555555) != 0);
}

template <uint Type>
static float4 project_row(
    device const uchar *input, device const uchar *weight,
    constant Projection &p, uint n, uint row, uint lane
) {
    if (p.binary) return project_grouped<Type, true, false>(input, weight, p, n, row, lane);
    if (p.matrix_scale) return project_grouped<Type, false, true>(input, weight, p, n, row, lane);
    return project_grouped<Type, false, false>(input, weight, p, n, row, lane);
}

kernel void project_vector(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Projection &p [[buffer(3)]],
    device const uchar *residual [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 partial;
    uint n = tid.x / 32;
    float result = 0;
    if (!(p.width & 127)) {
        bool grouped = !p.binary && !p.matrix_scale;
        // Share long grouped reductions between the two SIMD groups.
        bool wide = grouped && p.width >= 4096;
        uint first = wide ? n / 2 * 2 : grouped ? n * 2 : n;
        if (wide) lane = tid.x % 64;
        float4 sums;
        if (p.input_type == 0) sums = project_row<0>(input, weight, p, first, tid.y, lane);
        else if (p.input_type == 1) sums = project_row<1>(input, weight, p, first, tid.y, lane);
        else sums = project_row<2>(input, weight, p, first, tid.y, lane);
        if (grouped) {
            float4 reduced = simd_sum(sums);
            if (wide) {
                if (lane == 32) partial = reduced.xy;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0) reduced.xy += partial;
            }
            if (lane == 0) {
                size_t index = size_t(tid.y) * p.outputs + first;
                for (uint j = 0; j < 2; ++j) {
                    if (first + j < p.outputs) store(out, residual, index + j, p, reduced[j]);
                }
            }
            return;
        }
        result = sums.x;
    } else {
        size_t base = size_t(tid.y) * p.width;
        auto scales = reinterpret_cast<device const ushort *>(
            weight + size_t(p.outputs) * p.groups * (p.binary ? 16 : 32));
        for (uint k = lane; k < p.width; k += 32) {
            float x = load(input, base + k, p.input_type);
            size_t block = size_t(n) * p.groups + k / 128;
            float code;
            if (p.binary) {
                uint bits = weight[16 * block + k % 128 / 8];
                code = float((bits >> (7 - k % 8)) & 1) * 2.0f - 1.0f;
            } else {
                uint bits = weight[32 * block + k % 32];
                uint symbol = (bits >> (6 - 2 * (k % 128 / 32))) & 3;
                code = symbol == 3 ? NAN : float(symbol) - 1.0f;
            }
            result += x * code * scale(scales, block, p);
        }
    }
    float sum = simd_sum(result);
    if (!lane) store(out, residual, size_t(tid.y) * p.outputs + n, p, sum);
}

// A threadgroup projects a 64 x 64 tile, with one 32 x 32 quadrant per SIMD group.
enum : uint { Depth = 32 };

template <typename A, typename W>
static void matrix_tile(
    device const uchar *input, device const uchar *weight, device uchar *out,
    device const uchar *residual, constant Projection &p, uint2 tile, uint tid, uint sg, uint lane,
    threadgroup A *a, threadgroup W *b
) {
    auto scales = reinterpret_cast<device const ushort *>(
        weight + size_t(p.outputs) * p.groups * (p.binary ? 16 : 32));
    uint start_m = tile.y * 64, start_n = tile.x * 64;
    uint line = tid / 2, offset = tid % 2 * (Depth / 2);
    uint m_row = min(start_m + line, p.tokens - 1), n_row = min(start_n + line, p.outputs - 1);
    uint tm = (sg / 2) * 32, tn = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.width; k += Depth) {
        size_t block = size_t(n_row) * p.groups + k / 128;
        #pragma clang loop unroll(full)
        for (uint d = offset; d < offset + Depth / 2; d += 4) {
            size_t index = size_t(m_row) * p.width + k + d;
            uint dst = line * Depth + d;
            if (sizeof(W) == 2) {
                // Full ternary groups have four 32-wide panels sharing the same bytes.
                if (sizeof(A) == 2) {
                    *reinterpret_cast<threadgroup ushort4 *>(a + dst) =
                        reinterpret_cast<device const packed_ushort4 *>(input)[index / 4];
                } else {
                    *reinterpret_cast<threadgroup float4 *>(a + dst) =
                        reinterpret_cast<device const packed_float4 *>(input)[index / 4];
                }
                auto bytes = reinterpret_cast<device const uchar4 *>(weight);
                uchar4 bits = bytes[8 * block + d / 4];
                ushort4 codes = ushort4((bits >> (6 - (k / 32 % 4) * 2)) & 3);
                ushort4 amp(scales[block]);
                ushort4 w = select(amp, amp ^ 0x8000, codes == 0);
                w = select(w, ushort4(0), codes == 1);
                w = select(w, ushort4(0x7fc0), codes == 3);
                *reinterpret_cast<threadgroup ushort4 *>(b + dst) = w;
            } else {
                float4 x(0), w;
                if (!(p.width & 3)) {
                    if (k + d < p.width) x = load4(input, index / 4, p.input_type);
                } else {
                    for (uint i = 0; i < 4; ++i) {
                        if (k + d + i < p.width) x[i] = load(input, index + i, p.input_type);
                    }
                }
                if (p.binary) {
                    uint bits = weight[16 * block + (k % 128 + d) / 8];
                    w = binary(bits << (d % 8));
                } else {
                    auto packed = reinterpret_cast<device const uchar4 *>(weight);
                    w = ternary(uint4(packed[8 * block + d / 4]), 6 - (k / 32 % 4) * 2);
                }
                w *= scale(scales, block, p);
                if (k + d + 4 > p.width) {
                    w = select(w, float4(0), k + d + uint4(0, 1, 2, 3) >= p.width);
                }
                *reinterpret_cast<threadgroup float4 *>(a + dst) = x;
                *reinterpret_cast<threadgroup float4 *>(b + dst) = w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint inner = 0; inner < Depth; inner += 8) {
            simdgroup_matrix<W, 8, 8> y[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(y[j], b + (tn + j * 8) * Depth + inner, Depth, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_matrix<A, 8, 8> x;
                simdgroup_load(x, a + (tm + i * 8) * Depth + inner, Depth);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], x, y[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Each Apple SIMD lane owns two adjacent elements of an 8x8 fragment.
    uint row = start_m + tm + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = start_n + tn + ((lane & 8) >> 1) + ((lane & 1) << 1);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        uint m = row + i * 8;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            uint n = col + j * 8;
            if (m < p.tokens && n < p.outputs) {
                thread auto &values = acc[i][j].thread_elements();
                size_t dst = size_t(m) * p.outputs + n;
                store(out, residual, dst, p, values[0]);
                if (n + 1 < p.outputs) store(out, residual, dst + 1, p, values[1]);
            }
        }
    }
}

kernel void project_matrix(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Projection &p [[buffer(3)]],
    device const uchar *residual [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float a[64 * Depth];
    alignas(16) threadgroup float b[64 * Depth];
    matrix_tile(input, weight, out, residual, p, tile, tid, sg, lane, a, b);
}

kernel void project_ternary_matrix(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Projection &p [[buffer(3)]],
    device const uchar *residual [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float a[64 * Depth];
    alignas(16) threadgroup bfloat b[64 * Depth];
    if (p.input_type == 0) {
        matrix_tile(input, weight, out, residual, p, tile, tid, sg, lane, reinterpret_cast<threadgroup half *>(a), b);
    } else if (p.input_type == 1) {
        matrix_tile(input, weight, out, residual, p, tile, tid, sg, lane, reinterpret_cast<threadgroup bfloat *>(a), b);
    } else {
        matrix_tile(input, weight, out, residual, p, tile, tid, sg, lane, a, b);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_auto_binary_ternary_linear_bf16);

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype, input_dtype, residual;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if ((p->weight_dtype != REDWOOD_GRP_BINARY && p->weight_dtype != REDWOOD_GRP_TERNARY &&
         p->weight_dtype != REDWOOD_MAT_TERNARY) ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        p->residual > 1 || (p->residual && p->output_dtype == REDWOOD_FP32) ||
        !p->width || p->width > UINT32_MAX - 127 || p->tokens > UINT32_MAX - 63 ||
        p->outputs > UINT32_MAX / 32 - 1 ||
        p->tokens > SIZE_MAX / p->width / redwood_itemsize(p->input_dtype) ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width * redwood_itemsize(p->input_dtype);
    outputs[0] = p->tokens * p->outputs * redwood_itemsize(p->output_dtype);
    inputs[2] = p->residual ? outputs[0] : inputs[0];
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_auto_binary_ternary_linear_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    const Projection layout = {
        p->tokens, p->width, p->outputs, (p->width + 127) / 128,
        p->input_dtype - REDWOOD_FP16, p->output_dtype - REDWOOD_FP16,
        p->weight_dtype == REDWOOD_GRP_BINARY, p->weight_dtype == REDWOOD_MAT_TERNARY, p->residual
    };
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}, {inputs[2], 0}
    };
    const bool full_ternary = !layout.binary && !layout.matrix_scale && !(p->width & 127);
    if (p->tokens < 8) {
        const size_t columns = 2;
        size_t lanes = p->width >= 4096 ? 64 : 32;
        size_t threads = full_ternary ? (p->outputs + columns - 1) / columns * lanes : p->outputs * 32;
        const RedwoodMetalGrid grid = {{threads, p->tokens, 1}, {64, 1, 1}};
        return REDWOOD_METAL_DISPATCH(
            context, redwood_metal_auto_binary_ternary_linear_bf16, "project_vector", bindings, grid
        );
    }
    const RedwoodMetalGrid grid = {
        {((p->outputs + 63) / 64) * 128, (p->tokens + 63) / 64, 1}, {128, 1, 1}
    };
    const char *entry = full_ternary ? "project_ternary_matrix" : "project_matrix";
    return REDWOOD_METAL_DISPATCH(
        context, redwood_metal_auto_binary_ternary_linear_bf16, entry, bindings, grid
    );
}

REDWOOD_KERNEL const char *redwood_metal_auto_binary_ternary_linear_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, output = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    packed = {'grp_binary', 'grp_ternary', 'mat_ternary'}\n"
           "    floating = {'fp16', 'bf16', 'fp32'}\n"
           "    if weight.dtype not in packed or x.dtype not in floating or output.dtype not in floating:\n"
           "        raise ValueError('requires binary or ternary weights and floating activations')\n"
           "    residual = context.inputs.get('residual')\n"
           "    if residual is not None:\n"
           "        if residual.dtype not in ('bf16', 'fp16') or residual.dtype != output.dtype or context.attrs['dtype'] != output.dtype:\n"
           "            raise ValueError('requires a matching BF16 or FP16 residual')\n"
           "        if residual.shape != output.shape or output.shape != x.shape[:-1] + weight.shape[:1]:\n"
           "            raise ValueError('requires an unbroadcast residual')\n"
           "    for tensor in (*context.inputs.values(), output):\n"
           "        if (tensor.strides or _contiguous_strides(tensor.shape)) != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    p = _linear(context)\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'],\n"
           "                weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'], input_dtype=p['a_dtype'],\n"
           "                residual=int(residual is not None))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating linear projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "\n"
           "def with_residual(x: Tensor, weight: Tensor, residual: Tensor, *, dtype) -> tuple[Tensor, ...]:\n"
           "    if dtype not in ('bf16', 'fp16'):\n"
           "        raise ValueError('requires a BF16 or FP16 projection cast')\n"
           "    return (Add(residual, Cast(Linear(x, weight), dtype)),)\n"
           "\n"
           "physical_inputs = ('x', 'weight', 'x')\n"
           "pattern_variants = {with_residual: ('x', 'weight', 'residual')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_auto_binary_ternary_linear_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"residual", "uint32_t", offsetof(Parameters, residual), NULL},
    };
    static const size_t inputs[] = {4, 4, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 3, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_auto_binary_ternary_linear_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
