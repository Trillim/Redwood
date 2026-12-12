typedef struct {
    unsigned int tokens, width, outputs, groups;
    unsigned int input_type, output_type, binary, matrix_scale;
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

static void store(device uchar *p, size_t i, uint type, float value) {
    if (type == 0) {
        reinterpret_cast<device half *>(p)[i] = half(value);
    } else if (type == 1) {
        uint bits = as_type<uint>(value);
        uint rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
        if ((bits & 0x7fffffff) > 0x7f800000) rounded = (bits >> 16) | 64;
        reinterpret_cast<device ushort *>(p)[i] = ushort(rounded);
    } else {
        reinterpret_cast<device float *>(p)[i] = value;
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

static float4 signed_values(uchar4 bits, uint shift) {
    uchar4 symbols = bits >> shift;
    float4 signs = select(float4(-1), float4(1), (symbols & 2) != 0);
    return select(signs, float4(0), (symbols & 1) != 0);
}

// Each byte contains four ternary symbols spaced 32 positions apart.
template <uint Type, bool Binary, bool Matrix>
static float2 project_grouped(
    device const uchar *input, device const uchar *weight,
    constant Projection &p, uint n, uint row, uint lane
) {
    constexpr bool paired = !Binary && !Matrix;
    constexpr uint bytes = Binary ? 16 : 32;
    constexpr uint width = paired ? 64 : 32;
    auto scales = reinterpret_cast<device const ushort *>(weight + size_t(p.outputs) * p.groups * bytes);
    float gamma = Matrix ? *reinterpret_cast<device const float *>(scales) : 1.0f;
    if (!Matrix) scales += size_t(n) * p.groups;
    weight += size_t(n) * p.groups * bytes;
    uint2 invalid(0);
    float2 result(0);
    for (uint part = lane; part < p.width / 16; part += width) {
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
            for (uint j = 0; j < (paired ? 2 : 1); ++j) {
                // For an odd output count the last pair reads its only row twice.
                uint delta = min(j, p.outputs - n - 1) * p.groups;
                auto packed = reinterpret_cast<device const uchar4 *>(weight);
                uchar4 bits = packed[delta * 8 + part];
                uint word = as_type<uint>(bits);
                invalid[j] |= word & (word >> 1);
                float factor = Matrix ? gamma : as_type<float>(uint(scales[delta + part / 8]) << 16);
                float sum = dot(a, signed_values(bits, 6)) + dot(b, signed_values(bits, 4))
                          + dot(c, signed_values(bits, 2)) + dot(d, signed_values(bits, 0));
                result[j] += sum * factor;
            }
        }
    }
    // A packed 11 symbol is reserved. Check all codes once per dot product.
    return select(result, float2(NAN), (invalid & 0x55555555) != 0);
}

template <uint Type>
static float2 project_row(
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
    uint2 tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tid.x / 32;
    threadgroup float2 lower;
    float result = 0;
    if (!(p.width & 127)) {
        // Two SIMD groups split the dot products for two weight rows.
        // Each lane loads its activation fragment once for both projections.
        bool paired = !p.binary && !p.matrix_scale;
        uint first = paired ? (n & ~1u) : n;
        uint part = paired ? tid.x % 64 : lane;
        float2 pair;
        if (p.input_type == 0) pair = project_row<0>(input, weight, p, first, tid.y, part);
        else if (p.input_type == 1) pair = project_row<1>(input, weight, p, first, tid.y, part);
        else pair = project_row<2>(input, weight, p, first, tid.y, part);
        if (paired) {
            float2 reduced = simd_sum(pair);
            if (tid.x % 64 == 0) lower = reduced;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid.x % 64 == 32) {
                reduced += lower;
                size_t index = size_t(tid.y) * p.outputs + first;
                store(out, index, p.output_type, reduced.x);
                if (first + 1 < p.outputs) store(out, index + 1, p.output_type, reduced.y);
            }
            return;
        }
        result = pair.x;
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
    if (!lane) store(out, size_t(tid.y) * p.outputs + n, p.output_type, sum);
}

// Use 64 x 64 tiles with two 8-wide matrix multiplies per panel.
// The grouped ternary specialization has no partially filled weight blocks.
enum : uint { PanelStride = 20 };

template <uint Type, bool FullTernary>
static void matrix_tile(
    device const uchar *input, device const uchar *weight, device uchar *out,
    constant Projection &p, uint2 tile, uint tid, uint sg, uint lane,
    threadgroup float *a, threadgroup float *b
) {
    uint type = FullTernary ? Type : p.input_type;
    bool is_binary = !FullTernary && p.binary;
    auto scales = reinterpret_cast<device const ushort *>(
        weight + size_t(p.outputs) * p.groups * (is_binary ? 16 : 32));
    uint start_m = tile.y * 64, start_n = tile.x * 64;
    uint tm = (sg / 2) * 32, tn = (sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.width; k += 16) {
        #pragma clang loop unroll(full)
        for (uint line = tid / 4; line < 64; line += 32) {
            uint offset = tid % 4 * 4, m = start_m + line, n = start_n + line;
            float4 x(0), w(0);
            if (m < p.tokens) {
                size_t index = size_t(m) * p.width + k + offset;
                if (FullTernary || (p.width & 3) == 0) {
                    if (FullTernary || k + offset < p.width) x = load4(input, index / 4, type);
                } else {
                    for (uint i = 0; i < 4; ++i) {
                        if (k + offset + i < p.width) x[i] = load(input, index + i, type);
                    }
                }
            }
            if (n < p.outputs) {
                size_t block = size_t(n) * p.groups + k / 128;
                if (is_binary) {
                    uint bits = weight[16 * block + (k % 128 + offset) / 8];
                    w = binary(bits << (offset % 8));
                } else {
                    auto packed = reinterpret_cast<device const uchar4 *>(weight);
                    uint4 bits = uint4(packed[8 * block + (k % 32 + offset) / 4]);
                    w = ternary(bits, 6 - (k % 128 / 32) * 2);
                }
                w *= FullTernary ? as_type<float>(uint(scales[block]) << 16) : scale(scales, block, p);
                if (!FullTernary && k + offset + 4 > p.width) {
                    w = select(w, float4(0), k + offset + uint4(0, 1, 2, 3) >= p.width);
                }
            }
            *reinterpret_cast<threadgroup float4 *>(a + line * PanelStride + offset) = x;
            *reinterpret_cast<threadgroup float4 *>(b + line * PanelStride + offset) = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint inner = 0; inner < 16; inner += 8) {
            simdgroup_float8x8 y[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(y[j], b + (tn + j * 8) * PanelStride + inner, PanelStride, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 x;
                simdgroup_load(x, a + (tm + i * 8) * PanelStride + inner, PanelStride);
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
                store(out, dst, p.output_type, values[0]);
                if (n + 1 < p.outputs) store(out, dst + 1, p.output_type, values[1]);
            }
        }
    }
}

kernel void project_matrix(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Projection &p [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    alignas(16) threadgroup float a[64 * PanelStride], b[64 * PanelStride];
    bool full = !p.binary && !p.matrix_scale && !(p.width & 127);
    if (full && p.input_type == 0) matrix_tile<0, true>(input, weight, out, p, tile, tid, sg, lane, a, b);
    else if (full && p.input_type == 1) matrix_tile<1, true>(input, weight, out, p, tile, tid, sg, lane, a, b);
    else matrix_tile<2, false>(input, weight, out, p, tile, tid, sg, lane, a, b);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_auto_binary_ternary_linear);

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype, input_dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if ((p->weight_dtype != REDWOOD_GRP_BINARY && p->weight_dtype != REDWOOD_GRP_TERNARY &&
         p->weight_dtype != REDWOOD_MAT_TERNARY) ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        !p->width || p->width > UINT32_MAX - 127 || p->tokens > UINT32_MAX - 63 ||
        p->outputs > UINT32_MAX / 32 - 1 ||
        p->tokens > SIZE_MAX / p->width / redwood_itemsize(p->input_dtype) ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width * redwood_itemsize(p->input_dtype);
    outputs[0] = p->tokens * p->outputs * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_auto_binary_ternary_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    const Projection layout = {
        p->tokens, p->width, p->outputs, (p->width + 127) / 128,
        p->input_dtype - REDWOOD_FP16, p->output_dtype - REDWOOD_FP16,
        p->weight_dtype == REDWOOD_GRP_BINARY, p->weight_dtype == REDWOOD_MAT_TERNARY
    };
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    if (p->tokens < 8) {
        size_t columns = p->outputs;
        if (!layout.binary && !layout.matrix_scale && !(p->width & 127)) columns += columns % 2;
        const RedwoodMetalGrid grid = {{columns * 32, p->tokens, 1}, {64, 1, 1}};
        return REDWOOD_METAL_DISPATCH(
            context, redwood_metal_auto_binary_ternary_linear, "project_vector", bindings, grid
        );
    }
    const RedwoodMetalGrid grid = {
        {((p->outputs + 63) / 64) * 128, (p->tokens + 63) / 64, 1}, {128, 1, 1}
    };
    return REDWOOD_METAL_DISPATCH(
        context, redwood_metal_auto_binary_ternary_linear, "project_matrix", bindings, grid
    );
}

REDWOOD_KERNEL const char *redwood_metal_auto_binary_ternary_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, output = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    packed = {'grp_binary', 'grp_ternary', 'mat_ternary'}\n"
           "    floating = {'fp16', 'bf16', 'fp32'}\n"
           "    if weight.dtype not in packed or x.dtype not in floating or output.dtype not in floating:\n"
           "        raise ValueError('requires binary or ternary weights and floating activations')\n"
           "    for tensor in (x, weight):\n"
           "        if (tensor.strides or _contiguous_strides(tensor.shape)) != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    p = _linear(context)\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'],\n"
           "                weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'], input_dtype=p['a_dtype'])\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating linear projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_auto_binary_ternary_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
    };
    static const size_t inputs[] = {2, 4}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 2, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_auto_binary_ternary_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
