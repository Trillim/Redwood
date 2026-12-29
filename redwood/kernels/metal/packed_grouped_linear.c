enum { COMPACT = 2 };

typedef struct {
    unsigned int rows, width, outputs, padded;
    unsigned int input_dtype, weight_dtype, output_dtype, bias_dtype;
    unsigned int groups, group_width, group_bytes, quantize;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { BF16 = 10, FP32, ROW_INT8, GRP_INT8 = 14, GRP_INT4, GRP_INT5, DUBGRP_INT6, MXFP4 = 20 };

static inline float load_value(device const uchar *data, size_t i, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[i];
    if (dtype == BF16) return as_type<float>(uint(reinterpret_cast<device const ushort *>(data)[i]) << 16);
    return float(reinterpret_cast<device const half *>(data)[i]);
}

static inline void store_value(device uchar *output, size_t i, uint dtype, float value) {
    if (dtype == FP32) {
        reinterpret_cast<device float *>(output)[i] = value;
    } else if (dtype == BF16) {
        uint bits = as_type<uint>(value);
        uint rounded = (bits & 0x7fffffffu) > 0x7f800000u ?
            bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
        reinterpret_cast<device ushort *>(output)[i] = ushort(rounded >> 16);
    } else {
        reinterpret_cast<device half *>(output)[i] = half(value);
    }
}

static inline float refined_divide(float a, float b) {
    float q = precise::divide(a, b);
    return fma(fma(-b, q, a), precise::divide(1.0f, b), q);
}

static inline float4 activation(device const uchar *input, size_t i, uint dtype) {
    if (dtype == FP32) return float4(reinterpret_cast<device const packed_float4 *>(input)[i]);
    ushort4 raw = ushort4(reinterpret_cast<device const packed_ushort4 *>(input)[i]);
    return dtype == BF16 ? as_type<float4>(uint4(raw) << 16) : float4(as_type<half4>(raw));
}

// Shift small operands into FP16 range. Accumulation remains FP32.
constant constexpr float panel_scale = 64.0f;

// Eight lanes round one group. As in the scalar implementation, a single
// unrepresentable scale disables activation rounding for the entire row.
kernel void prepare_groups(
    device const uchar *input [[buffer(0)]], device float4 *x [[buffer(1)]],
    constant Layout &p [[buffer(2)]], uint2 pos [[thread_position_in_grid]],
    uint2 workers [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint width = p.width / 4;
    size_t row = size_t(pos.y) * width;
    // Store the scaled FP16 panel once. The group steps after it allow
    // reconstruction from the original input if an operand overflows.
    bool compact = p.quantize == COMPACT;
    auto steps = reinterpret_cast<device float *>(x) + size_t(p.rows) * width * 2;
    bool invalid = false;
    for (uint j = pos.x; j < width; j += workers.x) {
        float4 v = activation(input, row + j, p.input_dtype);
        invalid |= any((as_type<uint4>(v) & 0x7f800000u) == 0x7f800000u);
        float4 m = abs(v);
        float peak = max(max(m.x, m.y), max(m.z, m.w));
        peak = max(peak, simd_shuffle_xor(peak, 1));
        peak = max(peak, simd_shuffle_xor(peak, 2));
        peak = max(peak, simd_shuffle_xor(peak, 4));
        float step = refined_divide(peak, 127.0f);
        float scale = float(half(step));
        invalid |= (peak != 0 && scale == 0) || step > 65504.0f;
        if (scale != 0 && step <= 65504.0f) v = rint(v * refined_divide(1.0f, step)) * scale;
        if (compact) {
            reinterpret_cast<device half4 *>(x)[row + j] = half4(v * panel_scale);
            if (!(j % 8)) steps[(row + j) / 8] = step;
        } else x[row + j] = v;
    }
    threadgroup bool failed[32];
    bool bad = simd_any(invalid);
    if (!lane) failed[pos.x / 32] = bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_any(lane < workers.x / 32 && failed[lane])) {
        for (uint j = pos.x; j < width; j += workers.x) {
            float4 v = activation(input, row + j, p.input_dtype);
            if (compact) {
                reinterpret_cast<device half4 *>(x)[row + j] = half4(v * panel_scale);
                if (!(j % 8)) steps[(row + j) / 8] = 0;
            } else x[row + j] = v;
        }
    }
}

kernel void prepare(
    device const uchar *input [[buffer(0)]], device float *x [[buffer(1)]],
    constant Layout &p [[buffer(2)]], uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    size_t base = size_t(pos.y) * p.width;
    x += size_t(pos.y) * p.padded;
    if (!p.quantize) {
        x[pos.x] = pos.x < p.width ? load_value(input, base + pos.x, p.input_dtype) : 0;
        return;
    }
    // Q6 uses one signed peak for each 256 elements, with lowest-index ties.
    uint first = pos.x / 32 * 256 + lane;
    float values[8], peak = 0;
    for (uint j = 0; j < 8; ++j) {
        values[j] = load_value(input, base + first + j * 32, p.input_dtype);
        peak = max(peak, abs(values[j]));
    }
    peak = simd_max(peak);
    uint index = 256;
    for (uint j = 0; j < 8; ++j) {
        if (abs(values[j]) == peak) index = min(index, j * 32 + lane);
    }
    index = simd_min(index);
    float inverse = 0, scale = 0;
    if (peak > 0 && peak <= 0x1p40f && index < 256) {
        float signed_peak = load_value(input, base + first - lane + index, p.input_dtype);
        inverse = refined_divide(-127.0f, signed_peak);
        if ((as_type<uint>(inverse) & 0x7f800000u) == 0x7f800000u) inverse = 0;
        else scale = refined_divide(1.0f, inverse);
    }
    for (uint j = 0; j < 8; ++j) {
        x[first + j * 32] = inverse == 0 ? values[j] : rint(values[j] * inverse) * scale;
    }
}

template<uint format>
static inline float4 load_weight(
    device const uchar *weight, constant Layout &p, uint row, uint k
) {
    uint type = format ? format : p.weight_dtype;
    using Offset = conditional_t<format == 0, size_t, uint>;
    Offset total = Offset(p.outputs) * p.groups;
    // Keep fixed-width group addressing independent of the variable-width formats.
    if (type == GRP_INT4 || type == GRP_INT8) {
        Offset group = Offset(row) * p.groups + k / 32;
        Offset bytes = type == GRP_INT4 ? 16 : 32;
        device const uchar *scales = weight + total * bytes;
        ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + 2 * group));
        float scale = as_type<float>(uint(bits) << 16);
        if (type == GRP_INT8) {
            auto codes = reinterpret_cast<device const packed_char4 *>(weight + group * 32 + k % 32);
            return float4(*codes) * scale;
        }
        auto packed = reinterpret_cast<device const packed_uchar4 *>(weight + group * 16 + k % 16);
        uint4 codes = (uint4(*packed) >> (k % 32 / 16 * 4)) & 15;
        return (float4(codes) - 8) * scale;
    }
    uint group_width = format == DUBGRP_INT6 ? 256 : format == GRP_INT5 ? 32 : p.group_width;
    uint offset = k % group_width;
    Offset block = Offset(row) * p.groups + k / group_width;
    uint group_bytes = format == DUBGRP_INT6 ? 128 : format == GRP_INT5 ? 16 : p.group_bytes;
    device const uchar *data = weight + block * group_bytes;
    device const uchar *scales = weight + total * group_bytes;
    if (type == MXFP4) {
        ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(data + offset / 2));
        uint4 code = uint4(bits) >> uint4(0, 4, 8, 12);
        uint4 magnitude = (uint4(0xc8643210u) >> ((code & 7u) * 4)) & 15;
        uint exponent = scales[block];
        if (exponent == 255) return float4(NAN);
        float scale = as_type<float>(exponent ? exponent << 23 : 0x00400000u);
        return select(float4(magnitude), -float4(magnitude), (code & 8u) != 0u) * (0.5f * scale);
    }
    ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + 2 * block));
    float scale = as_type<float>(uint(bits) << 16);
    if (type == ROW_INT8) {
        auto codes = reinterpret_cast<device const char *>(data);
        if (offset + 4 <= p.group_width) {
            return float4(*reinterpret_cast<device const packed_char4 *>(codes + offset)) * scale;
        }
        float4 tail = 0;
        for (uint j = 0; j < 4; ++j) {
            if (offset + j < p.group_width) tail[j] = codes[offset + j];
        }
        return tail * scale;
    }
    device const uchar *high = scales + 2 * total;
    if (type == DUBGRP_INT6) {
        uint part = offset / 128, lane = offset % 128 / 32;
        auto lo = data + part * 64 + lane / 2 * 32 + offset % 32;
        auto hi = high + block * 64 + part * 32 + offset % 32;
        auto factors = reinterpret_cast<device const char *>(high + total * 64);
        uint4 lower = uint4(*reinterpret_cast<device const packed_uchar4 *>(lo));
        uint4 upper = uint4(*reinterpret_cast<device const packed_uchar4 *>(hi));
        uint4 codes = ((lower >> (lane % 2 * 4)) & 15) | (((upper >> (lane * 2)) & 3) << 4);
        return (float4(codes) - 32) * (float(factors[block * 16 + offset / 16]) * scale);
    }
    uint4 packed = uint4(*reinterpret_cast<device const packed_uchar4 *>(data + offset % 16));
    uint4 codes = (packed >> (offset / 16 * 4)) & 15;
    uint upper = high[block * 4 + offset / 8] >> (offset % 8);
    codes |= ((uint4(upper) >> uint4(0, 1, 2, 3)) & 1) << 4;
    return (float4(codes) - 16) * scale;
}

template<bool with_bias>
static inline void finish(
    device uchar *output, device const uchar *bias, constant Layout &p,
    size_t row, uint column, float value
) {
    size_t i = row * p.outputs + column;
    if (with_bias) value += load_value(bias, column, p.bias_dtype);
    store_value(output, i, p.output_dtype, value);
}

template<uint format, bool with_bias>
kernel void project_vector(
    device const float *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device uchar *output [[buffer(2)]], device const uchar *bias [[buffer(3)]],
    constant Layout &p [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint column = pos.x / 32;
    x += size_t(pos.y) * p.padded;
    float sum = 0;
    if (format == GRP_INT4 || format == GRP_INT5) {
        // Each byte supplies two dots with a shared scale.
        uint total = p.outputs * p.groups;
        device const uchar *scales = weight + total * 16;
        uint start = column * p.groups;
        #pragma clang loop unroll_count(1)
        for (uint k = lane * 4; k < p.width / 2; k += 128) {
            uint g = start + k / 16;
            auto packed = *reinterpret_cast<device const packed_uchar4 *>(weight + g * 16 + k % 16);
            ushort4 low = ushort4(packed) & 15;
            ushort4 high = ushort4(packed) >> 4;
            if (format == GRP_INT5) {
                device const uchar *data = scales + 2 * total + g * 4;
                uchar a = data[k % 16 / 8] >> (k % 8);
                uchar b = data[k % 16 / 8 + 2] >> (k % 8);
                low |= ((ushort4(a) >> ushort4(0, 1, 2, 3)) & 1) << 4;
                high |= ((ushort4(b) >> ushort4(0, 1, 2, 3)) & 1) << 4;
            }
            ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + g * 2));
            float scale = as_type<float>(uint(bits) << 16);
            float z = format == GRP_INT4 ? 8.0f : 16.0f;
            device const float4 *row = reinterpret_cast<device const float4 *>(x + k / 16 * 32 + k % 16);
            sum += (dot(row[0], float4(low) - z) + dot(row[4], float4(high) - z)) * scale;
        }
    } else if (format == DUBGRP_INT6) {
        // The four regions of a half block share one upper bit plane.
        uint total = p.outputs * p.groups;
        auto scales = weight + total * 128, high = scales + total * 2;
        auto factors = reinterpret_cast<device const char *>(high + total * 64);
        for (uint t = lane; t < p.width / 16; t += 32) {
            uint k = t / 8 * 128 + t % 8 * 4;
            uint block = column * p.groups + k / 256;
            ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + block * 2));
            float scale = as_type<float>(uint(bits) << 16);
            auto lo = weight + block * 128 + (k % 256 / 128 * 64) + k % 32;
            auto hi = high + block * 64 + (k % 256 / 128 * 32) + k % 32;
            uint4 plane = uint4(*reinterpret_cast<device const packed_uchar4 *>(hi));
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                uint4 raw = uint4(*reinterpret_cast<device const packed_uchar4 *>(lo + (j / 2) * 32));
                uint4 codes = ((raw >> (j % 2 * 4)) & 15) | (((plane >> (j * 2)) & 3) << 4);
                float factor = factors[block * 16 + k % 256 / 16 + j * 2];
                auto v = *reinterpret_cast<device const float4 *>(x + k + j * 32);
                sum += dot(v, (float4(codes) - 32) * (factor * scale));
            }
        }
    } else {
        #pragma clang loop unroll_count(1)
        for (uint k = lane * 4; k < p.width; k += 128) {
            float4 values = *reinterpret_cast<device const float4 *>(x + k);
            sum += dot(values, load_weight<format>(weight, p, column, k));
        }
    }
    sum = simd_sum(sum);
    if (!lane) finish<with_bias>(output, bias, p, pos.y, column, sum);
}

// A packed scale or activation can exceed FP16 range. Recompute only
// affected output pairs from the original FP32 operands.
template<uint format>
static inline float2 recover(
    float2 v, device const uchar *input, device const float *x, device const uchar *w, constant Layout &p, uint row, uint c
) {
    if (any((as_type<uint2>(v) & 0x7f800000u) == 0x7f800000u) && c < p.outputs) {
        float2 full = 0;
        for (uint i = 0; i < p.width; i += 4) {
            size_t offset = size_t(row) * p.padded + i;
            float4 a;
            if (format == GRP_INT8 || format == GRP_INT4) {
                float step = x[size_t(p.rows) * p.padded / 2 + offset / 32];
                a = activation(input, offset / 4, p.input_dtype);
                if (step != 0) a = rint(a * refined_divide(1.0f, step)) * float(half(step));
            } else a = *reinterpret_cast<device const float4 *>(x + offset);
            full.x += dot(a, load_weight<format>(w, p, c, i));
            full.y += dot(a, load_weight<format>(w, p, min(c + 1, p.outputs - 1), i));
        }
        return full;
    }
    return v * (1.0f / (panel_scale * panel_scale));
}

template<uint tile, uint format, bool with_bias, bool gated = false>
kernel void project_matrix(
    device const float *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device uchar *output [[buffer(2)]], device const uchar *bias [[buffer(3)]],
    constant Layout &p [[buffer(4)]],
    device const uchar *input [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    using Scalar = conditional_t<format != 0, half, float>;
    using Vector = conditional_t<format != 0, half4, float4>;
    using Matrix = conditional_t<format != 0, simdgroup_half8x8, simdgroup_float8x8>;
    constexpr uint depth = 32, stride = format ? 32 : 36, fragments = tile / 16;
    constexpr uint buffers = format ? 2 : 1;
    uint row = group.y * tile, column = group.x * (gated ? tile / 2 : tile);
    uint m = simd / 2 * (tile / 2), n = simd % 2 * (tile / 2);
    alignas(16) threadgroup Scalar left_tiles[buffers][tile * stride], right_tiles[buffers][tile * stride];
    simdgroup_float8x8 sum[fragments][fragments];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < fragments; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    constexpr uint lanes = 128 / tile;
    uint r = tid / lanes, t = tid % lanes * (depth / lanes);
    uint ri = min(row + r, p.rows - 1);
    // Interleave eight up columns with their gates in adjacent SIMD matrices.
    uint ci = min(column + (gated ? (r / 16 * 8 + r % 8) : r), p.outputs - 1);
    auto panel = gated && (r & 8) ? bias : weight;
    auto xp = x + size_t(ri) * p.padded;
    for (uint k = 0; k < p.width; k += depth) {
        auto a = left_tiles[k / depth % buffers];
        auto b = right_tiles[k / depth % buffers];
        #pragma clang loop unroll(full)
        for (uint j = t; j < t + depth / lanes; j += 4) {
            float4 right = format || k + j < p.width ? load_weight<format>(panel, p, ci, k + j) : 0;
            auto av = reinterpret_cast<threadgroup Vector *>(a + r * stride + j);
            auto bv = reinterpret_cast<threadgroup Vector *>(b + r * stride + j);
            if (format == GRP_INT8 || format == GRP_INT4) {
                auto packed = reinterpret_cast<device const half *>(x) + size_t(ri) * p.padded + k + j;
                *av = Vector(*reinterpret_cast<device const half4 *>(packed));
            } else {
                auto left = *reinterpret_cast<device const float4 *>(xp + k + j);
                *av = Vector(left * (format ? panel_scale : 1.0f));
            }
            *bv = Vector(right * (format ? panel_scale : 1.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            Matrix right[fragments];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < fragments; ++j) {
                simdgroup_load(right[j], b + (n + j * 8) * stride + d, stride, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < fragments; ++i) {
                Matrix left;
                simdgroup_load(left, a + (m + i * 8) * stride + d, stride);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < fragments; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], left, right[j], sum[i][j]);
                }
            }
        }
        if (buffers == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    row += m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    column += (gated ? n / 2 : n) + ((lane & 8) >> 1) + ((lane & 1) << 1);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        if (row + i * 8 >= p.rows) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < (gated ? fragments / 2 : fragments); ++j) {
            auto v = sum[i][gated ? j * 2 : j].thread_elements();
            uint c = column + j * 8;
            float2 values(v[0], v[1]);
            if (format) values = recover<format>(values, input, x, weight, p, row + i * 8, c);
            if (gated) {
                #pragma clang fp reassociate(off) contract(off)
                auto gv = sum[i][j * 2 + 1].thread_elements();
                float2 g(gv[0], gv[1]);
                if (format) g = recover<format>(g, input, x, bias, p, row + i * 8, c);
                float2 e = exp(-abs(g));
                values *= g * precise::divide(select(e, float2(1.0f), g >= 0), 1.0f + e);
            }
            if (c < p.outputs) finish<with_bias>(output, bias, p, row + i * 8, c, values[0]);
            if (c + 1 < p.outputs) finish<with_bias>(output, bias, p, row + i * 8, c + 1, values[1]);
        }
    }
}

template [[host_name("project_vector")]] kernel decltype(project_vector<0, false>) project_vector<0, false>;
template [[host_name("project_vector_bias")]] kernel decltype(project_vector<0, true>) project_vector<0, true>;
template [[host_name("project_matrix")]] kernel decltype(project_matrix<32, 0, false>) project_matrix<32, 0, false>;
template [[host_name("project_matrix_bias")]] kernel decltype(project_matrix<32, 0, true>) project_matrix<32, 0, true>;
template [[host_name("project_vector_q4")]] kernel decltype(project_vector<GRP_INT4, false>) project_vector<GRP_INT4, false>;
template [[host_name("project_vector_q4_bias")]] kernel decltype(project_vector<GRP_INT4, true>) project_vector<GRP_INT4, true>;
template [[host_name("project_matrix_q4")]] kernel decltype(project_matrix<64, GRP_INT4, false>) project_matrix<64, GRP_INT4, false>;
template [[host_name("project_matrix_q4_bias")]] kernel decltype(project_matrix<64, GRP_INT4, true>) project_matrix<64, GRP_INT4, true>;
template [[host_name("project_vector_q5")]] kernel decltype(project_vector<GRP_INT5, false>) project_vector<GRP_INT5, false>;
template [[host_name("project_vector_q5_bias")]] kernel decltype(project_vector<GRP_INT5, true>) project_vector<GRP_INT5, true>;
template [[host_name("project_matrix_q5")]] kernel decltype(project_matrix<64, GRP_INT5, false>) project_matrix<64, GRP_INT5, false>;
template [[host_name("project_matrix_q5_bias")]] kernel decltype(project_matrix<64, GRP_INT5, true>) project_matrix<64, GRP_INT5, true>;
template [[host_name("project_vector_q6")]] kernel decltype(project_vector<DUBGRP_INT6, false>) project_vector<DUBGRP_INT6, false>;
template [[host_name("project_vector_q6_bias")]] kernel decltype(project_vector<DUBGRP_INT6, true>) project_vector<DUBGRP_INT6, true>;
template [[host_name("project_matrix_q6")]] kernel decltype(project_matrix<64, DUBGRP_INT6, false>) project_matrix<64, DUBGRP_INT6, false>;
template [[host_name("project_matrix_q6_bias")]] kernel decltype(project_matrix<64, DUBGRP_INT6, true>) project_matrix<64, DUBGRP_INT6, true>;
template [[host_name("project_vector_q8")]] kernel decltype(project_vector<GRP_INT8, false>) project_vector<GRP_INT8, false>;
template [[host_name("project_vector_q8_bias")]] kernel decltype(project_vector<GRP_INT8, true>) project_vector<GRP_INT8, true>;
template [[host_name("project_matrix_q8")]] kernel decltype(project_matrix<64, GRP_INT8, false>) project_matrix<64, GRP_INT8, false>;
template [[host_name("project_matrix_q8_bias")]] kernel decltype(project_matrix<64, GRP_INT8, true>) project_matrix<64, GRP_INT8, true>;

template [[host_name("swiglu")]] kernel decltype(project_matrix<32, 0, false, true>) project_matrix<32, 0, false, true>;
template [[host_name("swiglu_q4")]] kernel decltype(project_matrix<64, GRP_INT4, false, true>) project_matrix<64, GRP_INT4, false, true>;
template [[host_name("swiglu_q5")]] kernel decltype(project_matrix<64, GRP_INT5, false, true>) project_matrix<64, GRP_INT5, false, true>;
template [[host_name("swiglu_q6")]] kernel decltype(project_matrix<64, DUBGRP_INT6, false, true>) project_matrix<64, DUBGRP_INT6, false, true>;
template [[host_name("swiglu_q8")]] kernel decltype(project_matrix<64, GRP_INT8, false, true>) project_matrix<64, GRP_INT8, false, true>;
#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_packed_grouped_linear);

typedef struct {
    size_t tokens, width, outputs;
    uint32_t input_dtype, weight_dtype, output_dtype, bias_dtype, gated;
} Parameters;

enum { PANEL_ROWS = 4096 };

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX - 255 || p->outputs > UINT32_MAX / 32 ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        (p->weight_dtype != REDWOOD_GRP_INT4 && p->weight_dtype != REDWOOD_GRP_INT5 &&
         p->weight_dtype != REDWOOD_DUBGRP_INT6 && p->weight_dtype != REDWOOD_GRP_INT8 &&
         p->weight_dtype != REDWOOD_ROW_INT8 && p->weight_dtype != REDWOOD_MXFP4) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->input_dtype, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, inputs + 1) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, p->output_dtype, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = inputs[0];
    if (p->gated) {
        if (p->gated != 1 || p->bias_dtype || p->output_dtype != REDWOOD_FP32) return REDWOOD_ERROR;
        if (p->weight_dtype == REDWOOD_ROW_INT8 || p->weight_dtype == REDWOOD_MXFP4 || p->width % 32) return REDWOOD_ERROR;
        inputs[2] = inputs[1];
    } else if (p->bias_dtype && (!redwood_float(p->bias_dtype) ||
        !redwood_packed_payload_size(1, p->outputs, p->bias_dtype, inputs + 2))) {
        return REDWOOD_ERROR;
    }
    size_t rows = p->tokens < PANEL_ROWS ? p->tokens : PANEL_ROWS;
    *scratch = rows * ((p->width + 31) / 32 * 32) * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_packed_grouped_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    uint32_t type = p->weight_dtype;
    uint32_t group = type == REDWOOD_ROW_INT8 ? p->width : type == REDWOOD_DUBGRP_INT6 ? 256 : 32;
    uint32_t bytes = type == REDWOOD_ROW_INT8 ? p->width : type == REDWOOD_DUBGRP_INT6 ? 128 :
                     type == REDWOOD_GRP_INT8 ? 32 : 16;
    // The BF16 scalar kernels use unrounded activations for an incomplete four-row tile.
    bool partial = !p->bias_dtype && p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 &&
                   type != REDWOOD_GRP_INT5 && p->tokens > 1 && p->tokens < 4;
    bool quantize = !partial && type != REDWOOD_MXFP4 && type != REDWOOD_ROW_INT8 &&
                    p->outputs >= 16 && p->width <= 65536 && p->width % group == 0;
    // Match packed_linear_bias's activation rounding for reduced precision outputs.
    if (p->bias_dtype && p->output_dtype != REDWOOD_FP32) {
        quantize = quantize && p->width >= 256 && (type != REDWOOD_GRP_INT5 || p->tokens == 1);
    }
    Layout layout = {
        0, p->width, p->outputs, (p->width + 31) / 32 * 32,
        p->input_dtype, type, p->output_dtype, p->bias_dtype,
        (p->width + group - 1) / group, group, bytes, 0
    };
    for (size_t first = 0; first < p->tokens; first += PANEL_ROWS) {
        layout.rows = p->tokens - first < PANEL_ROWS ? p->tokens - first : PANEL_ROWS;
        layout.quantize = quantize;
        if (quantize && (type == REDWOOD_GRP_INT8 || type == REDWOOD_GRP_INT4) && (p->gated || layout.rows >= 64) &&
            p->outputs <= UINT32_MAX / p->width) layout.quantize = COMPACT;
        const RedwoodMetalBinding activation[] = {
            {(const uint8_t *)inputs[0] + first * p->width * redwood_itemsize(p->input_dtype), 0},
            {scratch, 0}, {&layout, sizeof(layout)}
        };
        size_t lanes = quantize ? layout.groups * 32 : layout.padded;
        bool vectorize = quantize && group == 32;
        size_t workers = (lanes + 127) / 128 * 32;
        if (workers > 512) workers = 512;
        RedwoodMetalGrid grid = {{vectorize ? workers : lanes, layout.rows, 1}, {vectorize ? workers : 256, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_packed_grouped_linear, vectorize ? "prepare_groups" : "prepare", activation, grid
        );
        if (status != REDWOOD_OK) return status;
        const RedwoodMetalBinding projection[] = {
            {scratch, 0}, {inputs[1], 0},
            {(uint8_t *)outputs[0] + first * p->outputs * redwood_itemsize(p->output_dtype), 0},
            {inputs[2], 0},
            {&layout, sizeof(layout)}, activation[0]
        };
        bool gated = p->gated;
        bool vector = !gated && layout.rows < 8;
        static const char *const entries[][2][2] = {
            {{"project_matrix", "project_matrix_bias"}, {"project_vector", "project_vector_bias"}},
            {{"project_matrix_q4", "project_matrix_q4_bias"}, {"project_vector_q4", "project_vector_q4_bias"}},
            {{"project_matrix_q5", "project_matrix_q5_bias"}, {"project_vector_q5", "project_vector_q5_bias"}},
            {{"project_matrix_q8", "project_matrix_q8_bias"}, {"project_vector_q8", "project_vector_q8_bias"}},
            {{"project_matrix_q6", "project_matrix_q6_bias"}, {"project_vector_q6", "project_vector_q6_bias"}}
        };
        size_t variant = 0;
        if (type == REDWOOD_GRP_INT5 && (gated || vector || layout.rows >= 128)) {
            variant = 2;
        } else if (gated || vector || layout.rows >= 64) {
            if (type == REDWOOD_GRP_INT4 && (vector || layout.quantize == COMPACT)) variant = 1;
            if (type == REDWOOD_GRP_INT8 && (vector || layout.quantize == COMPACT)) variant = 3;
            if (type == REDWOOD_DUBGRP_INT6) variant = 4;
        }
        // Specialized kernels use 32-bit byte offsets into each weight plane.
        if (p->width % group || p->outputs > UINT32_MAX / p->width) variant = 0;
        size_t tile = variant ? 64 : 32;
        const char *entry = entries[variant][vector][p->bias_dtype != 0];
        if (gated) {
            static const char *const fused[] = {"swiglu", "swiglu_q4", "swiglu_q5", "swiglu_q8", "swiglu_q6"};
            entry = fused[variant];
        }
        size_t columns = gated ? tile / 2 : tile;
        grid = vector
            ? (RedwoodMetalGrid){{p->outputs * 32, layout.rows, 1}, {p->outputs >= 8192 ? 512 : 256, 1, 1}}
            : (RedwoodMetalGrid){{(p->outputs + columns - 1) / columns * 128,
                                  (layout.rows + tile - 1) / tile, 1}, {128, 1, 1}};
        if (vector) {
            const RedwoodMetalBinding bindings[] = {
                projection[0], projection[1], projection[2], projection[3], projection[4]
            };
            status = REDWOOD_METAL_DISPATCH(context, redwood_metal_packed_grouped_linear, entry, bindings, grid);
        } else {
            status = REDWOOD_METAL_DISPATCH(context, redwood_metal_packed_grouped_linear, entry, projection, grid);
        }
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_metal_packed_grouped_linear_rdl(void) {
    return "from redwood.rdl import Linear, Cast, Tensor, Mul, Silu\n"
           "from redwood.compiler.kernels.bindings import _linear, _DTYPE_IDS, _contiguous_strides, _storage_shape\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias=None, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "def biased(x: Tensor, weight: Tensor, bias: Tensor, *, dtype=None) -> tuple[Tensor, ...]:\n"
           "    result = Linear(x, weight, bias=bias)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "def swiglu(x: Tensor, weight: Tensor, gate: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(Linear(x, weight), Silu(Linear(x, gate))),)\n"
           "physical_inputs = ('x', 'weight', 'x')\n"
           "pattern_variants = {biased: ('x', 'weight', 'bias'), swiglu: ('x', 'weight', 'gate')}\n"
           "def bind(c):\n"
           "    x, weight = c.inputs['x'], c.inputs['weight']\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or c.outputs[0].dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires floating activations and output')\n"
           "    if weight.dtype not in {'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_int8', 'row_int8', 'mxfp4'}:\n"
           "        raise ValueError('requires packed projection weights')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*c.inputs.values(), *c.outputs)):\n"
           "        raise ValueError('requires contiguous tensors')\n"
           "    if not x.shape or len(weight.shape) != 2 or weight.shape[1] != x.shape[-1]:\n"
           "        raise ValueError('requires compatible projection dimensions')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    p = _linear(c)\n"
           "    bias = c.inputs.get('bias')\n"
           "    if bias is not None:\n"
           "        if bias.shape != weight.shape[:1] or bias.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "            raise ValueError('requires a channel bias')\n"
           "        if x.dtype == 'fp32' and (p['m'].value or 0) < 1024:\n"
           "            raise ValueError('small FP32 projections prefer a separate bias')\n"
           "    gate = c.inputs.get('gate')\n"
           "    if gate is not None:\n"
           "        if weight.dtype in {'row_int8', 'mxfp4'} or not weight.shape[1].value or weight.shape[1].value % 32:\n"
           "            raise ValueError('requires group quantized weights')\n"
           "        if gate.dtype != weight.dtype or _storage_shape(gate) != gate.shape or gate.shape != weight.shape:\n"
           "            raise ValueError('requires equal packed gate and up shapes')\n"
           "        if p['m'].value is not None and p['m'].value < 64:\n"
           "            raise ValueError('requires a prefill matrix')\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'], input_dtype=p['a_dtype'],\n"
           "                weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'],\n"
           "                bias_dtype=_DTYPE_IDS[bias.dtype] if bias is not None else 0, gated=int(gate is not None))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_packed_grouped_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"gated", "uint32_t", offsetof(Parameters, gated), NULL}
    };
    static const size_t inputs[] = {4, 1, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 8, fields,
        3, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_packed_grouped_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
