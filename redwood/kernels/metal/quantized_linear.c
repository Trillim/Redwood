typedef struct {
    unsigned int tokens, width, outputs;
    unsigned int output_dtype, groups, residual;
} ProjectionLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp reassociate(off)

enum { FP16 = 9, BF16, FP32, ROW_INT8, MAT_TERNARY, GRP_INT8, GRP_INT4, GRP_INT5,
       DUBGRP_INT6, GRP_BINARY, GRP_TERNARY, MXFP4 };

static inline ushort to_bf16(float x) {
    uint bits = as_type<uint>(x);
    uint rounded = (bits & 0x7fffffffu) > 0x7f800000u ?
        bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
    return ushort(rounded >> 16);
}

static inline float round_bf16(float x) {
    return as_type<float>(uint(to_bf16(x)) << 16);
}

static inline float silu_mul(float a, float b) {
    #pragma clang fp contract(off)
    float gate = round_bf16(a);
    float up = round_bf16(b);
    // Preserve the intermediate BF16 values before each promoted FP32 operation.
    float e = round_bf16(exp(-abs(gate)));
    float denominator = round_bf16(e + 1.0f);
    float sigmoid = precise::divide(gate >= 0.0f ? 1.0f : e, denominator);
    if (!(gate >= 0.0f)) sigmoid = round_bf16(sigmoid);
    return (gate * sigmoid) * up;
}

static inline void store_value(
    device uchar *out, device const uchar *extra, size_t index, constant ProjectionLayout &p, float x
) {
    if (p.output_dtype == FP32) {
        reinterpret_cast<device float *>(out)[index] = x;
    } else if (p.output_dtype == BF16) {
        if (p.residual) {
            // The projection rounds to BF16 before adding the skip connection.
            ushort bits = reinterpret_cast<device const ushort *>(extra)[index];
            x = as_type<float>(uint(bits) << 16) + round_bf16(x);
        }
        reinterpret_cast<device ushort *>(out)[index] = to_bf16(x);
    } else {
        reinterpret_cast<device half *>(out)[index] = half(x);
    }
}

static inline float bf16_scale(device const uchar *scales, size_t index) {
    ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + index * 2));
    return as_type<float>(uint(bits) << 16);
}

static inline float matrix_scale(device const uchar *weight, constant ProjectionLayout &p) {
    size_t pitch = ((p.width + 127) / 128) * 32;
    return *reinterpret_cast<device const float *>(weight + pitch * p.outputs);
}

static inline int4 load_codes(device const char *x) {
    return int4(*reinterpret_cast<device const packed_char4 *>(x));
}

template<uint type>
constant constexpr uint group_width = type == DUBGRP_INT6 ? 256 :
    (type == GRP_BINARY || type == GRP_TERNARY) ? 128 : 32;
template<uint type>
constant constexpr uint record_bytes = type == DUBGRP_INT6 ? 128 :
    (type == GRP_INT8 || type == GRP_TERNARY) ? 32 : 16;

template<uint type>
static inline float group_scale(device const uchar *weight, constant ProjectionLayout &p, size_t block) {
    auto scales = weight + size_t(p.outputs) * p.groups * record_bytes<type>;
    if (type == MXFP4) {
        // The integer E2M1 codes below use twice the represented value.
        uint exponent = scales[block];
        if (exponent == 255) return NAN;
        return as_type<float>(exponent <= 1 ? 0x200000u << exponent : (exponent - 1) << 23);
    }
    return bf16_scale(scales, block);
}

template<uint type>
static inline float4 load_block(
    device const uchar *weight, constant ProjectionLayout &p, size_t block, uint offset
) {
    auto values = weight + block * record_bytes<type>;
    if (type == GRP_INT8) {
        return float4(load_codes(reinterpret_cast<device const char *>(values + offset)));
    }
    if (type == GRP_BINARY) {
        uint bits = values[offset / 8] << (offset % 8);
        return float4((uint4(bits) >> uint4(7, 6, 5, 4)) & 1) * 2.0f - 1.0f;
    }
    if (type == GRP_TERNARY) {
        uint4 bits = uint4(*reinterpret_cast<device const packed_uchar4 *>(values + offset % 32));
        uint4 codes = (bits >> (6 - (offset / 32) * 2)) & 3;
        return select(float4(codes) - 1.0f, float4(NAN), codes == 3);
    }
    if (type == MXFP4) {
        ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(values + offset / 2));
        uint4 codes = (uint4(bits) >> uint4(0, 4, 8, 12)) & 15;
        uint4 magnitude = codes & 7;
        uint4 doubled = select(magnitude, (magnitude - 2) << 1, magnitude >= 4);
        doubled = select(doubled, uint4(12), magnitude == 7);
        return select(float4(doubled), -float4(doubled), codes >= 8);
    }
    if (type == DUBGRP_INT6) {
        uint part = offset / 128, lane = (offset % 128) / 32;
        auto lo = values + part * 64 + lane / 2 * 32 + offset % 32;
        auto high = weight + size_t(p.outputs) * p.groups * (record_bytes<type> + 2);
        auto hi = high + block * 64 + part * 32 + offset % 32;
        auto factors = reinterpret_cast<device const char *>(high + size_t(p.outputs) * p.groups * 64);
        uint4 lower = uint4(*reinterpret_cast<device const packed_uchar4 *>(lo));
        uint4 upper = uint4(*reinterpret_cast<device const packed_uchar4 *>(hi));
        uint4 codes = ((lower >> (lane % 2 * 4)) & 15) | (((upper >> (lane * 2)) & 3) << 4);
        return (float4(codes) - 32.0f) * float(factors[block * 16 + offset / 16]);
    }
    uint4 bits = uint4(*reinterpret_cast<device const packed_uchar4 *>(values + offset % 16));
    uint4 codes = (bits >> (offset / 16 * 4)) & 15;
    if (type == GRP_INT5) {
        auto high = weight + size_t(p.outputs) * p.groups * (record_bytes<type> + 2);
        uint upper = high[block * 4 + offset / 8] >> (offset % 8);
        codes |= ((uint4(upper) >> uint4(0, 1, 2, 3)) & 1) << 4;
        return float4(codes) - 16.0f;
    }
    return float4(codes) - 8.0f;
}

template<uint type, uint lanes_per_output = 32>
kernel void project_vector(
    device const char *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant ProjectionLayout &p [[buffer(4)]],
    device atomic_uint *error [[buffer(5)]],
    device const uchar *extra [[buffer(6)]],
    uint2 id [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint column = id.x / lanes_per_output;
    if (column >= p.outputs) return;
    lane %= lanes_per_output;
    uint row = id.y;
    x += size_t(row) * p.width;
    float result;
    if (type == ROW_INT8) {
        auto w = reinterpret_cast<device const char *>(weight) + size_t(column) * p.width;
        auto factors = weight + size_t(p.outputs) * p.width;
        // At most 1024 terms contribute to each lane component, so the
        // INT8 products and these partial sums fit exactly in FP32.
        float4 sum = 0;
        if (p.width % 16 == 0) {
            for (uint start = 16 * lane; start < p.width; start += 16 * lanes_per_output) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    uint k = start + 4 * i;
                    sum += float4(load_codes(x + k)) * float4(load_codes(w + k));
                }
            }
        } else {
            for (uint k = 4 * lane; k + 3 < p.width; k += 4 * lanes_per_output) {
                sum += float4(load_codes(x + k)) * float4(load_codes(w + k));
            }
        }
        int total = int(sum.x) + int(sum.y) + int(sum.z) + int(sum.w);
        uint k = (p.width & ~3u) + lane;
        if (k < p.width) total += int(x[k]) * int(w[k]);
        if (lanes_per_output == 32) {
            total = simd_sum(total);
        } else {
            for (ushort shift = lanes_per_output / 2; shift; shift /= 2) {
                total += simd_shuffle_xor(total, shift);
            }
        }
        result = float(total) * (bf16_scale(factors, column) * precise::divide(1.0f, scales[row]));
    } else {
        float sum = 0;
        // Decode 32 values per lane so paired nibbles and the group scale are reused.
        constexpr uint lanes = group_width<type> / 32;
        constexpr uint stride = lanes * 4;
        if (p.width % group_width<type> == 0) {
            for (uint part = lane; part < p.groups * lanes; part += 32) {
                uint offset = (part % lanes) * 4;
                size_t block = size_t(column) * p.groups + part / lanes;
                uint k = (part / lanes) * group_width<type> + offset;
                float4 partial = 0;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 8; ++i) {
                    float4 a = float4(load_codes(x + k + i * stride));
                    float4 b = load_block<type>(weight, p, block, offset + i * stride);
                    partial += a * b;
                }
                sum += (partial.x + partial.y + partial.z + partial.w) * group_scale<type>(weight, p, block);
            }
        } else {
            for (uint k = lane * 4; k < p.width; k += 128) {
                size_t block = size_t(column) * p.groups + k / group_width<type>;
                float4 w = load_block<type>(weight, p, block, k % group_width<type>);
                float4 codes = 0;
                if (k + 4 <= p.width) {
                    codes = float4(load_codes(x + k));
                } else {
                    for (uint j = 0; j + k < p.width; ++j) codes[j] = float(x[k + j]);
                    w = select(w, float4(0), uint4(0, 1, 2, 3) + k >= p.width);
                }
                sum += dot(w, codes) * group_scale<type>(weight, p, block);
            }
        }
        float total = simd_sum(sum);
        result = type == GRP_INT8 ? total * precise::divide(1.0f, scales[row])
                                   : precise::divide(total, scales[row]);
    }
    if (!lane) store_value(out, extra, size_t(row) * p.outputs + column, p, result);
}

template<uint type>
kernel void project_gate_vector(
    device const char *x [[buffer(0)]],
    device const uchar *a [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device ushort *out [[buffer(3)]],
    constant ProjectionLayout &p [[buffer(4)]],
    device const uchar *b [[buffer(6)]],
    uint2 id [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint column = id.x / 32;
    if (column >= p.outputs) return;
    x += size_t(id.y) * p.width;
    constexpr uint lanes = group_width<type> / 32;
    constexpr uint stride = lanes * 4;
    float2 sum = 0;
    for (uint part = lane; part < p.groups * lanes; part += 32) {
        uint offset = (part % lanes) * 4;
        size_t block = size_t(column) * p.groups + part / lanes;
        uint k = (part / lanes) * group_width<type> + offset;
        float4 gate = 0, up = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            uint step = i * stride;
            float4 codes = float4(load_codes(x + k + step));
            gate += codes * load_block<type>(a, p, block, offset + step);
            up += codes * load_block<type>(b, p, block, offset + step);
        }
        sum.x += (gate.x + gate.y + gate.z + gate.w) * group_scale<type>(a, p, block);
        sum.y += (up.x + up.y + up.z + up.w) * group_scale<type>(b, p, block);
    }
    float2 total(simd_sum(sum.x), simd_sum(sum.y));
    if (!lane) {
        float scale = scales[id.y];
        float2 value = type == GRP_INT8 ? total * precise::divide(1.0f, scale) :
            float2(precise::divide(total.x, scale), precise::divide(total.y, scale));
        out[size_t(id.y) * p.outputs + column] = to_bf16(silu_mul(value.x, value.y));
    }
}

template<uint columns_per_simd, bool gated = false>
kernel void project_ternary(
    device const char *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant ProjectionLayout &p [[buffer(4)]],
    device atomic_uint *error [[buffer(5)]],
    device const uchar *extra [[buffer(6)]],
    uint2 id [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint column = (id.x / 32) * columns_per_simd;
    if (column >= p.outputs) return;
    uint pitch = ((p.width + 127) / 128) * 32;
    uint row = id.y;
    x += size_t(row) * p.width;
    constexpr uint streams = gated ? 2 : 1;
    device const uchar *matrices[streams] = {weight};
    if (gated) matrices[1] = extra;
    float sums[streams][columns_per_simd] = {};
    uint invalid = 0;
    // Share four activation vectors across several packed output rows.
    uint blocks = (p.width / 128) * 8;
    for (uint block = lane; block < blocks; block += 32) {
        uint k = (block / 8) * 128 + (block % 8) * 4;
        half4 activations[4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            activations[j] = half4(load_codes(x + k + 32 * j)) * -0.5h;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < streams; ++j) {
            auto weights = matrices[j] + size_t(column) * pitch;
            #pragma clang loop unroll(full)
            for (uint c = 0; c < columns_per_simd; ++c) {
                auto packed = reinterpret_cast<device const packed_uchar4 *>(weights + size_t(c) * pitch);
                uint bits = as_type<uint>(packed[block]);
                invalid |= bits & (bits >> 1);
                // Flipping the low bit maps codes 0, 1, 2 to +2, 0, -2 in the top two FP16 bits.
                uint word = bits ^ 0x55555555u;
                half4 partial(0);
                #pragma clang loop unroll(full)
                for (uint k = 0; k < 4; ++k) {
                    uint even = (word << (8 + 2 * k)) & 0xc000c000u;
                    uint odd = (word << (2 * k)) & 0xc000c000u;
                    half4 codes = half4(as_type<half2>(even), as_type<half2>(odd)).xzyw;
                    partial += activations[k] * codes;
                }
                // Each block sums 16 integers with magnitude <= 128, exact even in FP16.
                sums[j][c] += float(dot(partial, half4(1)));
            }
        }
    }
    int tail = 0;
    if (columns_per_simd == 1 && !gated) {
        auto weights = weight + size_t(column) * pitch;
        for (uint k = p.width / 128 * 128 + lane; k < p.width; k += 32) {
            int code = (weights[(k / 128) * 32 + lane] >> (6 - ((k % 128) / 32) * 2)) & 3;
            invalid |= uint(code == 3);
            tail += int(x[k]) * (code - 1);
        }
    }
    if (invalid & 0x55555555u) atomic_store_explicit(error, 1, memory_order_relaxed);

    float activation_scale = scales[row];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < columns_per_simd; ++c) {
        if (column + c >= p.outputs) continue;
        float values[streams];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < streams; ++j) {
            int total = simd_sum(int(sums[j][c]) + tail);
            values[j] = precise::divide(float(total) * matrix_scale(matrices[j], p), activation_scale);
        }
        if (!lane) {
            float result = gated ? silu_mul(values[0], values[1]) : values[0];
            store_value(out, extra, size_t(row) * p.outputs + column + c, p, result);
        }
    }
}

template [[host_name("project_ternary_1")]] kernel decltype(project_ternary<1>) project_ternary<1>;
template [[host_name("project_ternary_2")]] kernel decltype(project_ternary<2>) project_ternary<2>;
template [[host_name("project_ternary_4")]] kernel decltype(project_ternary<4>) project_ternary<4>;

// INT8 activations and ternary symbols convert exactly to half. Even the
// largest accepted dot product (131071 terms) remains an exact FP32 integer.
template<uint side>
kernel void ternary_matrix(
    device const char *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant ProjectionLayout &p [[buffer(4)]],
    device atomic_uint *error [[buffer(5)]],
    device const uchar *extra [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint depth = 32, pitch = depth + 4, fragments = side / 16;
    alignas(8) threadgroup half a[side * pitch], b[side * pitch];
    uint row = tile.y * side, column = tile.x * side;
    uint y = (simd / 2) * (side / 2), z = (simd % 2) * (side / 2);
    uint stride = (p.width + 127) / 128 * 32;
    simdgroup_float8x8 sums[fragments][fragments];
    for (uint i = 0; i < fragments; ++i) {
        for (uint j = 0; j < fragments; ++j) sums[i][j] = simdgroup_float8x8(0);
    }
    uint invalid = 0;
    for (uint base = 0; base < p.width; base += depth) {
        #pragma clang loop unroll(full)
        for (uint pos = tid * 4; pos < side * depth; pos += 128 * 4) {
            uint line = pos / depth, k = pos % depth;
            uint m = min(row + line, p.tokens - 1), n = min(column + line, p.outputs - 1);
            auto ptr = weight + size_t(n) * stride + base / 128 * 32 + k;
            uint bits = as_type<uint>(*reinterpret_cast<device const packed_uchar4 *>(ptr));
            uint codes = (bits >> (6 - (base / 32 % 4) * 2)) & 0x03030303u;
            invalid |= codes & (codes >> 1);  // Only the reserved 0b11 symbol sets both bits.
            *reinterpret_cast<threadgroup half4 *>(a + line * pitch + k) =
                half4(load_codes(x + size_t(m) * p.width + base + k));
            *reinterpret_cast<threadgroup half4 *>(b + line * pitch + k) = half4(as_type<uchar4>(codes)) - 1.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < depth; k += 8) {
            simdgroup_half8x8 bx[fragments];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < fragments; ++j) {
                simdgroup_load(bx[j], b + (z + j * 8) * pitch + k, pitch, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < fragments; ++i) {
                simdgroup_half8x8 ax;
                simdgroup_load(ax, a + (y + i * 8) * pitch + k, pitch);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < fragments; ++j) {
                    simdgroup_multiply_accumulate(sums[i][j], ax, bx[j], sums[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (invalid) atomic_store_explicit(error, 1, memory_order_relaxed);
    float gamma = matrix_scale(weight, p);
    row += y + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    column += z + ((lane & 8) >> 1) + ((lane & 1) << 1);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        uint m = row + i * 8;
        if (m >= p.tokens) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < fragments; ++j) {
            auto pair = sums[i][j].thread_elements();
            for (uint k = 0; k < 2; ++k) {
                uint n = column + j * 8 + k;
                if (n < p.outputs) {
                    float value = precise::divide(pair[k] * gamma, scales[m]);
                    store_value(out, extra, size_t(m) * p.outputs + n, p, value);
                }
            }
        }
    }
}

template [[host_name("ternary_matrix_32")]] kernel decltype(ternary_matrix<32>) ternary_matrix<32>;
template [[host_name("ternary_matrix_64")]] kernel decltype(ternary_matrix<64>) ternary_matrix<64>;

template<uint type, bool gated = false>
kernel void project_matrix(
    device const char *x [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    constant ProjectionLayout &p [[buffer(4)]],
    device atomic_uint *error [[buffer(5)]],
    device const uchar *extra [[buffer(6)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr uint pitch = 36;
    constexpr uint streams = gated ? 2 : 1;
    threadgroup float a[32 * pitch], b[streams][32 * pitch];
    device const uchar *weights[streams] = {weight};
    if (gated) weights[1] = extra;
    uint row = tile.y * 32;
    uint column = tile.x * 32;
    uint y = (simd / 2) * 16;
    uint z = (simd % 2) * 16;
    // Each lane owns a pair of adjacent columns in a SIMD matrix fragment.
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    float2 total[streams][2][2] = {};
    int2 integral[2][2] = {};
    bool ternary = type == MAT_TERNARY;
    bool row_int8 = type == ROW_INT8;
    for (uint base = 0; base < p.width; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 256; i += 128) {
            uint line = i / 8, k = i % 8 * 4;
            float4 av = 0;
            if (row + line < p.tokens) {
                av = float4(load_codes(x + size_t(row + line) * p.width + base + k));
            }
            *reinterpret_cast<threadgroup packed_float4 *>(a + line * pitch + k) = av;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < streams; ++j) {
                float4 bv = 0;
                if (column + line < p.outputs) {
                    if (ternary) {
                        uint stride = (p.width + 127) / 128 * 32;
                        auto w = weights[j] + size_t(column + line) * stride + base / 128 * 32 + k;
                        uchar4 bytes = *reinterpret_cast<device const packed_uchar4 *>(w);
                        uchar4 codes = (bytes >> (6 - (base % 128) / 32 * 2)) & 3;
                        if (any(codes == 3)) atomic_store_explicit(error, 1, memory_order_relaxed);
                        bv = float4(codes) - 1.0f;
                    } else if (row_int8) {
                        auto w = reinterpret_cast<device const char *>(weights[j]) + size_t(column + line) * p.width;
                        bv = float4(load_codes(w + base + k));
                    } else {
                        size_t block = size_t(column + line) * p.groups + base / group_width<type>;
                        bv = load_block<type>(weights[j], p, block, base % group_width<type> + k);
                    }
                }
                *reinterpret_cast<threadgroup packed_float4 *>(b[j] + line * pitch + k) = bv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint stream = 0; stream < streams; ++stream) {
            simdgroup_float8x8 sums[2][2];
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) sums[i][j] = simdgroup_float8x8(0);
            }
            for (uint k = 0; k < 32; k += 8) {
                simdgroup_float8x8 ax[2], bx[2];
                for (uint i = 0; i < 2; ++i) {
                    simdgroup_load(ax[i], a + (y + i * 8) * pitch + k, pitch);
                    simdgroup_load(bx[i], b[stream] + (z + i * 8) * pitch + k, pitch, ulong2(0), true);
                }
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(sums[i][j], ax[i], bx[j], sums[i][j]);
                    }
                }
            }
            for (uint j = 0; j < 2; ++j) {
                float2 factor = 1;
                if (!ternary && !row_int8) {
                    for (uint k = 0; k < 2; ++k) {
                        uint n = column + z + j * 8 + c + k;
                        size_t block = size_t(n) * p.groups + base / group_width<type>;
                        if (n < p.outputs) factor[k] = group_scale<type>(weights[stream], p, block);
                    }
                }
                // A 32-wide INT8 dot is exact in FP32. Keep long row sums in INT32.
                for (uint i = 0; i < 2; ++i) {
                    auto v = sums[i][j].thread_elements();
                    if (row_int8) integral[i][j] += int2(v[0], v[1]);
                    else total[stream][i][j] += float2(v[0], v[1]) * factor;
                }
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        uint m = row + y + i * 8 + r;
        if (m >= p.tokens) continue;
        for (uint j = 0; j < 2; ++j) {
            for (uint k = 0; k < 2; ++k) {
                uint n = column + z + j * 8 + c + k;
                if (n >= p.outputs) continue;
                float values[streams];
                #pragma clang loop unroll(full)
                for (uint stream = 0; stream < streams; ++stream) {
                    float value = total[stream][i][j][k];
                    if (row_int8) {
                        auto factors = weights[stream] + size_t(p.outputs) * p.width;
                        value = float(integral[i][j][k]) * (bf16_scale(factors, n) * precise::divide(1.0f, scales[m]));
                    } else if (ternary) {
                        value = precise::divide(value * matrix_scale(weights[stream], p), scales[m]);
                    } else if (type == GRP_INT8) {
                        value *= precise::divide(1.0f, scales[m]);
                    } else {
                        value = precise::divide(value, scales[m]);
                    }
                    values[stream] = value;
                }
                float result = gated ? silu_mul(values[0], values[1]) : values[0];
                store_value(out, extra, size_t(m) * p.outputs + n, p, result);
            }
        }
    }
}

#define SPECIALIZE(type) \
    template [[host_name("project_vector_" #type)]] kernel decltype(project_vector<type>) project_vector<type>; \
    template [[host_name("project_matrix_" #type)]] kernel decltype(project_matrix<type>) project_matrix<type>

SPECIALIZE(ROW_INT8);
template [[host_name("project_vector_row_pair")]]
kernel decltype(project_vector<ROW_INT8, 16>) project_vector<ROW_INT8, 16>;
SPECIALIZE(GRP_INT8);
SPECIALIZE(GRP_INT4);
SPECIALIZE(GRP_INT5);
SPECIALIZE(DUBGRP_INT6);
SPECIALIZE(GRP_BINARY);
SPECIALIZE(GRP_TERNARY);
SPECIALIZE(MXFP4);

template [[host_name("project_gate_ternary_1")]]
kernel decltype(project_ternary<1, true>) project_ternary<1, true>;
template [[host_name("project_gate_ternary_2")]]
kernel decltype(project_ternary<2, true>) project_ternary<2, true>;
template [[host_name("project_gate_matrix_MAT_TERNARY")]]
kernel decltype(project_matrix<MAT_TERNARY, true>) project_matrix<MAT_TERNARY, true>;

#define GATED(type) \
    template [[host_name("project_gate_vector_" #type)]] kernel decltype(project_gate_vector<type>) project_gate_vector<type>; \
    template [[host_name("project_gate_matrix_" #type)]] kernel decltype(project_matrix<type, true>) project_matrix<type, true>

GATED(GRP_INT8);
GATED(GRP_INT4);
GATED(GRP_INT5);
GATED(DUBGRP_INT6);
GATED(GRP_BINARY);
GATED(GRP_TERNARY);
GATED(MXFP4);
#undef GATED

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_quantized_linear);

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype, gated, residual;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!redwood_float(p->output_dtype) || !p->width || p->width > INT32_MAX / (128 * 128)
        || p->outputs > UINT32_MAX / 32 || p->tokens > UINT32_MAX - 31
        || p->weight_dtype < REDWOOD_ROW_INT8 || p->weight_dtype > REDWOOD_MXFP4
        || (p->weight_dtype == REDWOOD_GRP_INT8 && p->width % 32)
        || (p->residual && (p->residual != 1 || p->gated || p->output_dtype != REDWOOD_BF16))
        || (p->gated && (p->gated != 1 || p->output_dtype != REDWOOD_BF16 ||
            p->weight_dtype == REDWOOD_ROW_INT8 || p->width > 8192 ||
            p->width % (p->weight_dtype == REDWOOD_DUBGRP_INT6 ? 256 :
                (p->weight_dtype == REDWOOD_MAT_TERNARY || p->weight_dtype == REDWOOD_GRP_BINARY ||
                 p->weight_dtype == REDWOOD_GRP_TERNARY) ? 128 : 32)))
        || !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width;
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * redwood_itemsize(p->output_dtype);
    inputs[3] = p->residual ? outputs[0] : inputs[1];
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_quantized_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    uint32_t type = p->weight_dtype;
    uint32_t group = type == REDWOOD_DUBGRP_INT6 ? 256 :
        (type == REDWOOD_GRP_BINARY || type == REDWOOD_GRP_TERNARY) ? 128 : 32;
    const ProjectionLayout layout = {
        (uint32_t)p->tokens, (uint32_t)p->width, (uint32_t)p->outputs,
        p->output_dtype, (uint32_t)((p->width + group - 1) / group), p->residual
    };
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}, {NULL, 0}, {inputs[3], 0}
    };
    if (p->gated) {
        #define GATE_ENTRY(type) [REDWOOD_##type] = {"project_gate_vector_" #type, "project_gate_matrix_" #type}
        static const char *const gate_entries[][2] = {
            [REDWOOD_MAT_TERNARY] = {"project_gate_ternary_1", "project_gate_matrix_MAT_TERNARY"},
            GATE_ENTRY(GRP_INT8), GATE_ENTRY(GRP_INT4), GATE_ENTRY(GRP_INT5),
            GATE_ENTRY(DUBGRP_INT6), GATE_ENTRY(GRP_BINARY), GATE_ENTRY(GRP_TERNARY), GATE_ENTRY(MXFP4)
        };
        #undef GATE_ENTRY
        bool narrow_ternary = type == REDWOOD_MAT_TERNARY && p->tokens < 16 && p->outputs < 512;
        bool matrix = p->tokens >= 8 && !narrow_ternary;
        size_t columns = type == REDWOOD_MAT_TERNARY && p->outputs % 2 == 0 && p->outputs >= 1024 ? 2 : 1;
        const char *name = matrix ? gate_entries[type][1] :
            columns == 2 ? "project_gate_ternary_2" : gate_entries[type][0];
        const RedwoodMetalGrid grid = {
            {matrix ? (p->outputs + 31) / 32 * 128 : (p->outputs / columns + 3) / 4 * 128,
             matrix ? (p->tokens + 31) / 32 : p->tokens, 1}, {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear, name, bindings, grid);
    }
    #define ENTRY(type) [REDWOOD_##type] = {"project_vector_" #type, "project_matrix_" #type}
    static const char *const entry[][2] = {
        ENTRY(ROW_INT8), [REDWOOD_MAT_TERNARY] = {"project_ternary_1", "ternary_matrix_32"},
        ENTRY(GRP_INT8), ENTRY(GRP_INT4), ENTRY(GRP_INT5),
        ENTRY(DUBGRP_INT6), ENTRY(GRP_BINARY), ENTRY(GRP_TERNARY), ENTRY(MXFP4)
    };
    #undef ENTRY
    if (p->tokens >= 8 && p->width % 32 == 0) {
        const bool wide = type == REDWOOD_MAT_TERNARY && p->tokens >= 192;
        const size_t side = wide ? 64 : 32;
        const RedwoodMetalGrid grid = {
            {((p->outputs + side - 1) / side) * 128, (p->tokens + side - 1) / side, 1}, {128, 1, 1}
        };
        const char *name = wide ? "ternary_matrix_64" : entry[type][1];
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear, name, bindings, grid);
    }
    if (type == REDWOOD_ROW_INT8 && p->width <= 2048 && p->outputs >= 4096) {
        const RedwoodMetalGrid grid = {
            {((p->outputs + 7) / 8) * 128, p->tokens, 1}, {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear, "project_vector_row_pair", bindings, grid);
    }
    if (type == REDWOOD_MAT_TERNARY && p->width % 128 == 0 && p->outputs % 2 == 0) {
        size_t columns = p->outputs >= 2048 && p->outputs % 4 == 0 ? 4 : 2;
        const RedwoodMetalGrid grid = {
            {((p->outputs / columns + 3) / 4) * 128, p->tokens, 1}, {128, 1, 1}
        };
        const char *name = columns == 4 ? "project_ternary_4" : "project_ternary_2";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear, name, bindings, grid);
    }
    const RedwoodMetalGrid grid = {{p->outputs * 32, p->tokens, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear, entry[type][0], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_quantized_linear_rdl(void) {
    return "from redwood.rdl import Abs, Add, Cast, Compare, Constant, Div, DType, Exp, Mul, QuantizedLinear, Select, Tensor\n"
           "from redwood.compiler.kernels.bindings import _DTYPE_IDS, _contiguous_strides, _quantized_linear, _storage_shape\n"
           "def bind(context):\n"
           "    weight = context.inputs['weight']\n"
           "    types = {'row_int8', 'mat_ternary', 'grp_int8', 'grp_int4', 'grp_int5', 'dubgrp_int6',\n"
           "             'grp_binary', 'grp_ternary', 'mxfp4'}\n"
           "    out = context.outputs[0]\n"
           "    if len(weight.shape) != 2 or out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('requires matrix weights and contiguous output')\n"
           "    if weight.dtype not in types or _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('projection requires a complete quantized weight matrix')\n"
           "    if weight.dtype == 'grp_int8' and (not weight.shape[-1].value or weight.shape[-1].value % 32):\n"
           "        raise ValueError('group INT8 projection requires a width divisible by 32')\n"
           "    up = context.inputs.get('up')\n"
           "    if up is not None:\n"
           "        width = weight.shape[-1].value\n"
           "        alignment = {'mat_ternary': 128, 'grp_binary': 128, 'grp_ternary': 128, 'dubgrp_int6': 256}.get(weight.dtype, 32)\n"
           "        if (weight.dtype == 'row_int8' or not width or width > 8192 or width % alignment\n"
           "                or up.dtype != weight.dtype or up.shape != weight.shape or _storage_shape(up) != up.shape\n"
           "                or up.strides != weight.strides or context.outputs[0].dtype != 'bf16'):\n"
           "            raise ValueError('gated projection requires matching vector-aligned packed weights and BF16 output')\n"
           "    residual = context.inputs.get('residual')\n"
           "    if residual is not None:\n"
           "        shape = context.inputs['x'].shape[:-1] + weight.shape[:1]\n"
           "        if (residual.dtype != 'bf16' or residual.shape != shape or context.outputs[0].dtype != 'bf16'\n"
           "                or residual.strides and residual.strides != _contiguous_strides(shape)):\n"
           "            raise ValueError('requires an unbroadcast contiguous BF16 residual')\n"
           "    return dict(_quantized_linear(context, weight_dtype=weight.dtype), weight_dtype=_DTYPE_IDS[weight.dtype],\n"
           "                gated=int(up is not None), residual=int(residual is not None))\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n"
           "physical_inputs = ('x', 'weight', 'scale', 'weight')\n"
           "def gated(x: Tensor, weight: Tensor, scale: Tensor, up: Tensor) -> tuple[Tensor, ...]:\n"
           "    gate = QuantizedLinear(x, weight, scale, dtype='bf16')\n"
           "    value = QuantizedLinear(x, up, scale, dtype='bf16')\n"
           "    e = Exp(Mul(Abs(gate), -1))\n"
           "    denominator = Add(e, 1)\n"
           "    sigmoid = Select(Compare(gate, 0, predicate='ge'), Div(Constant(1.0), Cast(denominator, 'fp32')),\n"
           "                     Cast(Div(e, denominator), 'fp32'))\n"
           "    silu = Mul(Cast(gate, 'fp32'), sigmoid)\n"
           "    return (Cast(Mul(silu, Cast(value, 'fp32')), 'bf16'),)\n"
           "def with_residual(x: Tensor, weight: Tensor, scale: Tensor, residual: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(residual, QuantizedLinear(x, weight, scale, dtype='bf16')),)\n"
           "pattern_variants = {gated: ('x', 'weight', 'scale', 'up'),\n"
           "                    with_residual: ('x', 'weight', 'scale', 'residual')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_quantized_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"gated", "uint32_t", offsetof(Parameters, gated), NULL},
        {"residual", "uint32_t", offsetof(Parameters, residual), NULL},
    };
    static const size_t inputs[] = {1, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        4, 1, requirements, NULL, inputs, outputs, 1,
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_quantized_linear_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
