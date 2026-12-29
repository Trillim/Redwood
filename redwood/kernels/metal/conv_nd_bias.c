typedef struct {
    unsigned int rank, in_group, out_group, channel_stride;
    unsigned int input[3], output[3], window[3], stride[3], padding[3], dilation[3], spacing[3];
    unsigned int positions, taps, channels, channels_last;
    unsigned int x_type, w_type, y_type, compute_type, bias_type, gelu, post;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { FP16, BF16, FP32 };

static inline float read_value(device const uchar *data, uint index, uint type) {
    if (type == FP32) return reinterpret_cast<device const float *>(data)[index];
    ushort word = reinterpret_cast<device const ushort *>(data)[index];
    return type == FP16 ? float(as_type<half>(word)) : as_type<float>(uint(word) << 16);
}

static inline ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffff) > 0x7f800000) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

static inline float rounded(float value, uint type) {
    if (type == FP16) return float(half(value));
    if (type == BF16) return as_type<float>(uint(bf16(value)) << 16);
    return value;
}

static inline float activate(float x, constant Layout &p) {
    if (!p.gelu) return x;
    // Match the standalone erf GELU, including the FP16 rounding points.
    float z = p.y_type == FP16 ? float(half(x) * half(0.7071067812f)) : x * 0.7071067812f;
    float t = 1.0f / (1.0f + 0.3275911f * abs(z));
    float v = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
               - 0.284496736f) * t + 0.254829592f) * t;
    float cdf = copysign(1.0f - v * exp(-z * z), z);
    if (p.y_type == FP16) return float((half(x) * 0.5h) * (half(cdf) + 1.0h));
    return (x * 0.5f) * (1.0f + cdf);
}

static inline void store(
    device uchar *y, device const uchar *bias, constant Layout &p, uint channel, uint position, float value
) {
    value = rounded(value, p.compute_type);
    value += read_value(bias, channel, p.bias_type);
    if (p.compute_type == p.bias_type) value = rounded(value, p.compute_type);
    value = activate(value, p);
    uint index = p.channels_last ? position * p.channels + channel : channel * p.positions + position;
    if (p.y_type == FP32) {
        reinterpret_cast<device float *>(y)[index] = value;
    } else {
        reinterpret_cast<device ushort *>(y)[index] = p.y_type == BF16
            ? bf16(value) : as_type<ushort>(half(value));
    }
}

static inline uint source_index(constant Layout &p, uint pos, uint tap) {
    uint offset = 0;
    for (uint i = p.rank; i > 0; --i) {
        uint d = i - 1;
        uint out = d ? pos % p.output[d] : pos;
        uint k = d ? tap % p.window[d] : tap;
        uint x = out * p.stride[d] + k * p.dilation[d] - p.padding[d];
        if (x >= p.input[d]) return UINT_MAX;
        offset += x * p.spacing[d];
        pos /= p.output[d];
        tap /= p.window[d];
    }
    return offset;
}

kernel void direct(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    uint channel = index / p.positions, pos = index % p.positions;
    uint first = channel / p.out_group * p.in_group;
    float result = 0;
    uint base = channel * p.in_group * p.taps;
    for (uint c = 0; c < p.in_group; ++c) {
        for (uint k = 0; k < p.taps; ++k) {
            uint offset = source_index(p, pos, k);
            if (offset == UINT_MAX) continue;
            float a = read_value(x, (first + c) * p.channel_stride + offset, p.x_type);
            float b = read_value(w, base + c * p.taps + k, p.w_type);
            result += a * b;
        }
    }
    store(y, bias, p, channel, pos, result);
}

// Adjacent threads read neighboring channels of the same pixel.
kernel void depthwise_image(
    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const float *bias [[buffer(4)]], uint3 id [[thread_position_in_grid]]
) {
    uint c = id.x, left = id.y * 2, top = id.z * 2;
    float4 sum = 0;
    // Four overlapping 7x7 windows share an 8x8 patch. Keep two rows at a time.
    float row[8] = {};
    for (uint j = 0; j < 8; ++j) {
        uint r = top + j - 3;
        float prev[8];
        for (uint i = 0; i < 8; ++i) {
            uint col = left + i - 3;
            prev[i] = row[i];
            row[i] = r < p.input[0] && col < p.input[1]
                ? x[r * p.spacing[0] + col * p.spacing[1] + c] : 0;
        }
        if (!j) continue;
        for (uint i = 0; i < 7; ++i) {
            uint col = left + i - 3;
            float weight = w[c * 49 + (j - 1) * 7 + i];
            if (r - 1 < p.input[0]) {
                if (col < p.input[1]) sum.x = fma(prev[i], weight, sum.x);
                if (col + 1 < p.input[1]) sum.y = fma(prev[i + 1], weight, sum.y);
            }
            if (r < p.input[0]) {
                if (col < p.input[1]) sum.z = fma(row[i], weight, sum.z);
                if (col + 1 < p.input[1]) sum.w = fma(row[i + 1], weight, sum.w);
            }
        }
    }
    for (uint k = 0; k < 4; ++k) {
        uint r = top + k / 2, col = left + k % 2;
        if (r >= p.input[0] || col >= p.input[1]) continue;
        uint pos = r * p.input[1] + col;
        y[p.channels_last ? pos * p.channels + c : c * p.positions + pos] = activate(sum[k] + bias[c], p);
    }
}

// Read channels together from time-major inputs, then transpose the tile for contiguous writes.
kernel void depthwise(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tile[32 * 33];
    uint lane = tid % 32, c = group.x * 32 + lane;
    uint start = group.y * 32 + (tid / 32) * 8;
    if (c < p.channels) {
        float sums[8] = {};
        for (uint k = 0; k < p.taps; ++k) {
            float weight = read_value(w, c * p.taps + k, p.w_type);
            for (uint i = 0; i < 8; ++i) {
                uint t = (start + i) * p.stride[0] + k * p.dilation[0] - p.padding[0];
                if (t < p.input[0]) sums[i] += weight * read_value(x, c + t * p.spacing[0], p.x_type);
            }
        }
        for (uint i = 0; i < 8; ++i) tile[(start % 32 + i) * 33 + lane] = sums[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = group.y * 32 + lane;
    if (pos < p.positions) {
        for (uint i = tid / 32; i < 32; i += 4) {
            uint out = group.x * 32 + i;
            if (out < p.channels) store(y, bias, p, out, pos, tile[lane * 33 + i]);
        }
    }
}

static inline float finish(float value, device const float *extra, uint index, constant Layout &p) {
    if (p.post == 1) {
        float scaled = value * extra[0];
        return value >= scaled ? value : scaled;
    }
    if (p.post == 2) return extra[index] + value;
    return activate(value, p);
}

// A time-contiguous 1D input lets each thread fetch four adjacent samples.
// Load aligned filter blocks directly from device memory, staging only the input.
kernel void temporal(
    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const float *bias [[buffer(4)]], device const float *extra [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float samples[16 * 68];
    uint row = (simd / 2) * 16, col = (simd % 2) * 32;
    uint start = group.x * 64, channel = group.z * p.out_group + group.y * 32;
    uint width = p.in_group * p.taps;
    simdgroup_float8x8 sums[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j) sums[i][j] = simdgroup_float8x8(0.0f);
    for (uint begin = 0; begin < width; begin += 16) {
        for (uint i = tid; i < 256; i += 128) {
            uint depth = begin + i / 16;
            uint c = group.z * p.in_group + depth / p.taps;
            uint offset = start + (i % 16) * 4 + (depth % p.taps) * p.dilation[0] - p.padding[0];
            for (uint j = 0; j < 4; ++j) {
                uint t = offset + j;
                samples[i / 16 * 68 + (i % 16) * 4 + j] = t < p.input[0] ? x[c * p.channel_stride + t] : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k += 8) {
            simdgroup_float8x8 a[2];
            for (uint i = 0; i < 2; ++i)
                simdgroup_load(a[i], w + (channel + row + i * 8) * width + begin + k, width);
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b, samples + k * 68 + col + j * 8, 68);
                for (uint i = 0; i < 2; ++i)
                    simdgroup_multiply_accumulate(sums[i][j], a[i], b, sums[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Each lane owns two neighboring output samples per 8x8 fragment.
    uint lane = tid % 32;
    row += channel + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += start + ((lane & 8) >> 1) + (lane & 1) * 2;
    for (uint i = 0; i < 2; ++i) {
        uint c = row + i * 8;
        for (uint j = 0; j < 4; ++j) {
            for (uint l = 0; l < 2; ++l) {
                uint pos = col + j * 8 + l;
                if (pos >= p.positions) continue;
                uint index = c * p.positions + pos;
                float value = sums[i][j].thread_elements()[l] + bias[c];
                y[index] = finish(value, extra, index, p);
            }
        }
    }
}

// Keep small convolutions independent across SIMD groups.
template <uint rows, uint cols>
kernel void compact(
    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const float *bias [[buffer(4)]], device const float *extra [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint start = group.x * (cols * 8), channel = group.z * p.out_group + group.y * (rows * 8);
    uint width = p.in_group * p.taps;
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + (lane & 1) * 2;
    simdgroup_float8x8 sums[rows][cols];
    for (uint i = 0; i < rows; ++i)
        for (uint j = 0; j < cols; ++j) sums[i][j] = simdgroup_float8x8(0.0f);
    // Rounded-up reciprocal division is exact here: width * taps <= 65536.
    uint inv = 65535u / p.taps + 1;
    for (uint depth = 0; depth < width; depth += 8) {
        simdgroup_float8x8 a[rows];
        for (uint i = 0; i < rows; ++i)
            simdgroup_load(a[i], w + (channel + i * 8) * width + depth, width);
        uint f = ((depth + r) * inv) >> 16;
        uint feature = group.z * p.in_group + f;
        uint offset = start + c + (depth + r - f * p.taps) * p.dilation[0] - p.padding[0];
        for (uint j = 0; j < cols; ++j) {
            simdgroup_float8x8 b;
            uint t = offset + j * 8;
            auto samples = x + feature * p.channel_stride;
            if (cols > 1 && t < p.input[0] - 1) {
                float2 pair = *reinterpret_cast<device const packed_float2 *>(samples + t);
                b.thread_elements()[0] = pair.x;
                b.thread_elements()[1] = pair.y;
            } else {
                for (uint l = 0; l < 2; ++l)
                    b.thread_elements()[l] = t + l < p.input[0] ? samples[(t + l) * p.spacing[0]] : 0;
            }
            for (uint i = 0; i < rows; ++i)
                simdgroup_multiply_accumulate(sums[i][j], a[i], b, sums[i][j]);
        }
    }
    uint row = channel + r, col = start + c;
    for (uint i = 0; i < rows; ++i) {
        uint c = row + i * 8;
        for (uint j = 0; j < cols; ++j) {
            for (uint l = 0; l < 2; ++l) {
                uint pos = col + j * 8 + l;
                if (pos >= p.positions) continue;
                uint index = c * p.positions + pos;
                float value = sums[i][j].thread_elements()[l] + bias[c];
                y[index] = finish(value, extra, index, p);
            }
        }
    }
}

template [[host_name("short_time")]] kernel decltype(compact<1, 1>) compact<1, 1>;
template [[host_name("long_time")]] kernel decltype(compact<4, 2>) compact<4, 2>;

// When input channels are contiguous, each tap is a strided matrix product.
// Read transposed input fragments directly, expanding the filter only in registers.
kernel void channelwise_input(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint row = group.z * p.out_group + group.y * 32 + (simd / 2) * 16;
    uint col = min(group.x * 32, p.positions - 32) + (simd % 2) * 16;
    uint fr = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint fc = ((lane & 8) >> 1) + (lane & 1) * 2;
    uint stride = p.stride[0] * p.spacing[0];
    simdgroup_float8x8 sums[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) sums[i][j] = simdgroup_float8x8(0);
    for (uint tap = 0; tap < p.taps; ++tap) {
        uint offset = group.z * p.in_group + tap * p.dilation[0] * p.spacing[0];
        for (uint k = 0; k < p.in_group; k += 8) {
            simdgroup_float8x8 a[2];
            for (uint i = 0; i < 2; ++i) {
                uint base = ((row + fr + i * 8) * p.in_group + k + fc) * p.taps + tap;
                a[i].thread_elements()[0] = read_value(w, base, p.w_type);
                a[i].thread_elements()[1] = read_value(w, base + p.taps, p.w_type);
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b, x + offset + (col + j * 8) * stride + k, stride, ulong2(0), true);
                for (uint i = 0; i < 2; ++i)
                    simdgroup_multiply_accumulate(sums[i][j], a[i], b, sums[i][j]);
            }
        }
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            for (uint t = 0; t < 2; ++t) {
                uint pos = col + fc + j * 8 + t;
                if (pos >= group.x * 32)
                    store(y, bias, p, row + fr + i * 8, pos, sums[i][j].thread_elements()[t]);
            }
}

// Each lane reads two neighboring frames of a long, time-major convolution.
kernel void grouped(
    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const float *bias [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint stride = p.in_group * p.taps;
    uint row = group.z * p.out_group + group.y * 16;
    uint col = group.x * 8;
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + (lane & 1) * 2;
    simdgroup_float8x8 upper(0), lower(0);
    for (uint k = 0; k < p.in_group; ++k) {
        uint channel = group.z * p.in_group + k;
        for (uint tap = 0; tap < p.taps; tap += 8) {
            simdgroup_float8x8 a0, a1, b;
            auto weights = w + row * stride + k * p.taps + tap;
            simdgroup_load(a0, weights, stride);
            simdgroup_load(a1, weights + 8 * stride, stride);
            for (uint l = 0; l < 2; ++l) {
                uint t = col + c + l + tap + r - p.padding[0];
                b.thread_elements()[l] = t < p.input[0] ? x[t * p.spacing[0] + channel] : 0;
            }
            simdgroup_multiply_accumulate(upper, a0, b, upper);
            simdgroup_multiply_accumulate(lower, a1, b, lower);
        }
    }
    for (uint l = 0; l < 2; ++l) {
        uint t = col + c + l;
        if (t >= p.positions) continue;
        uint out = row + r;
        y[out * p.positions + t] = activate(upper.thread_elements()[l] + bias[out], p);
        y[(out + 8) * p.positions + t] = activate(lower.thread_elements()[l] + bias[out + 8], p);
    }
}

// Four SIMD groups compute a 32-channel by 32-position tile directly from the input.
kernel void tiled(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float activations[16 * 36], weights[32 * 20], result[32 * 32];
    uint row = (simd / 2) * 16, col = (simd % 2) * 16;
    uint start = group.x * 32, channel = group.y * 32;
    uint width = p.in_group * p.taps;
    simdgroup_float8x8 c00(0), c01(0), c10(0), c11(0);
    for (uint begin = 0; begin < width; begin += 16) {
        for (uint i = tid; i < 16 * 32; i += 128) {
            uint pos = start + i % 32;
            uint depth = begin + i / 32;
            float a = 0;
            if (depth < width && pos < p.positions) {
                uint offset = source_index(p, pos, depth % p.taps);
                uint c = group.z * p.in_group + depth / p.taps;
                if (offset != UINT_MAX) a = read_value(x, c * p.channel_stride + offset, p.x_type);
            }
            activations[(i / 32) * 36 + i % 32] = a;
            uint out = channel + i / 16;
            uint k = begin + i % 16;
            uint weight = (group.z * p.out_group + out) * width + k;
            weights[(i / 16) * 20 + i % 16] = out < p.out_group && k < width
                ? read_value(w, weight, p.w_type) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 16; i += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, weights + row * 20 + i, 20);
            simdgroup_load(a1, weights + (row + 8) * 20 + i, 20);
            simdgroup_load(b0, activations + i * 36 + col, 36);
            simdgroup_load(b1, activations + i * 36 + col + 8, 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00, result + row * 32 + col, 32);
    simdgroup_store(c01, result + row * 32 + col + 8, 32);
    simdgroup_store(c10, result + (row + 8) * 32 + col, 32);
    simdgroup_store(c11, result + (row + 8) * 32 + col + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) {
        uint out = channel + i / 32, pos = start + i % 32;
        if (out < p.out_group && pos < p.positions) {
            store(y, bias, p, group.z * p.out_group + out, pos, result[i]);
        }
    }
}

// Split adjacent samples into even and odd taps, reusing the next even sample for a third tap.
template <uint taps>
kernel void downsample(
    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device float *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint depth = 8 * taps;
    alignas(16) threadgroup float a[2][32 * depth], b[2][depth * 32];
    uint m = group.z * p.out_group + group.y * 32;
    // Shift the last tile left to keep all vector loads in bounds. Only write its new positions.
    uint n = min(group.x * 32, p.positions - 32);
    uint row = (simd / 2) * 16, col = (simd % 2) * 16;
    simdgroup_float8x8 sums[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) sums[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.in_group; k += 8) {
        auto weights = a[k / 8 % 2];
        auto samples = b[k / 8 % 2];
        uint r = tid / 4, c = tid % 4 * 2 * taps;
        auto src_w = w + ((m + r) * p.in_group + k) * taps + c;
        for (uint t = 0; t < taps; ++t) {
            *reinterpret_cast<threadgroup float2 *>(weights + r * depth + c + t * 2) =
                *reinterpret_cast<device const packed_float2 *>(src_w + t * 2);
        }
        uint channel = tid / 16, pos = tid % 16 * 2;
        auto src = x + (group.z * p.in_group + k + channel) * p.channel_stride;
        uint start = n + pos;
        float4 input = *reinterpret_cast<device const packed_float4 *>(src + start * 2);
        auto dst = reinterpret_cast<threadgroup float2 *>(samples + channel * taps * 32 + pos);
        dst[0] = input.xz;
        dst[16] = input.yw;
        if (taps == 3) dst[32] = float2(input.z, src[start * 2 + 4]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            simdgroup_float8x8 v[2];
            for (uint j = 0; j < 2; ++j) simdgroup_load(v[j], samples + d * 32 + col + j * 8, 32);
            for (uint i = 0; i < 2; ++i) {
                simdgroup_float8x8 u;
                simdgroup_load(u, weights + (row + i * 8) * depth + d, depth);
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(sums[i][j], u, v[j], sums[i][j]);
                }
            }
        }
    }
    // Each SIMD lane owns two adjacent columns of an 8×8 fragment.
    uint lane = tid % 32;
    row += m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += n + ((lane & 8) >> 1) + ((lane & 1) << 1);
    for (uint i = 0; i < 2; ++i) {
        uint out = row + i * 8;
        for (uint j = 0; j < 2; ++j) {
            for (uint l = 0; l < 2; ++l) {
                uint t = col + j * 8 + l;
                if (t >= group.x * 32) {
                    y[out * p.positions + t] = activate(sums[i][j].thread_elements()[l] + bias[out], p);
                }
            }
        }
    }
}

template [[host_name("downsample2")]] kernel decltype(downsample<2>) downsample<2>;
template [[host_name("downsample3")]] kernel decltype(downsample<3>) downsample<3>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_conv_nd_bias);

typedef struct {
    size_t dimensions, channels, outputs, groups;
    const size_t *input_shape, *output_shape, *kernel, *stride, *padding, *dilation, *output_padding;
    uint32_t input_dtype, weight_dtype, bias_dtype, output_dtype, post, gelu, channels_last;
    size_t channel_stride;
    const size_t *input_strides;
} Parameters;

static bool temporal_layout(const Parameters *p) {
    return p->dimensions == 1 && p->stride[0] == 1 && p->input_strides[0] == 1 &&
           !p->channels_last && p->outputs / p->groups % 32 == 0 && p->channels / p->groups >= 8 &&
           (p->channels / p->groups * p->kernel[0]) % 16 == 0 &&
           p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
           p->bias_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32;
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->dimensions || p->dimensions > 3 || !p->channels || !p->outputs || !p->groups ||
        p->channels > UINT32_MAX || p->outputs > UINT32_MAX || p->channel_stride > UINT32_MAX ||
        p->channels_last > 1 || p->gelu > 1 || p->post > 2 ||
        p->channels % p->groups || p->outputs % p->groups || !redwood_float(p->input_dtype) ||
        !redwood_float(p->weight_dtype) || !redwood_float(p->output_dtype) || !redwood_float(p->bias_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t positions = p->outputs, weights = p->channels / p->groups * p->outputs;
    for (size_t d = 0; d < p->dimensions; ++d) {
        size_t in = p->input_shape[d], out = p->output_shape[d], taps = p->kernel[d];
        size_t pad = p->padding[d], stride = p->stride[d], dilation = p->dilation[d];
        if (!in || !out || !taps || !stride || !dilation ||
            in > UINT32_MAX || out > UINT32_MAX / positions || taps > UINT32_MAX / weights ||
            pad > UINT32_MAX || stride > UINT32_MAX || dilation > UINT32_MAX ||
            p->input_strides[d] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        size_t extent = (taps - 1) * dilation + 1;
        if (in + 2 * pad > UINT32_MAX || in + 2 * pad < extent ||
            out != (in + 2 * pad - extent) / stride + 1) {
            return REDWOOD_ERROR;
        }
        positions *= out;
        weights *= taps;
    }
    size_t span;
    if (!redwood_span(p->dimensions, p->input_shape, p->input_strides, &span) ||
        span > UINT32_MAX || (p->channels - 1) * p->channel_stride > UINT32_MAX - span) {
        return REDWOOD_ERROR;
    }
    span += (p->channels - 1) * p->channel_stride;
    if (p->post && (p->gelu || !temporal_layout(p))) return REDWOOD_ERROR;
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = weights * redwood_itemsize(p->weight_dtype);
    inputs[2] = p->outputs * redwood_itemsize(p->bias_dtype);
    outputs[0] = positions * redwood_itemsize(p->output_dtype);
    inputs[3] = p->post == 2 ? outputs[0] : p->post ? sizeof(float) : inputs[2];
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_conv_nd_bias(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Layout layout = {
        .rank = p->dimensions, .in_group = p->channels / p->groups,
        .out_group = p->outputs / p->groups, .channel_stride = p->channel_stride,
        .positions = 1, .taps = 1, .channels = p->outputs, .channels_last = p->channels_last,
        .x_type = p->input_dtype - REDWOOD_FP16, .w_type = p->weight_dtype - REDWOOD_FP16,
        .y_type = p->output_dtype - REDWOOD_FP16,
        .compute_type = (p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32) - REDWOOD_FP16,
        .bias_type = p->bias_dtype - REDWOOD_FP16, .gelu = p->gelu, .post = p->post,
    };
    for (size_t d = 0; d < p->dimensions; ++d) {
        layout.input[d] = p->input_shape[d];
        layout.output[d] = p->output_shape[d];
        layout.window[d] = p->kernel[d];
        layout.stride[d] = p->stride[d];
        layout.padding[d] = p->padding[d];
        layout.dilation[d] = p->dilation[d];
        layout.spacing[d] = p->input_strides[d];
        layout.positions *= layout.output[d];
        layout.taps *= layout.window[d];
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}, {inputs[2], 0}
    };
    if (layout.rank == 2 && layout.in_group == 1 && layout.out_group == 1 &&
        layout.channel_stride == 1 && layout.window[0] == 7 && layout.window[1] == 7 &&
        layout.stride[0] == 1 && layout.stride[1] == 1 && layout.padding[0] == 3 &&
        layout.padding[1] == 3 && layout.dilation[0] == 1 && layout.dilation[1] == 1 &&
        p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
        p->bias_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32) {
        const RedwoodMetalGrid grid = {
            {p->outputs, (layout.input[1] + 1) / 2, (layout.input[0] + 1) / 2}, {32, 4, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, "depthwise_image", bindings, grid);
    }
    if (layout.rank == 1 && layout.in_group == 1 && layout.out_group == 1 &&
        layout.channel_stride == 1 && !layout.channels_last && layout.positions >= 16) {
        const RedwoodMetalGrid grid = {
            {((p->outputs + 31) / 32) * 128, (layout.positions + 31ULL) / 32, 1},
            {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, "depthwise", bindings, grid);
    }
    if (layout.rank == 1 && layout.stride[0] == 1 && layout.dilation[0] == 1 &&
        layout.taps >= 32 && layout.taps % 8 == 0 && layout.out_group % 16 == 0 &&
        layout.channel_stride == 1 && !layout.channels_last && !layout.post &&
        p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
        p->bias_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32) {
        const RedwoodMetalGrid grouped = {
            {((layout.positions + 7ULL) / 8) * 32, layout.out_group / 16, p->groups},
            {32, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, "grouped", bindings, grouped);
    }
    const RedwoodMetalBinding temporal_bindings[] = {
        bindings[0], bindings[1], bindings[2], bindings[3], bindings[4], {inputs[3], 0}
    };
    bool temporal = temporal_layout(p) && (p->post || layout.positions >= 8);
    bool interleaved = layout.rank == 1 && layout.stride[0] == 1 && layout.channel_stride == 1 &&
        layout.in_group % 8 == 0 && layout.out_group % 8 == 0 && !layout.channels_last &&
        layout.positions <= 512 && p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
        p->bias_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32;
    if ((temporal || interleaved) && layout.taps <= 16 && layout.in_group * layout.taps <= 4096 &&
        (layout.in_group > 32 || layout.positions <= 4096)) {
        bool small = layout.positions <= 512;
        size_t rows = small ? 8 : 32, cols = small ? 8 : 16;
        const RedwoodMetalGrid grid = {
            {((layout.positions + cols - 1) / cols) * 32, layout.out_group / rows, p->groups},
            {32, 1, 1}
        };
        const char *entry = small ? "short_time" : "long_time";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, entry, temporal_bindings, grid);
    }
    if (temporal) {
        const RedwoodMetalGrid grid = {
            {((layout.positions + 63ULL) / 64) * 128, layout.out_group / 32, p->groups},
            {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, "temporal", temporal_bindings, grid);
    }
    if (layout.out_group >= 16 && layout.in_group >= 8 && layout.positions >= 8) {
        const RedwoodMetalGrid grid = {
            {((layout.positions + 31ULL) / 32) * 128, (layout.out_group + 31ULL) / 32, p->groups},
            {128, 1, 1}
        };
        if (layout.rank == 1 && !layout.padding[0] && layout.channel_stride == 1 &&
            layout.spacing[0] >= layout.in_group && layout.positions >= 32 &&
            layout.in_group % 8 == 0 && layout.out_group % 32 == 0 &&
            p->input_dtype == REDWOOD_FP32) {
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, "channelwise_input", bindings, grid);
        }
        const char *name = "tiled";
        if (layout.rank == 1 && layout.stride[0] == 2 && !layout.padding[0] && layout.dilation[0] == 1 &&
            (layout.taps == 2 || layout.taps == 3) && layout.spacing[0] == 1 && !layout.channels_last &&
            layout.in_group % 8 == 0 && layout.out_group % 32 == 0 && layout.positions >= 32 &&
            p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
            p->output_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32) {
            name = layout.taps == 2 ? "downsample2" : "downsample3";
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, name, bindings, grid);
    }
    const RedwoodMetalGrid grid = {{p->outputs * layout.positions, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd_bias, "direct", bindings, grid);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_conv_nd_bias_rdl(void) {
    return "from redwood.rdl import Add, Cast, Conv, DType, Gelu, Maximum, Mul, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *,\n"
           "            kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1,\n"
           "            dtype: DType | None=None) -> tuple[Tensor, ...]:\n"
           "    result = Conv(x, weight, kernel=kernel, stride=stride,\n"
           "                  padding=padding, dilation=dilation, groups=groups, bias=bias)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "\n"
           "def with_gelu(x: Tensor, weight: Tensor, gelu_bias: Tensor, *,\n"
           "              kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1):\n"
           "    return (Gelu(Conv(x, weight, kernel=kernel, stride=stride, padding=padding,\n"
           "                      dilation=dilation, groups=groups, bias=gelu_bias)),)\n"
           "def with_leaky_relu(x: Tensor, weight: Tensor, bias: Tensor, slope: Tensor, *,\n"
           "                    kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1):\n"
           "    y = Conv(x, weight, kernel=kernel, stride=stride, padding=padding,\n"
           "             dilation=dilation, groups=groups, bias=bias)\n"
           "    return (Maximum(y, Mul(y, slope)),)\n"
           "\n"
           "def with_residual(x: Tensor, weight: Tensor, bias: Tensor, residual: Tensor, *,\n"
           "                  kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1):\n"
           "    y = Conv(x, weight, kernel=kernel, stride=stride, padding=padding,\n"
           "             dilation=dilation, groups=groups, bias=bias)\n"
           "    return (Add(residual, y),)\n"
           "\n"
           "physical_inputs = ('x', 'weight', 'bias', 'bias')\n"
           "pattern_variants = {with_gelu: ('x', 'weight', 'gelu_bias', 'gelu_bias'),\n"
           "                    with_leaky_relu: ('x', 'weight', 'bias', 'slope'),\n"
           "                    with_residual: ('x', 'weight', 'bias', 'residual')}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, y = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    k, groups = c.attrs['kernel'], c.attrs.get('groups', 1)\n"
           "    n = len(k)\n"
           "    if not 1 <= n <= 3 or any(v <= 0 for v in k):\n"
           "        raise ValueError('convolution requires one to three positive kernel dimensions')\n"
           "    if len(x.shape) != n + 1 or len(w.shape) != n + 2 or len(y.shape) != n + 1:\n"
           "        raise ValueError('convolution ranks differ')\n"
           "    channels = x.shape[0]\n"
           "    if groups <= 0 or channels.op != 'const' or channels.value % groups:\n"
           "        raise ValueError('convolution requires fixed divisible channels')\n"
           "    if w.shape[2:] != tuple(_constant_expression(v) for v in k):\n"
           "        raise ValueError('convolution weight kernel differs')\n"
           "    out = w.shape[0]\n"
           "    if (w.shape[1] != _constant_expression(channels.value // groups)\n"
           "            or y.shape[0] != out or out.op != 'const' or out.value % groups):\n"
           "        raise ValueError('convolution channel shapes differ')\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (x, w, y)):\n"
           "        raise ValueError('convolution requires floating tensors')\n"
           "    def matches(t, expected):\n"
           "        strides = t.strides or _contiguous_strides(t.shape)\n"
           "        return all(size == _constant_expression(1) or actual == wanted\n"
           "                   for size, actual, wanted in zip(t.shape, strides, expected, strict=True))\n"
           "    if not matches(w, _contiguous_strides(w.shape)):\n"
           "        raise ValueError('convolution requires contiguous weights')\n"
           "    last = not matches(y, _contiguous_strides(y.shape))\n"
           "    if last:\n"
           "        expected = (_constant_expression(1), *_contiguous_strides((*y.shape[1:], out))[:-1])\n"
           "        if not matches(y, expected):\n"
           "            raise ValueError('convolution requires channel-first or channel-last output storage')\n"
           "    gelu = 'gelu_bias' in c.inputs\n"
           "    bias = c.inputs['gelu_bias' if gelu else 'bias']\n"
           "    if bias.shape != (out,) or bias.dtype not in ('fp16', 'bf16', 'fp32'):\n"
           "        raise ValueError('convolution requires a floating bias per output channel')\n"
           "    if not matches(bias, _contiguous_strides(bias.shape)):\n"
           "        raise ValueError('convolution requires contiguous bias')\n"
           "    def axes(name, default):\n"
           "        value = c.attrs.get(name, default)\n"
           "        values = (value,) * n if isinstance(value, int) else value\n"
           "        minimum = 0 if name in ('padding', 'output_padding') else 1\n"
           "        if not isinstance(values, tuple) or len(values) != n or any(not isinstance(v, int) or v < minimum for v in values):\n"
           "            raise ValueError('invalid convolution ' + name)\n"
           "        return values\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    post = 1 if 'slope' in c.inputs else 2 if 'residual' in c.inputs else 0\n"
           "    if post:\n"
           "        extra = c.inputs['slope' if post == 1 else 'residual']\n"
           "        if any(t.dtype != 'fp32' for t in (x, w, bias, y, extra)):\n"
           "            raise ValueError('expected an FP32 temporal convolution')\n"
           "        if (n != 1 or last or axes('stride', 1)[0] != 1 or xs[1] != _constant_expression(1)\n"
           "                or out.op != 'const' or out.value // groups % 32\n"
           "                or channels.value // groups < 8 or channels.value // groups * k[0] % 16):\n"
           "            raise ValueError('requires a compatible temporal layout')\n"
           "        if extra.shape != (() if post == 1 else y.shape) or not matches(extra, _contiguous_strides(extra.shape)):\n"
           "            raise ValueError('expected scalar slope or contiguous residual')\n"
           "    return dict(dimensions=n, channels=channels, outputs=out, groups=groups,\n"
           "                input_shape=x.shape[1:], output_shape=y.shape[1:], kernel=k,\n"
           "                channel_stride=xs[0], input_strides=xs[1:], channels_last=int(last),\n"
           "                stride=axes('stride', 1), padding=axes('padding', 0),\n"
           "                dilation=axes('dilation', 1), output_padding=axes('output_padding', 0),\n"
           "                input_dtype=_DTYPE_IDS[x.dtype], weight_dtype=_DTYPE_IDS[w.dtype],\n"
           "                output_dtype=_DTYPE_IDS[y.dtype], bias_dtype=_DTYPE_IDS[bias.dtype], gelu=int(gelu), post=post)\n";
}

#pragma clang diagnostic pop

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_conv_nd_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"dimensions", "size_t", offsetof(Parameters, dimensions), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"groups", "size_t", offsetof(Parameters, groups), NULL},
        {"input_shape", "size_t", offsetof(Parameters, input_shape), "dimensions"},
        {"output_shape", "size_t", offsetof(Parameters, output_shape), "dimensions"},
        {"kernel", "size_t", offsetof(Parameters, kernel), "dimensions"},
        {"stride", "size_t", offsetof(Parameters, stride), "dimensions"},
        {"padding", "size_t", offsetof(Parameters, padding), "dimensions"},
        {"dilation", "size_t", offsetof(Parameters, dilation), "dimensions"},
        {"output_padding", "size_t", offsetof(Parameters, output_padding), "dimensions"},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"post", "uint32_t", offsetof(Parameters, post), NULL},
        {"gelu", "uint32_t", offsetof(Parameters, gelu), NULL},
        {"channels_last", "uint32_t", offsetof(Parameters, channels_last), NULL},
        {"channel_stride", "size_t", offsetof(Parameters, channel_stride), NULL},
        {"input_strides", "size_t", offsetof(Parameters, input_strides), "dimensions"},
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        4, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_conv_nd_bias_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
