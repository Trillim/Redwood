typedef struct {
    unsigned int heads, kv_heads, queries, length, values, key_dim, value_dim;
    unsigned int q_head, q_token, q_channel;
    unsigned int k_head, k_token, k_channel;
    unsigned int v_head, v_token, v_channel;
    unsigned int q_dtype, k_dtype, v_dtype, output_dtype;
    unsigned int causal, windowed, window, default_scale;
    float scale;
} Attention;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { FP16 = 9, BF16 = 10, FP32 = 11 };

static inline float read_value(device const uchar *data, size_t index, uint dtype) {
    if (dtype == BF16) return as_type<float>(uint(reinterpret_cast<device const ushort *>(data)[index]) << 16);
    if (dtype == FP16) return float(reinterpret_cast<device const half *>(data)[index]);
    return reinterpret_cast<device const float *>(data)[index];
}

static inline float4 read_four(device const uchar *data, size_t index, uint dtype) {
    if (dtype == FP32) return *reinterpret_cast<device const packed_float4 *>(data + index * 4);
    ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(data + index * 2);
    return dtype == BF16 ? float4(as_type<bfloat4>(bits)) : float4(as_type<half4>(bits));
}

static inline ushort to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline void write_value(device uchar *data, size_t index, uint dtype, float value) {
    if (dtype == BF16) {
        reinterpret_cast<device ushort *>(data)[index] = to_bf16(value);
    } else if (dtype == FP16) {
        reinterpret_cast<device half *>(data)[index] = half(value);
    } else {
        reinterpret_cast<device float *>(data)[index] = value;
    }
}

static inline uint2 bounds(constant Attention &p, uint query) {
    uint position = uint(max(long(query) + p.length - p.queries + 1, 0L));
    return uint2(p.windowed && position > p.window ? position - p.window : 0,
                 p.causal ? position : p.length);
}

kernel void attend(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant Attention &p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint query = group.x, head = group.y, kv = head / (p.heads / p.kv_heads);
    uint2 limits = bounds(p, query);
    size_t q_row = size_t(query) * p.q_token + size_t(head) * p.q_head;
    uint start = group.z * 128;
    float acc[4] = {};
    float high = -INFINITY, mass = 0;
    for (uint token = limits.x; token < limits.y; ++token) {
        size_t key = size_t(token) * p.k_token + size_t(kv) * p.k_head;
        size_t value = size_t(token) * p.v_token + size_t(kv) * p.v_head;
        float score = 0;
        for (size_t d = lane; d < p.key_dim; d += 32) {
            float a = read_value(q, q_row + d * p.q_channel, p.q_dtype);
            float b = read_value(k, key + d * p.k_channel, p.k_dtype);
            score = fma(a, b, score);
        }
        score = simd_sum(score) * p.scale;
        float next = max(high, score);
        float pivot = next == -INFINITY ? 0 : next;
        float previous = fast::exp2(high - pivot), weight = fast::exp2(score - pivot);
        high = next;
        mass = fma(mass, previous, weight);
        for (uint i = 0; i < 4; ++i) {
            uint d = start + lane + i * 32;
            if (d < p.value_dim) {
                float x = read_value(v, value + size_t(d) * p.v_channel, p.v_dtype);
                acc[i] = fma(x, weight, acc[i] * previous);
            }
        }
    }
    size_t row = (size_t(query) * p.heads + head) * p.value_dim;
    for (uint i = 0; i < 4; ++i) {
        uint d = start + lane + i * 32;
        if (d < p.value_dim) write_value(out, row + d, p.output_dtype, mass > 0 ? acc[i] / mass : 0);
    }
}

// One SIMD group computes a slice of the cache for queries sharing a KV head.
template <uint width, uint rows, uint dtype>
static inline void decode(
    device const uchar *q, device const uchar *k, device const uchar *v,
    device float *partial, constant Attention &p, uint blocks, uint3 group, uint lane
) {
    uint ratio = p.heads / p.kv_heads;
    uint groups = (ratio - 1) / rows + 1;
    uint kv = group.x / groups, first = (group.x % groups) * rows;
    uint first_head = kv * ratio + first;
    size_t query = size_t(group.z) * p.q_token + size_t(first_head) * p.q_head;
    uint2 limits = bounds(p, group.z);
    // On 64-wide BF16 heads each eight-lane group reduces a different
    // key tile. Merge their online softmax states once after the loop.
    constexpr bool quartered = width == 64 && dtype == BF16;
    constexpr uint slices = quartered ? 4 : 1, batch = quartered ? 2 : 4;
    constexpr uint stride = quartered ? 32 : 128;
    constexpr uint vectors = (width + stride - 1) / stride;
    uint slice = quartered ? lane / 8 : 0;
    uint channel = lane * 4 % min(width, stride);
    uint begin = limits.x + (group.y * slices + slice) * batch, end = limits.y;
    float4 queries[rows][vectors], acc[rows][vectors] = {};
    float high[rows], mass[rows] = {};
    #pragma unroll
    for (uint h = 0; h < rows; ++h) {
        high[h] = -INFINITY;
        #pragma unroll
        for (uint i = 0; i < vectors; ++i) {
            size_t index = query + size_t(h) * p.q_head + channel + i * stride;
            queries[h][i] = (quartered || lane * 4 < width) && first + h < ratio ? read_four(q, index, p.q_dtype) : float4(0);
        }
    }
    // Renormalize once per tile, excluding the tail from the softmax.
    for (uint token = begin; token < end; token += batch * blocks * slices) {
        float scores[rows][batch], next[rows], pivot[rows];
        #pragma unroll
        for (uint h = 0; h < rows; ++h) next[h] = high[h];
        #pragma unroll
        for (uint j = 0; j < batch; ++j) {
            size_t key = size_t(min(token + j, end - 1)) * p.k_token + size_t(kv) * p.k_head + channel;
            float4 keys[vectors];
            #pragma unroll
            for (uint i = 0; i < vectors; ++i) {
                keys[i] = read_four(k, key + i * stride, dtype ? dtype : p.k_dtype);
            }
            #pragma unroll
            for (uint h = 0; h < rows; ++h) {
                float score = 0;
                #pragma unroll
                for (uint i = 0; i < vectors; ++i) score += dot(queries[h][i], keys[i]);
                if (quartered) {
                    score += simd_shuffle_xor(score, ushort(4));
                    score += simd_shuffle_xor(score, ushort(2));
                    score += simd_shuffle_xor(score, ushort(1));
                } else {
                    score = simd_sum(score);
                }
                score *= p.scale;
                scores[h][j] = token + j < end ? score : -INFINITY;
                next[h] = max(next[h], scores[h][j]);
            }
        }
        #pragma unroll
        for (uint h = 0; h < rows; ++h) {
            pivot[h] = next[h] == -INFINITY ? 0 : next[h];
            float previous = fast::exp2(high[h] - pivot[h]);
            high[h] = next[h];
            mass[h] *= previous;
            #pragma unroll
            for (uint i = 0; i < vectors; ++i) acc[h][i] *= previous;
        }
        #pragma unroll
        for (uint j = 0; j < batch; ++j) {
            size_t value = size_t(min(token + j, end - 1)) * p.v_token + size_t(kv) * p.v_head + channel;
            float4 values[vectors];
            #pragma unroll
            for (uint i = 0; i < vectors; ++i) values[i] = read_four(v, value + i * stride, dtype ? dtype : p.v_dtype);
            #pragma unroll
            for (uint h = 0; h < rows; ++h) {
                float weight = fast::exp2(scores[h][j] - pivot[h]);
                mass[h] += weight;
                #pragma unroll
                for (uint i = 0; i < vectors; ++i) acc[h][i] = fma(values[i], weight, acc[h][i]);
            }
        }
    }
    if (quartered) {
        #pragma unroll
        for (uint h = 0; h < rows; ++h) {
            float top = max(high[h], simd_shuffle_xor(high[h], ushort(16)));
            top = max(top, simd_shuffle_xor(top, ushort(8)));
            float weight = fast::exp2(high[h] - (top == -INFINITY ? 0 : top));
            high[h] = top;
            mass[h] *= weight;
            mass[h] += simd_shuffle_xor(mass[h], ushort(16));
            mass[h] += simd_shuffle_xor(mass[h], ushort(8));
            #pragma unroll
            for (uint i = 0; i < vectors; ++i) {
                acc[h][i] *= weight;
                acc[h][i] += simd_shuffle_xor(acc[h][i], ushort(16));
                acc[h][i] += simd_shuffle_xor(acc[h][i], ushort(8));
            }
        }
    }
    if (lane * 4 >= min(width, stride)) return;
    #pragma unroll
    for (uint h = 0; h < rows; ++h) {
        if (first + h >= ratio) break;
        size_t row = size_t(group.z) * p.heads + first_head + h;
        auto dest = partial + (row * blocks + group.y) * (width + 4);
        if (lane == 0) {
            dest[width] = high[h];
            dest[width + 1] = mass[h];
        }
        #pragma unroll
        for (uint i = 0; i < vectors; ++i) {
            *reinterpret_cast<device packed_float4 *>(dest + channel + i * stride) = acc[h][i];
        }
    }
}

#define DECODE(width, rows, dtype, suffix) \
    kernel void decode_##width##_##rows##suffix( \
        device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]], \
        device const uchar *v [[buffer(2)]], device float *partial [[buffer(3)]], \
        constant Attention &p [[buffer(4)]], constant uint &blocks [[buffer(5)]], \
        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
        uint simd [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]] \
    ) { \
        group.x = group.x * groups + simd; \
        decode<width, rows, dtype>(q, k, v, partial, p, blocks, group, lane); \
    }

#define DECODE_WIDTH(width) \
    DECODE(width, 1, 0, _float) \
    DECODE(width, 2, 0, _float) \
    DECODE(width, 1, BF16, _bf16) \
    DECODE(width, 2, BF16, _bf16) \
    DECODE(width, 1, FP16, _fp16) \
    DECODE(width, 2, FP16, _fp16)

DECODE_WIDTH(64)
DECODE_WIDTH(128)
DECODE_WIDTH(256)

kernel void merge(
    device const float *partial [[buffer(0)]], device uchar *out [[buffer(1)]],
    constant Attention &p [[buffer(2)]], constant uint &blocks [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint width = p.value_dim, stride = width + 4, column = group.x * 32 + lane;
    size_t row = size_t(group.z) * p.heads + group.y;
    partial += row * blocks * stride;
    threadgroup float maxima[32], masses[32], sums[32][32+1];
    float high = -INFINITY;
    for (uint i = lane + simd * 32; i < blocks; i += 1024) high = max(high, partial[i * stride + width]);
    high = simd_max(high);
    if (!lane) maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high = simd_max(maxima[lane]);
    if (high == -INFINITY) high = 0;
    float acc = 0, mass = 0;
    for (uint i = simd; i < blocks; i += 32) {
        float weight = fast::exp2(partial[i * stride + width] - high);
        mass = fma(weight, partial[i * stride + width + 1], mass);
        acc = fma(weight, partial[i * stride + column], acc);
    }
    if (!lane) masses[simd] = mass;
    sums[lane][simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group now reduces one column across all partitions.
    mass = simd_sum(masses[lane]);
    float total = simd_sum(sums[simd][lane]);
    if (!lane) write_value(out, row * width + group.x * 32 + simd, p.output_dtype, mass > 0 ? total / mass : 0);
}

// BF16 tiles are staged as raw bits in half matrices.
template <typename Fragment>
static inline auto as_bf16(Fragment bits) {
    simdgroup_matrix<bfloat, 8, 8> result;
    for (uint i = 0; i < 2; ++i) {
        half value = bits.thread_elements()[i];
        result.thread_elements()[i] = as_type<bfloat>(value);
    }
    return result;
}

template <typename Quad>
static inline Quad read_tile(device const uchar *data, size_t index, uint dtype) {
    return read_four(data, index, dtype);
}

template <>
inline half4 read_tile<half4>(device const uchar *data, size_t index, uint dtype) {
    return *reinterpret_cast<device const packed_half4 *>(data + 2 * index);
}

// Each SIMD group keeps eight rows in registers. Splitting wide outputs
// across two groups makes room for both the accumulators and softmax state.
template <uint width, uint splits, uint rows, bool bf16, typename T, typename Quad, bool fp32 = false>
static inline void tiled(
    device const uchar *q, device const uchar *k, device const uchar *v,
    device uchar *out, constant Attention &p, uint2 group, uint tid, uint simd, uint lane,
    threadgroup Quad *queries, threadgroup Quad *keys, threadgroup Quad *values, threadgroup float2 *parts
) {
    constexpr uint columns = width / splits, threads = 4 * rows * splits;
    constexpr bool padded = bf16 && width == 64;
    constexpr uint quads = sizeof(T) == 2 && (width == threads || padded) ? 2 : 1;
    // Pair two score fragments to halve the number of softmax updates.
    constexpr bool paired = width == 32 || padded || width * sizeof(T) == 256;
    constexpr uint tokens = paired ? 16 : 8;
    constexpr uint stride = padded ? width + 8 : paired ? width : width + 4;
    uint head = group.x, kv = head / (p.heads / p.kv_heads);
    // Schedule the longest causal tiles first.
    uint start = ((p.queries - 1) / rows - group.y) * rows;
    uint query = (simd / splits) * 8, offset = (simd % splits) * columns;
    // Each lane owns two adjacent columns of an 8x8 matrix fragment.
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint qi = start + query + row;
    uint2 limits = bounds(p, min(qi, p.queries - 1));
    uint first = bounds(p, start).x, last = bounds(p, min(start + rows - 1, p.queries - 1)).y;
    #pragma unroll
    for (uint chunk = tid; chunk < rows * width / 4; chunk += threads) {
        uint index = min(start + chunk / (width / 4), p.queries - 1);
        size_t source = size_t(index) * p.q_token + size_t(head) * p.q_head + chunk * 4 % width;
        queries[chunk] = read_tile<Quad>(q, source, fp32 ? FP32 : p.q_dtype);
    }
    // A single SIMD group per query tile leaves room to reuse the query fragments.
    constexpr bool cache_query = splits == 1 && (sizeof(T) == 2 || paired);
    simdgroup_matrix<T, 8, 8> cached[columns / 8];
    if (cache_query) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < columns / 8; ++i) {
            simdgroup_load(cached[i], reinterpret_cast<threadgroup T *>(queries) + query * width + i * 8, width);
        }
    }
    static_assert(!paired || (cache_query && rows == 2 * tokens), "invalid shared query tile");
    if (paired) {
        // Finish caching all query fragments before overwriting the tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        keys = queries;
        values = queries + tokens * stride / 4;
    }
    simdgroup_float8x8 acc[columns / 8];
    #pragma unroll
    for (uint i = 0; i < columns / 8; ++i) acc[i] = simdgroup_float8x8(0);
    float high = -INFINITY, mass = 0;
    for (uint token = first; token < last; token += tokens) {
        #pragma unroll
        for (uint chunk = tid * quads; chunk < tokens * width / 4; chunk += threads * quads) {
            // The score mask excludes padded lanes from the softmax.
            uint row_in_tile = chunk / (width / 4), channel = chunk * 4 % width;
            uint index = min(token + row_in_tile, last - 1);
            size_t a = size_t(index) * p.k_token + size_t(kv) * p.k_head + channel;
            size_t b = size_t(index) * p.v_token + size_t(kv) * p.v_head + channel;
            uint tile = chunk + row_in_tile * ((stride - width) / 4);
            #pragma unroll
            for (uint i = 0; i < quads; ++i) {
                keys[tile + i] = read_tile<Quad>(k, a + 4 * i, fp32 ? FP32 : p.k_dtype);
                values[tile + i] = read_tile<Quad>(v, b + 4 * i, fp32 ? FP32 : p.v_dtype);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scores(0), tail;
        if (paired) tail = simdgroup_float8x8(0);
        #pragma unroll
        for (uint i = offset; i < offset + columns; i += 8) {
            simdgroup_matrix<T, 8, 8> key, second, input;
            auto data = reinterpret_cast<threadgroup T *>(keys) + i;
            simdgroup_load(key, data, stride, ulong2(0), true);
            if (paired) simdgroup_load(second, data + 8 * stride, stride, ulong2(0), true);
            if (cache_query) input = cached[i / 8];
            else simdgroup_load(input, reinterpret_cast<threadgroup T *>(queries) + query * width + i, width);
            if (bf16) {
                simdgroup_multiply_accumulate(scores, as_bf16(input), as_bf16(key), scores);
                if (paired) simdgroup_multiply_accumulate(tail, as_bf16(input), as_bf16(second), tail);
            } else {
                simdgroup_multiply_accumulate(scores, input, key, scores);
                if (paired) simdgroup_multiply_accumulate(tail, input, second, tail);
            }
        }
        thread auto &a = scores.thread_elements();
        // The two groups sharing a query tile exchange partial dot products.
        if (splits == 2) {
            uint slot = simd * 32 + lane;
            parts[slot] = float2(a[0], a[1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float2 pair = parts[slot ^ 32u];
            a[0] += pair[0];
            a[1] += pair[1];
        }
        uint j = token + col;
        a[0] = j >= limits.x && j < limits.y ? a[0] * p.scale : -INFINITY;
        a[1] = j + 1 >= limits.x && j + 1 < limits.y ? a[1] * p.scale : -INFINITY;
        float next = max(a[0], a[1]);
        if (paired) {
            thread auto &b = tail.thread_elements();
            b[0] = j + 8 >= limits.x && j + 8 < limits.y ? b[0] * p.scale : -INFINITY;
            b[1] = j + 9 >= limits.x && j + 9 < limits.y ? b[1] * p.scale : -INFINITY;
            next = max(next, max(b[0], b[1]));
        }
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(8)));
        next = max(high, next);
        float pivot = next == -INFINITY ? 0 : next;
        float old = fast::exp2(high - pivot);
        high = next;
        a[0] = fast::exp2(a[0] - pivot);
        a[1] = fast::exp2(a[1] - pivot);
        float sum = a[0] + a[1];
        if (paired) {
            thread auto &b = tail.thread_elements();
            b[0] = fast::exp2(b[0] - pivot);
            b[1] = fast::exp2(b[1] - pivot);
            sum += b[0] + b[1];
        }
        mass = fma(mass, old, sum);
        #pragma unroll
        for (uint i = 0; i < columns / 8; ++i) {
            simdgroup_matrix<T, 8, 8> value, second;
            auto data = reinterpret_cast<threadgroup T *>(values) + offset + i * 8;
            simdgroup_load(value, data, stride);
            if (paired) simdgroup_load(second, data + 8 * stride, stride);
            thread auto &result = acc[i].thread_elements();
            result[0] *= old;
            result[1] *= old;
            if (bf16) {
                simdgroup_multiply_accumulate(acc[i], scores, as_bf16(value), acc[i]);
                if (paired) simdgroup_multiply_accumulate(acc[i], tail, as_bf16(second), acc[i]);
            } else {
                simdgroup_multiply_accumulate(acc[i], scores, value, acc[i]);
                if (paired) simdgroup_multiply_accumulate(acc[i], tail, second, acc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // All four lanes of a row used the same rescaling, so reduce their sums just once.
    mass += simd_shuffle_xor(mass, ushort(1));
    mass += simd_shuffle_xor(mass, ushort(8));
    if (qi >= p.queries) return;
    size_t target = (size_t(qi) * p.heads + head) * width + offset + col;
    float inverse = mass > 0 ? 1.0f / mass : 0;
    #pragma unroll
    for (uint i = 0; i < columns / 8; ++i) {
        thread auto &result = acc[i].thread_elements();
        write_value(out, target + i * 8, fp32 ? FP32 : p.output_dtype, result[0] * inverse);
        write_value(out, target + i * 8 + 1, fp32 ? FP32 : p.output_dtype, result[1] * inverse);
    }
}

kernel void small_f32(
    device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]],
    device const uchar *v [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant Attention &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Paired tiles reuse query storage for K and V after caching the queries.
    threadgroup float4 tile[32 * 64 / 4];
    threadgroup float2 parts[1];
    tiled<64, 1, 32, false, float, float4, true>(q, k, v, out, p, group, tid, simd, lane,
            tile, tile, tile, parts);
}

#define PREFILL(width, splits, rows, bf16, dtype, T) \
    kernel void prefill_##dtype##_##width( \
        device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]], \
        device const uchar *v [[buffer(2)]], device uchar *out [[buffer(3)]], \
        constant Attention &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
        uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]] \
    ) { \
        threadgroup T##4 queries[rows / 4 * (width + ((bf16 && width == 64) ? 8 : 0))], keys[2 * (width + 4)], values[2 * (width + 4)]; \
        threadgroup float2 parts[4 * rows * splits]; \
        tiled<width, splits, rows, bf16, T>(q, k, v, out, p, group, tid, simd, lane, \
            queries, keys, values, parts); \
    }

PREFILL(32, 1, 32, true, bf16, half)
PREFILL(64, 1, 32, true, bf16, half)
PREFILL(128, 1, 32, true, bf16, half)
PREFILL(256, 2, 32, true, bf16, half)
PREFILL(32, 1, 32, false, fp16, half)
PREFILL(64, 1, 32, false, fp16, half)
PREFILL(128, 1, 32, false, fp16, half)
PREFILL(256, 2, 32, false, fp16, half)
PREFILL(32, 1, 32, false, float, float)
PREFILL(64, 1, 32, false, float, float)
PREFILL(128, 1, 32, false, float, float)
PREFILL(256, 2, 8, false, float, float)

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_attention_bf16);

// Allocation uses maximum shapes. Reserve split-query scratch even when the
// maximum query count selects the prefill path.
static uint32_t block_count(const Attention *p) {
    uint32_t n = p->windowed && p->window < p->length ? p->window : p->length;
    if (!n) return 0;
    if (n <= 1024) return 32;
    return n >= 8192 ? 256 : (n + 31) / 32;
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Attention *p = parameters;
    if (!p->kv_heads || p->heads % p->kv_heads || !p->key_dim || !p->value_dim ||
        p->queries > INT32_MAX || p->length > INT32_MAX || p->values != p->length ||
        !redwood_float(p->output_dtype) ||
        p->causal > 1 || p->windowed > 1 || p->default_scale > 1 || !isfinite(p->scale)) {
        return REDWOOD_ERROR;
    }
    const size_t shapes[][3] = {
        {p->heads, p->queries, p->key_dim},
        {p->kv_heads, p->length, p->key_dim},
        {p->kv_heads, p->length, p->value_dim}
    };
    const size_t strides[][3] = {
        {p->q_head, p->q_token, p->q_channel},
        {p->k_head, p->k_token, p->k_channel},
        {p->v_head, p->v_token, p->v_channel}
    };
    const uint32_t dtypes[] = {p->q_dtype, p->k_dtype, p->v_dtype};
    for (unsigned i = 0; i < 3; ++i) {
        size_t span;
        if (!redwood_float(dtypes[i]) || !redwood_span(3, shapes[i], strides[i], &span)
            || span > SIZE_MAX / redwood_itemsize(dtypes[i])) return REDWOOD_ERROR;
        inputs[i] = span * redwood_itemsize(dtypes[i]);
    }
    size_t rows = (size_t)p->queries * p->heads;
    size_t partials = (size_t)block_count(p) * p->heads;
    if (rows > SIZE_MAX / p->value_dim / redwood_itemsize(p->output_dtype) ||
        partials > SIZE_MAX / (p->value_dim + 4ull) / sizeof(float)) return REDWOOD_ERROR;
    outputs[0] = rows * p->value_dim * redwood_itemsize(p->output_dtype);
    *scratch = partials * (p->value_dim + 4ull) * sizeof(float);
    return REDWOOD_OK;
}

#define PROGRAMS(width) { \
    {"decode_" #width "_1_float", "decode_" #width "_2_float"}, \
    {"decode_" #width "_1_bf16", "decode_" #width "_2_bf16"}, \
    {"decode_" #width "_1_fp16", "decode_" #width "_2_fp16"} \
}
static const char *const decode_programs[][3][2] = {PROGRAMS(64), PROGRAMS(128), PROGRAMS(256)};
#undef PROGRAMS

REDWOOD_KERNEL RedwoodStatus redwood_metal_attention_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    Attention p = *(const Attention *)parameters;
    if (!p.heads || !p.queries) return REDWOOD_OK;
    p.scale = (p.default_scale ? 1.0f / sqrtf((float)p.key_dim) : p.scale) * 1.44269504089f;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {p.length ? inputs[1] : inputs[0], 0},
        {p.length ? inputs[2] : inputs[0], 0}, {outputs[0], 0}, {&p, sizeof(p)}
    };
    uint32_t width = p.key_dim;
    if (width == p.value_dim && (width == 32 || width == 64 || width == 128 || width == 256)
        && p.q_channel == 1 && p.k_channel == 1 && p.v_channel == 1) {
        uint32_t dtype = p.k_dtype == p.v_dtype ? p.k_dtype : REDWOOD_FP32;
        unsigned format = dtype == REDWOOD_BF16 ? 1 : dtype == REDWOOD_FP16 ? 2 : 0;
        uint32_t blocks = block_count(&p);
        if (width >= 64 && p.queries < 8 && p.queries <= p.length && blocks) {
            unsigned size = width == 64 ? 0 : width == 128 ? 1 : 2;
            // Share the split budget across query rows without growing scratch.
            blocks /= p.queries;
            const RedwoodMetalBinding split[] = {
                bindings[0], bindings[1], bindings[2], {scratch, 0}, bindings[4], {&blocks, sizeof(blocks)}
            };
            uint32_t ratio = p.heads / p.kv_heads;
            uint32_t rows = ratio > 1 ? 2 : 1;
            uint32_t pairs = (ratio - 1) / rows + 1;
            size_t groups = (size_t)p.kv_heads * pairs;
            uint32_t simds = 1;
            // Keep pairs sharing a KV head together and limit partial-result traffic.
            bool half_decode = dtype == REDWOOD_FP16 && (width == 128 || width == 256);
            if (p.queries == 1 && (half_decode || (dtype == REDWOOD_BF16 && (width == 64 || width == 256)))) {
                if (width == 256 && pairs <= 4) simds = pairs;
                uint32_t limit = (half_decode || simds > 1 ? 512 : 1024) / groups;
                if (limit < 64) limit = 64;
                if (blocks > limit) blocks = limit;
            }
            const RedwoodMetalGrid grid = {{32 * groups, blocks, p.queries}, {32 * simds, 1, 1}};
            const char *entry = decode_programs[size][format][rows - 1];
            RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bf16, entry, split, grid);
            if (status != REDWOOD_OK) return status;
            const RedwoodMetalBinding merge[] = {split[3], bindings[3], bindings[4], split[5]};
            const RedwoodMetalGrid reduce = {{width * 32, p.heads, p.queries}, {1024, 1, 1}};
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bf16, "merge", merge, reduce);
        }
        if (width == 64 && p.length <= 256 && p.queries >= 8 && p.queries <= 256 &&
            p.q_dtype == REDWOOD_FP32 && p.k_dtype == REDWOOD_FP32 &&
            p.v_dtype == REDWOOD_FP32 && p.output_dtype == REDWOOD_FP32) {
            const RedwoodMetalGrid grid = {{128 * (size_t)p.heads, (p.queries + 31) / 32, 1}, {128, 1, 1}};
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bf16, "small_f32", bindings, grid);
        }
        if (p.queries >= 8) {
            unsigned size = width == 32 ? 0 : width == 64 ? 1 : width == 128 ? 2 : 3;
            static const char *const entries[][4] = {
                {"prefill_float_32", "prefill_float_64", "prefill_float_128", "prefill_float_256"},
                {"prefill_bf16_32", "prefill_bf16_64", "prefill_bf16_128", "prefill_bf16_256"},
                {"prefill_fp16_32", "prefill_fp16_64", "prefill_fp16_128", "prefill_fp16_256"}
            };
            if (p.q_dtype != dtype) format = 0;
            uint32_t rows = width == 256 && !format ? 8 : 32;
            uint32_t threads = rows * (width == 256 ? 8 : 4);
            const RedwoodMetalGrid grid = {
                {(size_t)p.heads * threads, (p.queries + rows - 1ull) / rows, 1}, {threads, 1, 1}
            };
            const char *entry = entries[format][size];
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bf16, entry, bindings, grid);
        }
    }
    const RedwoodMetalGrid grid = {{p.queries * 32ull, p.heads, (p.value_dim + 127ull) / 128}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bf16, "attend", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_attention_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _contiguous_strides\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale = None, window = None, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n"
           "def bind(context):\n"
           "    result = _attention(context)\n"
           "    q, k, v = (context.inputs[name] for name in ('q', 'k', 'v'))\n"
           "    if k.shape[1] != v.shape[1] or q.shape[2] != k.shape[2]:\n"
           "        raise ValueError('expected matching KV heads and query/key widths')\n"
           "    out = context.outputs[0]\n"
           "    if out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('expected contiguous attention output')\n"
           "    result['values'] = v.shape[0]\n"
           "    del result['rank']\n"
           "    for name in ('q', 'k', 'v'):\n"
           "        if context.inputs[name].dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "            raise ValueError('Metal attention requires floating point inputs')\n"
           "        del result[name + '_rows'], result[name + '_columns']\n"
           "        strides = result.pop(name + '_strides')\n"
           "        for axis, stride in zip(('head', 'token', 'channel'), strides):\n"
           "            result[name + '_' + axis] = stride\n"
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_attention_bf16_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Attention, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(heads), FIELD(kv_heads), FIELD(queries), FIELD(length), FIELD(values), FIELD(key_dim), FIELD(value_dim),
        FIELD(q_head), FIELD(q_token), FIELD(q_channel),
        FIELD(k_head), FIELD(k_token), FIELD(k_channel),
        FIELD(v_head), FIELD(v_token), FIELD(v_channel),
        FIELD(q_dtype), FIELD(k_dtype), FIELD(v_dtype), FIELD(output_dtype),
        FIELD(causal), FIELD(windowed), FIELD(window), FIELD(default_scale),
        {"scale", "float", offsetof(Attention, scale), NULL}
    };
#undef FIELD
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Attention), REDWOOD_ALIGNOF(Attention), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_attention_bf16_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &capabilities;
}

#endif
