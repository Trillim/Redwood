typedef struct {
    unsigned int heads, kv_heads, queries, length, key_dim, value_dim;
    unsigned int q_head, q_token, q_channel;
    unsigned int k_head, k_token, k_channel;
    unsigned int v_head, v_token, v_channel;
    unsigned int q_dtype, k_dtype, v_dtype, output_dtype;
    unsigned int causal, windowed, window, default_scale;
    unsigned int sinks, bias_dtype, bias_head, bias_query, bias_key;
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
    return dtype == BF16 ? as_type<float4>(uint4(bits) << 16) : float4(as_type<half4>(bits));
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

template <bool bf16_sinks>
static inline float score(
    device const uchar *bias, constant Attention &p, size_t offset, uint key,
    uint2 limits, float product
) {
    if (key < limits.x || key >= limits.y) return -INFINITY;
    if (bf16_sinks || p.q_dtype == p.k_dtype) {
        if (bf16_sinks || p.q_dtype == BF16) product = as_type<float>(uint(to_bf16(product)) << 16);
        else if (p.q_dtype == FP16) product = float(half(product));
    }
    float value = product * p.scale;
    if (!bf16_sinks && !p.sinks) value += read_value(bias, offset + size_t(key) * p.bias_key, p.bias_dtype) * 1.44269504089f;
    return value;
}

static inline simdgroup_float8x8 expand_bf16(simdgroup_half8x8 bits) {
    simdgroup_float8x8 result;
    for (uint i = 0; i < 2; ++i) {
        result.thread_elements()[i] = as_type<float>(uint(as_type<ushort>(bits.thread_elements()[i])) << 16);
    }
    return result;
}

// During prefill each SIMD group owns eight queries. For a split decode
// it instead owns up to eight query heads sharing the same KV head.
template <uint width, bool bf16_sinks, bool direct>
static inline void attention(
    device const uchar *q, device const uchar *k, device const uchar *v, device const uchar *bias,
    device uchar *output, constant Attention &p, uint blocks, uint3 group, uint lane,
    uint tid, uint simd, threadgroup float *keys, threadgroup float *values
) {
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint ratio = p.heads / p.kv_heads;
    uint head, kv, query, first, last;
    bool active;
    if (blocks) {
        kv = group.y;
        uint relative = 8 * group.z + row;
        active = relative < ratio;
        head = kv * ratio + min(relative, ratio - 1);
        query = 0;
        uint2 limits = bounds(p, 0);
        uint span = (limits.y - limits.x + blocks - 1) / blocks;
        first = limits.x + group.x * span;
        last = min(first + span, limits.y);
    } else {
        head = group.y;
        kv = head / ratio;
        uint start = 32 * group.x;
        active = start + simd * 8 + row < p.queries;
        query = min(start + simd * 8 + row, p.queries - 1);
        first = bounds(p, start).x;
        last = bounds(p, min(start + 31, p.queries - 1)).y;
    }
    uint2 limits = bounds(p, query);
    limits.y = min(limits.y, last);
    size_t offset = size_t(head) * p.bias_head + size_t(query) * p.bias_query;
    size_t q_row = size_t(query) * p.q_token + size_t(head) * p.q_head;
    simdgroup_float8x8 queries[width / 8], acc[width / 8];
    #pragma unroll
    for (uint i = 0; i < width / 8; ++i) {
        acc[i] = simdgroup_float8x8(0);
        thread auto &elements = queries[i].thread_elements();
        for (uint j = 0; j < 2; ++j) {
            uint d = i * 8 + col + j;
            elements[j] = d < p.key_dim ? read_value(q, q_row + size_t(d) * p.q_channel, p.q_dtype) : 0;
        }
    }
    float high = -INFINITY, mass = 0;
    if ((bf16_sinks || p.sinks) && (!blocks || group.x == 0)) {
        high = read_value(bias, head, p.bias_dtype) * 1.44269504089f;
        mass = high > -INFINITY ? 1 : 0;
    }
    bool dense = bf16_sinks || (p.key_dim == width && p.value_dim == width &&
                                p.k_channel == 1 && p.v_channel == 1);
    for (uint token = first; token < last; token += 16) {
        if (!direct) {
            for (uint chunk = tid; chunk < 16 * width / 4; chunk += blocks ? 32 : 128) {
                uint index = token + chunk / (width / 4), d = chunk * 4 % width;
                float4 key = 0, value = 0;
                if (index < last && dense) {
                    key = read_four(k, size_t(index) * p.k_token + size_t(kv) * p.k_head + d, bf16_sinks ? BF16 : p.k_dtype);
                    value = read_four(v, size_t(index) * p.v_token + size_t(kv) * p.v_head + d, bf16_sinks ? BF16 : p.v_dtype);
                } else if (index < last) {
                    size_t ki = size_t(index) * p.k_token + size_t(kv) * p.k_head;
                    size_t vi = size_t(index) * p.v_token + size_t(kv) * p.v_head;
                    for (uint j = 0; j < 4; ++j) {
                        if (d + j < p.key_dim) key[j] = read_value(k, ki + size_t(d + j) * p.k_channel, p.k_dtype);
                        if (d + j < p.value_dim) value[j] = read_value(v, vi + size_t(d + j) * p.v_channel, p.v_dtype);
                    }
                }
                *reinterpret_cast<threadgroup float4 *>(keys + chunk * 4) = key;
                *reinterpret_cast<threadgroup float4 *>(values + chunk * 4) = value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Direct matrix loads need a complete 16-key tile. Shift the tail
        // left and mask the keys processed by the preceding tile.
        uint base = direct ? min(token, p.length - 16) : token;
        if (direct) limits.x = max(limits.x, token);
        simdgroup_float8x8 left(0), right(0);
        #pragma unroll
        for (uint i = 0; i < width / 8; ++i) {
            simdgroup_float8x8 a, b;
            if (direct) {
                simdgroup_half8x8 a16, b16;
                auto ptr = reinterpret_cast<device const half *>(k)
                           + size_t(base) * p.k_token + size_t(kv) * p.k_head + i * 8;
                simdgroup_load(a16, ptr, p.k_token, ulong2(0), true);
                simdgroup_load(b16, ptr + 8ul * p.k_token, p.k_token, ulong2(0), true);
                a = expand_bf16(a16);
                b = expand_bf16(b16);
            } else {
                simdgroup_load(a, keys + i * 8, width, ulong2(0), true);
                simdgroup_load(b, keys + 8 * width + i * 8, width, ulong2(0), true);
            }
            simdgroup_multiply_accumulate(left, queries[i], a, left);
            simdgroup_multiply_accumulate(right, queries[i], b, right);
        }
        thread auto &a = left.thread_elements();
        thread auto &b = right.thread_elements();
        uint j = base + col;
        a[0] = score<bf16_sinks>(bias, p, offset, j, limits, a[0]);
        a[1] = score<bf16_sinks>(bias, p, offset, j + 1, limits, a[1]);
        b[0] = score<bf16_sinks>(bias, p, offset, j + 8, limits, b[0]);
        b[1] = score<bf16_sinks>(bias, p, offset, j + 9, limits, b[1]);
        float next = max(max(a[0], a[1]), max(b[0], b[1]));
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(8)));
        next = max(high, next);
        float pivot = next == -INFINITY ? 0 : next;
        float old = fast::exp2(high - pivot);
        high = next;
        a[0] = fast::exp2(a[0] - pivot);
        a[1] = fast::exp2(a[1] - pivot);
        b[0] = fast::exp2(b[0] - pivot);
        b[1] = fast::exp2(b[1] - pivot);
        float sum = a[0] + a[1] + b[0] + b[1];
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        mass = fma(mass, old, sum);
        #pragma unroll
        for (uint i = 0; i < width / 8; ++i) {
            simdgroup_float8x8 va, vb;
            if (direct) {
                simdgroup_half8x8 a16, b16;
                auto ptr = reinterpret_cast<device const half *>(v)
                           + size_t(base) * p.v_token + size_t(kv) * p.v_head + i * 8;
                simdgroup_load(a16, ptr, p.v_token);
                simdgroup_load(b16, ptr + 8ul * p.v_token, p.v_token);
                va = expand_bf16(a16);
                vb = expand_bf16(b16);
            } else {
                simdgroup_load(va, values + i * 8, width);
                simdgroup_load(vb, values + 8 * width + i * 8, width);
            }
            thread auto &result = acc[i].thread_elements();
            result[0] *= old;
            result[1] *= old;
            simdgroup_multiply_accumulate(acc[i], left, va, acc[i]);
            simdgroup_multiply_accumulate(acc[i], right, vb, acc[i]);
        }
        if (!direct) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    auto dst = reinterpret_cast<device float *>(output);
    size_t index = blocks ? (size_t(head) * blocks + group.x) * (p.value_dim + 4)
                          : (size_t(query) * p.heads + head) * p.value_dim;
    if (blocks && col == 0) {
        dst[index + p.value_dim] = high;
        dst[index + p.value_dim + 1] = mass;
    }
    float inverse = mass > 0 ? 1.0f / mass : 0;
    #pragma unroll
    for (uint i = 0; i < width / 8; ++i) {
        thread auto &result = acc[i].thread_elements();
        for (uint j = 0; j < 2; ++j) {
            uint d = i * 8 + col + j;
            if (d < p.value_dim) {
                if (blocks) dst[index + d] = result[j];
                else write_value(output, index + d, p.output_dtype, result[j] * inverse);
            }
        }
    }
}

#define ATTENTION(width, bf16_sinks, direct, entry) \
    kernel void entry( \
        device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]], \
        device const uchar *v [[buffer(2)]], device const uchar *bias [[buffer(3)]], \
        device uchar *out [[buffer(4)]], constant Attention &p [[buffer(5)]], \
        constant uint &blocks [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], \
        uint simd [[simdgroup_index_in_threadgroup]] \
    ) { \
        threadgroup float4 keys[direct ? 1 : 4 * width], values[direct ? 1 : 4 * width]; \
        attention<width, bf16_sinks, direct>(q, k, v, bias, out, p, blocks, group, lane, tid, simd, \
            reinterpret_cast<threadgroup float *>(keys), reinterpret_cast<threadgroup float *>(values)); \
    }

ATTENTION(64, false, false, attention_64)
ATTENTION(128, false, false, attention_128)
ATTENTION(256, false, false, attention_256)
ATTENTION(64, true, false, attention_64_bf16_sinks)
ATTENTION(64, true, true, decode_64_bf16_sinks)

#if __METAL_VERSION__ >= 310

static inline float mask_scores(
    thread simdgroup_float8x8 &scores, uint key, uint2 limits, float scale
) {
    thread auto &s = scores.thread_elements();
    // Round the dot product before applying the attention scale.
    s[0] = key >= limits.x && key < limits.y ? float(bfloat(s[0])) * scale : -INFINITY;
    s[1] = key + 1 >= limits.x && key + 1 < limits.y ? float(bfloat(s[1])) * scale : -INFINITY;
    return max(s[0], s[1]);
}

static inline float exponentiate(thread simdgroup_float8x8 &scores, float pivot) {
    thread auto &s = scores.thread_elements();
    s[0] = fast::exp2(s[0] - pivot);
    s[1] = fast::exp2(s[1] - pivot);
    return s[0] + s[1];
}

template <uint tile>
static inline float normalize_scores(
    thread simdgroup_float8x8 &a, thread simdgroup_float8x8 &b,
    thread simdgroup_float8x8 &c, thread simdgroup_float8x8 &d,
    uint key, uint2 limits, float scale, thread float &high, thread float &mass
) {
    float next = max(mask_scores(a, key, limits, scale), mask_scores(b, key + 8, limits, scale));
    if (tile == 32) {
        float other = max(mask_scores(c, key + 16, limits, scale), mask_scores(d, key + 24, limits, scale));
        next = max(next, other);
    }
    next = max(next, simd_shuffle_xor(next, ushort(1)));
    next = max(next, simd_shuffle_xor(next, ushort(8)));
    next = max(high, next);
    float pivot = next == -INFINITY ? 0 : next;
    float old = fast::exp2(high - pivot);
    high = next;
    float sum = exponentiate(a, pivot) + exponentiate(b, pivot);
    if (tile == 32) sum += exponentiate(c, pivot) + exponentiate(d, pivot);
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(8));
    mass = fma(mass, old, sum);
    return old;
}

// Pack a 32-key tile for direct, coalesced loads by every query SIMD group.
// Each lane reads four BF16 pairs, one per 8x8 fragment. K is transposed.
kernel void pack_kv(
    device const bfloat *k [[buffer(0)]], device const bfloat *v [[buffer(1)]],
    device bfloat *packed [[buffer(2)]], constant Attention &p [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]
) {
    uint lane = id.x % 32, tile = id.x / 256, channel = id.x / 32 % 8;
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint offset = (id.y * ((p.length + 31) / 32) + tile) * 4096 + channel * 256 + lane * 8;
    k += size_t(id.y) * p.k_head + channel * 8 + row;
    v += size_t(id.y) * p.v_head + channel * 8 + col;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint start = tile * 32 + j * 8;
        for (uint x = 0; x < 2; ++x) {
            packed[offset + 2 * j + x] = k[size_t(min(start + col + x, p.length - 1)) * p.k_token];
            packed[offset + 2048 + 2 * j + x] = v[size_t(min(start + row, p.length - 1)) * p.v_token + x];
        }
    }
}

using Fragment = simdgroup_matrix<bfloat, 8, 8>;

static inline void load_pair(thread Fragment &matrix, uint bits) {
    auto pair = as_type<bfloat2>(bits);
    matrix.thread_elements()[0] = pair.x;
    matrix.thread_elements()[1] = pair.y;
}

static inline void add_scores(
    Fragment input, uint4 data, thread simdgroup_float8x8 &a, thread simdgroup_float8x8 &b,
    thread simdgroup_float8x8 &c, thread simdgroup_float8x8 &d
) {
    Fragment ka, kb, kc, kd;
    load_pair(ka, data.x);
    load_pair(kb, data.y);
    load_pair(kc, data.z);
    load_pair(kd, data.w);
    simdgroup_multiply_accumulate(a, input, ka, a);
    simdgroup_multiply_accumulate(b, input, kb, b);
    simdgroup_multiply_accumulate(c, input, kc, c);
    simdgroup_multiply_accumulate(d, input, kd, d);
}

// Each SIMD group handles eight queries. Form the next score tile while
// applying the current probabilities to V, keeping the two products independent.
kernel void prefill_packed(
    device const bfloat *q [[buffer(0)]], device const uint4 *tiles [[buffer(1)]],
    device const uchar *bias [[buffer(3)]], device uchar *out [[buffer(4)]],
    constant Attention &p [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint head = group.x, kv = head / (p.heads / p.kv_heads);
    uint start = ((p.queries - 1) / 16 - group.y) * 16;
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint qi = start + simd * 8 + row, query = min(qi, p.queries - 1);
    uint2 limits = bounds(p, query);
    uint last = bounds(p, min(start + 15, p.queries - 1)).y;
    size_t source = size_t(query) * p.q_token + size_t(head) * p.q_head;
    float high = read_value(bias, head, p.bias_dtype) * 1.44269504089f;
    float mass = high > -INFINITY ? 1 : 0;
    tiles += kv * ((p.length + 31) / 32) * 512 + lane;
    Fragment input[8];
    simdgroup_float8x8 acc[8];
    simdgroup_float8x8 a(0), b(0), c(0), d(0);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        thread auto &elements = input[i].thread_elements();
        elements[0] = q[source + size_t(i * 8 + col) * p.q_channel];
        elements[1] = q[source + size_t(i * 8 + col + 1) * p.q_channel];
        acc[i] = simdgroup_float8x8(0);
    }
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        add_scores(input[i], tiles[i * 32], a, b, c, d);
    }
    for (uint token = 0; token < last; token += 32) {
        // Repeat the final tile to keep the last iteration in bounds.
        auto next = tiles + (token + 32 < last ? 512 : 0);
        uint4 keys[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) keys[i] = next[i * 32];
        float old = normalize_scores<32>(a, b, c, d, token + col, limits, p.scale, high, mass);
        simdgroup_float8x8 na(0), nb(0), nc(0), nd(0);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint4 data = tiles[256 + i * 32];
            Fragment va, vb, vc, vd;
            load_pair(va, data.x);
            load_pair(vb, data.y);
            load_pair(vc, data.z);
            load_pair(vd, data.w);
            thread auto &result = acc[i].thread_elements();
            result[0] *= old;
            result[1] *= old;
            simdgroup_multiply_accumulate(acc[i], a, va, acc[i]);
            simdgroup_multiply_accumulate(acc[i], b, vb, acc[i]);
            simdgroup_multiply_accumulate(acc[i], c, vc, acc[i]);
            simdgroup_multiply_accumulate(acc[i], d, vd, acc[i]);
            add_scores(input[i], i < 4 ? keys[i] : next[i * 32], na, nb, nc, nd);
        }
        tiles = next;
        a = na;
        b = nb;
        c = nc;
        d = nd;
    }
    if (qi >= p.queries) return;
    size_t target = (size_t(qi) * p.heads + head) * 64 + col;
    float inv = mass > 0 ? 1.0f / mass : 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        thread auto &result = acc[i].thread_elements();
        write_value(out, target + i * 8, p.output_dtype, result[0] * inv);
        write_value(out, target + i * 8 + 1, p.output_dtype, result[1] * inv);
    }
}

template <uint tile>
static inline void prefill_sinks(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const uchar *bias, device uchar *out, constant Attention &p, uint2 group, uint tid,
    uint simd, uint lane, threadgroup bfloat *keys, threadgroup bfloat *values
) {
    // Full attention reuses each K/V fragment across two groups of eight queries.
    constexpr bool paired = tile == 32;
    constexpr uint rows = 32, width = 64, quads = paired ? 4 : 2;
    constexpr uint threads = paired ? 64 : 128;
    uint head = group.x, kv = head / (p.heads / p.kv_heads);
    // Run the longest causal tiles first and keep heads sharing K and V together.
    uint start = ((p.queries - 1) / rows - group.y) * rows;
    // Each lane owns two adjacent columns of one row of the 8x8 fragment.
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint qi = start + simd * (paired ? 16 : 8) + row, query = min(qi, p.queries - 1);
    uint query2 = min(qi + 8, p.queries - 1);
    uint2 limits = bounds(p, query), limits2 = bounds(p, query2);
    uint first = bounds(p, start).x, last = bounds(p, min(start + rows - 1, p.queries - 1)).y;
    size_t source = size_t(query) * p.q_token + size_t(head) * p.q_head;
    size_t source2 = size_t(query2) * p.q_token + size_t(head) * p.q_head;
    Fragment input[width / 8], input2[width / 8];
    simdgroup_float8x8 acc[width / 8], acc2[width / 8];
    #pragma unroll
    for (uint i = 0; i < width / 8; ++i) {
        acc[i] = simdgroup_float8x8(0);
        if (paired) {
            acc2[i] = simdgroup_float8x8(0);
            thread auto &elements2 = input2[i].thread_elements();
            elements2[0] = q[source2 + size_t(i * 8 + col) * p.q_channel];
            elements2[1] = q[source2 + size_t(i * 8 + col + 1) * p.q_channel];
        }
        thread auto &elements = input[i].thread_elements();
        elements[0] = q[source + size_t(i * 8 + col) * p.q_channel];
        elements[1] = q[source + size_t(i * 8 + col + 1) * p.q_channel];
    }
    float high = read_value(bias, head, p.bias_dtype) * 1.44269504089f;
    float mass = high > -INFINITY ? 1 : 0;
    float high2 = high, mass2 = mass;
    for (uint token = first; token < last; token += tile) {
        #pragma unroll
        for (uint chunk = tid * quads; chunk < tile * width / 4; chunk += threads * quads) {
            uint r = chunk / (width / 4), d = chunk * 4 % width;
            // A partial tile repeats the last valid key. The score mask excludes the extra lanes.
            uint index = min(token + r, last - 1);
            size_t ki = size_t(index) * p.k_token + size_t(kv) * p.k_head + d;
            size_t vi = size_t(index) * p.v_token + size_t(kv) * p.v_head + d;
            #pragma unroll
            for (uint i = 0; i < quads; ++i) {
                auto key = *reinterpret_cast<device const packed_ushort4 *>(k + ki + 4 * i);
                auto val = *reinterpret_cast<device const packed_ushort4 *>(v + vi + 4 * i);
                reinterpret_cast<threadgroup bfloat4 *>(keys)[chunk + i] = as_type<bfloat4>(ushort4(key));
                reinterpret_cast<threadgroup bfloat4 *>(values)[chunk + i] = as_type<bfloat4>(ushort4(val));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A-D hold scores for the first eight queries, E-H for the next eight.
        // Explicit fragments benchmark faster than indexing an array in this loop.
        simdgroup_float8x8 a(0), b(0), c, d;
        simdgroup_float8x8 e, f, g, h;
        if (paired) {
            c = simdgroup_float8x8(0);
            d = simdgroup_float8x8(0);
            e = simdgroup_float8x8(0);
            f = simdgroup_float8x8(0);
            g = simdgroup_float8x8(0);
            h = simdgroup_float8x8(0);
        }
        #pragma unroll
        for (uint i = 0; i < width / 8; ++i) {
            Fragment ka, kb, kc, kd;
            auto data = keys + i * 8;
            simdgroup_load(ka, data, width, ulong2(0), true);
            simdgroup_load(kb, data + 8 * width, width, ulong2(0), true);
            simdgroup_multiply_accumulate(a, input[i], ka, a);
            simdgroup_multiply_accumulate(b, input[i], kb, b);
            if (paired) {
                simdgroup_multiply_accumulate(e, input2[i], ka, e);
                simdgroup_multiply_accumulate(f, input2[i], kb, f);
                simdgroup_load(kc, data + 16 * width, width, ulong2(0), true);
                simdgroup_load(kd, data + 24 * width, width, ulong2(0), true);
                simdgroup_multiply_accumulate(c, input[i], kc, c);
                simdgroup_multiply_accumulate(g, input2[i], kc, g);
                simdgroup_multiply_accumulate(d, input[i], kd, d);
                simdgroup_multiply_accumulate(h, input2[i], kd, h);
            }
        }
        float old = normalize_scores<tile>(a, b, c, d, token + col, limits, p.scale, high, mass);
        float old2;
        if (paired) old2 = normalize_scores<tile>(e, f, g, h, token + col, limits2, p.scale, high2, mass2);
        #pragma unroll
        for (uint i = 0; i < width / 8; ++i) {
            Fragment va, vb, vc, vd;
            auto data = values + i * 8;
            simdgroup_load(va, data, width);
            simdgroup_load(vb, data + 8 * width, width);
            thread auto &result = acc[i].thread_elements();
            result[0] *= old;
            result[1] *= old;
            simdgroup_multiply_accumulate(acc[i], a, va, acc[i]);
            simdgroup_multiply_accumulate(acc[i], b, vb, acc[i]);
            if (paired) {
                thread auto &result2 = acc2[i].thread_elements();
                result2[0] *= old2;
                result2[1] *= old2;
                simdgroup_multiply_accumulate(acc2[i], e, va, acc2[i]);
                simdgroup_multiply_accumulate(acc2[i], f, vb, acc2[i]);
                simdgroup_load(vc, data + 16 * width, width);
                simdgroup_load(vd, data + 24 * width, width);
                simdgroup_multiply_accumulate(acc[i], c, vc, acc[i]);
                simdgroup_multiply_accumulate(acc2[i], g, vc, acc2[i]);
                simdgroup_multiply_accumulate(acc[i], d, vd, acc[i]);
                simdgroup_multiply_accumulate(acc2[i], h, vd, acc2[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qi >= p.queries) return;
    size_t target = (size_t(qi) * p.heads + head) * width + col;
    float inv = mass > 0 ? 1.0f / mass : 0;
    #pragma unroll
    for (uint i = 0; i < width / 8; ++i) {
        thread auto &result = acc[i].thread_elements();
        write_value(out, target + i * 8, p.output_dtype, result[0] * inv);
        write_value(out, target + i * 8 + 1, p.output_dtype, result[1] * inv);
    }
    if (!paired || qi + 8 >= p.queries) return;
    target += 8ul * p.heads * width;
    inv = mass2 > 0 ? 1.0f / mass2 : 0;
    #pragma unroll
    for (uint i = 0; i < width / 8; ++i) {
        thread auto &result = acc2[i].thread_elements();
        write_value(out, target + i * 8, p.output_dtype, result[0] * inv);
        write_value(out, target + i * 8 + 1, p.output_dtype, result[1] * inv);
    }
}

#define SINKS(tile) \
    kernel void prefill_sinks_##tile( \
        device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]], \
        device const bfloat *v [[buffer(2)]], device const uchar *bias [[buffer(3)]], \
        device uchar *out [[buffer(4)]], constant Attention &p [[buffer(5)]], \
        constant uint &blocks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]], \
        uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]] \
    ) { \
        threadgroup bfloat4 keys[tile * 64 / 4], values[tile * 64 / 4]; \
        prefill_sinks<tile>(q, k, v, bias, out, p, group, tid, simd, lane, \
            reinterpret_cast<threadgroup bfloat *>(keys), reinterpret_cast<threadgroup bfloat *>(values)); \
    }

SINKS(16)
SINKS(32)

#endif

kernel void merge(
    device const float *partial [[buffer(0)]], device uchar *out [[buffer(1)]],
    constant Attention &p [[buffer(2)]], constant uint &blocks [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint width = p.value_dim, stride = width + 4, head = group.y, column = group.x * 32 + lane;
    partial += size_t(head) * blocks * stride;
    threadgroup float maxima[16], masses[16], sums[16][32];
    float high = -INFINITY;
    for (uint i = lane + simd * 32; i < blocks; i += 512) high = max(high, partial[i * stride + width]);
    high = simd_max(high);
    if (!lane) maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high = simd_max(maxima[lane & 15]);
    if (high == -INFINITY) high = 0;
    float acc = 0, mass = 0;
    for (uint i = simd; i < blocks; i += 16) {
        float weight = fast::exp2(partial[i * stride + width] - high);
        mass = fma(weight, partial[i * stride + width + 1], mass);
        if (column < width) acc = fma(weight, partial[i * stride + column], acc);
    }
    if (!lane) masses[simd] = mass;
    sums[simd][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd || column >= width) return;
    mass = 0;
    acc = 0;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        mass += masses[i];
        acc += sums[i][lane];
    }
    write_value(out, size_t(head) * width + column, p.output_dtype, mass > 0 ? acc / mass : 0);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_attention_bias);
REDWOOD_METAL_LIBRARY(redwood_metal_attention_bias_v31);

// Allocation uses maximum shapes. Reserve split-query scratch even when the
// maximum query count selects the prefill path.
static uint32_t block_count(const Attention *p) {
    uint32_t n = p->windowed && p->window < p->length ? p->window : p->length;
    return n < 128 ? 0 : n >= 32768 ? 512 : (n + 63) / 64;
}

// The packed layout uses 32-bit element offsets. Larger buffers use the
// unpacked shader. Keep the scratch bound monotonic for dynamic lengths.
enum { MAX_PACKED_TILES = UINT32_MAX / 4096 };

static size_t packed_tiles(const Attention *p) {
    // A dynamic head width can shrink to 64 at runtime. Dispatch checks
    // the actual width, while allocation sees the upper bound.
    if (!p->sinks || p->windowed || p->queries < 1024 || !p->length ||
        p->key_dim < 64 || p->value_dim < 64 || p->q_dtype != REDWOOD_BF16 ||
        p->k_dtype != REDWOOD_BF16 || p->v_dtype != REDWOOD_BF16) return 0;
    return (size_t)p->kv_heads * ((p->length + 31) / 32);
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Attention *p = parameters;
    if (!p->kv_heads || p->heads % p->kv_heads || !p->key_dim || !p->value_dim ||
        p->key_dim > 256 || p->value_dim > 256 || p->sinks > 1 || !redwood_float(p->bias_dtype) ||
        p->queries > INT32_MAX || p->length > INT32_MAX || !redwood_float(p->output_dtype) ||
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
    if (p->sinks) {
        inputs[3] = p->heads * redwood_itemsize(p->bias_dtype);
    } else {
        size_t span;
        const size_t shape[] = {p->heads, p->queries, p->length};
        const size_t stride[] = {p->bias_head, p->bias_query, p->bias_key};
        if (!redwood_span(3, shape, stride, &span) ||
            span > SIZE_MAX / redwood_itemsize(p->bias_dtype)) return REDWOOD_ERROR;
        inputs[3] = span * redwood_itemsize(p->bias_dtype);
    }
    size_t rows = (size_t)p->queries * p->heads;
    size_t partials = (size_t)block_count(p) * p->heads;
    if (rows > SIZE_MAX / p->value_dim / redwood_itemsize(p->output_dtype) ||
        partials > SIZE_MAX / (p->value_dim + 4ull) / sizeof(float)) return REDWOOD_ERROR;
    outputs[0] = rows * p->value_dim * redwood_itemsize(p->output_dtype);
    *scratch = partials * (p->value_dim + 4ull) * sizeof(float);
    size_t count = packed_tiles(p);
    size_t packed = (count < MAX_PACKED_TILES ? count : MAX_PACKED_TILES) * 8192;
    if (packed > *scratch) *scratch = packed;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_attention_bias(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    Attention p = *(const Attention *)parameters;
    if (!p.heads || !p.queries) return REDWOOD_OK;
    p.scale = (p.default_scale ? 1.0f / sqrtf((float)p.key_dim) : p.scale) * 1.44269504089f;

    uint32_t blocks = p.queries == 1 ? block_count(&p) : 0;
    RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {p.length ? inputs[1] : inputs[0], 0}, {p.length ? inputs[2] : inputs[0], 0},
        {p.sinks || p.length ? inputs[3] : inputs[0], 0}, {blocks ? scratch : outputs[0], 0},
        {&p, sizeof(p)}, {&blocks, sizeof(blocks)}
    };
    uint32_t width = p.key_dim > p.value_dim ? p.key_dim : p.value_dim;
    const char *entry = width <= 64 ? "attention_64" : width <= 128 ? "attention_128" : "attention_256";
    if (p.sinks && p.key_dim == 64 && p.value_dim == 64 && p.k_channel == 1 && p.v_channel == 1 &&
        p.q_dtype == REDWOOD_BF16 && p.k_dtype == REDWOOD_BF16 && p.v_dtype == REDWOOD_BF16) {
        if (!blocks) {
            if (__builtin_available(macOS 14.0, *)) {
                size_t threads = p.windowed ? 128 : 64;
                RedwoodMetalGrid grid = {
                    {p.heads * threads, (p.queries + 31ull) / 32, 1}, {threads, 1, 1}
                };
                // Smaller tiles waste less work at both ends of a sliding window.
                const char *shader = p.windowed ? "prefill_sinks_16" : "prefill_sinks_32";
                size_t count = packed_tiles(&p);
                if (count && count <= MAX_PACKED_TILES) {
                    const RedwoodMetalBinding pack[] = {bindings[1], bindings[2], {scratch, 0}, bindings[5]};
                    const RedwoodMetalGrid tiles = {{((p.length + 31) / 32) * 256, p.kv_heads, 1}, {256, 1, 1}};
                    RedwoodStatus status = REDWOOD_METAL_DISPATCH(
                        context, redwood_metal_attention_bias_v31, "pack_kv", pack, tiles
                    );
                    if (status != REDWOOD_OK) return status;
                    bindings[1].data = scratch;
                    grid.threads[1] = (p.queries + 15ull) / 16;
                    shader = "prefill_packed";
                }
                return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bias_v31, shader, bindings, grid);
            }
        }
        int aligned = !((p.k_token | p.k_head | p.v_token | p.v_head) & 3);
        entry = blocks >= 128 && aligned ? "decode_64_bf16_sinks" : "attention_64_bf16_sinks";
    }
    uint32_t ratio = p.heads / p.kv_heads;
    const RedwoodMetalGrid grid = {
        {blocks ? 32 * blocks : (p.queries + 31ull) / 32 * 128, blocks ? p.kv_heads : p.heads,
         blocks ? (ratio + 7ull) / 8 : 1}, {blocks ? 32 : 128, 1, 1}
    };
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bias, entry, bindings, grid);
    if (status != REDWOOD_OK || !blocks) return status;
    const RedwoodMetalBinding merge[] = {bindings[4], {outputs[0], 0}, bindings[5], bindings[6]};
    const RedwoodMetalGrid reduce = {{(p.value_dim + 31) / 32 * 512, p.heads, 1}, {512, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bias, "merge", merge, reduce);
}

REDWOOD_KERNEL const char *redwood_metal_attention_bias_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _broadcast_strides, _product, _contiguous_strides, _DTYPE_IDS\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, mask: Tensor | None = None, sinks: Tensor | None = None, causal: bool = True, scale = None, window = None, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    if (mask is None) == (sinks is None):\n"
           "        raise ValueError('expected a mask or sinks')\n"
           "    return (Attention(q, k, v, mask=mask, sinks=sinks, causal=causal, scale=scale, window=window, dtype=dtype),)\n"
           "def bind(context):\n"
           "    result = _attention(context)\n"
           "    if context.inputs['v'].shape[1] != context.inputs['k'].shape[1]:\n"
           "        raise ValueError('expected matching KV head counts')\n"
           "    del result['rank']\n"
           "    for name in ('q', 'k', 'v'):\n"
           "        if context.inputs[name].dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "            raise ValueError('Metal attention requires floating point inputs')\n"
           "        del result[name + '_rows'], result[name + '_columns']\n"
           "        strides = result.pop(name + '_strides')\n"
           "        for axis, stride in zip(('head', 'token', 'channel'), strides):\n"
           "            result[name + '_' + axis] = stride\n"
           "    has_sinks = 'sinks' in context.inputs\n"
           "    bias = context.inputs['sinks' if has_sinks else 'mask']\n"
           "    if bias.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('expected floating mask or sinks')\n"
           "    if has_sinks:\n"
           "        if _product(bias.shape) != result['heads'] or (bias.strides and bias.strides != _contiguous_strides(bias.shape)):\n"
           "            raise ValueError('expected one contiguous sink per query head')\n"
           "        strides = (0, 0, 0)\n"
           "    else:\n"
           "        shape = (result['heads'], result['queries'], result['length'])\n"
           "        strides = _broadcast_strides(bias.shape, shape, bias.strides)\n"
           "    result.update(sinks=int(has_sinks), bias_dtype=_DTYPE_IDS[bias.dtype],\n"
           "                  bias_head=strides[0], bias_query=strides[1], bias_key=strides[2])\n"
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_attention_bias_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Attention, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(heads), FIELD(kv_heads), FIELD(queries), FIELD(length), FIELD(key_dim), FIELD(value_dim),
        FIELD(q_head), FIELD(q_token), FIELD(q_channel),
        FIELD(k_head), FIELD(k_token), FIELD(k_channel),
        FIELD(v_head), FIELD(v_token), FIELD(v_channel),
        FIELD(q_dtype), FIELD(k_dtype), FIELD(v_dtype), FIELD(output_dtype),
        FIELD(causal), FIELD(windowed), FIELD(window), FIELD(default_scale),
        FIELD(sinks), FIELD(bias_dtype), FIELD(bias_head), FIELD(bias_query), FIELD(bias_key),
        {"scale", "float", offsetof(Attention, scale), NULL}
    };
#undef FIELD
    static const size_t inputs[] = {2, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Attention), REDWOOD_ALIGNOF(Attention), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_attention_bias_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
