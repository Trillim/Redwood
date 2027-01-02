typedef struct {
    unsigned int queries, length, heads, dim, width, keep, shift, blocks, rows, bf16, completed;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Select complete blocks only. The unfinished causal tail is always kept.
template<uint per_thread, bool split = false, bool merge = false>
kernel void select_blocks(
    device const float *scores [[buffer(0)]], device uint *selected [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint query = group.x;
    uint complete = (p.length - p.queries + query + 1) >> p.shift;
    uint partitions = (p.blocks + 16383) / 16384;
    uint offset = split ? group.y * 16384 : 0;
    uint span = split ? min(16384u, complete - min(complete, offset)) : complete;
    uint first = 0;
    // A block outside its partition's top k cannot enter the global top k.
    auto candidates = selected;
    if (split || merge) candidates += (p.queries + query * partitions) * (p.keep + 1);
    selected = split ? candidates + group.y * (p.keep + 1) : selected + query * (p.keep + 1);
    if (merge && tid < partitions) first = candidates[tid * (p.keep + 1) + p.keep];
    // Bias IEEE bits into ascending integer order, with one key for both zeros.
    uint base = tid * per_thread;
    uint keys[per_thread] = {};
    for (uint i = 0; i < per_thread; ++i) {
        uint index = base + i;
        if (merge) {
            if (index >= partitions * p.keep) continue;
            index = candidates[index + index / p.keep];
        }
        if (index < span) {
            uint bits = as_type<uint>(scores[ulong(query) * p.blocks + offset + index]);
            if (!merge && (bits & 0x7fffffffu) > 0x7f800000u) first = index + 1;
            if (!(bits << 1)) bits = 0;
            keys[i] = bits >> 31 ? ~bits : bits ^ 0x80000000u;
        }
    }
    // In an ordered Argmax, a NaN discards earlier candidates. Padding
    // supplies at least keep entries after the last visible NaN.
    threadgroup uint counts[32];
    first = simd_max(first);
    if (!lane) counts[simd] = first;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    first = simd_max(lane < 16 ? counts[lane] : 0u);
    uint size = span - first;
    if (!tid) selected[p.keep] = split ? (first ? offset + first : 0u) : min(size, p.keep);
    if (size <= p.keep) {
        for (uint i = tid; i < (split ? p.keep : size); i += 512) {
            selected[i] = i < size ? offset + first + i : UINT_MAX;
        }
        return;
    }
    // Each partition already discarded scores before its last NaN.
    if (merge && first) first = ((first - 1) / 16384) * p.keep;
    for (uint i = 0; i < per_thread; ++i) {
        if (base + i < first) keys[i] = 0;
    }

    // Find the kth key one bit at a time. Alternate count buffers so no
    // SIMD group overwrites another group's live reduction.
    uint threshold = 0;
    for (uint bit = 0x80000000u; bit; bit >>= 1) {
        uint candidate = threshold | bit;
        uint votes = 0;
        for (uint i = 0; i < per_thread; ++i) votes += keys[i] >= candidate;
        votes = simd_sum(votes);
        uint slot = bit & 0xaaaaaaaau ? 16 : 0;
        if (!lane) counts[slot + simd] = votes;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_sum(lane < 16 ? counts[slot + lane] : 0u) >= p.keep) threshold = candidate;
    }
    // Select lower indices first on ties, preserving cache order.
    uint local = 0, tied = 0;
    for (uint i = 0; i < per_thread; ++i) {
        local += keys[i] > threshold;
        tied += keys[i] == threshold;
    }
    uint both = simd_sum(local + (tied << 16));
    if (!lane) counts[16 + simd] = both;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint totals = lane < 16 ? counts[16 + lane] : 0;
    uint needed = p.keep - (simd_sum(totals) & 65535u);
    uint prefix = simd_sum(lane < simd ? totals : 0);
    uint skip = (prefix >> 16) + simd_prefix_exclusive_sum(tied);
    uint out = (prefix & 65535u) + simd_prefix_exclusive_sum(local) + min(skip, needed);
    for (uint i = 0; i < per_thread; ++i) {
        bool tie = keys[i] == threshold;
        if (keys[i] > threshold || (tie && skip < needed)) {
            uint index = base + i;
            selected[out++] = merge ? candidates[index + index / p.keep] : offset + index;
        }
        skip += tie;
    }
}

template [[host_name("select_short")]] kernel decltype(select_blocks<16>) select_blocks<16>;
template [[host_name("select_long")]] kernel decltype(select_blocks<64>) select_blocks<64>;

template [[host_name("select_parts")]] kernel decltype(select_blocks<32, true>) select_blocks<32, true>;
template [[host_name("merge_short")]] kernel decltype(select_blocks<16, false, true>) select_blocks<16, false, true>;
template [[host_name("merge_long")]] kernel decltype(select_blocks<64, false, true>) select_blocks<64, false, true>;

static inline uint lookup(device const uint *selected, uint kept, uint end, uint pos, uint shift) {
    uint block = pos >> shift;
    uint id = block < kept ? selected[block] : end >> shift;
    return min((id << shift) + (pos & ((1u << shift) - 1)), end - 1);
}

static float coefficient(device const ushort *weights, uint i, constant Parameters &p) {
    if (p.bf16) return as_type<float>(uint(weights[i]) << 16);
    return reinterpret_cast<device const float *>(weights)[i];
}

// Absorb the key projection into Q before attention, then project the weighted
// latent sum to the value space. Neither pass expands historical KV.
template<bool value>
kernel void project(
    device const float *x [[buffer(0)]], device const ushort *weights [[buffer(1)]],
    device float *y [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint head = group.z;
    uint inner = value ? p.width : p.dim, cols = value ? p.dim : p.width;
    weights += (head * 2 + uint(value)) * p.dim * p.width * (p.bf16 ? 1 : 2);
    uint r = group.y * 32 + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint n = group.x * 32 + sg * 8;
    simdgroup_float8x8 sums[4];
    for (uint i = 0; i < 4; ++i) sums[i] = simdgroup_float8x8(0);
    for (uint k = 0; k < inner; k += 8) {
        simdgroup_float8x8 b;
        uint at = value ? (n + c) * inner + k + r % 8 : (k + r % 8) * cols + n + c;
        b.thread_elements()[0] = coefficient(weights, at, p);
        b.thread_elements()[1] = coefficient(weights, at + (value ? inner : 1), p);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            uint row = min(r + 8 * i, p.queries - 1);
            uint pos = (row * p.heads + head) * inner + k + c;
            simdgroup_float8x8 a;
            a.thread_elements()[0] = x[pos];
            a.thread_elements()[1] = x[pos + 1];
            simdgroup_multiply_accumulate(sums[i], a, b, sums[i]);
        }
    }
    for (uint i = 0; i < 4; ++i) {
        if (r + i * 8 >= p.queries) return;
        uint pos = ((r + i * 8) * p.heads + head) * cols + n + c;
        y[pos] = sums[i].thread_elements()[0];
        y[pos + 1] = sums[i].thread_elements()[1];
    }
}

template [[host_name("embed")]] kernel decltype(project<false>) project<false>;
template [[host_name("unembed")]] kernel decltype(project<true>) project<true>;

// During decode, avoid computing 31 unused rows per head.
kernel void vector_project(
    device const float *x [[buffer(0)]], device const ushort *weights [[buffer(1)]],
    device float *y [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    constant uint &value [[buffer(4)]], uint3 index [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = index.z, col = index.x / 32;
    uint inner = value ? p.width : p.dim, cols = value ? p.dim : p.width;
    weights += (head * 2 + value) * p.dim * p.width * (p.bf16 ? 1 : 2);
    uint token = index.y * p.heads + head;
    if (!value) {
        // Split rows between pairs of lanes. Each pair reads eight adjacent
        // coefficients instead of issuing one strided load per output.
        col = col * 8 + (lane & 1) * 4;
        float4 sum = 0;
        for (uint k = lane / 2; k < inner; k += 16) {
            uint at = k * cols + col;
            float4 coeff;
            if (p.bf16) {
                auto bits = *reinterpret_cast<device const packed_ushort4 *>(weights + at);
                coeff = as_type<float4>(uint4(bits) << 16);
            } else {
                coeff = float4(reinterpret_cast<device const packed_float4 *>(weights)[at / 4]);
            }
            sum += x[token * inner + k] * coeff;
        }
        for (ushort stride = 16; stride > 1; stride /= 2) sum += simd_shuffle_xor(sum, stride);
        if (lane < 2) *reinterpret_cast<device packed_float4 *>(y + token * cols + col) = sum;
        return;
    }
    float sum = 0;
    for (uint k = lane; k < inner; k += 32) {
        sum += x[token * inner + k] * coefficient(weights, col * inner + k, p);
    }
    sum = simd_sum(sum);
    if (!lane) y[token * cols + col] = sum;
}

// Divide a prefill window into independent groups of heads and positions.
template<bool values>
kernel void attention_product(
    device const float *q [[buffer(0)]], device const half *keys [[buffer(1)]],
    device const uint *indices [[buffer(2)]], device float *out [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], constant uint2 &tile [[buffer(5)]],
    device float *matrix [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint query = group.z + tile.x, pitch = tile.y;
    uint end = p.length - p.queries + query + 1;
    auto selected = indices + query * (p.keep + 1);
    uint kept = selected[p.keep];
    uint count = (kept << p.shift) + (end & ((1u << p.shift) - 1));
    if (!values && group.x * 32 >= count) return;
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint head = group.y * 16;
    uint c0 = group.x * 32;
    matrix += (group.z * p.heads + head) * pitch;
    q += (query * p.heads + head) * p.width;
    out += (query * p.heads + head) * p.width;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0);
    }
    uint offsets[4][2];
    if (!values) {
        for (uint j = 0; j < 4; ++j) {
            for (uint t = 0; t < 2; ++t)
                offsets[j][t] = lookup(selected, kept, end, c0 + j * 8 + col + t, p.shift) * p.width + row;
        }
    }
    const uint inner = values ? count : p.width;
    #pragma clang loop unroll_count(4)
    for (uint d = 0; d < inner; d += 8) {
        simdgroup_float8x8 a[2];
        for (uint i = 0; i < 2; ++i) {
            if (values) simdgroup_load(a[i], matrix + i * 8 * pitch + d, pitch);
            else simdgroup_load(a[i], q + i * 8 * p.width + d, p.width);
        }
        uint start = 0;
        if (values) start = lookup(selected, kept, end, d + row, p.shift) * p.width + c0 + col;
        for (uint j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            if (values) {
                auto pair = *reinterpret_cast<device const packed_half2 *>(keys + start + j * 8);
                b.thread_elements()[0] = pair.x;
                b.thread_elements()[1] = pair.y;
            } else {
                b.thread_elements()[0] = keys[offsets[j][0] + d];
                b.thread_elements()[1] = keys[offsets[j][1] + d];
            }
            for (uint i = 0; i < 2; ++i) simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
        }
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            if (values) simdgroup_store(acc[i][j], out + i * 8 * p.width + c0 + j * 8, p.width);
            else simdgroup_store(acc[i][j], matrix + i * 8 * pitch + c0 + j * 8, pitch);
        }
    }
}

template [[host_name("attention_logits")]] kernel decltype(attention_product<false>) attention_product<false>;
template [[host_name("attention_values")]] kernel decltype(attention_product<true>) attention_product<true>;

kernel void attention_probabilities(
    device const uint *indices [[buffer(0)]], device float *matrix [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], constant uint2 &tile [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint query = group.y + tile.x;
    uint end = p.length - p.queries + query + 1;
    uint kept = indices[query * (p.keep + 1) + p.keep];
    uint count = (kept << p.shift) + (end & ((1u << p.shift) - 1));
    matrix += (group.y * p.heads + group.x) * tile.y;
    threadgroup float temp[8];
    float high = -INFINITY;
    for (uint t = tid; t < count; t += 256) high = max(high, matrix[t]);
    high = simd_max(high);
    if (!lane) temp[sg] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high = simd_max(lane < 8 ? temp[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = 1.44269504089f / sqrt(float(p.dim));
    float mass = 0;
    for (uint t = tid; t < count; t += 256) {
        float e = fast::exp2((matrix[t] - high) * scale);
        matrix[t] = e;
        mass += e;
    }
    mass = simd_sum(mass);
    if (!lane) temp[sg] = mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mass = simd_sum(lane < 8 ? temp[lane] : 0.0f);
    for (uint t = tid; t < ((count + 7) & ~7u); t += 256) {
        matrix[t] = t < count ? matrix[t] / mass : 0.0f;
    }
}

// Each of eight SIMD groups owns a channel slice for eight heads sharing KV rows.
template<uint width>
kernel void attend(
    device const float *q [[buffer(0)]], device const half *k [[buffer(1)]],
    device uint *scratch [[buffer(2)]],
    device float *out [[buffer(3)]], constant Parameters &p [[buffer(4)]],
    constant uint &parts [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint splits = 8, columns = width / splits;
    // Alternating pages lets the next tile start before every group finishes reading.
    threadgroup float2 staging[2][32 * splits];
    uint page = 0;
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint offset = group.y * 8 + row, head = min(offset, p.heads - 1);
    uint query = group.z, end = p.length - p.queries + query + 1;
    auto selected = scratch + query * (p.keep + 1);
    uint kept = selected[p.keep];
    uint count = (kept << p.shift) + (end & ((1u << p.shift) - 1));
    uint dst = (query * p.heads + head) * width;
    q += dst + col + sg * columns;
    simdgroup_float8x8 queries[columns / 8], acc[columns / 8];
    #pragma unroll
    for (uint i = 0; i < columns / 8; ++i) {
        queries[i].thread_elements()[0] = q[i * 8];
        queries[i].thread_elements()[1] = q[(i * 8 + 1)];
        acc[i] = simdgroup_float8x8(0);
    }
    float high = -INFINITY, mass = 0;
    float scale = 1.44269504089f / sqrt(float(p.dim));
    for (uint token = group.x * 8; token < count; token += parts * 8) {
        uint x = lookup(selected, kept, end, token + col, p.shift);
        uint y = lookup(selected, kept, end, token + col + 1, p.shift);
        uint z = lookup(selected, kept, end, token + row, p.shift);
        auto k0 = k + x * width + sg * columns + row;
        auto k1 = k + y * width + sg * columns + row;
        auto value = k + z * width + sg * columns + col;
        simdgroup_float8x8 score(0);
        #pragma unroll
        for (uint i = 0; i < columns / 8; ++i) {
            simdgroup_float8x8 key;
            key.thread_elements()[0] = k0[i * 8];
            key.thread_elements()[1] = k1[i * 8];
            simdgroup_multiply_accumulate(score, queries[i], key, score);
        }
        thread auto &s = score.thread_elements();
        auto dots = staging[page];
        page ^= 1;
        dots[sg * 32 + lane] = float2(s[0], s[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 tmp = 0;
        #pragma unroll
        for (uint i = 0; i < splits; ++i) tmp += dots[i * 32 + lane];
        s[0] = tmp.x;
        s[1] = tmp.y;
        s[0] = token + col < count ? s[0] * scale : -INFINITY;
        s[1] = token + col + 1 < count ? s[1] * scale : -INFINITY;
        float next = max(s[0], s[1]);
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(8)));
        next = max(high, next);
        float old = fast::exp2(high - next);
        high = next;
        s[0] = fast::exp2(s[0] - high);
        s[1] = fast::exp2(s[1] - high);
        float sum = s[0] + s[1];
        mass = fma(mass, old, sum);
        #pragma unroll
        for (uint i = 0; i < columns / 8; ++i) {
            simdgroup_float8x8 val;
            val.thread_elements()[0] = value[i * 8];
            val.thread_elements()[1] = value[i * 8 + 1];
            acc[i].thread_elements()[0] *= old;
            acc[i].thread_elements()[1] *= old;
            simdgroup_multiply_accumulate(acc[i], score, val, acc[i]);
        }
    }
    mass += simd_shuffle_xor(mass, ushort(1));
    mass += simd_shuffle_xor(mass, ushort(8));
    if (offset >= p.heads) return;
    auto result = out + dst;
    if (parts > 1) {
        uint index = (query * p.heads + head) * parts + group.x;
        result = reinterpret_cast<device float *>(scratch + p.queries * (p.keep + 1)) + index * (width + 4);
        if (!col && !sg) {
            result[width] = high;
            result[width + 1] = mass;
        }
    }
    result += columns * sg;
    float factor = parts == 1 && mass > 0 ? 1.0f / mass : 1;
    #pragma unroll
    for (uint i = 0; i < columns / 8; ++i) {
        result[i * 8 + col] = acc[i].thread_elements()[0] * factor;
        result[i * 8 + col + 1] = acc[i].thread_elements()[1] * factor;
    }
}

template [[host_name("attend64")]] kernel decltype(attend<64>) attend<64>;
template [[host_name("attend128")]] kernel decltype(attend<128>) attend<128>;
template [[host_name("attend256")]] kernel decltype(attend<256>) attend<256>;
template [[host_name("attend512")]] kernel decltype(attend<512>) attend<512>;

kernel void merge(
    device const float *scratch [[buffer(0)]], device float *out [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], constant uint &parts [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint width = p.width, stride = width + 4, column = group.x * 32 + lane;
    auto partial = scratch + p.queries * (p.keep + 1) + group.y * parts * stride;
    threadgroup float maxima[8], masses[8], sums[8][32];
    float high = -INFINITY;
    for (uint i = lane + simd * 32; i < parts; i += 256) high = max(high, partial[i * stride + width]);
    high = simd_max(high);
    if (!lane) maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high = simd_max(maxima[lane & 7]);
    if (high == -INFINITY) high = 0;
    float acc = 0, mass = 0;
    for (uint i = simd; i < parts; i += 8) {
        float weight = fast::exp2(partial[i * stride + width] - high);
        mass = fma(weight, partial[i * stride + width + 1], mass);
        acc = fma(weight, partial[i * stride + column], acc);
    }
    if (!lane) masses[simd] = mass;
    sums[simd][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd) return;
    mass = 0;
    acc = 0;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        mass += masses[i];
        acc += sums[i][lane];
    }
    out[group.y * width + column] = mass > 0 ? acc / mass : 0;
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_latent_attention);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || p->heads > 1024 || !p->dim || p->dim > 512 || p->dim % 32 ||
        !p->keep || p->keep > 2048 || p->bf16 > 1 || p->shift > 8 || p->queries > p->length ||
        p->length > (262144u << p->shift) || p->completed > 1 ||
        p->blocks != (p->length + (p->completed ? 0u : (1u << p->shift) - 1)) >> p->shift ||
        p->queries != p->rows || p->queries > UINT32_MAX / p->heads / 512 ||
        (p->width != 64 && p->width != 128 && p->width != 256 && p->width != 512))
        return REDWOOD_ERROR;
    size_t selected = (size_t)p->queries * (p->keep + 1);
    size_t partials = 256 * p->heads * (p->width + 4);
    if (p->blocks > 32768) {
        size_t candidates = selected * ((p->blocks + 16383) / 16384);
        if (partials < candidates) partials = candidates;
    }
    if (selected + partials > UINT32_MAX) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->queries * p->heads * p->dim * sizeof(float);
    inputs[1] = (size_t)p->length * p->width * sizeof(uint16_t);
    inputs[2] = p->heads * 2 * p->dim * p->width * (p->bf16 ? sizeof(uint16_t) : sizeof(float));
    inputs[3] = (size_t)p->rows * p->blocks * sizeof(float);
    *scratch = (selected + partials + 2ULL * p->queries * p->heads * p->width) * sizeof(float);
    return REDWOOD_OK;
}

static RedwoodStatus projection(const RedwoodKernelContext *context, const Parameters *p,
                                const void *x, const void *w, void *y, uint32_t value) {
    size_t cols = value ? p->dim : p->width;
    if (p->queries <= 2) {
        const RedwoodMetalBinding bindings[] = {{x, 0}, {w, 0}, {y, 0}, {p, sizeof(*p)}, {&value, sizeof(value)}};
        const RedwoodMetalGrid grid = {{cols * (value ? 32 : 4), p->queries, p->heads}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, "vector_project", bindings, grid);
    }
    const RedwoodMetalBinding bindings[] = {{x, 0}, {w, 0}, {y, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{cols * 4, (p->queries + 31) / 32, p->heads}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, value ? "unembed" : "embed", bindings, grid);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_latent_attention(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->queries) return REDWOOD_OK;
    size_t elements = p->queries * p->heads * p->width;
    float *q = scratch, *y = q + elements;
    void *indices = y + elements;
    RedwoodStatus status = projection(context, p, inputs[0], inputs[2], q, 0);
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding pick[] = {{inputs[3], 0}, {indices, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid rows = {{p->queries * 512ULL, 1, 1}, {512, 1, 1}};
    const char *selector = p->blocks <= 8192 ? "select_short" : "select_long";
    if (p->blocks > 32768) {
        size_t partitions = (p->blocks + 16383) / 16384;
        const RedwoodMetalGrid grid = {{p->queries * 512ULL, partitions, 1}, {512, 1, 1}};
        status = REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, "select_parts", pick, grid);
        if (status != REDWOOD_OK) return status;
        selector = partitions * p->keep <= 8192 ? "merge_short" : "merge_long";
    }
    status = REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, selector, pick, rows);
    if (status != REDWOOD_OK) return status;
    uint32_t pitch = ((p->keep + 1) << p->shift);
    if (pitch > p->length) pitch = p->length;
    pitch = (pitch + 31) & ~31u;
    if (p->queries >= 128 && p->heads % 16 == 0 && p->width >= 256 && pitch <= 4096) {
        // Bound the score window to the existing split-reduction scratch allocation.
        float *matrix = (float *)indices + p->queries * (p->keep + 1);
        uint32_t chunk = 256 * (p->width + 4) / pitch;
        if (chunk > 256) chunk = 256;
        for (uint32_t start = 0; start < p->queries; start += chunk) {
            uint32_t size = p->queries - start < chunk ? p->queries - start : chunk;
            uint32_t tile[] = {start, pitch};
            const RedwoodMetalBinding batch[] = {
                {q, 0}, {inputs[1], 0}, {indices, 0}, {y, 0}, {p, sizeof(*p)}, {tile, sizeof(tile)}, {matrix, 0}
            };
            const RedwoodMetalGrid logits = {{pitch, p->heads / 16, size}, {32, 1, 1}};
            status = REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, "attention_logits", batch, logits);
            if (status != REDWOOD_OK) return status;
            const RedwoodMetalBinding scores[] = {batch[2], batch[6], batch[4], batch[5]};
            const RedwoodMetalGrid sm = {{256 * p->heads, size, 1}, {256, 1, 1}};
            status = REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, "attention_probabilities", scores, sm);
            if (status != REDWOOD_OK) return status;
            const RedwoodMetalGrid values = {{p->width, p->heads / 16, size}, {32, 1, 1}};
            status = REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, "attention_values", batch, values);
            if (status != REDWOOD_OK) return status;
        }
        return projection(context, p, y, inputs[2], outputs[0], 1);
    }
    uint32_t parts = p->queries < 128 ? 256 / p->queries : 1;
    // More partitions can cost more to merge than they save in attention.
    if (parts > 12) parts = 12;
    if (parts > (p->length + 7) / 8) parts = (p->length + 7) / 8;
    const RedwoodMetalBinding bindings[] = {
        {q, 0}, {inputs[1], 0}, {indices, 0}, {y, 0}, {p, sizeof(*p)}, {&parts, sizeof(parts)}
    };
    const RedwoodMetalGrid grid = {{parts * 256, (p->heads + 7) / 8, p->queries}, {256, 1, 1}};
    const char *entry = p->width == 64 ? "attend64" : p->width == 128 ? "attend128" :
                        p->width == 256 ? "attend256" : "attend512";
    status = REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, entry, bindings, grid);
    if (status != REDWOOD_OK) return status;
    if (parts > 1) {
        const RedwoodMetalBinding merge[] = {bindings[2], bindings[3], bindings[4], bindings[5]};
        const RedwoodMetalGrid reduce = {{p->width * 8, p->queries * p->heads, 1}, {256, 1, 1}};
        status = REDWOOD_METAL_DISPATCH(context, redwood_metal_latent_attention, "merge", merge, reduce);
        if (status != REDWOOD_OK) return status;
    }
    return projection(context, p, y, inputs[2], outputs[0], 1);
}

REDWOOD_KERNEL const char *redwood_metal_latent_attention_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def body(q: Tensor, latent: Tensor, weight: Tensor, scores: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    wk = Slice(weight, axis=1, stop=dim, rank=3)\n"
           "    wv = Slice(weight, axis=1, start=dim, rank=3)\n"
           "    query = Matmul(Permute(q, (1, 0, 2)), wk)\n"
           "    query = Mul(Permute(query, (1, 0, 2)), (width / dim) ** 0.5)\n"
           "    y = BlockSparseAttention(query, latent, latent, scores, block=block, keep=keep)\n"
           "    y = Matmul(Permute(y, (1, 0, 2)), Permute(wv, (0, 2, 1)))\n"
           "    return (Permute(y, (1, 0, 2)),)\n"
           "\n"
           "def pattern(q: Tensor, latent: Tensor, weight: Tensor, scores: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    return body(q, latent, weight, scores, block=block, keep=keep, dim=dim, width=width)\n"
           "\n"
           "@Construct\n"
           "def completed_body(q: Tensor, latent: Tensor, weight: Tensor, complete: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    # All keys in the incomplete block are visible, independent of its score.\n"
           "    tail = Broadcast(Constant(0.0), (Dim(complete, 0), 1))\n"
           "    padded = Concat((complete, tail), axis=1, rank=2)\n"
           "    total = FloorDiv(Add(Dim(latent, 0), block - 1), block)\n"
           "    scores = Slice(padded, axis=1, stop=total, rank=2)\n"
           "    wk = Slice(weight, axis=1, stop=dim, rank=3)\n"
           "    wv = Slice(weight, axis=1, start=dim, rank=3)\n"
           "    query = Matmul(Permute(q, (1, 0, 2)), wk)\n"
           "    query = Mul(Permute(query, (1, 0, 2)), (width / dim) ** 0.5)\n"
           "    y = BlockSparseAttention(query, latent, latent, scores, block=block, keep=keep)\n"
           "    y = Matmul(Permute(y, (1, 0, 2)), Permute(wv, (0, 2, 1)))\n"
           "    return (Permute(y, (1, 0, 2)),)\n"
           "\n"
           "def ranked(q: Tensor, latent: Tensor, weight: Tensor, complete: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    return completed_body(q, latent, weight, complete, block=block, keep=keep, dim=dim, width=width)\n"
           "\n"
           "pattern_variants = {ranked: ('q', 'latent', 'weight', 'complete')}\n"
           "def bind(ctx):\n"
           "    q, latent, weight = (ctx.inputs[n] for n in ('q', 'latent', 'weight'))\n"
           "    completed = 'complete' in ctx.inputs\n"
           "    scores = ctx.inputs['complete' if completed else 'scores']\n"
           "    out, = ctx.outputs\n"
           "    block, keep = ctx.attrs['block'], ctx.attrs['keep']\n"
           "    d, width = ctx.attrs['dim'], ctx.attrs['width']\n"
           "    if (d <= 0 or d > 512 or d % 32 or width not in (64, 128, 256, 512) or\n"
           "        not 1 <= block <= 256 or block & (block - 1) or not 1 <= keep <= 2048):\n"
           "        raise ValueError('unsupported latent attention dimensions')\n"
           "    if (len(q.shape) != 3 or q.shape[2].value != d or out.shape != q.shape or\n"
           "        len(latent.shape) != 3 or tuple(x.value for x in latent.shape[1:]) != (1, width) or\n"
           "        len(weight.shape) != 3 or weight.shape[0] != q.shape[1] or\n"
           "        tuple(x.value for x in weight.shape[1:]) != (2*d, width) or len(scores.shape) != 2):\n"
           "        raise ValueError('incompatible latent projection or attention shape')\n"
           "    if (q.dtype != 'fp32' or scores.dtype != 'fp32' or out.dtype != 'fp32' or\n"
           "        latent.dtype != 'fp16' or weight.dtype not in ('bf16', 'fp32')):\n"
           "        raise ValueError('expected FP32 queries and scores, FP16 cache and BF16 or FP32 weights')\n"
           "    if any(x.strides != _contiguous_strides(x.shape) for x in (q, latent, weight, scores, out)):\n"
           "        raise ValueError('expected contiguous latent attention tensors')\n"
           "    return dict(queries=q.shape[0], length=latent.shape[0], heads=q.shape[1], dim=d,\n"
           "                width=width, keep=keep, shift=block.bit_length()-1, blocks=scores.shape[1],\n"
           "                rows=scores.shape[0], bf16=int(weight.dtype == 'bf16'), completed=int(completed))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_latent_attention_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(queries), FIELD(length), FIELD(heads), FIELD(dim), FIELD(width),
        FIELD(keep), FIELD(shift), FIELD(blocks), FIELD(rows), FIELD(bf16), FIELD(completed)
    };
#undef FIELD
    static const size_t inputs[] = {4, 2, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_latent_attention_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
