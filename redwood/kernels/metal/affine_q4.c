#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, routes, experts, n, k, x_routes, x_stride, gated, mixed;
    float limit;
} Parameters;

#if defined(__METAL_VERSION__)

inline float bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

struct Bank {
    device const uint *weights;
    device const ushort *scales;
    device const ushort *biases;
};

inline float swiglu(float gate, float up, float limit = 0.0f) {
    #pragma clang fp reassociate(off) contract(off)
    if (limit > 0.0f) {
        gate = gate <= limit ? gate : limit;
        up = up >= -limit ? min(up, limit) : -limit;
    }
    float e = exp(-abs(gate));
    float prob = precise::divide(gate >= 0 ? 1.0f : e, 1.0f + e);
    return (gate * prob) * up;
}

// The four gate rows share one activation and reduce to one output channel.
inline float weighted_mean(float4 gates, device const float *values, size_t width) {
    float result = 0;
    for (uint j = 0; j < 4; ++j) {
        float z = gates[j];
        float e = exp(-abs(z));
        float w = z >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
        result += w * values[j * width];
    }
    return result * 0.25f;
}

kernel void mix_rows(
    device const float *gates [[buffer(0)]], device const float *values [[buffer(1)]],
    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    size_t width = p.n / 4, base = pos.y * p.n + pos.x;
    float4 z;
    for (uint j = 0; j < 4; ++j) z[j] = gates[base + j * width];
    out[pos.y * width + pos.x] = weighted_mean(z, values + base, width);
}

template<bool odd, bool wide, bool gated = false, bool mixed = false>
kernel void vector_projection(
    device const float *x [[buffer(0)]], device const uint *w [[buffer(1)]],
    device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
    device const packed_uint2 *indices [[buffer(4)]], device float *out [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device const uint *up [[buffer(8)]], device const ushort *us [[buffer(9)]],
    device const ushort *ub [[buffer(10)]],
    uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    Bank banks[2] = {{w, scales, biases}, {up, us, ub}};
    uint slot = pos.y;
    ulong expert = p.experts ? as_type<ulong>(uint2(indices[slot])) : 0;
    if (p.experts && expert >= p.experts) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    uint k = p.k;
    x += p.x_routes == 1 ? (slot / uint(p.routes)) * p.x_stride : size_t(slot) * k;
    // Split long rows across four SIMD groups when there are few output channels.
    threadgroup float2 partial[4];
    if (!p.experts && p.n < 1024 && p.k >= 1024) {
        uint col = pos.x / 128;
        float2 sum = 0;
        for (uint i = tid * 8; i < k; i += 1024) {
            size_t offset = (expert * p.n + col) * (k / 8) + i / 8;
            for (uint j = 0; j < (gated ? 2u : 1u); ++j) {
                uint bits = banks[j].weights[offset];
                float scale = bf16(banks[j].scales[offset / 8]);
                float bias = bf16(banks[j].biases[offset / 8]);
                for (uint t = 0; t < 8; ++t) {
                    sum[j] += x[i + t] * fma(float((bits >> (t * 4)) & 15), scale, bias);
                }
            }
        }
        sum = simd_sum(sum);
        if (!lane) partial[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd) {
            sum = simd_sum(lane < 4 ? partial[lane] : float2(0));
            if (!lane) out[size_t(pos.y) * p.n + col] = gated ? swiglu(sum.x, sum.y) : sum.x;
        }
        return;
    }
    // Each SIMD group handles adjacent rows, or a matching gate and up row.
    uint col = (pos.x / 32) * (gated || mixed ? 1 : 2);
    size_t row = expert * p.n + col;
    float4 sum = 0;
    size_t stride = k / 64;
    bool tail = odd && col + 1 == p.n;
    if (wide) {
        for (uint i = lane * 16; i < k; i += 512) {
            float4 x0 = *reinterpret_cast<device const packed_float4 *>(x + i);
            float4 x1 = *reinterpret_cast<device const packed_float4 *>(x + i + 4);
            float4 x2 = *reinterpret_cast<device const packed_float4 *>(x + i + 8);
            float4 x3 = *reinterpret_cast<device const packed_float4 *>(x + i + 12);
            float total = dot(x0 + x1 + x2 + x3, float4(1));
            constexpr float4 adjust = float4(1, 0x1p-4f, 0x1p-8f, 0x1p-12f);
            constexpr uint4 mask = uint4(15, 240, 3840, 61440);
            x0 *= adjust;
            x1 *= adjust;
            x2 *= adjust;
            x3 *= adjust;
            for (uint j = 0; j < 2; ++j) {
                Bank bank = banks[gated ? j : 0];
                size_t group = (row + (gated || tail ? 0 : j)) * stride + i / 64;
                uint2 bits = *reinterpret_cast<device const packed_uint2 *>(bank.weights + group * 8 + (i / 8) % 8);
                float a = dot(x0, float4(bits.x & mask)) + dot(x1, float4((bits.x >> 16) & mask));
                float b = dot(x2, float4(bits.y & mask)) + dot(x3, float4((bits.y >> 16) & mask));
                sum[j] += (a + b) * bf16(bank.scales[group]) + total * bf16(bank.biases[group]);
            }
        }
    } else {
        for (uint i = lane * 8; i < k; i += 256) {
            float4 lo = *reinterpret_cast<device const packed_float4 *>(x + i);
            float4 hi = *reinterpret_cast<device const packed_float4 *>(x + i + 4);
            float total = dot(lo + hi, float4(1));
            // Fold the shifts into the activation so both weight words use masks only.
            constexpr float4 adjust = float4(1, 0x1p-4f, 0x1p-8f, 0x1p-12f);
            constexpr uint4 mask = uint4(15, 240, 3840, 61440);
            lo *= adjust;
            hi *= adjust;
            for (uint j = 0; j < (mixed ? 4u : 2u); ++j) {
                Bank bank = banks[gated ? j : 0];
                size_t delta = mixed ? j * (p.n / 4) : (gated || tail ? 0 : j);
                size_t group = (row + delta) * stride + i / 64;
                uint bits = bank.weights[group * 8 + (i / 8) % 8];
                float value = dot(lo, float4(bits & mask)) + dot(hi, float4((bits >> 16) & mask));
                sum[j] += value * bf16(bank.scales[group]) + total * bf16(bank.biases[group]);
            }
        }
    }
    sum = simd_sum(sum);
    if (mixed) {
        if (!lane) {
            size_t width = p.n / 4;
            auto values = reinterpret_cast<device const float *>(indices);
            out[slot * width + col] = weighted_mean(sum, values + slot * p.n + col, width);
        }
        return;
    }
    if (lane == 0) {
        out += size_t(slot) * p.n + col;
        if (gated) out[0] = swiglu(sum.x, sum.y, p.limit);
        else if (tail) out[0] = sum.x;
        else *reinterpret_cast<device packed_float2 *>(out) = sum.xy;
    }
}

template [[host_name("vector_projection")]] kernel decltype(vector_projection<false, false>) vector_projection<false, false>;
template [[host_name("odd_projection")]] kernel decltype(vector_projection<true, false>) vector_projection<true, false>;
template [[host_name("wide_projection")]] kernel decltype(vector_projection<false, true>) vector_projection<false, true>;
template [[host_name("gate_vector")]] kernel decltype(vector_projection<false, false, true>) vector_projection<false, false, true>;
template [[host_name("gate_wide")]] kernel decltype(vector_projection<false, true, true>) vector_projection<false, true, true>;

template [[host_name("mix_vector")]]
kernel decltype(vector_projection<false, false, false, true>) vector_projection<false, false, false, true>;

// One SIMD group per expert. The exclusive count of earlier slots partitions
// order[], and adding one header per expert leaves room for each partial tile.
kernel void group_routes(
    device const packed_uint2 *indices [[buffer(0)]], device uint *order [[buffer(1)]],
    device uint4 *tiles [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    device atomic_uint *error [[buffer(4)]],
    uint expert [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint rows = 64;
    uint slots = p.tokens * p.routes;
    uint first = 0, count = 0;
    bool invalid = false;
    for (uint i = lane; i < slots; i += 32) {
        ulong id = as_type<ulong>(uint2(indices[i]));
        invalid |= id >= p.experts;
        first += id < expert;
        count += id == expert;
    }
    if (simd_any(invalid)) {
        if (!lane) atomic_store_explicit(error, 1u, memory_order_relaxed);
        for (size_t i = expert * 32 + lane; i < slots / rows + p.experts; i += p.experts * 32) {
            tiles[i] = uint4(0);
        }
        return;
    }
    first = simd_sum(first);
    count = simd_sum(count);
    uint start = first / rows + expert, end = (first + count) / rows + expert;
    for (uint t = lane; t <= end - start; t += 32) {
        uint offset = min(t * rows, count);
        tiles[start + t] = uint4(expert, first + offset, min(rows, count - offset), 0);
    }
    uint next = first;
    for (uint base = 0; next < first + count; base += 32) {
        uint i = base + lane;
        uint match = i < slots && as_type<ulong>(uint2(indices[i])) == expert;
        uint index = next + simd_prefix_exclusive_sum(match);
        if (match) order[index] = i;
        next += simd_sum(match);
    }
}

template<uint rows, bool gated>
inline void tiled_projection(
    device const float *x, Bank weights, Bank up, device float *out, constant Parameters &p,
    device const uint *order, uint4 tile,
    threadgroup float *b, uint3 group, uint splits, uint tid, uint sg, uint lane
) {
    uint col = group.x * (gated ? 16 : 32), k = p.k;
    constexpr uint threads = rows >= 32 ? 128 : 32;
    constexpr uint fragments = rows * 4 / threads;
    size_t expert = size_t(tile.x) * p.n;

    // Load activations straight into the two elements each lane owns in an 8x8 fragment.
    uint row = sg * (fragments * 8) + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint column = ((lane & 8) >> 1) + ((lane & 1) << 1);
    size_t offsets[fragments];
    for (uint i = 0; i < fragments; ++i) {
        uint slot = tile.y + min(row + i * 8, tile.z - 1);
        if (p.experts) slot = order[slot];
        offsets[i] = p.x_routes == 1 ? (slot / uint(p.routes)) * p.x_stride : size_t(slot) * k;
    }
    simdgroup_float8x8 sum[fragments][4];
    for (uint i = 0; i < fragments; ++i) {
        for (uint j = 0; j < 4; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    out += size_t(group.z) * p.tokens * p.n * (gated ? 2 : 1);
    for (uint base = group.z * 64; base < k; base += splits * 64) {
        // Fetch the next packed tile before waiting on the shared dequantization buffer.
        constexpr uint count = 32 * 8 / threads;
        float scales_local[count], biases_local[count];
        uint4 unpacked[count];
        #pragma unroll
        for (uint it = 0; it < count; ++it) {
            uint i = tid / 8 + it * (threads / 8);
            size_t index = expert + min(col + (gated ? i % 16 : i), uint(p.n) - 1);
            size_t offset = index * (k / 8) + base / 8 + tid % 8;
            // The two halves of a gated tile hold matching output channels.
            Bank bank = gated && i >= 16 ? up : weights;
            uint bits = bank.weights[offset];
            scales_local[it] = bf16(bank.scales[offset / 8]);
            biases_local[it] = bf16(bank.biases[offset / 8]);
            unpacked[it] = uint4(bits) >> uint4(0, 4, 8, 12);
        }
        if (threads == 32) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint it = 0; it < count; ++it) {
            uint i = tid / 8 + it * (threads / 8);
            float scale = scales_local[it];
            float bias = biases_local[it];
            uint4 codes = unpacked[it];
            threadgroup float4 *dest = reinterpret_cast<threadgroup float4 *>(b + i * 64 + tid % 8 * 8);
            dest[0] = fma(float4(codes & 15), scale, bias);
            dest[1] = fma(float4((codes >> 16) & 15), scale, bias);
        }
        if (threads == 32) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg * fragments * 8 >= tile.z) continue;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 64; d += 8) {
            simdgroup_float8x8 left[fragments], right[4];
            for (uint i = 0; i < fragments; ++i) {
                float2 v = *reinterpret_cast<device const packed_float2 *>(x + offsets[i] + base + d + column);
                left[i].thread_elements()[0] = v.x;
                left[i].thread_elements()[1] = v.y;
            }
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(right[j], b + j * 8 * 64 + d, 64, ulong2(0), true);
            }
            for (uint i = 0; i < fragments; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], left[i], right[j], sum[i][j]);
                }
            }
        }
    }
    for (uint i = 0; i < fragments; ++i) {
        if (row + i * 8 >= tile.z) continue;
        uint dst = tile.y + row + i * 8;
        if (p.experts) dst = order[dst];
        for (uint j = 0; j < (gated ? 2u : 4u); ++j) {
            auto values = sum[i][j].thread_elements();
            uint c = col + column + j * 8;
            for (uint t = 0; t < 2; ++t) {
                if (c + t >= p.n) continue;
                size_t index = size_t(dst) * p.n + c + t;
                if (!gated) {
                    out[index] = values[t];
                } else {
                    float u = sum[i][j + 2].thread_elements()[t];
                    if (splits == 1) out[index] = swiglu(values[t], u, p.limit);
                    else reinterpret_cast<device packed_float2 *>(out)[index] = float2(values[t], u);
                }
            }
        }
    }
}

template<bool gated>
kernel void matrix_projection(
    device const float *x [[buffer(0)]], device const uint *w [[buffer(1)]],
    device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    device const uint *order [[buffer(6)]], device const uint4 *tiles [[buffer(7)]],
    device const uint *up [[buffer(8)]], device const ushort *us [[buffer(9)]],
    device const ushort *ub [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    Bank weights = {w, scales, biases}, second = {up, us, ub};
    threadgroup float b[32 * 64];
    // Visit nearby tiles of the same expert together to reuse a stripe of packed weights.
    if (p.experts && grid.x % 64 == 0 && group.y / 64 < grid.y / 64) {
        uint stripe = group.x / 64 + (group.y % 64) * (grid.x / 64);
        group.y = group.y / 64 * 64 + group.x % 64;
        group.x = stripe;
    }
    uint m = group.y * 64;
    uint4 tile = p.experts ? tiles[group.y] : uint4(0, m, min(64u, uint(p.tokens) - m), 0);
    if (!tile.z || (tile.z <= 16 && sg)) return;

    // A partial expert tile needs only one SIMD group for up to 16 rows.
    if (tile.z <= 8) {
        tiled_projection<8, gated>(x, weights, second, out, p, order, tile, b, group, grid.z, tid, sg, lane);
    } else if (tile.z <= 16) {
        tiled_projection<16, gated>(x, weights, second, out, p, order, tile, b, group, grid.z, tid, sg, lane);
    } else if (tile.z <= 32) {
        tiled_projection<32, gated>(x, weights, second, out, p, order, tile, b, group, grid.z, tid, sg, lane);
    } else {
        tiled_projection<64, gated>(x, weights, second, out, p, order, tile, b, group, grid.z, tid, sg, lane);
    }
}

template [[host_name("matrix")]] kernel decltype(matrix_projection<false>) matrix_projection<false>;
template [[host_name("gate_matrix")]] kernel decltype(matrix_projection<true>) matrix_projection<true>;

template<bool gated>
kernel void reduce_sums(
    device const float *parts [[buffer(0)]], device float *out [[buffer(1)]],
    constant uint &splits [[buffer(2)]], uint index [[thread_position_in_grid]],
    uint count [[threads_per_grid]]
) {
    if (gated) {
        auto pairs = reinterpret_cast<device const packed_float2 *>(parts);
        float2 sum = 0;
        for (uint i = 0; i < splits; ++i) sum += float2(pairs[i * count + index]);
        out[index] = swiglu(sum.x, sum.y);
    } else {
        float sum = 0;
        for (uint i = 0; i < splits; ++i) sum += parts[i * count + index];
        out[index] = sum;
    }
}

template [[host_name("reduce_parts")]] kernel decltype(reduce_sums<false>) reduce_sums<false>;
template [[host_name("reduce_gate")]] kernel decltype(reduce_sums<true>) reduce_sums<true>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_affine_q4);

enum { TARGET_GROUPS = 512, MAX_SPLITS = 32 };

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t banks = p->experts ? p->experts : 1;
    const size_t shape[] = {p->tokens, p->x_routes, p->k};
    const size_t strides[] = {p->x_stride, p->k, 1};
    size_t span;
    if (!isfinite(p->limit) || p->limit < 0 || (p->limit && (!p->experts || !p->gated))) return REDWOOD_ERROR;
    if (p->gated > 1 || p->k > UINT32_MAX - MAX_SPLITS * 64 ||
        p->n > UINT32_MAX / 128 || p->experts > UINT32_MAX / 32 ||
        !p->k || p->k % 64 || !p->n || !p->routes || (!p->experts && p->routes != 1) ||
        (p->x_routes != 1 && p->x_routes != p->routes) ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        banks > SIZE_MAX / p->n / (p->k / 2) ||
        p->tokens > SIZE_MAX / p->routes / p->n / sizeof(float) ||
        p->tokens > (UINT32_MAX / 2) / p->routes ||
        (p->x_routes > 1 && p->x_stride != p->x_routes * p->k)) {
        return REDWOOD_ERROR;
    }
    if (p->mixed > 1 || (p->mixed && (p->n % 4 || p->k >= 512 || p->experts || p->gated))) return REDWOOD_ERROR;
    inputs[0] = span * sizeof(float);
    inputs[1] = banks * p->n * (p->k / 2);
    inputs[2] = inputs[3] = banks * p->n * (p->k / 64) * sizeof(uint16_t);
    inputs[4] = p->experts ? p->tokens * p->routes * sizeof(int64_t) : inputs[0];
    inputs[5] = inputs[1];
    inputs[6] = inputs[7] = inputs[2];
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    // The narrow projection never splits K. Prefill only needs room for its gates.
    if (p->mixed) {
        inputs[4] = *scratch = outputs[0];
        outputs[0] /= 4;
        return REDWOOD_OK;
    }
    size_t slots = p->tokens * p->routes;
    // Each gated tile stores a pair of partial sums per output.
    if (p->experts) {
        *scratch = ((slots + 3) / 4 + slots / 32 + p->experts) * 16;
    } else {
        *scratch = p->tokens >= 8 && p->k >= 512 && p->n <= TARGET_GROUPS / 2 * 32
            ? TARGET_GROUPS * 32 * 32 * sizeof(float) * (p->gated ? 2 : 1) : 16;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_affine_q4(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->tokens) return REDWOOD_OK;
    size_t slots = p->tokens * p->routes;
    bool small = slots <= (1u << 24) / p->k / p->n;
    if (small || slots < (p->experts ? p->experts * 3 : 8)) {
        const RedwoodMetalBinding bindings[] = {
            {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
            {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}, {NULL, 0},
            {inputs[5], 0}, {inputs[6], 0}, {inputs[7], 0}
        };
        bool split = !p->experts && p->n < 1024 && p->k >= 1024;
        size_t pairs = p->gated ? p->n : (p->n + 1) / 2;
        size_t threads = p->mixed ? p->n / 4 * 32 : split ? p->n * 128 : pairs * 32;
        RedwoodMetalGrid grid = {{threads, slots, 1}, {128, 1, 1}};
        const char *entry;
        if (p->mixed) entry = "mix_vector";
        else if (p->gated) entry = p->k >= 2048 ? "gate_wide" : "gate_vector";
        else if (!split && p->n % 2) entry = "odd_projection";
        else entry = p->k >= 2048 ? "wide_projection" : "vector_projection";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4, entry, bindings, grid);
    }

    size_t groups = (slots + 63) / 64;
    size_t columns = p->gated ? (p->n + 15) / 16 : (p->n + 31) / 32;
    uint32_t splits = 1;
    void *tiles = scratch;
    if (p->experts) {
        groups = slots / 64 + p->experts;
        tiles = (uint32_t *)scratch + ((slots + 3) & ~(size_t)3);
        const RedwoodMetalBinding bindings[] = {
            {inputs[4], 0}, {scratch, 0}, {tiles, 0}, {p, sizeof(*p)}, {NULL, 0}
        };
        RedwoodMetalGrid grid = {{p->experts * 32, 1, 1}, {32, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_affine_q4, "group_routes", bindings, grid
        );
        if (status != REDWOOD_OK) return status;
    } else {
        // Keep the summation order of the two independent projections.
        size_t blocks = ((slots + 31) / 32) * ((p->n + 31) / 32);
        while (splits < MAX_SPLITS && blocks * (2 * splits) <= TARGET_GROUPS &&
               p->k >= 512 * splits) {
            splits *= 2;
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {splits > 1 || p->mixed ? scratch : outputs[0], 0}, {p, sizeof(*p)}, {scratch, 0}, {tiles, 0},
        {inputs[5], 0}, {inputs[6], 0}, {inputs[7], 0}
    };
    RedwoodMetalGrid grid = {{columns * 128, groups, splits}, {128, 1, 1}};
    const char *entry = p->gated ? "gate_matrix" : "matrix";
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4, entry, bindings, grid);
    if (status != REDWOOD_OK) return status;
    if (p->mixed) {
        const RedwoodMetalBinding mix[] = {{scratch, 0}, {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
        RedwoodMetalGrid shape = {{p->n / 4, slots, 1}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4, "mix_rows", mix, shape);
    }
    if (splits == 1) return status;
    const RedwoodMetalBinding reduce[] = {{scratch, 0}, {outputs[0], 0}, {&splits, sizeof(splits)}};
    RedwoodMetalGrid reduction = {{p->n * slots, 1, 1}, {256, 1, 1}};
    const char *combine = p->gated ? "reduce_gate" : "reduce_parts";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4, combine, reduce, reduction);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_affine_q4_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def unpack(weight, scales, biases):\n"
           "    powers = Stack(tuple(Constant(16**i) for i in range(8)), rank=0)\n"
           "    codes = Mod(FloorDiv(Reshape(Cast(weight, 'int64'), (-1, 1)), powers), 16)\n"
           "    groups = Reshape(Cast(codes, 'fp32'), (-1, 64))\n"
           "    return Add(Mul(groups, Reshape(Cast(scales, 'fp32'), (-1, 1))),\n"
           "               Reshape(Cast(biases, 'fp32'), (-1, 1)))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    matrix = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Mul(Dim(weight, 1), 8)))\n"
           "    return (Matmul(x, Permute(matrix, (1, 0))),)\n"
           "\n"
           "def routed(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    bank = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Dim(weight, 1), Mul(Dim(weight, 2), 8)))\n"
           "    selected = Gather(bank, indices=indices)\n"
           "    a = Reshape(x, (Dim(x, 0), Dim(x, 1), 1, Dim(x, 2)))\n"
           "    product = Matmul(a, Permute(selected, (0, 1, 3, 2)))\n"
           "    return (Reshape(product, (Dim(indices, 0), Dim(indices, 1), Dim(weight, 1))),)\n"
           "\n"
           "def dense_gate(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, up: Tensor, us: Tensor, ub: Tensor):\n"
           "    gate, = pattern(x, weight, scales, biases)\n"
           "    value, = pattern(x, up, us, ub)\n"
           "    return (Mul(Silu(gate), value),)\n"
           "\n"
           "def routed_gate(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, up: Tensor, us: Tensor, ub: Tensor, indices: Tensor):\n"
           "    gate, = routed(x, weight, scales, biases, indices)\n"
           "    value, = routed(x, up, us, ub, indices)\n"
           "    return (Mul(Silu(gate), value),)\n"
           "\n"
           "def bounded_gate(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor,\n"
           "                 up: Tensor, us: Tensor, ub: Tensor, indices: Tensor, *, low: float, high: float):\n"
           "    gate, = routed(x, weight, scales, biases, indices)\n"
           "    value, = routed(x, up, us, ub, indices)\n"
           "    return (Mul(Silu(Minimum(gate, high)), Clip(value, low, high)),)\n"
           "\n"
           "def mixed_projection(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, h: Tensor):\n"
           "    high, = pattern(x, weight, scales, biases)\n"
           "    gates = Reshape(high, (-1, 4, Dim(h, 2)))\n"
           "    return (Mean(Mul(h, Sigmoid(gates)), axes=(1,)),)\n"
           "\n"
           "operands = ('x', 'weight', 'scales', 'biases')\n"
           "other = ('up', 'us', 'ub')\n"
           "physical_inputs = (*operands, 'x', *operands[1:])\n"
           "pattern_variants = {routed: (*operands, 'indices', *operands[1:]),\n"
           "                    dense_gate: (*operands, 'x', *other), routed_gate: (*operands, 'indices', *other),\n"
           "                    mixed_projection: (*operands, 'h', *operands[1:]),\n"
           "                    bounded_gate: (*operands, 'indices', *other)}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in operands)\n"
           "    limit = c.attrs.get('high', 0.0)\n"
           "    if 'low' in c.attrs and (limit <= 0 or c.attrs['low'] != -limit):\n"
           "        raise ValueError('expected symmetric positive clipping limit')\n"
           "    gated = 'up' in c.inputs\n"
           "    if gated:\n"
           "        for name, ref in zip(other, (w, s, b)):\n"
           "            arg = c.inputs[name]\n"
           "            if (arg.shape != ref.shape or arg.dtype != ref.dtype or\n"
           "                    (arg.strides and arg.strides != _contiguous_strides(arg.shape))):\n"
           "                raise ValueError('requires matching contiguous up weights')\n"
           "    y, = c.outputs\n"
           "    ids = c.inputs.get('indices')\n"
           "    rank = 2 if ids is None else 3\n"
           "    if len(x.shape) != rank or len(w.shape) != rank or len(s.shape) != rank:\n"
           "        raise ValueError('requires matrices or routed matrices')\n"
           "    if w.dtype != 'uint32' or s.dtype != 'bf16' or b.dtype != 'bf16' or x.dtype != 'fp32' or y.dtype != 'fp32':\n"
           "        raise ValueError('requires uint32 weights, BF16 scales and biases, FP32 activations')\n"
           "    k, n = x.shape[-1], w.shape[-2]\n"
           "    if not k.value or k.value % 64 or not n.value or w.shape[-1].value != k.value // 8:\n"
           "        raise ValueError('requires 64-value groups and fixed feature sizes')\n"
           "    if b.shape != s.shape or s.shape[:-1] != w.shape[:-1] or s.shape[-1].value != k.value // 64:\n"
           "        raise ValueError('invalid affine parameters')\n"
           "    stride = x.strides or _contiguous_strides(x.shape)\n"
           "    h = c.inputs.get('h')\n"
           "    if h is not None:\n"
           "        if (k.value >= 512 or h.dtype != 'fp32' or len(h.shape) != 3 or h.shape[0] != x.shape[0] or\n"
           "                h.shape[1].value != 4 or not h.shape[2].value or h.shape[2].value * 4 != n.value or\n"
           "                (h.strides and h.strides != _contiguous_strides(h.shape))):\n"
           "            raise ValueError('requires four contiguous FP32 groups and a narrow projection')\n"
           "    if stride[-1].value != 1 or y.shape[0] != x.shape[0] or y.shape[-1] != (n if h is None else h.shape[2]):\n"
           "        raise ValueError('requires contiguous activation rows and matching output shape')\n"
           "    for v in (w, s, b, y) if ids is None else (w, s, b, y, x, ids):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    routes, experts, x_routes = 1, 0, 1\n"
           "    if ids is not None:\n"
           "        if ids.dtype != 'int64' or len(ids.shape) != 3 or ids.shape[-1].value != 1 or y.shape[:2] != ids.shape[:2]:\n"
           "            raise ValueError('requires one int64 index per route')\n"
           "        routes, experts, x_routes = ids.shape[1], w.shape[0], x.shape[1]\n"
           "        if not experts.value or not routes.value or x_routes.value not in (1, routes.value):\n"
           "            raise ValueError('requires static expert and route counts')\n"
           "    return dict(tokens=x.shape[0], routes=routes, experts=experts, n=n, k=k, x_routes=x_routes,\n"
           "                x_stride=stride[0], gated=int(gated), mixed=int(h is not None), limit=limit)\n";
}

#pragma clang diagnostic pop
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_affine_q4_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_routes", "size_t", offsetof(Parameters, x_routes), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL},
        {"gated", "size_t", offsetof(Parameters, gated), NULL},
        {"mixed", "size_t", offsetof(Parameters, mixed), NULL},
        {"limit", "float", offsetof(Parameters, limit), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2, 4, 4, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 10, fields, 8, 1,
        requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_affine_q4_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
