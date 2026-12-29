#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

enum { MATRIX_ROWS = 32, MATRIX_COLS = 64, BF16_ROWS = 64, MIN_ROUTES = 64 };

typedef struct {
    size_t tokens, routes, experts, width, inner, pack;
    float gate_cap, up_cap;
} Parameters;

typedef struct {
    unsigned int tokens, routes, experts, rows, k, pack, gate;
    float gate_cap, up_cap;
} Projection;

#if defined(__METAL_VERSION__)

inline float outer_scale(float a, float b) {
    // Lift subnormal inputs by 2^24 before the GPU can flush them to zero.
    uint ax = as_type<uint>(a) & 0x7fffffff, bx = as_type<uint>(b) & 0x7fffffff;
    bool small_a = ax && ax < 0x800000, small_b = bx && bx < 0x800000;
    if (small_a && !bx) {
        uint sign = (as_type<uint>(a) ^ as_type<uint>(b)) & 0x80000000;
        return as_type<float>(sign | 0x7f800000);
    }
    if (small_a) a = copysign(float(ax) * 0x1p-125f, a);
    if (small_b) b = copysign(float(bx) * 0x1p-125f, b);
    float ratio = precise::divide(a, b);
    return small_a == small_b ? ratio : ratio * (small_a ? 0x1p-24f : 0x1p24f);
}

static ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    return (bits & 0x7fffffffu) > 0x7f800000u ? ushort((bits >> 16) | 64)
        : ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static float sigmoid(float x) {
    #pragma clang fp reassociate(off) contract(off)
    float e = exp(-abs(x));
    return (x >= 0.0f ? 1.0f : e) / (1.0f + e);
}

static float softcap(float x, float cap) {
    #pragma clang fp reassociate(off) contract(off)
    // Match the sigmoid expansion of Tanh.
    return (2.0f * sigmoid(2.0f * precise::divide(x, cap)) - 1.0f) * cap;
}

// Round the scaled projections before the activation or route reduction.
inline void write_pair(
    device ushort *out, uint offset, float2 pair, float scale, constant Projection &p
) {
    #pragma clang fp reassociate(off) contract(off)
    ushort2 rounded = ushort2(bf16(pair.x * scale), bf16(pair.y * scale));
    if (p.gate) {
        float2 x = as_type<float2>(uint2(rounded) << 16);
        out[offset / 2] = bf16((softcap(x.x, p.gate_cap) * sigmoid(x.x)) * softcap(x.y, p.up_cap));
    } else {
        out[offset] = rounded.x;
        out[offset + 1] = rounded.y;
    }
}

// Decode each weight once per small group of routes. Keep the same lane
// assignment and reduction order as the single-route projection.
template <uint Rows, uint Batch, uint Pack>
inline void project_rows(
    device const packed_ushort4 *x, device const uchar *codes, device const uchar *scales,
    constant float *values, constant float *factors, device ushort *out,
    device const uint *order, uint start, uint count, uint row, float scale,
    constant Projection &p, uint lane
) {
    uint k = p.k;
    uint slots[Batch], offsets[Batch];
    float sums[Rows][Batch] = {};
    for (uint t = 0; t < Batch; ++t) {
        slots[t] = Batch == 1 ? start : order[min(start + t, count - 1)];
        offsets[t] = (p.gate ? slots[t] / p.routes : slots[t]) * (k / 4);
    }
    auto pairs = reinterpret_cast<constant packed_float2 *>(values);
    for (uint i = lane; i < k / 4; i += 32) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < Rows; ++r) {
            uint j = r * (k / 4) + i;
            float4 w;
            if (Pack == 2) {
                uchar2 c = reinterpret_cast<device const packed_uchar2 *>(codes)[j];
                w = float4(float2(pairs[c.x]), float2(pairs[c.y]));
            } else {
                uchar4 c = reinterpret_cast<device const packed_uchar4 *>(codes)[j];
                w = float4(values[c.x], values[c.y], values[c.z], values[c.w]);
            }
            w *= factors[scales[j / (8 / Pack)]];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < Batch; ++t) {
                float4 a = as_type<float4>(uint4(x[offsets[t] + i]) << 16);
                sums[r][t] += dot(a, w);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; r += 2) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < Batch; ++t) {
            float2 pair = float2(simd_sum(sums[r][t]), simd_sum(sums[r + 1][t]));
            if (!lane && start + t < count) write_pair(out, slots[t] * p.rows + row + r, pair, scale, p);
        }
    }
}

template <bool grouped>
kernel void project(
    device const packed_ushort4 *x [[buffer(0)]],
    device const uint *order [[buffer(1)]],
    device const uchar *codes [[buffer(2)]],
    device const uchar *scales [[buffer(3)]],
    constant float *values [[buffer(4)]],
    constant float *factors [[buffer(5)]],
    device ushort *out [[buffer(6)]],
    constant Projection &p [[buffer(7)]],
    device const float *amax [[buffer(8)]],
    device const float *denominator [[buffer(9)]],
    device atomic_uint *error [[buffer(10)]],
    uint3 id [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint rows = p.pack == 2 && !grouped ? 8 : 4;
    uint row = id.x / 32 * rows;
    size_t expert = grouped ? id.y : size_t(reinterpret_cast<device const long *>(order)[id.y]);
    if (expert >= p.experts) {
        if (id.x == 0) atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    size_t index = expert * p.rows + row;
    codes += index * (p.k / p.pack);
    scales += index * (p.k / (32 / p.pack));
    float scale = p.pack == 2 ? outer_scale(amax[expert], denominator[0]) : 1.0f;
    if (grouped) {
        order += expert * (p.tokens * p.routes + 1);
        uint count = order[0] & 0x7fffffffu;
        order += 1;
        for (uint i = id.z * 4; i < count; i += grid.z * 4) {
            if (p.pack == 2) {
                project_rows<4, 4, 2>(x, codes, scales, values, factors, out, order, i, count, row, scale, p, lane);
            } else {
                project_rows<4, 4, 1>(x, codes, scales, values, factors, out, order, i, count, row, scale, p, lane);
            }
        }
    } else if (p.pack == 2) {
        project_rows<8, 1, 2>(x, codes, scales, values, factors, out, order, id.y, id.y + 1, row, scale, p, lane);
    } else {
        project_rows<4, 1, 1>(x, codes, scales, values, factors, out, order, id.y, id.y + 1, row, scale, p, lane);
    }
}

template [[host_name("vector")]] kernel decltype(project<false>) project<false>;
template [[host_name("grouped")]] kernel decltype(project<true>) project<true>;

// Products of two four-bit significands fit in the eight bits of BF16.
// Excluding extreme exponents prevents underflow and overflow of the product.
inline bool short_factor(float x) {
    uint u = as_type<uint>(x) & 0x7fffffffu;
    return u == 0 || u == 0x7fc00000u ||
           ((u & 0xfffffu) == 0 && (u >> 23) >= 67 && (u >> 23) <= 187);
}

// Each expert owns one list of route slots. Repeated indices are valid.
kernel void bucket(
    device const long *indices [[buffer(0)]],
    device uint *order [[buffer(1)]],
    constant Projection &p [[buffer(2)]],
    device atomic_uint *error [[buffer(3)]],
    constant float *values [[buffer(4)]],
    constant float *factors [[buffer(5)]],
    uint expert [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint items = p.tokens * p.routes;
    order += expert * (items + 1);
    uint count = 0;
    for (uint base = 0; base < items; base += 32) {
        uint item = base + lane;
        ulong id = item < items ? ulong(indices[item]) : p.experts;
        if (!expert && item < items && id >= p.experts) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
        }
        uint match = id == expert;
        uint pos = count + simd_prefix_exclusive_sum(match);
        if (match) order[1 + pos] = item;
        count += simd_sum(match);
    }
    // Use the high bit of the count to select the matching tile precision.
    bool exact = p.pack == 2 && items >= p.experts * MIN_ROUTES;
    if (exact) {
        for (uint j = lane; j < 256; j += 32) {
            exact &= short_factor(values[j]) && short_factor(factors[j]);
            exact &= short_factor(values[256 + j]);
        }
    }
    exact = simd_all(exact);
    if (lane == 0) order[0] = count | (exact ? 0u : 0x80000000u);
}

// A threadgroup shares decoded weights across 32 or 64 routes for one expert.
// Both variants accumulate in FP32.
template <typename T>
kernel void grouped_matrix(
    device const packed_ushort4 *x [[buffer(0)]],
    device const uint *order [[buffer(1)]],
    device const uchar *codes [[buffer(2)]],
    device const uchar *scales [[buffer(3)]],
    constant float *values [[buffer(4)]],
    constant float *factors [[buffer(5)]],
    device ushort *out [[buffer(6)]],
    constant Projection &p [[buffer(7)]],
    device const float *amax [[buffer(8)]],
    device const float *denominator [[buffer(9)]],
    device atomic_uint *error [[buffer(10)]],
    uint3 pos [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K = 32;
    constexpr uint rows_per_load = sizeof(T) == 2 ? 16 : 32;
    constexpr uint cols = 2 * rows_per_load;
    constexpr uint rows = sizeof(T) == 2 ? BF16_ROWS : MATRIX_ROWS;
    constexpr uint fragments = rows / 16;
    threadgroup T input[rows * K], weights[cols * K];
    uint pack = sizeof(T) == 2 ? 2 : p.pack;
    uint expert = pos.y;
    order += expert * (p.tokens * p.routes + 1);
    if (bool(order[0] >> 31) != (sizeof(T) == 4)) return;
    uint count = order[0] & 0x7fffffffu;
    if (pos.z * rows >= count) return;
    order += 1;
    float scale = pack == 2 ? outer_scale(amax[expert], denominator[0]) : 1.0f;
    uint k = p.k;
    uint col = pos.x * cols;
    uint row = tid / 4;
    uint segment = tid % 4;
    auto table = reinterpret_cast<constant packed_float2 *>(values);
    size_t bank = size_t(expert) * p.rows + col + row;
    codes += bank * (k / pack);
    scales += bank * (k / (32 / pack));
    uint m = sg / (cols / 32) * (rows / 2);
    uint n = sg % (cols / 32) * 32;
    // Each lane writes one adjacent pair from each 8 x 8 fragment.
    uint item = m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint dest = col + n + ((lane & 8) >> 1) + ((lane & 1) << 1);

    for (uint start = pos.z * rows; start < count; start += grid.z * rows) {
        uint source[rows / rows_per_load];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows / rows_per_load; ++r) {
            uint slot = order[min(start + row + rows_per_load * r, count - 1)];
            source[r] = (p.gate ? slot / p.routes : slot) * (k / 4) + segment * 2;
        }
        simdgroup_float8x8 sums[fragments][4];
        #pragma clang loop unroll(full)
        for (uint a = 0; a < fragments; ++a) {
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 4; ++b) sums[a][b] = simdgroup_float8x8(0.0f);
        }
        for (uint i = 0; i < k; i += K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto activations = reinterpret_cast<threadgroup vec<T, 4> *>(input) + tid * 2;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < rows / rows_per_load; ++r) {
                uint offset = source[r] + i / 4;
                activations[8 * rows_per_load * r] = vec<T, 4>(as_type<bfloat4>(ushort4(x[offset])));
                activations[8 * rows_per_load * r + 1] = vec<T, 4>(as_type<bfloat4>(ushort4(x[offset + 1])));
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < cols; r += rows_per_load) {
                uint j = r * k + i + segment * 8;
                auto dst = reinterpret_cast<threadgroup vec<T, 4> *>(weights + r * K) + tid * 2;
                if (pack == 2) {
                    uchar4 c = reinterpret_cast<device const packed_uchar4 *>(codes)[j / 8];
                    float scale = factors[scales[j / 16]];
                    dst[0] = vec<T, 4>(float4(float2(table[c.x]), float2(table[c.y])) * scale);
                    dst[1] = vec<T, 4>(float4(float2(table[c.z]), float2(table[c.w])) * scale);
                } else {
                    float scale = factors[scales[j / 32]];
                    #pragma clang loop unroll(full)
                    for (uint d = 0; d < 2; ++d) {
                        uchar4 c = reinterpret_cast<device const packed_uchar4 *>(codes)[j / 4 + d];
                        dst[d] = vec<T, 4>(float4(values[c.x], values[c.y], values[c.z], values[c.w]) * scale);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Even an empty SIMD group must help stage tiles and reach both barriers.
            if (start + m >= count) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < K; j += 8) {
                simdgroup_matrix<T, 8, 8> left[fragments], right[4];
                #pragma clang loop unroll(full)
                for (uint t = 0; t < fragments; ++t) {
                    simdgroup_load(left[t], input + (m + 8 * t) * K + j, K);
                }
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) {
                    simdgroup_load(right[t], weights + (n + 8 * t) * K + j, K, ulong2(0), true);
                }
                #pragma clang loop unroll(full)
                for (uint a = 0; a < fragments; ++a) {
                    #pragma clang loop unroll(full)
                    for (uint b = 0; b < 4; ++b) {
                        simdgroup_multiply_accumulate(sums[a][b], left[a], right[b], sums[a][b]);
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint a = 0; a < fragments; ++a) {
            uint index = start + item + 8 * a;
            if (index >= count) continue;
            uint base = order[index] * p.rows + dest;
            #pragma clang loop unroll(full)
            for (uint b = 0; b < 4; ++b) {
                auto v = sums[a][b].thread_elements();
                write_pair(out, base + b * 8, float2(v[0], v[1]), scale, p);
            }
        }
    }
}

template [[host_name("grouped_matrix")]] kernel decltype(grouped_matrix<float>) grouped_matrix<float>;
template [[host_name("grouped_bf16")]] kernel decltype(grouped_matrix<bfloat>) grouped_matrix<bfloat>;

kernel void combine(
    device const ushort *projected [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device ushort *out [[buffer(2)]],
    constant Projection &p [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]
) {
    #pragma clang fp reassociate(off) contract(off)
    float sum = 0.0f;
    for (uint route = 0; route < p.routes; ++route) {
        uint item = id.y * p.routes + route;
        float value = as_type<float>(uint(projected[item * p.rows + id.x]) << 16);
        sum += weights[item] * value;
    }
    out[id.y * p.rows + id.x] = bf16(sum);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_routed_swiglu);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % MATRIX_COLS || p->width > 65536 ||
        !p->inner || p->inner % 32 || p->inner > 65536 ||
        !isfinite(p->gate_cap) || !p->gate_cap || !isfinite(p->up_cap) || !p->up_cap ||
        !p->experts || p->experts > 512 || !p->routes || p->routes > 64 ||
        (p->pack != 1 && p->pack != 2) || p->tokens > 65536 / p->routes) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    if (items > UINT32_MAX / p->width || items > UINT32_MAX / (2 * p->inner)) return REDWOOD_ERROR;
    size_t bank = p->experts * p->width * p->inner;
    inputs[0] = p->tokens * p->width * sizeof(uint16_t);
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = items * sizeof(float);
    inputs[3] = 2 * bank / p->pack;
    inputs[4] = 2 * bank / (32 / p->pack);
    inputs[5] = 256 * p->pack * sizeof(float);
    inputs[6] = 256 * sizeof(float);
    inputs[7] = inputs[11] = (p->pack == 2 ? p->experts : 1) * sizeof(float);
    inputs[8] = inputs[12] = sizeof(float);
    inputs[9] = bank / p->pack;
    inputs[10] = bank / (32 / p->pack);
    outputs[0] = inputs[0];
    *scratch = items * (p->inner + p->width) * sizeof(uint16_t) +
        p->experts * (items + 1) * sizeof(uint32_t);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_routed_swiglu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->tokens) return REDWOOD_OK;
    size_t items = p->tokens * p->routes;
    uint16_t *hidden = scratch;
    uint16_t *projected = hidden + items * p->inner;
    uint32_t *order = (uint32_t *)(projected + items * p->width);
    Projection layout = {p->tokens, p->routes, p->experts, 2 * p->inner, p->width, p->pack, 1, p->gate_cap, p->up_cap};
    bool grouped = items >= 2 * p->experts;
    bool matrix = items >= MATRIX_ROWS / 2 * p->experts;
    if (grouped) {
        const RedwoodMetalBinding collect[] = {{inputs[1], 0}, {order, 0}, {&layout, sizeof(layout)}, {NULL, 0}, {inputs[5], 0}, {inputs[6], 0}};
        const RedwoodMetalGrid groups = {{32 * p->experts, 1, 1}, {32, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_swiglu, "bucket", collect, groups);
        if (status != REDWOOD_OK) return status;
    }
    for (size_t stage = 0; stage < 2; ++stage) {
        if (stage) {
            layout.gate = 0;
            layout.k = p->inner;
            layout.rows = p->width;
        }
        size_t codes = stage ? 9 : 3;
        size_t outer = stage ? 11 : 7;
        const RedwoodMetalBinding bindings[] = {
            {stage ? hidden : inputs[0], 0}, {grouped ? order : inputs[1], 0},
            {inputs[codes], 0}, {inputs[codes + 1], 0}, {inputs[5], 0}, {inputs[6], 0},
            {stage ? projected : hidden, 0}, {&layout, sizeof(layout)},
            {inputs[outer], 0}, {inputs[outer + 1], 0}, {NULL, 0}
        };
        size_t tile = p->pack == 2 ? 8 : 4;
        RedwoodMetalGrid grid = {{layout.rows / tile * 32, items, 1}, {64, 1, 1}};
        if (matrix) {
            // Extra batches expose parallel work when many routes choose the same expert.
            size_t batch = p->experts * MATRIX_ROWS;
            size_t batches = (4 * items + batch - 1) / batch;
            grid = (RedwoodMetalGrid){{layout.rows / MATRIX_COLS * 128, p->experts, batches}, {128, 1, 1}};
        } else if (grouped) {
            size_t groups = (items + 2 * p->experts - 1) / (2 * p->experts);
            grid = (RedwoodMetalGrid){{layout.rows / 4 * 32, p->experts, groups}, {128, 1, 1}};
        }
        const char *entry = matrix ? "grouped_matrix" : grouped ? "grouped" : "vector";
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_swiglu, entry, bindings, grid);
        if (status != REDWOOD_OK) return status;
        if (p->pack == 2 && items >= p->experts * MIN_ROUTES) {
            // BF16 tiles have twice as many rows and half as many columns.
            grid.group[0] = 64;
            grid.threads[2] = (grid.threads[2] + 1) / 2;
            status = REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_swiglu, "grouped_bf16", bindings, grid);
            if (status != REDWOOD_OK) return status;
        }
    }
    const RedwoodMetalBinding combine[] = {{projected, 0}, {inputs[2], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}};
    const RedwoodMetalGrid grid = {{p->width, p->tokens, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_swiglu, "combine", combine, grid);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_routed_swiglu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def RoutedLookup(\n"
           "    x: Tensor,\n"
           "    indices: Tensor,\n"
           "    codes: Tensor,\n"
           "    scales: Tensor,\n"
           "    values: Tensor,\n"
           "    factors: Tensor,\n"
           ") -> Tensor:\n"
           "    tokens, routes = Dim(indices, 0), Dim(indices, 1)\n"
           "    rows, groups = Dim(codes, 1), Dim(scales, 2)\n"
           "    selected = Gather(codes, indices=indices)\n"
           "    scale_ids = Gather(scales, indices=indices)\n"
           "    decoded = Gather(values, indices=Reshape(Cast(selected, \"int64\"), (-1, 1)))\n"
           "    scale = Gather(factors, indices=Reshape(Cast(scale_ids, \"int64\"), (-1, 1)))\n"
           "    blocks = Reshape(decoded, (tokens, routes, rows, groups, -1))\n"
           "    scaled = Mul(blocks, Reshape(scale, (tokens, routes, rows, groups, 1)))\n"
           "    weights = Reshape(scaled, (tokens, routes, rows, Dim(x, 3)))\n"
           "    return Matmul(x, Permute(weights, (0, 1, 3, 2)))\n"
           "\n"
           "\n"
           "def softcap(x: Tensor, cap: float) -> Tensor:\n"
           "    return Mul(Tanh(Div(x, cap)), cap)\n"
           "\n"
           "\n"
           "@Construct\n"
           "def SoftcappedSwiGLU(x: Tensor, *, gate_cap: float, up_cap: float) -> Tensor:\n"
           "    # Even rows hold gates, odd rows hold up projections.\n"
           "    gate = Cast(Slice(x, axis=2, start=0, step=2, rank=3), \"fp32\")\n"
           "    up = Cast(Slice(x, axis=2, start=1, step=2, rank=3), \"fp32\")\n"
           "    hidden = Mul(Mul(softcap(gate, gate_cap), Sigmoid(gate)), softcap(up, up_cap))\n"
           "    return Cast(hidden, \"bf16\")\n"
           "\n"
           "\n"
           "@Construct\n"
           "def RoutedSwiGLU(\n"
           "    x: Tensor, indices: Tensor, weights: Tensor,\n"
           "    gate: Tensor, gate_scales: Tensor, values: Tensor, factors: Tensor,\n"
           "    gate_max: Tensor | None, gate_den: Tensor | None,\n"
           "    down: Tensor, down_scales: Tensor,\n"
           "    down_max: Tensor | None, down_den: Tensor | None,\n"
           "    *, routes: int, width: int, inner: int, gate_cap: float, up_cap: float,\n"
           ") -> Tensor:\n"
           "    def project(\n"
           "        source: Tensor, codes: Tensor, scales: Tensor,\n"
           "        amax: Tensor | None, denominator: Tensor | None,\n"
           "    ) -> Tensor:\n"
           "        result = RoutedLookup(source, indices, codes, scales, values, factors)\n"
           "        result = Reshape(result, (Dim(x, 0), routes, Dim(codes, 1)))\n"
           "        if amax is not None and denominator is not None:\n"
           "            outer = Div(amax, denominator)\n"
           "            result = Mul(result, Reshape(Gather(outer, indices=indices), (Dim(x, 0), routes, 1)))\n"
           "        return Cast(result, \"bf16\")\n"
           "\n"
           "    source = Reshape(x, (Dim(x, 0), 1, 1, width))\n"
           "    fused = project(source, gate, gate_scales, gate_max, gate_den)\n"
           "    hidden = SoftcappedSwiGLU(fused, gate_cap=gate_cap, up_cap=up_cap)\n"
           "    hidden = Reshape(hidden, (Dim(x, 0), routes, 1, inner))\n"
           "    out = project(hidden, down, down_scales, down_max, down_den)\n"
           "    weights = Reshape(weights, (Dim(x, 0), routes, 1))\n"
           "    return Cast(Sum(Mul(weights, out), axes=(1,)), \"bf16\")\n"
           "\n"
           "\n"
           "operands = ('x', 'indices', 'weights', 'gate', 'gate_scales', 'values', 'factors')\n"
           "physical_inputs = (*operands, 'gate_max', 'gate_den', 'down', 'down_scales', 'down_max', 'down_den')\n"
           "\n"
           "def pattern(x: Tensor, indices: Tensor, weights: Tensor,\n"
           "            gate: Tensor, gate_scales: Tensor, values: Tensor, factors: Tensor,\n"
           "            gate_max: Tensor, gate_den: Tensor, down: Tensor, down_scales: Tensor,\n"
           "            down_max: Tensor, down_den: Tensor, *, routes: int, width: int, inner: int,\n"
           "            gate_cap: float, up_cap: float) -> tuple[Tensor, ...]:\n"
           "    return (RoutedSwiGLU(x, indices, weights, gate, gate_scales, values, factors,\n"
           "                         gate_max, gate_den, down, down_scales, down_max, down_den,\n"
           "                         routes=routes, width=width, inner=inner, gate_cap=gate_cap, up_cap=up_cap),)\n"
           "\n"
           "def unscaled(x: Tensor, indices: Tensor, weights: Tensor,\n"
           "             gate: Tensor, gate_scales: Tensor, values: Tensor, factors: Tensor,\n"
           "             down: Tensor, down_scales: Tensor, *, routes: int, width: int, inner: int,\n"
           "             gate_cap: float, up_cap: float) -> tuple[Tensor, ...]:\n"
           "    return (RoutedSwiGLU(x, indices, weights, gate, gate_scales, values, factors,\n"
           "                         None, None, down, down_scales, None, None,\n"
           "                         routes=routes, width=width, inner=inner, gate_cap=gate_cap, up_cap=up_cap),)\n"
           "\n"
           "pattern_variants = {unscaled: (*operands, 'factors', 'factors', 'down', 'down_scales', 'factors', 'factors')}\n"
           "\n"
           "def bind(c):\n"
           "    x, ids, weights, gate, gs, values, factors = (c.inputs[name] for name in operands)\n"
           "    down, ds = c.inputs['down'], c.inputs['down_scales']\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*c.inputs.values(), *c.outputs)):\n"
           "        raise ValueError('expected contiguous expert tensors')\n"
           "    if (x.dtype, ids.dtype, weights.dtype, values.dtype, factors.dtype) != ('bf16', 'int64', 'fp32', 'fp32', 'fp32'):\n"
           "        raise ValueError('expected BF16 activations, int64 indices and FP32 tables and weights')\n"
           "    if any(v.dtype != 'uint8' for v in (gate, gs, down, ds)):\n"
           "        raise ValueError('expected byte codes and scale indices')\n"
           "    if len(x.shape) != 2 or len(ids.shape) != 3 or ids.shape[0] != x.shape[0] or ids.shape != weights.shape:\n"
           "        raise ValueError('expected one weight and index per route')\n"
           "    width, inner, routes = c.attrs['width'], c.attrs['inner'], c.attrs['routes']\n"
           "    if x.shape[1].value != width or ids.shape[1].value != routes or ids.shape[2].value != 1:\n"
           "        raise ValueError('inconsistent route or activation shape')\n"
           "    if not 0 < routes <= 64 or not 0 < width <= 65536 or width % 64 or not 0 < inner <= 65536 or inner % 32:\n"
           "        raise ValueError('unsupported projection dimensions')\n"
           "    def shape(v):\n"
           "        return tuple(d.value for d in v.shape)\n"
           "    pack = 2 if 'gate_max' in c.inputs else 1\n"
           "    if shape(values) != (256, pack) or shape(factors) != (256, 1):\n"
           "        raise ValueError('expected one or two decoded values per byte and one factor per scale')\n"
           "    experts = gate.shape[0].value if gate.shape else None\n"
           "    if not experts or experts > 512:\n"
           "        raise ValueError('expected a fixed expert bank')\n"
           "    for codes, scales, n, k in ((gate, gs, 2 * inner, width), (down, ds, width, inner)):\n"
           "        if shape(codes) != (experts, n, k // pack) or shape(scales) != (experts, n, k // (32 // pack)):\n"
           "            raise ValueError('incompatible expert weights or scales')\n"
           "    if pack == 2:\n"
           "        for name in ('gate', 'down'):\n"
           "            amax, den = c.inputs[name + '_max'], c.inputs[name + '_den']\n"
           "            if amax.dtype != 'fp32' or den.dtype != 'fp32' or shape(amax) != (experts,) or shape(den) != (1,):\n"
           "                raise ValueError('expected FP32 expert maxima and a shared denominator')\n"
           "    if c.outputs[0].dtype != 'bf16' or c.outputs[0].shape != x.shape:\n"
           "        raise ValueError('expected a BF16 output matching the input shape')\n"
           "    return dict(tokens=x.shape[0], routes=routes, experts=experts, width=width, inner=inner, pack=pack,\n"
           "                gate_cap=c.attrs['gate_cap'], up_cap=c.attrs['up_cap'])\n";
}
#pragma clang diagnostic pop

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_routed_swiglu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"inner", "size_t", offsetof(Parameters, inner), NULL},
        {"pack", "size_t", offsetof(Parameters, pack), NULL},
        {"gate_cap", "float", offsetof(Parameters, gate_cap), NULL},
        {"up_cap", "float", offsetof(Parameters, up_cap), NULL},
    };
    static const size_t inputs[] = {2, 8, 4, 1, 1, 4, 4, 4, 4, 1, 1, 4, 4}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 13, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_routed_swiglu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
