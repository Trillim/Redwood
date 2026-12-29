#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

enum { MATRIX_ROWS = 32, MATRIX_COLS = 64 };
enum { VECTOR_ROWS = 8, TILE = 4, MAX_ITEMS = 16384 };

typedef struct {
    size_t tokens, routes, experts, rows, k, pack, shared;
} Parameters;

#if defined(__METAL_VERSION__)

// Reuse the activation vector across adjacent output rows without changing
// the columns each lane accumulates or the order of the reduction.
template <uint Rows, typename Index>
inline void project_rows(
    device const packed_ushort4 *x, device const uchar *codes, device const uchar *scales,
    constant float *values, constant float *factors, device float *out,
    Index k, uint pack, uint lane
) {
    float sums[Rows] = {};
    if (pack == 2) {
        auto pairs = reinterpret_cast<constant packed_float2 *>(values);
        auto ids = reinterpret_cast<device const packed_uchar2 *>(codes);
        for (Index i = lane; i < k / 4; i += 32) {
            float4 a = as_type<float4>(uint4(x[i]) << 16);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Rows; ++r) {
                uchar2 c = ids[r * (k / 4) + i];
                float4 w = float4(float2(pairs[c.x]), float2(pairs[c.y]));
                sums[r] += dot(a, w * factors[scales[r * (k / 16) + i / 4]]);
            }
        }
    } else {
        auto ids = reinterpret_cast<device const packed_uchar4 *>(codes);
        for (Index i = lane; i < k / 4; i += 32) {
            float4 a = as_type<float4>(uint4(x[i]) << 16);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < Rows; ++r) {
                uchar4 c = ids[r * (k / 4) + i];
                float4 w = float4(values[c.x], values[c.y], values[c.z], values[c.w]);
                sums[r] += dot(a, w * factors[scales[r * (k / 32) + i / 8]]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < Rows; ++r) {
        float sum = simd_sum(sums[r]);
        if (!lane) out[r] = sum;
    }
}

kernel void project(
    device const packed_ushort4 *x [[buffer(0)]],
    device const long *indices [[buffer(1)]],
    device const uchar *codes [[buffer(2)]],
    device const uchar *scales [[buffer(3)]],
    constant float *values [[buffer(4)]],
    constant float *factors [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Parameters &p [[buffer(7)]],
    device atomic_uint *error [[buffer(8)]],
    uint2 id [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint rows = grid.x / 32 == p.rows ? 1 : (p.pack == 2 ? VECTOR_ROWS : TILE);
    size_t row = id.x / 32 * rows, item = id.y;
    size_t expert = size_t(indices[item]);
    if (expert >= p.experts) {
        if (id.x == 0) atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    size_t index = expert * p.rows + row;
    x += (p.shared ? item / p.routes : item) * (p.k / 4);
    codes += index * (p.k / p.pack);
    scales += index * (p.k / (32 / p.pack));
    out += item * p.rows + row;
    if (rows == TILE) {
        project_rows<TILE>(x, codes, scales, values, factors, out, uint(p.k), 1, lane);
    } else if (rows == VECTOR_ROWS) {
        project_rows<VECTOR_ROWS>(x, codes, scales, values, factors, out, uint(p.k), 2, lane);
    } else {
        project_rows<1>(x, codes, scales, values, factors, out, p.k, p.pack, lane);
    }
}

// Each expert owns one list of route slots. Repeated indices are valid.
kernel void bucket(
    device const long *indices [[buffer(0)]],
    device uint *order [[buffer(1)]],
    constant Parameters &p [[buffer(2)]],
    device atomic_uint *error [[buffer(3)]],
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
    if (lane == 0) order[0] = count;
}

// Each threadgroup shares a decoded weight tile across 32 routes from one expert.
// The four SIMD groups accumulate separate 16 x 32 regions in FP32.
kernel void grouped_matrix(
    device const packed_ushort4 *x [[buffer(0)]],
    device const uint *order [[buffer(1)]],
    device const uchar *codes [[buffer(2)]],
    device const uchar *scales [[buffer(3)]],
    constant float *values [[buffer(4)]],
    constant float *factors [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Parameters &p [[buffer(7)]],
    uint3 pos [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint K = 32;
    threadgroup float input[MATRIX_ROWS * K], weights[MATRIX_COLS * K];
    uint expert = pos.y;
    order += expert * (p.tokens * p.routes + 1);
    uint count = order[0];
    order += 1;
    uint k = p.k;
    uint col = pos.x * MATRIX_COLS;
    uint row = tid / 4;
    uint segment = tid % 4;
    auto table = reinterpret_cast<constant packed_float2 *>(values);
    size_t bank = size_t(expert) * p.rows + col + row;
    codes += bank * (k / p.pack);
    scales += bank * (k / (32 / p.pack));
    uint m = sg / 2 * 16;
    uint n = sg % 2 * 32;
    // Each lane writes one adjacent pair from each 8 x 8 fragment.
    uint item = m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint dest = col + n + ((lane & 8) >> 1) + ((lane & 1) << 1);

    for (uint start = pos.z * MATRIX_ROWS; start < count; start += grid.z * MATRIX_ROWS) {
        uint slot = order[min(start + row, count - 1)];
        uint source = (p.shared ? slot / uint(p.routes) : slot) * (k / 4) + segment * 2;
        simdgroup_float8x8 sums[2][4];
        for (uint a = 0; a < 2; ++a) {
            for (uint b = 0; b < 4; ++b) sums[a][b] = simdgroup_float8x8(0.0f);
        }
        for (uint i = 0; i < k; i += K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto activations = reinterpret_cast<threadgroup float4 *>(input) + tid * 2;
            activations[0] = as_type<float4>(uint4(x[source + i / 4]) << 16);
            activations[1] = as_type<float4>(uint4(x[source + i / 4 + 1]) << 16);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < MATRIX_COLS; r += 32) {
                uint j = r * k + i + segment * 8;
                auto dst = reinterpret_cast<threadgroup float4 *>(weights + r * K) + tid * 2;
                if (p.pack == 2) {
                    uchar4 c = reinterpret_cast<device const packed_uchar4 *>(codes)[j / 8];
                    float scale = factors[scales[j / 16]];
                    dst[0] = float4(float2(table[c.x]), float2(table[c.y])) * scale;
                    dst[1] = float4(float2(table[c.z]), float2(table[c.w])) * scale;
                } else {
                    float scale = factors[scales[j / 32]];
                    for (uint d = 0; d < 2; ++d) {
                        uchar4 c = reinterpret_cast<device const packed_uchar4 *>(codes)[j / 4 + d];
                        dst[d] = float4(values[c.x], values[c.y], values[c.z], values[c.w]) * scale;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < K; j += 8) {
                simdgroup_float8x8 left[2], right[4];
                for (uint t = 0; t < 2; ++t) {
                    simdgroup_load(left[t], input + (m + 8 * t) * K + j, K);
                }
                for (uint t = 0; t < 4; ++t) {
                    simdgroup_load(right[t], weights + (n + 8 * t) * K + j, K, ulong2(0), true);
                }
                for (uint a = 0; a < 2; ++a) {
                    for (uint b = 0; b < 4; ++b) {
                        simdgroup_multiply_accumulate(sums[a][b], left[a], right[b], sums[a][b]);
                    }
                }
            }
        }
        for (uint a = 0; a < 2; ++a) {
            uint index = start + item + 8 * a;
            if (index >= count) continue;
            auto target = out + order[index] * p.rows + dest;
            for (uint b = 0; b < 4; ++b) {
                auto v = sums[a][b].thread_elements();
                target[b * 8] = v[0];
                target[b * 8 + 1] = v[1];
            }
        }
    }
}

// Each SIMD group decodes four output rows once for up to four routes.
// Keep the same K partition and reduction order as the single-route path.
kernel void grouped(
    device const packed_ushort4 *x [[buffer(0)]],
    device const uint *order [[buffer(1)]],
    device const uchar *codes [[buffer(2)]],
    device const uchar *scales [[buffer(3)]],
    device const float *values [[buffer(4)]],
    device const float *factors [[buffer(5)]],
    device float *out [[buffer(6)]],
    constant Parameters &p [[buffer(7)]],
    uint3 id [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint expert = id.y;
    order += expert * (p.tokens * p.routes + 1);
    uint count = order[0];
    order += 1;
    uint col = (id.x / 32) * TILE;
    uint k = p.k;
    size_t first = size_t(expert) * p.rows + col;
    codes += first * (k / p.pack);
    scales += first * (k / (32 / p.pack));
    for (uint start = id.z * TILE; start < count; start += grid.z * TILE) {
        uint slots[TILE], offsets[TILE];
        float sums[TILE][TILE] = {};
        #pragma clang loop unroll(full)
        for (uint t = 0; t < TILE; ++t) {
            slots[t] = order[min(start + t, count - 1)];
            offsets[t] = (p.shared ? slots[t] / uint(p.routes) : slots[t]) * (k / 4);
        }
        if (p.pack == 2) {
            auto pairs = reinterpret_cast<device const packed_float2 *>(values);
            auto ids = reinterpret_cast<device const packed_uchar2 *>(codes);
            for (uint i = lane; i < k / 4; i += 32) {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < TILE; ++r) {
                    uchar2 c = ids[r * (k / 4) + i];
                    float4 w = float4(float2(pairs[c.x]), float2(pairs[c.y]));
                    float4 weight = w * factors[scales[r * (k / 16) + i / 4]];
                    #pragma clang loop unroll(full)
                    for (uint t = 0; t < TILE; ++t) {
                        float4 a = as_type<float4>(uint4(x[offsets[t] + i]) << 16);
                        sums[r][t] += dot(a, weight);
                    }
                }
            }
        } else {
            auto ids = reinterpret_cast<device const packed_uchar4 *>(codes);
            for (uint i = lane; i < k / 4; i += 32) {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < TILE; ++r) {
                    uchar4 c = ids[r * (k / 4) + i];
                    float4 w = float4(values[c.x], values[c.y], values[c.z], values[c.w]);
                    float4 weight = w * factors[scales[r * (k / 32) + i / 8]];
                    #pragma clang loop unroll(full)
                    for (uint t = 0; t < TILE; ++t) {
                        float4 a = as_type<float4>(uint4(x[offsets[t] + i]) << 16);
                        sums[r][t] += dot(a, weight);
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < TILE; ++r) {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TILE; ++t) {
                float sum = simd_sum(sums[r][t]);
                if (!lane && start + t < count) out[slots[t] * p.rows + col + r] = sum;
            }
        }
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_routed_lookup);

static bool use_groups(const Parameters *p, size_t items) {
    return p->experts <= 512 && items >= 2 * p->experts && p->rows % TILE == 0 && p->k <= 65536;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((p->pack != 1 && p->pack != 2) || !p->k || p->k % (32 / p->pack) || !p->experts || !p->rows ||
        p->experts > SIZE_MAX / p->rows / p->k || p->shared > 1 ||
        (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    if (p->rows > UINT32_MAX / 32 || items > UINT32_MAX) return REDWOOD_ERROR;
    size_t bank = p->experts * p->rows;
    if (items > SIZE_MAX / sizeof(int64_t) || items > SIZE_MAX / p->k / sizeof(uint16_t) ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = (p->shared && items ? p->tokens : items) * p->k * sizeof(uint16_t);
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / p->pack);
    inputs[3] = bank * (p->k / (32 / p->pack));
    inputs[4] = 256 * p->pack * sizeof(float);
    inputs[5] = 256 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = 0;
    // Smaller runtime batches can still take the grouped path.
    if (use_groups(p, items)) {
        size_t slots = items < MAX_ITEMS ? items : MAX_ITEMS;
        *scratch = p->experts * (slots + 1) * sizeof(uint32_t);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_routed_lookup(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;

    size_t items = p->tokens * p->routes;
    if (items <= MAX_ITEMS && use_groups(p, items)) {
        const RedwoodMetalBinding collect[] = {{inputs[1], 0}, {scratch, 0}, {p, sizeof(*p)}, {NULL, 0}};
        const RedwoodMetalGrid groups = {{32 * p->experts, 1, 1}, {32, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_lookup, "bucket", collect, groups);
        if (status != REDWOOD_OK) return status;
        const RedwoodMetalBinding project[] = {
            {inputs[0], 0}, {scratch, 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
            {inputs[5], 0}, {outputs[0], 0}, {p, sizeof(*p)}
        };
        if (p->rows % MATRIX_COLS == 0 && p->k % 32 == 0 && items >= p->experts * MATRIX_ROWS / 2) {
            size_t batch = p->experts * MATRIX_ROWS;
            // Extra batches expose parallel work when many routes choose the same expert.
            size_t batches = (4 * items + batch - 1) / batch;
            const RedwoodMetalGrid grid = {{p->rows / MATRIX_COLS * 128, p->experts, batches}, {128, 1, 1}};
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_lookup, "grouped_matrix", project, grid);
        }
        size_t tiles = (items + p->experts * TILE - 1) / (p->experts * TILE);
        const RedwoodMetalGrid grid = {{p->rows / TILE * 32, p->experts, tiles}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_lookup, "grouped", project, grid);
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {inputs[5], 0}, {outputs[0], 0}, {p, sizeof(*p)}, {NULL, 0}
    };
    size_t tile = p->pack == 2 ? VECTOR_ROWS : TILE;
    size_t rows = p->rows % tile == 0 && p->k <= 65536 ? p->rows / tile : p->rows;
    const RedwoodMetalGrid grid = {{rows * 32, items, 1}, {64, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_lookup, "project", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_routed_lookup_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values', 'factors')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor, factors: Tensor) -> tuple[Tensor, ...]:\n"
           "    tokens, routes = Dim(indices, 0), Dim(indices, 1)\n"
           "    rows, groups = Dim(codes, 1), Dim(scales, 2)\n"
           "    selected = Gather(codes, indices=indices)\n"
           "    scale_ids = Gather(scales, indices=indices)\n"
           "    decoded = Gather(values, indices=Reshape(Cast(selected, \"int64\"), (-1, 1)))\n"
           "    scale = Gather(factors, indices=Reshape(Cast(scale_ids, \"int64\"), (-1, 1)))\n"
           "    blocks = Reshape(decoded, (tokens, routes, rows, groups, -1))\n"
           "    scaled = Mul(blocks, Reshape(scale, (tokens, routes, rows, groups, 1)))\n"
           "    weights = Reshape(scaled, (tokens, routes, rows, Dim(x, 3)))\n"
           "    return (Matmul(x, Permute(weights, (0, 1, 3, 2))),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values, factors = inputs\n"
           "    out = c.outputs[0]\n"
           "    if tuple(v.dtype for v in inputs) != ('bf16', 'int64', 'uint8', 'uint8', 'fp32', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 activations, int64 routes, byte codes and FP32 tables and result')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3, 3, 2, 2):\n"
           "        raise ValueError('expected routed vectors, expert banks and lookup tables')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*inputs, out)):\n"
           "        raise ValueError('routed lookup requires contiguous tensors')\n"
           "    tokens, routes, one = indices.shape\n"
           "    if one.value != 1 or x.shape[0] != tokens or x.shape[2].value != 1:\n"
           "        raise ValueError('expected one index and one activation vector per route')\n"
           "    if x.shape[1].value != 1 and x.shape[1] != routes:\n"
           "        raise ValueError('expected shared or per-route activations')\n"
           "    experts, rows, width = codes.shape\n"
           "    k = x.shape[3].value\n"
           "    pack = values.shape[1].value\n"
           "    if values.shape[0].value != 256 or tuple(d.value for d in factors.shape) != (256, 1) or pack not in (1, 2):\n"
           "        raise ValueError('expected a scale and one or two values per byte')\n"
           "    group = 32 // pack\n"
           "    if not k or k % group or width.value != k // pack:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // group:\n"
           "        raise ValueError('expected one scale per 8 pairs or 32 single values')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, pack=pack, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_routed_lookup_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"pack", "size_t", offsetof(Parameters, pack), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
    };
    static const size_t inputs[] = {2, 8, 1, 1, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_routed_lookup_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
