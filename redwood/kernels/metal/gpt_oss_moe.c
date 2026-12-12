enum { MAX_EXPERTS = 256, MAX_ROUTES = 16, TILE = 32, PANEL_ROWS = 4096, ROUTER_THREADS = 256 };

typedef struct {
    unsigned int rows, width, hidden, experts, routes;
    float limit;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Route {
    uint expert;
    float score;
};

static inline float bf16(ushort value) {
    return as_type<float>(uint(value) << 16);
}

static inline float rounded(float value) {
    uint bits = as_type<uint>(value);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1)) & 0xffff0000u);
}

// Refine the reciprocal near half-way INT8 rounding boundaries.
static inline float refined_divide(float a, float b) {
    float q = precise::divide(a, b);
    return fma(fma(-b, q, a), precise::divide(1.0f, b), q);
}

// Retain the scalar grouped projection's signed INT8 rounding and FP16 step.
static inline float2 quantize(float value) {
    float step = refined_divide(simd_max(abs(value)), 127.0f);
    float scale = float(half(step));
    if (scale == 0.0f || step > 65504.0f) return float2(value, 1.0f);
    return float2(rint(value * refined_divide(1.0f, step)), scale);
}

// Reduce each expert projection across a threadgroup, dividing the input
// quantization between the same groups.
kernel void logits(
    device const ushort *x [[buffer(0)]],
    device const ushort *router [[buffer(1)]],
    device const ushort *bias [[buffer(2)]],
    device float *values [[buffer(3)]],
    device float *quantized [[buffer(4)]],
    device atomic_uint *tile_count [[buffer(5)]],
    constant Layout &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint token = group.y, expert = group.x;
    x += token * p.width;
    if (tid == 0 && token == 0 && expert == 0) atomic_store_explicit(tile_count, 0u, memory_order_relaxed);
    for (uint i = expert * ROUTER_THREADS + tid; i < p.width; i += p.experts * ROUTER_THREADS) {
        uint at = token * p.width + i;
        float2 q = quantize(bf16(x[i]));
        quantized[at] = q.x;
        if (lane == 0) quantized[p.rows * p.width + at / 32] = q.y;
    }

    threadgroup float partial[ROUTER_THREADS / 32];
    device const ushort *w = router + expert * p.width;
    float sum = 0;
    for (uint i = tid * 4; i < p.width; i += ROUTER_THREADS * 4) {
        auto a = *reinterpret_cast<device const packed_ushort4 *>(x + i);
        auto b = *reinterpret_cast<device const packed_ushort4 *>(w + i);
        sum += dot(as_type<float4>(uint4(a) << 16), as_type<float4>(uint4(b) << 16));
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0) return;
    sum = simd_sum(lane < ROUTER_THREADS / 32 ? partial[lane] : 0);
    if (lane == 0) values[token * p.experts + expert] = rounded(rounded(sum) + bf16(bias[expert]));
}

kernel void choose(
    device Route *selected [[buffer(0)]],
    device const float *values [[buffer(1)]],
    constant Layout &p [[buffer(2)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    auto logits = values + token * p.experts;
    selected += token * p.routes;
    float maximum = 0, mass = 0;
    float score = 0;
    uint id = 0, taken = 0;
    for (uint r = 0; r < p.routes; ++r) {
        uint index = p.experts;
        float best = -INFINITY;
        for (uint e = lane; e < p.experts; e += 32) {
            if (!(taken & (1u << (e / 32))) && (index == p.experts || logits[e] > best)) {
                best = logits[e];
                index = e;
            }
        }
        float top = simd_max(best);
        uint expert = simd_min(best == top ? index : p.experts);
        if (expert == p.experts) expert = simd_min(index);
        if (lane == expert % 32) taken |= 1u << (expert / 32);
        if (r == 0) maximum = top;
        float weight = rounded(exp(rounded(top - maximum)));
        mass += weight;
        if (lane == r) {
            id = expert;
            score = weight;
        }
    }
    if (lane < p.routes) selected[lane] = {id, rounded(precise::divide(score, rounded(mass)))};
}

// Each token selects an expert at most once. Compact the expert's slots into
// its own row of the index table and publish only nonempty tiles.
kernel void bucket(
    device const Route *routes [[buffer(0)]],
    device uint *order [[buffer(1)]],
    device uint2 *tiles [[buffer(2)]],
    device atomic_uint *tile_count [[buffer(3)]],
    constant Layout &p [[buffer(4)]],
    uint expert [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint count = 0;
    uint rounded_slots = (p.rows * p.routes + 31) & ~31u;
    for (uint i = lane; i < rounded_slots; i += 32) {
        uint match = i < p.rows * p.routes && routes[i].expert == expert;
        uint index = count + simd_prefix_exclusive_sum(match);
        if (match) order[expert * p.rows + index] = i;
        count += simd_sum(match);
    }
    uint size = (count + TILE - 1) / TILE;
    uint offset = lane == 0 ? atomic_fetch_add_explicit(tile_count, size, memory_order_relaxed) : 0;
    offset = simd_broadcast_first(offset);
    for (uint i = lane; i < size; i += 32) {
        tiles[offset + i] = uint2(expert * p.rows + i * TILE, min(count - i * TILE, uint(TILE)));
    }
}

static inline float scale(uchar exponent, ushort2 codes, device atomic_uint *error) {
    if (exponent >= 253) {
        uint bits = as_type<uint>(codes);
        uint overflow = exponent == 253 ? (bits & (bits << 1)) : bits;
        if (exponent == 255 || (overflow & 0x44444444u)) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
        }
    }
    return as_type<float>(exponent ? uint(exponent) << 23 : 0x00400000u);
}

struct Decoded {
    float4 lo;
    float4 hi;
};

static inline Decoded unpack(ushort2 pair) {
    // Align the E2M1 magnitude with the low exponent bits and the high
    // mantissa bit in FP16. Moving the signs separately yields the exact
    // E2M1 values scaled by 2^-14, including subnormals for magnitude 0.5.
    uint bits = as_type<uint>(pair);
    uint2 words = uint2(bits << 4, bits);
    uint2 first = ((words & 0x00700070u) << 5) | ((words & 0x00800080u) << 8);
    uint2 last = ((words & 0x70007000u) >> 3) | (words & 0x80008000u);
    float4 ab = float4(as_type<half4>(first).xzyw);
    float4 cd = float4(as_type<half4>(last).xzyw);
    return {float4(ab.xy, cd.xy) * 0x1p14f, float4(ab.zw, cd.zw) * 0x1p14f};
}

// Keep the reduction residual when rounding exp to FP32 before quantization.
static inline float exp_negative(float value) {
    if (value < -87.0f) return 0;
    float exponent = rint(value * 1.4426950408889634f);
    float r = fma(exponent, -0.693147182464599609375f, value);
    float lo = exponent * 1.904654299957768e-9f;
    float q = fma(1.0f / 40320, r, 1.0f / 5040);
    q = fma(q, r, 1.0f / 720);
    q = fma(q, r, 1.0f / 120);
    q = fma(q, r, 1.0f / 24);
    q = fma(q, r, 1.0f / 6);
    q = fma(q, r, 0.5f);
    float base = fma(r, 1.0f, 1.0f);
    float residual = fma(q, r * r, fma(-1.0f, base, 1.0f) + r);
    return (base + fma(lo, base + residual, residual)) * as_type<float>(uint(int(exponent) + 127) << 23);
}

static inline float activate(float gate, float up, float limit) {
    gate = min(gate, limit);
    up = clamp(up, -limit, limit);
    float e = exp_negative(-abs(fma(gate, 1.702f, 0.0f)));
    float probability = refined_divide(gate >= 0 ? 1.0f : e, 1.0f + e);
    return fma(gate, probability, 0.0f) * (up + 1.0f);
}

template<bool gate>
static inline void project(
    device const float *x, device const ushort *w, device const ushort *bias,
    device const Route *routes, device float *y, constant Layout &p, device atomic_uint *error,
    uint2 group, uint simd, uint lane
) {
    uint n = gate ? 2 * p.hidden : p.width;
    uint k = gate ? p.width : p.hidden;
    uint slot = group.y, expert = routes[slot].expert;
    uint column = (group.x * 4 + simd) * 2;
    device const float *steps = x + p.rows * k + slot / p.routes * (k / 32);
    x += (gate ? slot / p.routes : slot) * k;
    device const uchar *scales = reinterpret_cast<device const uchar *>(w + size_t(p.experts) * n * (k / 4));
    size_t block = (size_t(expert) * n + column) * (k / 32);
    w += block * 8;
    scales += block;
    float2 sum = 0;
    for (uint i = lane * 8; i < k; i += 256) {
        float4 lo = *reinterpret_cast<device const float4 *>(x + i);
        float4 hi = *reinterpret_cast<device const float4 *>(x + i + 4);
        float step = gate ? steps[i / 32] : 1;
        for (uint c = 0; c < 2; ++c) {
            uint b = c * (k / 32) + i / 32;
            ushort2 pair = *reinterpret_cast<device const packed_ushort2 *>(w + c * (k / 4) + i / 4);
            auto weights = unpack(pair);
            float value = dot(lo, weights.lo) + dot(hi, weights.hi);
            sum[c] += value * (scale(scales[b], pair, error) * step);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        bias += expert * n + column;
        sum += float2(bf16(bias[0]), bf16(bias[1]));
        if (gate) {
            y[slot * p.hidden + column / 2] = activate(sum.x, sum.y, p.limit);
        } else {
            *reinterpret_cast<device float2 *>(y + slot * n + column) = sum * routes[slot].score;
        }
    }
}

#define VECTOR_PROJECTION(name, gate) \
kernel void name( \
    device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]], \
    device const ushort *bias [[buffer(2)]], device const Route *routes [[buffer(3)]], \
    device float *y [[buffer(4)]], constant Layout &p [[buffer(5)]], device atomic_uint *error [[buffer(6)]], \
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    project<gate>(x, w, bias, routes, y, p, error, group, simd, lane); \
}

VECTOR_PROJECTION(gate_vector, true)
VECTOR_PROJECTION(down_vector, false)

// A threadgroup shares one 32x32 activation tile and a transposed expert tile.
// Each simdgroup accumulates a 16x16 quadrant. Pairs of MXFP4 groups are
// summed before adding them to the full projection, as in the scalar path.
template<bool gate>
static inline void project_tiled(
    device const float *x, device const ushort *w, device const ushort *bias,
    device const Route *routes, device float *y, constant Layout &p, device atomic_uint *error,
    device const uint *order, device const uint2 *tiles, device const uint *counter,
    threadgroup float *a, threadgroup float *b, uint2 group, uint tid, uint simd, uint lane
) {
    if (group.x >= *counter) return;
    uint2 tile = tiles[group.x];
    uint expert = tile.x / p.rows;
    order += tile.x;
    uint n = gate ? p.hidden * 2 : p.width;
    uint k = gate ? p.width : p.hidden;
    uint col = group.y * TILE;
    device const uchar *scales = reinterpret_cast<device const uchar *>(w + size_t(p.experts) * n * (k / 4));
    size_t block = (size_t(expert) * n + col + tid / 4) * (k / 32);
    device const float *steps = x + p.rows * k;
    uint slot = order[min(tid / 4, tile.y - 1)];
    x += (gate ? slot / p.routes : slot) * k + (tid % 4) * 8;
    constexpr uint stride = TILE + 4;
    uint local = tid / 4 * stride + tid % 4 * 8;
    uint row = simd / 2 * 16;
    uint column = simd % 2 * 16;
    uint row_id = row + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint column_id = column + col + ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint source[2];
    for (uint i = 0; i < 2; ++i) source[i] = order[min(row_id + i * 8, tile.y - 1)] / p.routes;
    float2 sum[2][2], partial[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) sum[i][j] = 0;
    }
    for (uint base = 0; base < k; base += TILE) {
        simdgroup_float8x8 pair[2][2];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 2; ++j) pair[i][j] = simdgroup_float8x8(0);
        }
        size_t offset = block + base / 32;
        ushort2 packed = *reinterpret_cast<device const packed_ushort2 *>(w + offset * 8 + tid % 4 * 2);
        float factor = scale(scales[offset], packed, error);
        float4 lo = *reinterpret_cast<device const float4 *>(x + base);
        float4 hi = *reinterpret_cast<device const float4 *>(x + base + 4);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *reinterpret_cast<threadgroup float4 *>(a + local) = lo;
        *reinterpret_cast<threadgroup float4 *>(a + local + 4) = hi;
        auto weights = unpack(packed);
        *reinterpret_cast<threadgroup float4 *>(b + local) = weights.lo * factor;
        *reinterpret_cast<threadgroup float4 *>(b + local + 4) = weights.hi * factor;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 0; d < TILE; d += 8) {
            simdgroup_float8x8 left[2], right[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(left[i], a + (row + 8 * i) * stride + d, stride);
                simdgroup_load(right[i], b + (column + 8 * i) * stride + d, stride, ulong2(0), true);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(pair[i][j], left[i], right[j], pair[i][j]);
                }
            }
        }
        for (uint i = 0; i < 2; ++i) {
            float step = gate ? steps[source[i] * (k / 32) + base / 32] : 1;
            for (uint j = 0; j < 2; ++j) {
                auto lanes = pair[i][j].thread_elements();
                float2 values = float2(lanes[0], lanes[1]);
                if (base & TILE) {
                    sum[i][j] += fma(values, step, partial[i][j]);
                } else {
                    partial[i][j] = values * step;
                }
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        if (row_id + i * 8 >= tile.y) continue;
        uint target = order[row_id + i * 8];
        for (uint j = 0; j < 2; ++j) {
            uint c = column_id + j * 8;
            float2 values = sum[i][j];
            if (k & TILE) values += partial[i][j];
            float v0 = values[0] + bf16(bias[expert * n + c]);
            float v1 = values[1] + bf16(bias[expert * n + c + 1]);
            if (gate) {
                y[target * p.hidden + c / 2] = activate(v0, v1, p.limit);
            } else {
                *reinterpret_cast<device float2 *>(y + target * n + c) = float2(v0, v1) * routes[target].score;
            }
        }
    }
}

#define TILED_PROJECTION(name, gate) \
kernel void name( \
    device const float *x [[buffer(0)]], device const ushort *w [[buffer(1)]], \
    device const ushort *bias [[buffer(2)]], device const Route *routes [[buffer(3)]], \
    device float *y [[buffer(4)]], constant Layout &p [[buffer(5)]], device atomic_uint *error [[buffer(6)]], \
    device const uint *order [[buffer(7)]], device const uint2 *tiles [[buffer(8)]], \
    device const uint *counter [[buffer(9)]], uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float a[TILE * (TILE + 4)], b[TILE * (TILE + 4)]; \
    project_tiled<gate>(x, w, bias, routes, y, p, error, order, tiles, counter, a, b, group, tid, simd, lane); \
}

TILED_PROJECTION(gate_tiled, true)
TILED_PROJECTION(down_tiled, false)

kernel void quantize_hidden(device float *hidden [[buffer(0)]], uint index [[thread_position_in_grid]]) {
    float2 q = quantize(hidden[index]);
    hidden[index] = q.x * q.y;
}

kernel void combine(
    device const float *projected [[buffer(0)]], device float *output [[buffer(1)]],
    constant Layout &p [[buffer(2)]], uint2 position [[thread_position_in_grid]]
) {
    uint start = position.y * p.routes * p.width + position.x;
    float sum = 0;
    for (uint r = 0; r < p.routes; ++r) sum += projected[start + r * p.width];
    output[position.y * p.width + position.x] = sum;
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gpt_oss_moe);

typedef struct {
    size_t rows, width, hidden, experts, routes;
    float limit;
} Parameters;

static size_t panel_rows(const Parameters *p) {
    size_t extent = p->width > p->hidden ? p->width : p->hidden;
    size_t rows = p->rows < PANEL_ROWS ? p->rows : PANEL_ROWS;
    size_t limit = UINT32_MAX / extent / p->routes;
    return rows < limit ? rows : limit;
}

static size_t activation_size(const Parameters *p, size_t rows) {
    size_t elements = rows * p->width;
    return elements + ((elements / 32 + 3) & ~(size_t)3);
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->routes || p->routes > MAX_ROUTES || p->experts < p->routes || p->experts > MAX_EXPERTS ||
        !p->width || !p->hidden || p->width % 32 || p->hidden % 32 ||
        p->width > 65536 || p->hidden > 65536 || p->rows > SIZE_MAX / p->width / sizeof(float) ||
        !isfinite(p->limit) || p->limit <= 0) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(uint16_t);
    inputs[1] = p->experts * p->width * sizeof(uint16_t);
    inputs[2] = p->experts * sizeof(uint16_t);
    inputs[3] = p->experts * p->hidden * 2 * (p->width / 32) * 17;
    inputs[4] = p->experts * p->width * (p->hidden / 32) * 17;
    inputs[5] = p->experts * p->hidden * 2 * sizeof(uint16_t);
    inputs[6] = p->experts * p->width * sizeof(uint16_t);
    outputs[0] = p->rows * p->width * sizeof(float);
    size_t rows = panel_rows(p);
    size_t slots = rows * p->routes;
    *scratch = (activation_size(p, rows) + slots * (p->hidden + p->width)) * sizeof(float)
             + slots * 8 + rows * p->experts * sizeof(uint32_t)
             + (slots / TILE + p->experts) * 8 + sizeof(uint32_t);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gpt_oss_moe(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    size_t rows = panel_rows(p);
    size_t slots = rows * p->routes;
    if (!rows) return REDWOOD_OK;
    float *x = scratch;
    float *hidden = x + activation_size(p, rows);
    float *projected = hidden + slots * p->hidden;
    uint32_t *routes = (uint32_t *)(projected + slots * p->width);
    uint32_t *tiles = routes + 2 * slots;
    uint32_t *order = tiles + 2 * (slots / TILE + p->experts);
    uint32_t *counter = order + rows * p->experts;
    Layout layout = {0, p->width, p->hidden, p->experts, p->routes, p->limit};
    for (size_t start = 0; start < p->rows; start += rows) {
        layout.rows = p->rows - start < rows ? p->rows - start : rows;
        size_t count = layout.rows * p->routes;
        // Reuse the expert index table for logits until we bucket the routes.
        const RedwoodMetalBinding routing[] = {
            {(const uint16_t *)inputs[0] + start * p->width, 0}, {inputs[1], 0}, {inputs[2], 0},
            {order, 0}, {x, 0}, {counter, 0}, {&layout, sizeof(layout)}
        };
        RedwoodMetalGrid grid = {{p->experts * ROUTER_THREADS, layout.rows, 1}, {ROUTER_THREADS, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_gpt_oss_moe, "logits", routing, grid);
        if (status != REDWOOD_OK) return status;

        const RedwoodMetalBinding choice[] = {{routes, 0}, {order, 0}, {&layout, sizeof(layout)}};
        grid = (RedwoodMetalGrid){{layout.rows * 32, 1, 1}, {32, 1, 1}};
        status = REDWOOD_METAL_DISPATCH(context, redwood_metal_gpt_oss_moe, "choose", choice, grid);
        if (status != REDWOOD_OK) return status;

        bool tiled = count >= p->experts * 8;
        if (tiled) {
            const RedwoodMetalBinding sort[] = {
                {routes, 0}, {order, 0}, {tiles, 0}, {counter, 0}, {&layout, sizeof(layout)}
            };
            grid = (RedwoodMetalGrid){{p->experts * 32, 1, 1}, {32, 1, 1}};
            status = REDWOOD_METAL_DISPATCH(context, redwood_metal_gpt_oss_moe, "bucket", sort, grid);
            if (status != REDWOOD_OK) return status;
        }

        for (size_t stage = 0; stage < 2; ++stage) {
            size_t n = stage ? p->width : 2 * p->hidden;
            const RedwoodMetalBinding bindings[] = {
                {stage ? hidden : x, 0}, {inputs[3 + stage], 0}, {inputs[5 + stage], 0},
                {routes, 0}, {stage ? projected : hidden, 0}, {&layout, sizeof(layout)}, {NULL, 0}
            };
            grid = (RedwoodMetalGrid){{n / 8 * 128, count, 1}, {128, 1, 1}};
            const char *entry = stage ? "down_vector" : "gate_vector";
            if (tiled) {
                const RedwoodMetalBinding matrix[] = {
                    bindings[0], bindings[1], bindings[2], bindings[3], bindings[4], bindings[5], bindings[6],
                    {order, 0}, {tiles, 0}, {counter, 0}
                };
                grid = (RedwoodMetalGrid){{(count / TILE + p->experts) * 128, n / TILE, 1}, {128, 1, 1}};
                entry = stage ? "down_tiled" : "gate_tiled";
                status = REDWOOD_METAL_DISPATCH(context, redwood_metal_gpt_oss_moe, entry, matrix, grid);
            } else {
                status = REDWOOD_METAL_DISPATCH(context, redwood_metal_gpt_oss_moe, entry, bindings, grid);
            }
            if (status != REDWOOD_OK) return status;
            if (stage == 0) {
                const RedwoodMetalBinding quantize[] = {{hidden, 0}};
                grid = (RedwoodMetalGrid){{count * p->hidden, 1, 1}, {256, 1, 1}};
                status = REDWOOD_METAL_DISPATCH(context, redwood_metal_gpt_oss_moe, "quantize_hidden", quantize, grid);
                if (status != REDWOOD_OK) return status;
            }
        }

        const RedwoodMetalBinding result[] = {
            {projected, 0}, {(float *)outputs[0] + start * p->width, 0}, {&layout, sizeof(layout)}
        };
        grid = (RedwoodMetalGrid){{p->width, layout.rows, 1}, {256, 1, 1}};
        status = REDWOOD_METAL_DISPATCH(context, redwood_metal_gpt_oss_moe, "combine", result, grid);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_metal_gpt_oss_moe_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _storage_shape\n"
           "physical_inputs = ('x', 'router', 'router_bias', 'gate_up', 'down', 'gate_up_bias', 'down_bias')\n"
           "def pattern(x: Tensor, *, router: Tensor, router_bias: Tensor, gate_up: Tensor, down: Tensor,\n"
           "            gate_up_bias: Tensor, down_bias: Tensor, top_k: int = 4, limit: float = 7.0) -> tuple[Tensor, ...]:\n"
           "    return (GptOssMoE(x, router=router, router_bias=router_bias, gate_up=gate_up, down=down,\n"
           "                     gate_up_bias=gate_up_bias, down_bias=down_bias, top_k=top_k, limit=limit),)\n"
           "def bind(c):\n"
           "    x, router, rb, gate_up, down, gb, db = (c.inputs[k] for k in physical_inputs)\n"
           "    if tuple(len(v.shape) for v in (x, router, rb, gate_up, down, gb, db)) != (2, 2, 1, 3, 3, 2, 2):\n"
           "        raise ValueError('expected contiguous activation and expert banks')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (x, router, rb, gate_up, down, gb, db)):\n"
           "        raise ValueError('noncontiguous MoE input')\n"
           "    if rb.dtype != 'bf16' or gb.dtype != 'bf16' or db.dtype != 'bf16' or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 biases and FP32 output')\n"
           "    if (x.dtype, router.dtype, gate_up.dtype, down.dtype) != ('bf16', 'bf16', 'mxfp4', 'mxfp4'):\n"
           "        raise ValueError('expected BF16 activations and MXFP4 experts')\n"
           "    experts, doubled, width = gate_up.shape\n"
           "    if any(_storage_shape(w) != (experts, _product(w.shape[1:])) for w in (gate_up, down)):\n"
           "        raise ValueError('expected canonical MXFP4 expert banks')\n"
           "    if router.shape != (experts, width) or rb.shape != (experts,) or gb.shape != (experts, doubled) or down.shape[:2] != (experts, width) or db.shape != (experts, width):\n"
           "        raise ValueError('incompatible expert bank dimensions')\n"
           "    hidden = down.shape[-1]\n"
           "    if hidden.value is None or doubled.value != 2 * hidden.value or x.shape[-1] != width:\n"
           "        raise ValueError('incompatible expert projection widths')\n"
           "    out = c.outputs[0]\n"
           "    if len(out.shape) != 2 or out.shape[-1] != width or (out.strides and out.strides != _contiguous_strides(out.shape)):\n"
           "        raise ValueError('expected contiguous FP32 output rows')\n"
           "    return dict(rows=x.shape[0], width=width, hidden=hidden, experts=experts, routes=c.attrs.get('top_k', 4), limit=c.attrs.get('limit', 7.0))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gpt_oss_moe_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"hidden", "size_t", offsetof(Parameters, hidden), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"limit", "float", offsetof(Parameters, limit), NULL},
    };
    static const size_t inputs[] = {2, 2, 2, 2, 2, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields,
        7, 1, requirements, NULL, inputs, outputs, 64,
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gpt_oss_moe_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
