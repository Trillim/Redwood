#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, routes, experts, n, k, x_routes, x_stride, bits;
    float limit;
} Parameters;

#if defined(__METAL_VERSION__)

// Each group of 16 codes occupies exactly five or six aligned words.
// Each lane returns four chunks, with the next four codes in their low bits.
template<uint bits>
inline uint4 unpack(device const uchar *w, size_t group) {
    auto data = reinterpret_cast<device const ushort *>(w) + group * bits;
    uint words[bits];
    for (uint t = 0; t < bits; ++t) words[t] = data[t];
    uint4 result;
    #pragma unroll
    for (uint t = 0; t < 4; ++t) {
        uint shift = (t * bits * 4) % 16;
        uint start = (t * bits * 4) / 16;
        result[t] = (words[start] >> shift) | (words[start + 1] << (16 - shift));
    }
    return result;
}

struct Bank {
    device const uchar *weights;
    device const half *scales;
    device const half *biases;
};

inline float swiglu(float gate, float up, float limit) {
    float x = gate <= limit ? gate : limit;
    float y = up >= -limit ? min(up, limit) : -limit;
    float e = exp(-abs(x));
    float prob = precise::divide(x >= 0.0f ? 1.0f : e, 1.0f + e);
    return (x * prob) * y;
}

template<uint bits, bool gated = false>
kernel void vector_projection(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const half *scales [[buffer(2)]], device const half *biases [[buffer(3)]],
    device const packed_uint2 *indices [[buffer(4)]], device float *out [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    device const uchar *up [[buffer(8)]], device const half *us [[buffer(9)]],
    device const half *ub [[buffer(10)]],
    uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    Bank banks[2] = {{w, scales, biases}, {up, us, ub}};
    uint slot = pos.y, col = (pos.x / 32) * (gated ? 1 : 2);
    ulong expert = p.experts ? as_type<ulong>(uint2(indices[slot])) : 0;
    if (p.experts && expert >= p.experts) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    x += p.x_routes == 1 ? (slot / uint(p.routes)) * p.x_stride : size_t(slot) * p.k;
    // Fold the shifts into the activations shared by both columns.
    constexpr uint length = 16;
    constexpr uint columns = 2;
    constexpr uint mask = (1u << bits) - 1;
    constexpr uint4 masks = uint4(mask, mask << bits, mask << (2*bits), mask << (3*bits));
    constexpr float4 adjust = float4(1.0f, 1.0f / (1u << bits), 1.0f / (1u << (2*bits)), 1.0f / (1u << (3*bits)));
    float sums[columns] = {};
    uint k = p.k;
    for (uint i = lane * length; i < k; i += 32 * length) {
        float4 a[4];
        float4 total = 0;
        #pragma unroll
        for (uint t = 0; t < 4; ++t) {
            float4 v = *reinterpret_cast<device const packed_float4 *>(x + i + 4*t);
            total += v;
            a[t] = v * adjust;
        }
        #pragma unroll
        for (uint j = 0; j < columns; ++j) {
            Bank bank = banks[gated ? j : 0];
            size_t row = expert * p.n + min(col + (gated ? 0 : j), uint(p.n) - 1);
            size_t offset = row * (k / 8) + i / 8;
            uint4 codes = unpack<bits>(bank.weights, offset / 2);
            float value = 0;
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                uint q = codes[t];
                value += dot(a[t], float4(q & masks));
            }
            sums[j] += value * float(bank.scales[offset / 8]) +
                       dot(total, float4(1)) * float(bank.biases[offset / 8]);
        }
    }
    if (gated) {
        float gate = simd_sum(sums[0]), value = simd_sum(sums[1]);
        if (!lane) out[size_t(slot) * p.n + col] = swiglu(gate, value, p.limit);
        return;
    }
    for (uint j = 0; j < columns; ++j) {
        float v = simd_sum(sums[j]);
        if (!lane && col + j < p.n) out[size_t(slot) * p.n + col + j] = v;
    }
}

template [[host_name("vector5")]] kernel decltype(vector_projection<5>) vector_projection<5>;
template [[host_name("vector6")]] kernel decltype(vector_projection<6>) vector_projection<6>;
template [[host_name("gate_vector5")]] kernel decltype(vector_projection<5, true>) vector_projection<5, true>;
template [[host_name("gate_vector6")]] kernel decltype(vector_projection<6, true>) vector_projection<6, true>;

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

template<uint rows, uint bits, bool gated>
inline void tiled_projection(
    device const float *x, Bank weights, Bank up,
    device float *out, constant Parameters &p, device const uint *order, uint4 tile,
    threadgroup float *b, uint3 group, uint tid, uint sg, uint lane
) {
    uint col = group.x * (gated ? 16 : 32), k = p.k;
    constexpr uint threads = rows >= 32 ? 128 : 32;
    constexpr uint fragments = rows == 8 || rows == 32 ? 1 : 2;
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
    for (uint base = 0; base < k; base += 64) {
        if (threads == 32) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid / 4; i < 32; i += threads / 4) {
            size_t index = expert + min(col + (gated ? i % 16 : i), uint(p.n) - 1);
            size_t offset = index * (k / 64) + base / 64;
            Bank bank = gated && i >= 16 ? up : weights;
            float scale = float(bank.scales[offset]);
            float bias = float(bank.biases[offset]);
            uint4 codes = unpack<bits>(bank.weights, offset * 4 + tid % 4);
            auto dest = reinterpret_cast<threadgroup float4 *>(b + i * 64 + tid % 4 * 16);
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                uint q = codes[t];
                constexpr uint4 offsets = uint4(0, 1, 2, 3) * bits;
                dest[t] = fma(float4((uint4(q) >> offsets) & ((1u << bits) - 1)), scale, bias);
            }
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
                out[index] = gated ? swiglu(values[t], sum[i][j + 2].thread_elements()[t], p.limit)
                                   : values[t];
            }
        }
    }
}

template<uint bits, bool gated = false>
kernel void matrix_projection(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const half *scales [[buffer(2)]], device const half *biases [[buffer(3)]],
    device float *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    device const uint *order [[buffer(6)]], device const uint4 *tiles [[buffer(7)]],
    device const uchar *up [[buffer(8)]], device const half *us [[buffer(9)]],
    device const half *ub [[buffer(10)]],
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
        tiled_projection<8, bits, gated>(x, weights, second, out, p, order, tile, b, group, tid, sg, lane);
    } else if (tile.z <= 16) {
        tiled_projection<16, bits, gated>(x, weights, second, out, p, order, tile, b, group, tid, sg, lane);
    } else if (tile.z <= 32) {
        tiled_projection<32, bits, gated>(x, weights, second, out, p, order, tile, b, group, tid, sg, lane);
    } else {
        tiled_projection<64, bits, gated>(x, weights, second, out, p, order, tile, b, group, tid, sg, lane);
    }
}

template [[host_name("matrix5")]] kernel decltype(matrix_projection<5>) matrix_projection<5>;
template [[host_name("matrix6")]] kernel decltype(matrix_projection<6>) matrix_projection<6>;
template [[host_name("gate_matrix5")]] kernel decltype(matrix_projection<5, true>) matrix_projection<5, true>;
template [[host_name("gate_matrix6")]] kernel decltype(matrix_projection<6, true>) matrix_projection<6, true>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_affine_q56);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t banks = p->experts ? p->experts : 1;
    const size_t shape[] = {p->tokens, p->x_routes, p->k};
    const size_t strides[] = {p->x_stride, p->k, 1};
    size_t span;
    if (!isfinite(p->limit) || p->limit < 0 || (p->limit && p->experts) ||
        (p->bits != 5 && p->bits != 6) || p->k > UINT32_MAX - 512 ||
        p->n > UINT32_MAX / 128 || p->experts > UINT32_MAX / 32 ||
        !p->k || p->k % 64 || !p->n || !p->routes || (!p->experts && p->routes != 1) ||
        (p->x_routes != 1 && p->x_routes != p->routes) ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        banks > SIZE_MAX / p->n / (p->k / 8 * p->bits) ||
        p->tokens > SIZE_MAX / p->routes / p->n / sizeof(float) ||
        p->tokens > (UINT32_MAX / 2) / p->routes ||
        (p->x_routes > 1 && p->x_stride != p->x_routes * p->k)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[5] = inputs[1] = banks * p->n * (p->k / 8 * p->bits);
    inputs[6] = inputs[7] = inputs[2] = inputs[3] = banks * p->n * (p->k / 64) * sizeof(uint16_t);
    inputs[4] = p->experts ? p->tokens * p->routes * sizeof(int64_t) : inputs[0];
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    size_t slots = p->tokens * p->routes;
    *scratch = p->experts ? ((slots + 3) / 4 + slots / 64 + p->experts) * 16 : 16;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_affine_q56(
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
        size_t cols = p->limit ? p->n : (p->n + 1) / 2;
        RedwoodMetalGrid grid = {{cols * 32, slots, 1}, {128, 1, 1}};
        const char *entry = p->bits == 5 ? "vector5" : "vector6";
        if (p->limit) entry = p->bits == 5 ? "gate_vector5" : "gate_vector6";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q56, entry, bindings, grid);
    }

    size_t groups = (slots + 63) / 64;
    void *tiles = scratch;
    if (p->experts) {
        groups = slots / 64 + p->experts;
        tiles = (uint32_t *)scratch + ((slots + 3) & ~(size_t)3);
        const RedwoodMetalBinding bindings[] = {
            {inputs[4], 0}, {scratch, 0}, {tiles, 0}, {p, sizeof(*p)}, {NULL, 0}
        };
        RedwoodMetalGrid grid = {{p->experts * 32, 1, 1}, {32, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_affine_q56, "group_routes", bindings, grid
        );
        if (status != REDWOOD_OK) return status;
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {p, sizeof(*p)}, {scratch, 0}, {tiles, 0},
        {inputs[5], 0}, {inputs[6], 0}, {inputs[7], 0}
    };
    size_t cols = p->limit ? (p->n + 15) / 16 : (p->n + 31) / 32;
    RedwoodMetalGrid grid = {{cols * 128, groups, 1}, {128, 1, 1}};
    const char *entry = p->bits == 5 ? "matrix5" : "matrix6";
    if (p->limit) entry = p->bits == 5 ? "gate_matrix5" : "gate_matrix6";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q56, entry, bindings, grid);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_affine_q56_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def unpack_bits(weight, scales, biases, bits):\n"
           "    # Pair adjacent words in int64, retaining only the possible spill bits.\n"
           "    words = Reshape(Cast(weight, \"int64\"), (-1, bits))\n"
           "    offsets = Mul(Iota(32), bits)\n"
           "    which = FloorDiv(offsets, 32)\n"
           "    low = Take(words, which, axis=1, rank=2)\n"
           "    high = Take(words, Minimum(Add(which, 1), bits - 1), axis=1, rank=2)\n"
           "    pair = Add(low, Mul(Mod(high, 32), 4294967296))\n"
           "    powers = Stack(tuple(Constant(2 ** (i * bits % 32)) for i in range(32)), rank=0)\n"
           "    codes = Mod(FloorDiv(pair, powers), 2 ** bits)\n"
           "    groups = Reshape(Cast(codes, \"fp32\"), (-1, 64))\n"
           "    return Add(Mul(groups, Reshape(Cast(scales, \"fp32\"), (-1, 1))),\n"
           "               Reshape(Cast(biases, \"fp32\"), (-1, 1)))\n"
           "\n"
           "\n"
           "@Construct\n"
           "def affine(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, *, bits: int):\n"
           "    values = unpack_bits(weight, scales, biases, bits)\n"
           "    matrix = Reshape(values, (Dim(weight, 0), Mul(Dim(scales, 1), 64)))\n"
           "    return Matmul(x, Permute(matrix, (1, 0)))\n"
           "\n"
           "\n"
           "@Construct\n"
           "def experts(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor, *, bits: int):\n"
           "    values = unpack_bits(weight, scales, biases, bits)\n"
           "    bank = Reshape(values, (Dim(weight, 0), Dim(weight, 1), Mul(Dim(scales, 2), 64)))\n"
           "    selected = Gather(bank, indices=indices)\n"
           "    a = Reshape(x, (Dim(x, 0), Dim(x, 1), 1, Dim(x, 2)))\n"
           "    product = Matmul(a, Permute(selected, (0, 1, 3, 2)))\n"
           "    return Reshape(product, (Dim(indices, 0), Dim(indices, 1), Dim(weight, 1)))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    return (affine(x, weight, scales, biases, bits=5),)\n"
           "\n"
           "def dense6(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    return (affine(x, weight, scales, biases, bits=6),)\n"
           "\n"
           "def routed5(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    return (experts(x, weight, scales, biases, indices, bits=5),)\n"
           "\n"
           "def routed6(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    return (experts(x, weight, scales, biases, indices, bits=6),)\n"
           "\n"
           "def bounded(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, up: Tensor, us: Tensor, ub: Tensor,\n"
           "            *, bits: int, low: float, high: float):\n"
           "    gate = affine(x, weight, scales, biases, bits=bits)\n"
           "    value = affine(x, up, us, ub, bits=bits)\n"
           "    return (Mul(Silu(Minimum(gate, high)), Clip(value, low, high)),)\n"
           "\n"
           "operands = ('x', 'weight', 'scales', 'biases')\n"
           "other = ('up', 'us', 'ub')\n"
           "physical_inputs = (*operands, 'x', *operands[1:])\n"
           "routed = (*operands, 'indices', *operands[1:])\n"
           "pattern_variants = {dense6: physical_inputs, routed5: routed, routed6: routed,\n"
           "                    bounded: (*operands, 'x', *other)}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in operands)\n"
           "    limit = c.attrs.get('high', 0.0)\n"
           "    if 'up' in c.inputs:\n"
           "        if limit <= 0 or c.attrs['low'] != -limit:\n"
           "            raise ValueError('expected a symmetric positive clipping limit')\n"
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
           "    if w.dtype != 'uint32' or s.dtype != 'fp16' or b.dtype != 'fp16' or x.dtype != 'fp32' or y.dtype != 'fp32':\n"
           "        raise ValueError('requires uint32 weights, FP16 affine parameters and FP32 activations')\n"
           "    k, n = x.shape[-1], w.shape[-2]\n"
           "    width = w.shape[-1].value\n"
           "    if not k.value or k.value % 64 or not n.value or not width:\n"
           "        raise ValueError('requires 64-value groups and fixed feature sizes')\n"
           "    bits, extra = divmod(32 * width, k.value)\n"
           "    if extra or bits not in (5, 6) or bits != c.attrs.get('bits', bits):\n"
           "        raise ValueError('requires 5-bit or 6-bit weights')\n"
           "    if b.shape != s.shape or s.shape[:-1] != w.shape[:-1] or s.shape[-1].value != k.value // 64:\n"
           "        raise ValueError('invalid affine parameters')\n"
           "    stride = x.strides or _contiguous_strides(x.shape)\n"
           "    if stride[-1].value != 1 or y.shape[0] != x.shape[0] or y.shape[-1] != n:\n"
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
           "                x_stride=stride[0], bits=bits, limit=limit)\n";
}

#pragma clang diagnostic pop
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_affine_q56_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_routes", "size_t", offsetof(Parameters, x_routes), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL},
        {"bits", "size_t", offsetof(Parameters, bits), NULL},
        {"limit", "float", offsetof(Parameters, limit), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2, 4, 4, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 9, fields, 8, 1,
        requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_affine_q56_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
