#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, routes, experts, n, k, x_routes, x_stride;
} Parameters;

#if defined(__METAL_VERSION__)

inline float bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

template<bool odd, bool wide>
kernel void vector_projection(
    device const float *x [[buffer(0)]], device const uint *w [[buffer(1)]],
    device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
    device const packed_uint2 *indices [[buffer(4)]], device float *out [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    uint slot = pos.y;
    ulong expert = p.experts ? as_type<ulong>(uint2(indices[slot])) : 0;
    if (p.experts && expert >= p.experts) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    uint k = p.k;
    x += p.x_routes == 1 ? (slot / uint(p.routes)) * p.x_stride : size_t(slot) * k;
    // Split long rows across four SIMD groups. Otherwise process a pair of rows per SIMD group.
    threadgroup float partial[4];
    if (!p.experts && p.n < 1024 && p.k >= 1024) {
        uint col = pos.x / 128;
        float sum = 0;
        for (uint i = tid * 8; i < k; i += 1024) {
            size_t offset = (expert * p.n + col) * (k / 8) + i / 8;
            uint bits = w[offset];
            float scale = bf16(scales[offset / 8]), bias = bf16(biases[offset / 8]);
            for (uint j = 0; j < 8; ++j) {
                sum += x[i + j] * fma(float((bits >> (j * 4)) & 15), scale, bias);
            }
        }
        sum = simd_sum(sum);
        if (!lane) partial[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!simd) {
            sum = simd_sum(lane < 4 ? partial[lane] : 0.0f);
            if (!lane) out[size_t(pos.y) * p.n + col] = sum;
        }
        return;
    }
    uint col = (pos.x / 32) * 2;
    size_t row = expert * p.n + col;
    float2 sum = 0;
    size_t stride = k / 64;
    w += row * stride * 8;
    scales += row * stride;
    biases += row * stride;
    bool tail = odd && col + 1 == p.n;
    if (tail) stride = 0;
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
                size_t group = j * stride + i / 64;
                uint2 bits = *reinterpret_cast<device const packed_uint2 *>(w + group * 8 + (i / 8) % 8);
                float a = dot(x0, float4(bits.x & mask)) + dot(x1, float4((bits.x >> 16) & mask));
                float b = dot(x2, float4(bits.y & mask)) + dot(x3, float4((bits.y >> 16) & mask));
                sum[j] += (a + b) * bf16(scales[group]) + total * bf16(biases[group]);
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
            for (uint j = 0; j < 2; ++j) {
                size_t group = j * stride + i / 64;
                uint bits = w[group * 8 + (i / 8) % 8];
                float value = dot(lo, float4(bits & mask)) + dot(hi, float4((bits >> 16) & mask));
                sum[j] += value * bf16(scales[group]) + total * bf16(biases[group]);
            }
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        out += size_t(slot) * p.n + col;
        if (tail) out[0] = sum.x;
        else *reinterpret_cast<device packed_float2 *>(out) = sum;
    }
}

template [[host_name("vector_projection")]] kernel decltype(vector_projection<false, false>) vector_projection<false, false>;
template [[host_name("odd_projection")]] kernel decltype(vector_projection<true, false>) vector_projection<true, false>;

template [[host_name("wide_projection")]] kernel decltype(vector_projection<false, true>) vector_projection<false, true>;

// One SIMD group per expert. The exclusive count of earlier slots partitions
// order[], and adding one header per expert leaves room for each partial tile.
kernel void group_routes(
    device const packed_uint2 *indices [[buffer(0)]], device uint *order [[buffer(1)]],
    device uint4 *tiles [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    constant uint &rows [[buffer(4)]], device atomic_uint *error [[buffer(5)]],
    uint expert [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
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

template<uint rows>
inline void tiled_projection(
    device const float *x, device const uint *w, device const ushort *scales,
    device const ushort *biases, device float *out, constant Parameters &p,
    device const uint *order, device const uint4 *tiles,
    threadgroup float *a, threadgroup float *b, uint3 group, uint splits, uint tid, uint sg, uint lane
) {
    uint m = group.y * rows, col = group.x * 64, k = p.k;
    uint4 tile = p.experts ? tiles[group.y] : uint4(0, m, min(rows, uint(p.tokens) - m), 0);
    if (!tile.z) return;
    uint row = sg / 2 * (rows / 2), column = sg % 2 * 32;
    constexpr uint threads = rows == 8 ? 64 : 128;
    constexpr uint lanes_per_row = threads / rows;
    uint copy_row = tid / lanes_per_row;
    uint slot = tile.y + min(copy_row, tile.z - 1);
    if (p.experts) slot = order[slot];
    x += p.x_routes == 1 ? (slot / uint(p.routes)) * p.x_stride : size_t(slot) * k;
    size_t expert = size_t(tile.x) * p.n;
    constexpr uint fragments = rows == 32 ? 2 : 1;
    simdgroup_float8x8 sum[fragments][4];
    for (uint i = 0; i < fragments; ++i) {
        for (uint j = 0; j < 4; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    out += size_t(group.z) * p.tokens * p.n;
    for (uint base = group.z * 32; base < k; base += splits * 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid % lanes_per_row * 4; i < 32; i += lanes_per_row * 4) {
            *reinterpret_cast<threadgroup float4 *>(a + copy_row * 32 + i) =
                *reinterpret_cast<device const packed_float4 *>(x + base + i);
        }
        for (uint i = tid / 4; i < 64; i += threads / 4) {
            size_t index = expert + min(col + i, uint(p.n) - 1);
            size_t offset = index * (k / 8) + base / 8 + tid % 4;
            uint bits = w[offset];
            float scale = bf16(scales[offset / 8]), bias = bf16(biases[offset / 8]);
            uint4 codes = uint4(bits) >> uint4(0, 4, 8, 12);
            threadgroup float4 *dest = reinterpret_cast<threadgroup float4 *>(b + i * 32 + tid % 4 * 8);
            dest[0] = fma(float4(codes & 15), scale, bias);
            dest[1] = fma(float4((codes >> 16) & 15), scale, bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 32; d += 8) {
            simdgroup_float8x8 left[fragments], right[4];
            for (uint i = 0; i < fragments; ++i) {
                simdgroup_load(left[i], a + (row + i * 8) * 32 + d, 32);
            }
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(right[j], b + (column + j * 8) * 32 + d, 32, ulong2(0), true);
            }
            for (uint i = 0; i < fragments; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], left[i], right[j], sum[i][j]);
                }
            }
        }
    }
    row += ((lane & 16) >> 2) + ((lane >> 1) & 3);
    column += col + ((lane & 8) >> 1) + ((lane & 1) << 1);
    for (uint i = 0; i < fragments; ++i) {
        if (row + i * 8 >= tile.z) continue;
        uint dst = tile.y + row + i * 8;
        if (p.experts) dst = order[dst];
        for (uint j = 0; j < 4; ++j) {
            auto values = sum[i][j].thread_elements();
            uint c = column + j * 8;
            size_t index = size_t(dst) * p.n + c;
            if (c < p.n) out[index] = values[0];
            if (c + 1 < p.n) out[index + 1] = values[1];
        }
    }
}

#define PROJECTION(rows) \
kernel void matrix_##rows( \
    device const float *x [[buffer(0)]], device const uint *w [[buffer(1)]], \
    device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]], \
    device float *out [[buffer(4)]], constant Parameters &p [[buffer(5)]], \
    device const uint *order [[buffer(6)]], device const uint4 *tiles [[buffer(7)]], \
    uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float a[rows * 32], b[64 * 32]; \
    tiled_projection<rows>(x, w, scales, biases, out, p, order, tiles, a, b, group, grid.z, tid, sg, lane); \
}

PROJECTION(8)
PROJECTION(16)
PROJECTION(32)

kernel void reduce_parts(
    device const float *parts [[buffer(0)]], device float *out [[buffer(1)]],
    constant uint &splits [[buffer(2)]], uint index [[thread_position_in_grid]],
    uint count [[threads_per_grid]]
) {
    float sum = 0;
    for (uint i = 0; i < splits; ++i) sum += parts[i * count + index];
    out[index] = sum;
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_affine_q4);

enum { TARGET_GROUPS = 256, MAX_SPLITS = 32 };

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t banks = p->experts ? p->experts : 1;
    const size_t shape[] = {p->tokens, p->x_routes, p->k};
    const size_t strides[] = {p->x_stride, p->k, 1};
    size_t span;
    if (p->k > UINT32_MAX - MAX_SPLITS * 32 || p->n > UINT32_MAX / 128 || p->experts > UINT32_MAX / 32 ||
        !p->k || p->k % 64 || !p->n || !p->routes || (!p->experts && p->routes != 1) ||
        (p->x_routes != 1 && p->x_routes != p->routes) ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        banks > SIZE_MAX / p->n / (p->k / 2) ||
        p->tokens > SIZE_MAX / p->routes / p->n / sizeof(float) ||
        p->tokens > (UINT32_MAX / 2) / p->routes ||
        (p->x_routes > 1 && p->x_stride != p->x_routes * p->k)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[1] = banks * p->n * (p->k / 2);
    inputs[2] = inputs[3] = banks * p->n * (p->k / 64) * sizeof(uint16_t);
    inputs[4] = p->experts ? p->tokens * p->routes * sizeof(int64_t) : inputs[0];
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    size_t slots = p->tokens * p->routes;
    // Dense reductions use at most TARGET_GROUPS full tiles across all parts.
    if (p->experts) {
        *scratch = ((slots + 3) / 4 + slots / 8 + p->experts) * 16;
    } else {
        *scratch = p->tokens >= 8 && p->k >= 512 && p->n <= TARGET_GROUPS / 2 * 64
            ? TARGET_GROUPS * 32 * 64 * sizeof(float) : 16;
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
            {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}, {NULL, 0}
        };
        bool split = !p->experts && p->n < 1024 && p->k >= 1024;
        size_t threads = split ? p->n * 128 : (p->n + 1) / 2 * 32;
        RedwoodMetalGrid grid = {{threads, slots, 1}, {128, 1, 1}};
        const char *entry = !split && p->n % 2 ? "odd_projection" : "vector_projection";
        if (!split && !(p->n % 2) && p->k >= 2048) entry = "wide_projection";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4, entry, bindings, grid);
    }

    uint32_t rows = slots < (p->experts ? p->experts * 16 : 17) ? 16 : 32;
    if (p->experts && slots < p->experts * 6) rows = 8;
    size_t groups = (slots + rows - 1) / rows;
    size_t columns = (p->n + 63) / 64;
    uint32_t splits = 1;
    void *tiles = scratch;
    if (p->experts) {
        groups = slots / rows + p->experts;
        tiles = (uint32_t *)scratch + ((slots + 3) & ~(size_t)3);
        const RedwoodMetalBinding bindings[] = {
            {inputs[4], 0}, {scratch, 0}, {tiles, 0}, {p, sizeof(*p)}, {&rows, sizeof(rows)}, {NULL, 0}
        };
        RedwoodMetalGrid grid = {{p->experts * 32, 1, 1}, {32, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_affine_q4, "group_routes", bindings, grid
        );
        if (status != REDWOOD_OK) return status;
    } else {
        while (splits < MAX_SPLITS && groups * columns * (2 * splits) <= TARGET_GROUPS &&
               p->k >= 512 * splits) {
            splits *= 2;
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {splits > 1 ? scratch : outputs[0], 0}, {p, sizeof(*p)}, {scratch, 0}, {tiles, 0}
    };
    size_t threads = rows == 8 ? 64 : 128;
    RedwoodMetalGrid grid = {{columns * threads, groups, splits}, {threads, 1, 1}};
    const char *entry = rows == 8 ? "matrix_8" : rows == 16 ? "matrix_16" : "matrix_32";
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4, entry, bindings, grid);
    if (status != REDWOOD_OK || splits == 1) return status;
    const RedwoodMetalBinding reduce[] = {{scratch, 0}, {outputs[0], 0}, {&splits, sizeof(splits)}};
    RedwoodMetalGrid reduction = {{p->n * slots, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4, "reduce_parts", reduce, reduction);
}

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
           "operands = ('x', 'weight', 'scales', 'biases')\n"
           "physical_inputs = (*operands, 'x')\n"
           "pattern_variants = {routed: (*operands, 'indices')}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in operands)\n"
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
           "    return dict(tokens=x.shape[0], routes=routes, experts=experts, n=n, k=k, x_routes=x_routes, x_stride=stride[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_affine_q4_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_routes", "size_t", offsetof(Parameters, x_routes), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 5, 1,
        requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_affine_q4_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
