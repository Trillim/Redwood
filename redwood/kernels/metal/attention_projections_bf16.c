#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    unsigned int rows, width, query, relative, kv, sinks;
} Parameters;

#if defined(__METAL_VERSION__)

template <bool matrix, uint rows = 64, uint columns = 32>
kernel void project(
    device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]], device const bfloat *wq [[buffer(3)]],
    device const bfloat *wr [[buffer(4)]], device const bfloat *wk [[buffer(5)]],
    device const bfloat *wv [[buffer(6)]], device const bfloat *wg [[buffer(7)]],
    device const bfloat *ws [[buffer(8)]], device bfloat *yq [[buffer(9)]],
    device bfloat *yr [[buffer(10)]], device bfloat *yk [[buffer(11)]],
    device bfloat *yv [[buffer(12)]], device bfloat *yg [[buffer(13)]],
    device bfloat *ys [[buffer(14)]], constant Parameters &p [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint depth = 32;
    uint col = group.x * (matrix ? columns : 1);
    uint r0 = p.query, k0 = r0 + p.relative, v0 = k0 + p.kv, g0 = v0 + p.kv, s0 = g0 + p.query;
    auto x = col < k0 || col >= g0 ? q : col < v0 ? k : v;
    auto w = col < r0 ? wq : col < k0 ? wr : col < v0 ? wk : col < g0 ? wv : col < s0 ? wg : ws;
    auto y = col < r0 ? yq : col < k0 ? yr : col < v0 ? yk : col < g0 ? yv : col < s0 ? yg : ys;
    uint n = col < r0 ? p.query : col < k0 ? p.relative : col < g0 ? p.kv : col < s0 ? p.query : p.sinks;
    col -= col < r0 ? 0 : col < k0 ? r0 : col < v0 ? k0 : col < g0 ? v0 : col < s0 ? g0 : s0;
    if (!matrix) {
        auto a = reinterpret_cast<device const bfloat4 *>(x + size_t(group.y) * p.width);
        auto b = reinterpret_cast<device const bfloat4 *>(w + size_t(col) * p.width);
        threadgroup float partial[4];
        float dot_product = 0;
        for (uint d = tid; d < p.width / 4; d += 128) {
            dot_product += dot(float4(a[d]), float4(b[d]));
        }
        float sum = simd_sum(dot_product);
        if (!lane) partial[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd) return;
        sum = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (!lane) y[size_t(group.y) * n + col] = bfloat(sum);
    } else {
        constexpr uint loaders = 128 / rows, weight_loaders = 128 / columns;
        uint row = group.y * rows;
        uint r = simd / 2 * (rows / 2), s = simd % 2 * (columns / 2);
        alignas(16) threadgroup bfloat a_tiles[2][rows * depth], b_tiles[2][columns * depth];
        simdgroup_float8x8 sums[rows / 16][columns / 16];
        for (uint i = 0; i < rows / 16; ++i) {
            for (uint j = 0; j < columns / 16; ++j) sums[i][j] = simdgroup_float8x8(0);
        }
        // Alternate tiles so staging can overlap the previous multiply.
        for (uint k = 0; k < p.width; k += depth) {
            auto left = a_tiles[k / depth % 2];
            auto right = b_tiles[k / depth % 2];
            uint m = min(row + tid / loaders, p.rows - 1);
            uint a_start = tid % loaders * (depth / loaders);
            #pragma clang loop unroll(full)
            for (uint d = a_start; d < a_start + depth / loaders; d += 4) {
                *reinterpret_cast<threadgroup bfloat4 *>(left + tid / loaders * depth + d) =
                    *reinterpret_cast<device const bfloat4 *>(x + size_t(m) * p.width + k + d);
            }
            uint n_col = min(col + tid / weight_loaders, n - 1);
            uint b_start = tid % weight_loaders * (depth / weight_loaders);
            #pragma clang loop unroll(full)
            for (uint d = b_start; d < b_start + depth / weight_loaders; d += 4) {
                *reinterpret_cast<threadgroup bfloat4 *>(right + tid / weight_loaders * depth + d) =
                    *reinterpret_cast<device const bfloat4 *>(w + size_t(n_col) * p.width + k + d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < depth; d += 8) {
                simdgroup_matrix<bfloat, 8, 8> v[columns / 16];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < columns / 16; ++j) {
                    simdgroup_load(v[j], right + (s + j * 8) * depth + d, depth, ulong2(0), true);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < rows / 16; ++i) {
                    simdgroup_matrix<bfloat, 8, 8> u;
                    simdgroup_load(u, left + (r + i * 8) * depth + d, depth);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < columns / 16; ++j) {
                        simdgroup_multiply_accumulate(sums[i][j], u, v[j], sums[i][j]);
                    }
                }
            }
        }
        // Each lane holds two neighboring columns of an 8 x 8 fragment.
        r += row + ((lane & 16) >> 2) + ((lane >> 1) & 3);
        s += col + ((lane & 8) >> 1) + ((lane & 1) << 1);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < rows / 16; ++i) {
            if (r + i * 8 >= p.rows) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < columns / 16; ++j) {
                uint column = s + j * 8;
                size_t index = size_t(r + i * 8) * n + column;
                for (uint t = 0; t < 2; ++t) {
                    if (column + t < n) y[index + t] = bfloat(sums[i][j].thread_elements()[t]);
                }
            }
        }
    }
}

template [[host_name("vector_projection")]] kernel decltype(project<false>) project<false>;
template [[host_name("matrix_projection")]] kernel decltype(project<true>) project<true>;
template [[host_name("short_projection")]] kernel decltype(project<true, 32>) project<true, 32>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_attention_projections_bf16);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    size_t total = 2ULL * p->query + p->relative + 2ULL * p->kv + p->sinks;
    if (!p->width || p->width % 32 || p->width > UINT32_MAX - 32 ||
        !p->query || !p->relative || !p->kv || !p->sinks ||
        p->query % 32 || p->relative % 32 || p->kv % 32 ||
        p->rows > UINT32_MAX - 64 || total > UINT32_MAX / 128 ||
        p->rows > SIZE_MAX / 2 / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = inputs[2] = (size_t)p->rows * p->width * 2;
    const size_t columns[] = {p->query, p->relative, p->kv, p->kv, p->query, p->sinks};
    for (size_t i = 0; i < 6; ++i) {
        inputs[i + 3] = columns[i] * p->width * 2;
        outputs[i] = columns[i] * p->rows * 2;
    }
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_attention_projections_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {inputs[5], 0}, {inputs[6], 0}, {inputs[7], 0}, {inputs[8], 0}, {outputs[0], 0},
        {outputs[1], 0}, {outputs[2], 0}, {outputs[3], 0}, {outputs[4], 0}, {outputs[5], 0}, {p, sizeof(*p)}
    };
    size_t columns = 2ULL * p->query + p->relative + 2ULL * p->kv + p->sinks;
    size_t rows = p->rows <= 4 ? 1 : p->rows <= 256 ? 32 : 64;
    const char *entry = rows == 1 ? "vector_projection" : rows == 32 ? "short_projection" : "matrix_projection";
    size_t groups = rows == 1 ? columns : (columns + 31) / 32;
    const RedwoodMetalGrid grid = {{groups * 128, (p->rows + rows - 1) / rows, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_projections_bf16, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_attention_projections_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def AttentionProjections(\n"
           "    q: Tensor, k: Tensor, v: Tensor,\n"
           "    wq: Tensor, wr: Tensor, wk: Tensor, wv: Tensor, wg: Tensor, ws: Tensor,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return Linear(q, wq), Linear(q, wr), Linear(k, wk), Linear(v, wv), Linear(q, wg), Linear(q, ws)\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, wq: Tensor, wr: Tensor, wk: Tensor, wv: Tensor, wg: Tensor, ws: Tensor) -> tuple[Tensor, ...]:\n"
           "    return AttentionProjections(q, k, v, wq, wr, wk, wv, wg, ws)\n"
           "def bind(c):\n"
           "    q = c.inputs['q']\n"
           "    if len(q.shape) != 2 or any(c.inputs[m].shape != q.shape for m in ('k','v')):\n"
           "        raise ValueError('expected matching input matrices')\n"
           "    if any(t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape)\n"
           "           for t in (*c.inputs.values(), *c.outputs)):\n"
           "        raise ValueError('expected contiguous BF16')\n"
           "    weights = [c.inputs[m] for m in ('wq', 'wr', 'wk', 'wv', 'wg', 'ws')]\n"
           "    if any(len(t.shape) != 2 or t.shape[1] != q.shape[1] for t in weights):\n"
           "        raise ValueError('expected matching projection widths')\n"
           "    query, relative, key, value, gate, sinks = (w.shape[0] for w in weights)\n"
           "    if key != value or query != gate or not sinks.value:\n"
           "        raise ValueError('expected paired query/gate and key/value widths')\n"
           "    if any(not n.value or n.value % 32 for n in (q.shape[1], query, relative, key)):\n"
           "        raise ValueError('expected aligned projections')\n"
           "    return dict(rows=q.shape[0], width=q.shape[1], query=query, relative=relative, kv=key, sinks=sinks)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_attention_projections_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"query", "uint32_t", offsetof(Parameters, query), NULL},
        {"relative", "uint32_t", offsetof(Parameters, relative), NULL},
        {"kv", "uint32_t", offsetof(Parameters, kv), NULL},
        {"sinks", "uint32_t", offsetof(Parameters, sinks), NULL},
    };
    static const size_t inputs[] = {8, 8, 8, 8, 8, 8, 8, 8, 8}, outputs[] = {2, 2, 2, 2, 2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 9, 6, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_attention_projections_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
