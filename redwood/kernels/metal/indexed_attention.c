typedef struct {
    unsigned int queries, length, groups, kv_heads;
} Attention;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
inline uint descending(float x) {
    uint u = x == 0.0f ? 0u : as_type<uint>(x);
    return u & 0x80000000u ? u : ~u ^ 0x80000000u;
}
kernel void group_mask(device const float *input [[buffer(0)]], device uint *selected [[buffer(1)]],
                       constant uint3 &size [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[4096];
    threadgroup uint counts[16], prefix[16];
    threadgroup uint pair[2];
    uint total = size.x;
    uint groups = size.y;
    uint width = (total - size.z + row + 1) / 4;
    selected += row * 513;
    if (lid == 0)
        selected[min(width, 512u)] = width * 4;
    if (width <= 512) {
        if (lid < width)
            selected[lid] = lid * 4;
        return;
    }
    device const float *x = input + row * groups;
    uint key = 0, mask = 0, need = 512;
    // Find the 512th score, most significant byte first.
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = lid; i < 4096; i += 512)
            atomic_store_explicit(hist + i, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lid; i < width; i += 512) {
            uint u = descending(x[i]);
            if ((u & mask) == key)
                atomic_fetch_add_explicit(hist + sg * 256 + ((u >> shift) & 255u), 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint count = 0;
        if (lid < 256) {
            for (uint j = 0; j < 16; j++)
                count += atomic_load_explicit(hist + lid + 256 * j, memory_order_relaxed);
        }
        uint before = simd_prefix_exclusive_sum(count);
        if (lane == 31)
            counts[sg] = before + count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < sg; j++)
            before += counts[j];
        if (before < need && need <= before + count) {
            pair[0] = lid;
            pair[1] = need - before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        key |= pair[0] << shift;
        need = pair[1];
        mask |= 255u << shift;
    }
    // Each SIMD group owns a contiguous run for stable tie ordering.
    uint tiles = (width + 511) / 512;
    uint start = sg * tiles * 32 + lane;
    uint matches = 0, better = 0;
    for (uint i = start; i < min(width, (sg + 1) * tiles * 32); i += 32) {
        uint u = descending(x[i]);
        matches += u == key;
        better += u < key;
    }
    uint hits = simd_sum(matches), wins = simd_sum(better);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        counts[sg] = hits;
        prefix[sg] = wins;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        uint equal = simd_prefix_exclusive_sum(lane < 16 ? counts[lane] : 0u);
        uint prior = simd_prefix_exclusive_sum(lane < 16 ? prefix[lane] : 0u);
        if (lane < 16) {
            counts[lane] = equal;
            prefix[lane] = prior + min(need, equal);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint equal = counts[sg], base = prefix[sg];
    for (uint t = 0; t < tiles; ++t) {
        uint i = start + t * 32;
        uint v = i < width ? descending(x[i]) : 0xffffffffu;
        bool hit = v == key && i < width;
        uint pos = equal + simd_prefix_exclusive_sum(uint(hit));
        equal += simd_sum(uint(hit));
        bool live = i < width && (v < key || (hit && pos < need));
        uint target = base + simd_prefix_exclusive_sum(uint(live));
        if (live && target < 512)
            selected[target] = 4 * i;
        base += simd_sum(uint(live));
    }
}

static inline void write_value(device uchar *out, size_t index, float value) {
    reinterpret_cast<device bfloat *>(out)[index] = bfloat(value);
}

// The first 512 slots name complete groups. One extra slot holds the causal tail.
// For decode, distribute one query over multiple SIMD groups and merge their online softmax states.
template<bool prefill> kernel void
q_compact(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
          device const bfloat *v [[buffer(2)]], device const uint *indices [[buffer(3)]],
          device uchar *result [[buffer(4)]], constant Attention &p [[buffer(5)]],
          constant uint &blocks [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
          uint lane [[thread_index_in_simdgroup]]) {
    const uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    const uint head = group.y * 8 + row;
    auto out = reinterpret_cast<device float *>(result);
    uint last = p.length;
    const uint stride = p.kv_heads * 256;
    constexpr float scale = 1.44269504089f / 16;
    if (prefill) {
        last -= p.queries - group.x - 1;
        indices += group.x * 513;
        q += size_t(group.x) * (stride * 8);
    } else {

        out += (head * blocks + group.x) * 260;
    }

    uint visible = min(last / 4, 512u) * 4 + (last % 4);
    uint first = prefill ? 0 : group.x * 16;
    if (!prefill && first >= visible) {
        if (!col) {
            out[256] = -INFINITY;
            out[257] = 0;
        }
        return;
    }
    using Tile = simdgroup_matrix<bfloat, 8, 8>;
    Tile queries[32];
    simdgroup_float8x8 acc[32];
#pragma unroll
    for (uint i = 0; i < 32; i++) {
        simdgroup_load(queries[i], q + group.y * 2048 + 8 * i, 256);
        acc[i] = simdgroup_float8x8(0);
    }
    float high = -INFINITY, mass = 0;
    for (uint token = first; token < visible; token += prefill ? 16 : 16 * blocks) {
        uint valid = min(16u, visible - token);
        uint pos = token + min(lane, valid - 1);
        uint selected = min(indices[pos / 4] + pos % 4, last - 1);
        simdgroup_float8x8 left(0), right(0);
        const uint base = group.y * 256;
        const uint ta = simd_shuffle(selected, col + 0);
        const uint tb = simd_shuffle(selected, col + 1);
        const uint tc = simd_shuffle(selected, col + 8);
        const uint td = simd_shuffle(selected, col + 9);
#pragma unroll
        for (uint i = 0; i < 32; i++) {
            Tile a, b;
            uint j = base + i * 8 + row;
            a.thread_elements()[0] = k[ta * stride + j];
            a.thread_elements()[1] = k[tb * stride + j];
            b.thread_elements()[0] = k[tc * stride + j];
            b.thread_elements()[1] = k[td * stride + j];
            simdgroup_multiply_accumulate(left, queries[i], a, left);
            simdgroup_multiply_accumulate(right, queries[i], b, right);
        }
        thread auto &a = left.thread_elements();
        thread auto &b = right.thread_elements();
        a[0] = col < valid ? float(bfloat(a[0])) * scale : -INFINITY;
        a[1] = col + 1 < valid ? float(bfloat(a[1])) * scale : -INFINITY;
        b[0] = col + 8 < valid ? float(bfloat(b[0])) * scale : -INFINITY;
        b[1] = col + 9 < valid ? float(bfloat(b[1])) * scale : -INFINITY;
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
        const uint u = simd_shuffle(selected, row + 0) * stride + base + col;
        const uint w = simd_shuffle(selected, row + 8) * stride + base + col;
#pragma unroll
        for (uint i = 0; i < 32; ++i) {
            Tile va, vb;
            va.thread_elements()[0] = v[u + i * 8];
            va.thread_elements()[1] = v[u + i * 8 + 1];
            vb.thread_elements()[0] = v[w + i * 8];
            vb.thread_elements()[1] = v[w + i * 8 + 1];
            thread auto &result = acc[i].thread_elements();
            result[0] *= old;
            result[1] *= old;
            simdgroup_multiply_accumulate(acc[i], left, va, acc[i]);
            simdgroup_multiply_accumulate(acc[i], right, vb, acc[i]);
        }
    }
    if (prefill) {
        float inverse = mass > 0 ? 1.0f / mass : 0;
        size_t index = (size_t(group.x) * (p.kv_heads * 8) + head) * 256 + col;
#pragma unroll
        for (uint i = 0; i < 32; i++) {
            write_value(result, index + i * 8, acc[i].thread_elements()[0] * inverse);
            write_value(result, index + i * 8 + 1, acc[i].thread_elements()[1] * inverse);
        }
        return;
    }
    if (!col) {
        out[256] = high;
        out[257] = mass;
    }
#pragma unroll
    for (uint i = 0; i < 32; i++) {
        *reinterpret_cast<device float2 *>(out + i * 8 + col) =
            float2(acc[i].thread_elements()[0], acc[i].thread_elements()[1]);
    }
}

template [[host_name("d_compact")]] kernel decltype(q_compact<false>) q_compact<false>;
template [[host_name("compact")]] kernel decltype(q_compact<true>) q_compact<true>;

kernel void merge(device const float *partial [[buffer(0)]], device uchar *out [[buffer(1)]],
                  constant Attention &p [[buffer(2)]], constant uint &blocks [[buffer(3)]],
                  uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                  uint simd [[simdgroup_index_in_threadgroup]]) {
    uint width = 256, stride = width + 4, head = group.y, column = group.x * 32 + lane;
    partial += size_t(head) * blocks * stride;
    threadgroup float maxima[16], masses[16], sums[16][32];
    float high = -INFINITY;
    for (uint i = lane + simd * 32; i < blocks; i += 512)
        high = max(high, partial[i * stride + width]);
    high = simd_max(high);
    if (!lane)
        maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high = simd_max(maxima[lane & 15]);
    if (high == -INFINITY)
        high = 0;
    float acc = 0, mass = 0;
    for (uint i = simd; i < blocks; i += 16) {
        float weight = fast::exp2(partial[i * stride + width] - high);
        mass = fma(weight, partial[i * stride + width + 1], mass);
        if (column < width && weight != 0)
            acc = fma(weight, partial[i * stride + column], acc);
    }
    if (!lane)
        masses[simd] = mass;
    sums[simd][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd || column >= width)
        return;
    mass = 0;
    acc = 0;
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        mass += masses[i];
        acc += sums[i][lane];
    }
    write_value(out, size_t(head) * width + column, mass > 0 ? acc / mass : 0);
}

#else
#include "common.h"
REDWOOD_METAL_LIBRARY(redwood_metal_indexed_attention);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Attention *p = parameters;
    if (!p->kv_heads || p->length < 2048 || p->length < p->queries || p->groups != p->length / 4 ||
        p->queries > UINT32_MAX / p->groups || p->queries > UINT32_MAX / 2048 / p->kv_heads ||
        p->length > UINT32_MAX / 256 / p->kv_heads)
        return REDWOOD_ERROR;
    outputs[0] = inputs[0] = (size_t)p->queries * 2048 * p->kv_heads * 2;
    inputs[1] = inputs[2] = (size_t)p->length * 256 * p->kv_heads * 2;
    inputs[3] = (size_t)p->queries * p->groups * 4;

    // Reserve space for decode even when the allocation was sized for prefill.
    *scratch = ((size_t)p->queries * 516 + (size_t)129 * p->kv_heads * 8 * 260) * 4;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_indexed_attention(void *const *outputs, const void *const *inputs,
                                                             void *scratch, const void *parameters,
                                                             const RedwoodKernelContext *context) {
    const Attention *p = parameters;
    if (!p->queries)
        return REDWOOD_OK;
    const uint32_t shape[4] = {p->length, p->groups, p->queries, 0};
    const RedwoodMetalBinding select[] = {{inputs[3], 0}, {scratch, 0}, {shape, sizeof(shape)}};
    const RedwoodMetalGrid rows = {{p->queries * 512, 1, 1}, {512, 1, 1}};
    RedwoodStatus status =
        REDWOOD_METAL_DISPATCH(context, redwood_metal_indexed_attention, "group_mask", select, rows);
    if (status != REDWOOD_OK)
        return status;

    uint32_t blocks = p->queries == 1 ? (p->length + 63) / 64 : 0;
    if (blocks > 129)
        blocks = 129;
    void *partial = (uint32_t *)scratch + 516;
    const RedwoodMetalBinding data[] = {
        {inputs[0], 0},  {inputs[1], 0},           {inputs[2], 0}, {scratch, 0}, {blocks ? partial : outputs[0], 0},
        {p, sizeof(*p)}, {&blocks, sizeof(blocks)}};
    const RedwoodMetalGrid grid = {{32 * (blocks ? blocks : p->queries), p->kv_heads, 1}, {32, 1, 1}};
    status = REDWOOD_METAL_DISPATCH(context, redwood_metal_indexed_attention, blocks ? "d_compact" : "compact", data,
                                    grid);
    if (status != REDWOOD_OK || !blocks)
        return status;
    const RedwoodMetalBinding reduce[] = {{partial, 0}, {outputs[0], 0}, {p, sizeof(*p)}, {&blocks, sizeof(blocks)}};
    const RedwoodMetalGrid merge = {{8 * 512, p->kv_heads * 8, 1}, {512, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_indexed_attention, "merge", reduce, merge);
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_indexed_attention_parameters(void) {
    static const RedwoodParameter fields[] = {{"queries", "uint32_t", offsetof(Attention, queries), NULL},
                                              {"length", "uint32_t", offsetof(Attention, length), NULL},
                                              {"groups", "uint32_t", offsetof(Attention, groups), NULL},
                                              {"kv_heads", "uint32_t", offsetof(Attention, kv_heads), NULL}};
    static const size_t inputs[] = {2, 2, 2, 4}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Attention), REDWOOD_ALIGNOF(Attention), 4, fields, 4, 1, requirements, NULL, inputs, outputs, 16};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_indexed_attention_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

REDWOOD_KERNEL const char *redwood_metal_indexed_attention_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def block_mask(scores: Tensor, keys: Tensor) -> Tensor:\n"
           "    n = Dim(scores, 0)\n"
           "    total = Dim(keys, 0)\n"
           "    groups = FloorDiv(total, 4)\n"
           "    pos = Add(Iota(n), Sub(total, n))\n"
           "    complete = Reshape(FloorDiv(Add(pos, 1), 4), (-1, 1))\n"
           "    valid = Compare(Iota(groups), complete, predicate=\"lt\")\n"
           "    _, ids = TopK(Select(valid, scores, float(\"-inf\")), k=512, rank=2)\n"
           "    written = Add(ids, Reshape(Mul(Iota(n), groups), (-1, 1)))\n"
           "    active = Scatter(\n"
           "        Broadcast(Constant(0.0), (Mul(n, groups),)),\n"
           "        indices=Reshape(written, (-1, 1)),\n"
           "        values=Broadcast(Constant(1.0), (Mul(n, 512),)),\n"
           "    )\n"
           "    group = Reshape(active, (n, groups))\n"
           "    allowed = Select(Compare(Iota(groups), complete, predicate=\"ge\"), 1.0, group)\n"
           "    all_groups = Concat((allowed, Broadcast(Constant(1.0), (n, 1))), axis=1, rank=2)\n"
           "    visible = Take(all_groups, FloorDiv(Iota(total), 4), axis=1, rank=2)\n"
           "    mask = Select(Compare(visible, 0.0, predicate=\"gt\"), 0.0, float(\"-inf\"))\n"
           "    return mask\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, scores: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, mask=block_mask(scores, k), dtype=\"bf16\"),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k, v, scores = (ctx.inputs[name] for name in (\"q\", \"k\", \"v\", \"scores\"))\n"
           "    for t, dtype, rank in ((q, \"bf16\", 3), (k, \"bf16\", 3), (v, \"bf16\", 3), (scores, \"fp32\", 2)):\n"
           "        if (\n"
           "            t.dtype != dtype\n"
           "            or len(t.shape) != rank\n"
           "            or t.strides\n"
           "            and t.strides != _contiguous_strides(t.shape)\n"
           "        ):\n"
           "            raise ValueError(\"expected contiguous BF16 attention inputs and FP32 scores\")\n"
           "    heads = k.shape[1].value\n"
           "    if (\n"
           "        not heads\n"
           "        or q.shape[1].value != heads * 8\n"
           "        or k.shape != v.shape\n"
           "        or q.shape[2].value != 256\n"
           "        or k.shape[2].value != 256\n"
           "    ):\n"
           "        raise ValueError(\"expected groups of eight 256-wide query heads\")\n"
           "    if scores.shape[0] != q.shape[0]:\n"
           "        raise ValueError(\"incompatible score or cache dimensions\")\n"
           "    return dict(queries=q.shape[0], length=k.shape[0], groups=scores.shape[1], kv_heads=heads)\n";
}
#endif
