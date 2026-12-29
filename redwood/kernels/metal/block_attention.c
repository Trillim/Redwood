typedef struct {
    unsigned int queries, length, heads, kv_heads, width, keep, shift;
    unsigned int blocks, rows, values, q_token, q_head, q_channel, kv_half;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Select complete blocks only. The unfinished causal tail is always kept.
template<uint per_thread>
kernel void select_blocks(
    device const float *scores [[buffer(0)]], device uint *selected [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], uint query [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint complete = (p.length - p.queries + query + 1) >> p.shift;
    selected += query * (p.keep + 1);
    uint first = 0;
    // Bias IEEE bits into ascending integer order, with one key for both zeros.
    uint base = tid * per_thread;
    uint keys[per_thread] = {};
    for (uint i = 0; i < per_thread; ++i) {
        if (base + i < complete) {
            uint bits = as_type<uint>(scores[ulong(query) * p.blocks + base + i]);
            if ((bits & 0x7fffffffu) > 0x7f800000u) first = base + i + 1;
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
    uint size = complete - first;
    if (!tid) selected[p.keep] = min(size, p.keep);
    if (size <= p.keep) {
        for (uint i = tid; i < size; i += 512) selected[i] = first + i;
        return;
    }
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
        if (keys[i] > threshold || (tie && skip < needed)) selected[out++] = base + i;
        skip += tie;
    }
}

template [[host_name("select_short")]] kernel decltype(select_blocks<16>) select_blocks<16>;
template [[host_name("select_long")]] kernel decltype(select_blocks<64>) select_blocks<64>;

static inline uint lookup(device const uint *selected, uint kept, uint end, uint pos, uint shift) {
    uint block = pos >> shift;
    uint id = block < kept ? selected[block] : end >> shift;
    return min((id << shift) + (pos & ((1u << shift) - 1)), end - 1);
}

// Each of eight SIMD groups owns a channel slice for eight heads sharing KV rows.
template<uint width, typename KV>
kernel void attend(
    device const float *q [[buffer(0)]], device const KV *k [[buffer(1)]],
    device const KV *v [[buffer(2)]], device uint *scratch [[buffer(3)]],
    device float *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    constant uint &parts [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint splits = 8, columns = width / splits;
    // Alternating pages lets the next tile start before every group finishes reading.
    threadgroup float2 staging[2][32 * splits];
    uint page = 0;
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint ratio = p.heads / p.kv_heads;
    uint per_kv = (ratio + 7) / 8;
    uint kv = group.y / per_kv, offset = group.y % per_kv * 8 + row;
    uint head = kv * ratio + min(offset, ratio - 1);
    uint query = group.z, end = p.length - p.queries + query + 1;
    auto selected = scratch + query * (p.keep + 1);
    uint kept = selected[p.keep];
    uint count = (kept << p.shift) + (end & ((1u << p.shift) - 1));
    uint dst = (query * p.heads + head) * width;
    q += query * p.q_token + head * p.q_head + (col + sg * columns) * p.q_channel;
    simdgroup_float8x8 queries[columns / 8], acc[columns / 8];
    #pragma unroll
    for (uint i = 0; i < columns / 8; ++i) {
        queries[i].thread_elements()[0] = q[i * 8 * p.q_channel];
        queries[i].thread_elements()[1] = q[(i * 8 + 1) * p.q_channel];
        acc[i] = simdgroup_float8x8(0);
    }
    float high = -INFINITY, mass = 0;
    float scale = 1.44269504089f / sqrt(float(width));
    for (uint token = group.x * 8; token < count; token += parts * 8) {
        uint x = lookup(selected, kept, end, token + col, p.shift);
        uint y = lookup(selected, kept, end, token + col + 1, p.shift);
        uint z = lookup(selected, kept, end, token + row, p.shift);
        auto k0 = k + (x * p.kv_heads + kv) * width + sg * columns + row;
        auto k1 = k + (y * p.kv_heads + kv) * width + sg * columns + row;
        auto value = v + (z * p.kv_heads + kv) * width + sg * columns + col;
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
    if (offset >= ratio) return;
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

template [[host_name("attend64_float")]] kernel decltype(attend<64, float>) attend<64, float>;
template [[host_name("attend128_float")]] kernel decltype(attend<128, float>) attend<128, float>;
template [[host_name("attend256_float")]] kernel decltype(attend<256, float>) attend<256, float>;
template [[host_name("attend64_half")]] kernel decltype(attend<64, half>) attend<64, half>;
template [[host_name("attend128_half")]] kernel decltype(attend<128, half>) attend<128, half>;
template [[host_name("attend256_half")]] kernel decltype(attend<256, half>) attend<256, half>;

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

REDWOOD_METAL_LIBRARY(redwood_metal_block_attention);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->kv_heads || !p->heads || p->heads > 1024 || p->heads % p->kv_heads ||
        !p->keep || p->keep > 2048 || p->kv_half > 1 || p->shift > 8 || p->queries > p->length ||
        p->length > (32768u << p->shift) || p->blocks != (p->length + (1u << p->shift) - 1) >> p->shift ||
        (size_t)p->queries * (p->keep + 1) > UINT32_MAX ||
        p->queries != p->rows || p->values != p->length || p->length > UINT32_MAX / p->heads / 256 ||
        (p->width != 64 && p->width != 128 && p->width != 256)) return REDWOOD_ERROR;
    const size_t shape[] = {p->queries, p->heads, p->width};
    const size_t stride[] = {p->q_token, p->q_head, p->q_channel};
    size_t span;
    if (!redwood_span(3, shape, stride, &span) || span > UINT32_MAX) return REDWOOD_ERROR;
    inputs[0] = span * sizeof(float);
    outputs[0] = p->queries * p->heads * p->width * sizeof(float);
    inputs[1] = inputs[2] = p->length * p->kv_heads * p->width * (p->kv_half ? sizeof(uint16_t) : sizeof(float));
    inputs[3] = (size_t)p->rows * p->blocks * sizeof(float);
    *scratch = ((size_t)p->queries * (p->keep + 1) + 256 * p->heads * (p->width + 4)) * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_block_attention(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->queries) return REDWOOD_OK;
    const RedwoodMetalBinding pick[] = {{inputs[3], 0}, {scratch, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid rows = {{p->queries * 512ULL, 1, 1}, {512, 1, 1}};
    const char *selector = p->blocks <= 8192 ? "select_short" : "select_long";
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_block_attention, selector, pick, rows);
    if (status != REDWOOD_OK) return status;
    // Divide a fixed partial-result budget among short query batches.
    uint32_t parts = p->queries < 128 ? 256 / p->queries : 1;
    if (parts > 64) parts = 64;
    if (parts > (p->length + 7) / 8) parts = (p->length + 7) / 8;
    uint32_t groups = p->kv_heads * ((p->heads / p->kv_heads + 7) / 8);
    const RedwoodMetalBinding b[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {scratch, 0},
        {outputs[0], 0}, {p, sizeof(*p)}, {&parts, sizeof(parts)}
    };
    const RedwoodMetalGrid grid = {{parts * 256, groups, p->queries}, {256, 1, 1}};
    const char *entry = p->kv_half
        ? (p->width == 64 ? "attend64_half" : p->width == 128 ? "attend128_half" : "attend256_half")
        : (p->width == 64 ? "attend64_float" : p->width == 128 ? "attend128_float" : "attend256_float");
    status = REDWOOD_METAL_DISPATCH(context, redwood_metal_block_attention, entry, b, grid);
    if (status != REDWOOD_OK || parts == 1) return status;
    const RedwoodMetalBinding merge[] = {b[3], b[4], b[5], b[6]};
    const RedwoodMetalGrid reduce = {{p->width * 8, p->queries * p->heads, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_block_attention, "merge", merge, reduce);
}

REDWOOD_KERNEL const char *redwood_metal_block_attention_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "@Construct\n"
           "def _block_attention(q: Tensor, k: Tensor, v: Tensor, scores: Tensor, *, block: int, keep: int) -> tuple[Tensor, ...]:\n"
           "    rows, length = Dim(q, 0), Dim(k, 0)\n"
           "    end = Add(Iota(rows), Add(Sub(length, rows), 1))\n"
           "    complete = Reshape(FloorDiv(end, block), (-1, 1))\n"
           "    visible = Compare(Iota(Dim(scores, 1)), complete, predicate=\"lt\")\n"
           "    ranked = Select(visible, scores, float(\"-inf\"))\n"
           "    padded = Concat((ranked, Broadcast(Constant(float(\"-inf\")), (rows, keep))), axis=1, rank=2)\n"
           "    _, winners = TopK(padded, k=keep, rank=2)\n"
           "    offsets = Reshape(Mul(Iota(rows), Dim(padded, 1)), (-1, 1))\n"
           "    indices = Reshape(Add(winners, offsets), (-1, 1))\n"
           "    mask = Select(visible, float(\"-inf\"), 0.0)\n"
           "    mask = Concat((mask, Broadcast(Constant(0.0), (rows, keep))), axis=1, rank=2)\n"
           "    zeros = Broadcast(Constant(0.0), (Mul(rows, keep),))\n"
           "    flat = Scatter(Reshape(mask, (-1,)), indices=indices, values=zeros)\n"
           "    mask = Take(Reshape(flat, (rows, -1)), FloorDiv(Iota(length), block), axis=1, rank=2)\n"
           "    return (Attention(q, k, v, mask=mask),)\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, scores: Tensor, *, block: int, keep: int) -> tuple[Tensor, ...]:\n"
           "    return _block_attention(q, k, v, scores, block=block, keep=keep)\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k, v, scores = (ctx.inputs[name] for name in ('q', 'k', 'v', 'scores'))\n"
           "    block, keep = ctx.attrs['block'], ctx.attrs['keep']\n"
           "    if (q.dtype != 'fp32' or scores.dtype != 'fp32' or k.dtype != v.dtype or k.dtype not in ('fp16', 'fp32')):\n"
           "        raise ValueError('expected FP32 queries and scores with FP16 or FP32 KV')\n"
           "    if any(x.strides and x.strides != _contiguous_strides(x.shape) for x in (k, v, scores, *ctx.outputs)):\n"
           "        raise ValueError('expected contiguous KV tensors, block scores and output')\n"
           "    if (len(q.shape) != 3 or len(k.shape) != 3 or len(scores.shape) != 2 or\n"
           "        k.shape[1:] != v.shape[1:] or q.shape[2] != k.shape[2] or\n"
           "        q.shape[2].value not in (64, 128, 256) or not 1 <= block <= 256 or block & (block - 1) or\n"
           "        not 1 <= keep <= 2048 or k.maximum_shape[0] is None or k.maximum_shape[0] > block * 32768):\n"
           "        raise ValueError('expected power-of-two blocks and equal head widths')\n"
           "    strides = q.strides or _contiguous_strides(q.shape)\n"
           "    return dict(q_token=strides[0], q_head=strides[1], q_channel=strides[2],\n"
           "                queries=q.shape[0], length=k.shape[0], heads=q.shape[1], kv_heads=k.shape[1],\n"
           "                width=q.shape[2], keep=keep, shift=block.bit_length() - 1,\n"
           "                blocks=scores.shape[1], rows=scores.shape[0], values=v.shape[0], kv_half=int(k.dtype == 'fp16'))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_block_attention_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(queries), FIELD(length), FIELD(heads), FIELD(kv_heads), FIELD(width),
        FIELD(keep), FIELD(shift), FIELD(blocks), FIELD(rows), FIELD(values), FIELD(q_token), FIELD(q_head), FIELD(q_channel), FIELD(kv_half)
    };
#undef FIELD
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_block_attention_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
