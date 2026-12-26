typedef struct {
    unsigned int queries, length, values, heads, kv, window, full;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

using BF = simdgroup_matrix<bfloat, 8, 8>;
using F = simdgroup_float8x8;

// Use the smallest power of two that covers all visible keys.
static inline int value_shift(constant Parameters &p) {
    uint length = p.full ? p.length : min(p.length, p.window);
    return 32 - clz(length - 1);
}

static inline bfloat gated(float value, bfloat gate, constant Parameters &p) {
    float e = precise::exp(-abs(float(gate)));
    float x = value * ((float(gate) >= 0 ? 1.f : e) / (1.f + e));
    return bfloat(ldexp(x, value_shift(p)));
}

static inline bfloat4 load_four(device const bfloat *data) {
    return as_type<bfloat4>(ushort4(*reinterpret_cast<device const packed_ushort4 *>(data)));
}

template <bool shared, uint groups = 1>
kernel void attention(
    device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
    device const bfloat *v [[buffer(2)]], device const bfloat *rel [[buffer(3)]],
    device const bfloat *sinks [[buffer(4)]], device const bfloat *gate [[buffer(5)]],
    device bfloat *out [[buffer(6)]], device float *partial [[buffer(7)]],
    constant Parameters &p [[buffer(8)]], constant uint &splits [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint blocks = shared ? 0 : splits;
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint ratio = p.heads / p.kv;
    // SIMD groups share a padded 32-key tile. Split decode shares KV across heads.
    constexpr uint tiles = shared ? 4 : 2;
    constexpr uint pitch = 128 + 8;
    threadgroup bfloat4 staged_k[shared ? tiles * 8 * pitch / 4 : 1];
    threadgroup bfloat4 staged_v[shared ? tiles * 8 * pitch / 4 : 1];
    uint start = blocks ? 0 : 8 * groups * group.x;
    uint query = blocks ? 0 : min(start + simd * 8 + row, p.queries - 1);
    uint kv = blocks ? group.y : group.y / ratio;
    uint head = blocks ? kv * ratio + min(8 * group.z + row, ratio - 1) : group.y;
    uint index = query * p.heads + head;
    uint prefix = p.length - p.queries;
    uint end = prefix + query + 1;
    uint first = !p.full && prefix + start + 1 > p.window ? prefix + start + 1 - p.window : 0;
    uint last = min(prefix + start + 8 * groups, p.length);
    if (blocks) {
        uint span = (last - first + blocks - 1) / blocks;
        first += group.x * span;
        last = min(last, first + span);
    }
    BF input[16];
    F acc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        auto offset = index * 128 + i * 8 + col;
        input[i].thread_elements()[0] = q[offset];
        input[i].thread_elements()[1] = q[offset + 1];
        acc[i] = F(0);
    }
    // Include each learned sink once. It contributes no value to the numerator.
    float high = !blocks || !group.x ? float(sinks[index]) : -INFINITY;
    float mass = high == -INFINITY ? 0 : 1;
    // Bound the numerator without rounding small softmax weights to zero.
    float scale = ldexp(1.f, -value_shift(p));
    uint stride = p.kv * 128;
    k += kv * 128;
    v += kv * 128;
    rel += index * p.window;
    for (uint token = first; token < last; token += 8 * tiles) {
        if (shared) {
            #pragma unroll
            for (uint j = simd * 2 + lane / 16; j < 8 * tiles; j += groups * 2) {
                uint offset = min(token + j, last - 1) * stride + lane % 16 * 8;
                uint slot = j * (pitch / 4) + lane % 16 * 2;
                #pragma unroll
                for (uint z = 0; z < 2; ++z) {
                    staged_k[slot + z] = load_four(k + offset + z * 4);
                    staged_v[slot + z] = bfloat4(float4(load_four(v + offset + z * 4)) * scale);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        F scores[tiles];
        #pragma unroll
        for (uint j = 0; j < tiles; ++j) scores[j] = F(0);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            #pragma unroll
            for (uint j = 0; j < tiles; ++j) {
                BF keys;
                if (shared) {
                    auto tile = reinterpret_cast<threadgroup bfloat *>(staged_k) + j * 8 * pitch + i * 8;
                    simdgroup_load(keys, tile, pitch, ulong2(0), true);
                } else {
                    auto offset = min(token + 8 * j + col, last - 1) * stride + i * 8 + row;
                    keys.thread_elements()[0] = k[offset];
                    keys.thread_elements()[1] = k[min(token + 8 * j + col + 1, last - 1) * stride + i * 8 + row];
                }
                simdgroup_multiply_accumulate(scores[j], input[i], keys, scores[j]);
            }
        }
        float next = high;
        // Only tiles crossing the causal or relative window boundary need a per-key mask.
        if (shared && end >= token + 8 * tiles && end - token <= p.window) {
            #pragma unroll
            for (uint j = 0; j < tiles; ++j) {
                uint distance = end - 2 - token - col - j * 8;
                auto pair = *reinterpret_cast<device const packed_ushort2 *>(rel + distance);
                float2 bias = float2(as_type<bfloat2>(ushort2(pair))).yx;
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    float score = scores[j].thread_elements()[i] * rsqrt(128.f) + bias[i];
                    next = max(next, score);
                    scores[j].thread_elements()[i] = score;
                }
            }
        } else if (shared && p.full && end > p.window && end - p.window >= token + 8 * tiles) {
            #pragma unroll
            for (uint i = 0; i < 2 * tiles; ++i) {
                float score = scores[i / 2].thread_elements()[i % 2] * rsqrt(128.f);
                next = max(next, score);
                scores[i / 2].thread_elements()[i % 2] = score;
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 2 * tiles; ++i) {
                uint key = token + col + (i / 2) * 8 + i % 2;
                uint distance = end - 1 - key;
                float score = -INFINITY;
                if (key < min(end, last) && (p.full || distance < p.window)) {
                    float bias = distance < p.window ? float(rel[distance]) : 0;
                    score = scores[i / 2].thread_elements()[i % 2] * rsqrt(128.f) + bias;
                }
                next = max(next, score);
                scores[i / 2].thread_elements()[i % 2] = score;
            }
        }
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(8)));
        float pivot = next == -INFINITY ? 0 : next;
        float old = fast::exp(high - pivot);
        high = next;
        float sum = 0;
        #pragma unroll
        for (uint i = 0; i < 2 * tiles; ++i) {
            float w = fast::exp(scores[i / 2].thread_elements()[i % 2] - pivot);
            scores[i / 2].thread_elements()[i % 2] = w;
            sum += w;
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        mass = mass * old + sum;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            acc[i].thread_elements()[0] *= old;
            acc[i].thread_elements()[1] *= old;
            #pragma unroll
            for (uint j = 0; j < tiles; ++j) {
                BF values;
                if (shared) {
                    auto tile = reinterpret_cast<threadgroup bfloat *>(staged_v) + j * 8 * pitch + i * 8;
                    simdgroup_load(values, tile, pitch);
                } else {
                    auto offset = min(token + 8 * j + row, last - 1) * stride + i * 8 + col;
                    values.thread_elements()[0] = bfloat(float(v[offset]) * scale);
                    values.thread_elements()[1] = bfloat(float(v[offset + 1]) * scale);
                }
                simdgroup_multiply_accumulate(acc[i], scores[j], values, acc[i]);
            }
        }
        if (shared) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (blocks) {
        if (8 * group.z + row >= ratio) return;
        partial += (head * blocks + group.x) * 132;
        if (!col) {
            partial[128] = high;
            partial[129] = mass;
        }
    } else if (start + simd * 8 + row >= p.queries) return;
    #pragma unroll
    for (uint i = 0; i < 32; ++i) {
        float x = acc[i / 2].thread_elements()[i % 2];
        uint d = i / 2 * 8 + col + i % 2;
        uint offset = index * 128 + d;
        if (blocks) partial[d] = x;
        else out[offset] = gated(x / (mass > 0 ? mass : 1), gate[offset], p);
    }
}

template [[host_name("attention")]] kernel decltype(attention<false>) attention<false>;
template [[host_name("prefill")]] kernel decltype(attention<true, 4>) attention<true, 4>;
template [[host_name("wide")]] kernel decltype(attention<true, 8>) attention<true, 8>;

kernel void merge(
    device const float *partial [[buffer(0)]], device const bfloat *gate [[buffer(1)]],
    device bfloat *out [[buffer(2)]], constant uint &blocks [[buffer(3)]], constant Parameters &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    partial += group.y * blocks * 132;
    float high = -INFINITY;
    for (uint i = lane; i < blocks; i += 32) high = max(high, partial[i * 132 + 128]);
    high = simd_max(high);
    if (high == -INFINITY) high = 0;
    uint d = group.x * 32 + lane;
    float acc = 0, mass = 0;
    #pragma unroll 16
    for (uint i = 0; i < blocks; ++i) {
        float weight = fast::exp(partial[i * 132 + 128] - high);
        mass += weight * partial[i * 132 + 129];
        acc += weight * partial[i * 132 + d];
    }
    uint offset = group.y * 128 + d;
    out[offset] = gated(acc / (mass > 0 ? mass : 1), gate[offset], p);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gated_relative_attention_bf16);

static uint32_t block_count(const Parameters *p) {
    uint32_t n = !p->full && p->window < p->length ? p->window : p->length;
    if (n < 128) return 0;
    // Widen splits to bound merge work. Keep scratch monotone across thresholds.
    if (n <= 1024) return (n + 31) / 32;
    if (n <= 2048) return 32;
    if (n <= 8192) return (n + 63) / 64;
    if (n <= 16384) return 128;
    return n >= 65536 ? 512 : (n + 127) / 128;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->kv || !p->heads || p->heads % p->kv || !p->window || p->full > 1 ||
        p->length < p->queries || p->values != p->length ||
        p->length > UINT32_MAX / p->kv / 128 || p->queries > UINT32_MAX / p->heads / 128 ||
        p->queries > UINT32_MAX / p->heads / p->window || p->heads > UINT32_MAX / 512 / 132) {
        return REDWOOD_ERROR;
    }
    size_t rows = (size_t)p->queries * p->heads;
    inputs[0] = inputs[5] = outputs[0] = rows * 128 * 2;
    inputs[1] = inputs[2] = (size_t)p->length * p->kv * 128 * 2;
    inputs[3] = rows * p->window * 2;
    inputs[4] = rows * 2;
    *scratch = (size_t)block_count(p) * p->heads * 132 * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_relative_attention_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->queries) return REDWOOD_OK;
    uint32_t blocks = p->queries == 1 ? block_count(p) : 0;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {inputs[5], 0}, {outputs[0], 0}, {blocks ? scratch : outputs[0], 0}, {p, sizeof(*p)}, {&blocks, sizeof(blocks)}
    };
    if (p->queries >= 32) {
        // Reuse each tile across more queries for long global reads.
        const bool wide = p->full && p->queries >= 64 && p->length > p->window;
        const uint32_t rows = wide ? 64 : 32, threads = rows * 4;
        const RedwoodMetalGrid prefill = {
            {threads * ((p->queries + rows - 1) / rows), p->heads, 1}, {threads, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(
            context, redwood_metal_gated_relative_attention_bf16, wide ? "wide" : "prefill", bindings, prefill
        );
    }
    const RedwoodMetalGrid grid = {
        {32 * (blocks ? blocks : (p->queries + 7) / 8), blocks ? p->kv : p->heads,
         blocks ? (p->heads / p->kv + 7) / 8 : 1}, {32, 1, 1}
    };
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(
        context, redwood_metal_gated_relative_attention_bf16, "attention", bindings, grid
    );
    if (status != REDWOOD_OK || !blocks) return status;
    const RedwoodMetalBinding merge[] = {{scratch, 0}, {inputs[5], 0}, {outputs[0], 0}, {&blocks, sizeof(blocks)}, {p, sizeof(*p)}};
    const RedwoodMetalGrid reduce = {{128, p->heads, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_relative_attention_bf16, "merge", merge, reduce);
}

REDWOOD_KERNEL const char *redwood_metal_gated_relative_attention_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('q', 'k', 'v', 'rel', 'sinks', 'gate')\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, rel: Tensor, sinks: Tensor, gate: Tensor,\n"
           "            *, heads: int, kv: int, dim: int, window: int, full: bool) -> tuple[Tensor, ...]:\n"
           "    length, count = Dim(k, 0), Dim(q, 0)\n"
           "    position = Add(Iota(count), Sub(length, count))\n"
           "    distance = Sub(Reshape(position, (-1, 1)), Iota(length))\n"
           "    near = Compare(distance, window, predicate=\"lt\")\n"
           "    causal = Compare(distance, 0, predicate=\"ge\")\n"
           "    local = Select(near, causal, False)\n"
           "    offsets = Add(distance, Reshape(Mul(Iota(count), window), (-1, 1)))\n"
           "    profiles = Reshape(Permute(rel, (0, 2, 1)), (-1, heads))\n"
           "    bias = Gather(profiles, indices=Reshape(offsets, (count, length, 1)), mask=local)\n"
           "    bias = Permute(bias, (2, 0, 1))\n"
           "    grouped = Permute(Reshape(q, (count, kv, heads // kv, dim)), (1, 2, 0, 3))\n"
           "    kt = Reshape(Permute(k, (1, 2, 0)), (kv, 1, dim, length))\n"
           "    scores = Reshape(Matmul(Cast(grouped, \"fp32\"), kt), (heads, count, length))\n"
           "    scores = Add(Mul(scores, dim ** -0.5), bias)\n"
           "    scores = Select(causal if full else local, scores, float(\"-inf\"))\n"
           "    sinks = Permute(sinks, (1, 0))\n"
           "    probs = Softmax(scores, sinks=Reshape(sinks, (heads, count, 1)))\n"
           "    probs = Reshape(probs, (kv, heads // kv, count, length))\n"
           "    vt = Reshape(Permute(v, (1, 0, 2)), (kv, 1, length, dim))\n"
           "    context = Permute(Matmul(probs, vt), (2, 0, 1, 3))\n"
           "    gated = Mul(Reshape(context, (count, heads * dim)), Sigmoid(Cast(gate, \"fp32\")))\n"
           "    return (Cast(gated, 'bf16'),)\n"
           "\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    q, k, v, rel, sinks, gate = inputs\n"
           "    heads, kv, dim, window = (c.attrs[name] for name in ('heads', 'kv', 'dim', 'window'))\n"
           "    if dim != 128 or not kv or not heads or heads % kv or not window:\n"
           "        raise ValueError('expected grouped attention with 128 channels')\n"
           "    if any(t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape)\n"
           "           for t in (*inputs, c.outputs[0])):\n"
           "        raise ValueError('expected contiguous BF16 inputs and output')\n"
           "    if tuple(len(t.shape) for t in inputs) != (3, 3, 3, 3, 2, 2):\n"
           "        raise ValueError('expected token-major attention inputs')\n"
           "    if any(tuple(d.value for d in t.shape[1:]) != shape for t, shape in zip(\n"
           "            inputs, ((heads, dim), (kv, dim), (kv, dim), (heads, window), (heads,), (heads * dim,)))):\n"
           "        raise ValueError('inconsistent head shapes')\n"
           "    if any(t.shape[0] != q.shape[0] for t in (rel, sinks, gate)) or c.outputs[0].shape != gate.shape:\n"
           "        raise ValueError('inconsistent query lengths')\n"
           "    return dict(queries=q.shape[0], length=k.shape[0], values=v.shape[0],\n"
           "                heads=heads, kv=kv, window=window, full=int(c.attrs['full']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_relative_attention_bf16_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(queries), FIELD(length), FIELD(values), FIELD(heads), FIELD(kv), FIELD(window), FIELD(full)
    };
#undef FIELD
    static const size_t inputs[] = {2, 2, 2, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_relative_attention_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
