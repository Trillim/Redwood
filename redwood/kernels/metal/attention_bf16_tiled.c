#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t queries, length, heads;
} Parameters;

#if defined(__METAL_VERSION__)

using BF = simdgroup_matrix<bfloat, 8, 8>;
using F = simdgroup_float8x8;
#define HEAD(f) f(0) f(1) f(2) f(3) f(4) f(5) f(6) f(7) f(8) f(9) f(10) f(11) f(12) f(13) f(14) f(15)
#define FOUR(f) f(0) f(1) f(2) f(3)

// Put each head in a contiguous run so neighboring query groups reuse its keys and values.
kernel void pack(device const bfloat4 *k [[buffer(0)]], device const bfloat4 *v [[buffer(1)]],
                 device bfloat *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                 uint2 id [[thread_position_in_grid]]) {
    uint t = id.x / 32, c = id.x % 32, n = (p.length + 31) / 32 * 32;
    uint index = (min(t, uint(p.length) - 1) * p.heads + id.y) * 32 + c;
    uint base = id.y * n * 256;
    bfloat4 key = k[index];
    reinterpret_cast<device bfloat4 *>(out + base)[t * 32 + c] = key;
    reinterpret_cast<device bfloat4 *>(out + base + n * 128)[t * 32 + c] = v[index];
}

kernel void attention(device const bfloat2 *q [[buffer(0)]], device const bfloat *kv [[buffer(1)]],
                      device bfloat2 *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    uint n = (p.length + 31) / 32 * 32;
    auto keys = kv + group.y * 256 * n;
    auto values = keys + n * 128;
    uint stride = p.heads * 128, base = group.y * 128, length = p.length;
    uint row = group.x * 32 + tid / 32 * 8 + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint offset = (min(row, uint(p.queries) - 1) * stride + base + col) / 2;
    BF query[16];
    F acc[16];
#define INIT(i)                                                                                                   \
    {                                                                                                             \
        bfloat2 x = q[offset + i * 4];                                                                            \
        query[i].thread_elements()[0] = x.x;                                                                      \
        query[i].thread_elements()[1] = x.y;                                                                      \
        acc[i] = F(0);                                                                                            \
    }
    HEAD(INIT)
#undef INIT
    float high = -INFINITY, mass = 0;
    for (uint start = 0; start < length; start += 32) {
        F scores[4] = {F(0), F(0), F(0), F(0)};
#define DOT(j)                                                                                                    \
    {                                                                                                             \
        BF key;                                                                                                   \
        simdgroup_load(key, keys + start * 128 + j * 1024 + channel, 128, ulong2(0), true);                       \
        simdgroup_multiply_accumulate(scores[j], x, key, scores[j]);                                              \
    }
#define SCORE(i)                                                                                                  \
    {                                                                                                             \
        constexpr uint channel = i * 8;                                                                           \
        BF x = query[i];                                                                                          \
        FOUR(DOT)                                                                                                 \
    }
        HEAD(SCORE)
#undef SCORE
#undef DOT
        float next = high;
#define MAXIMUM(i)                                                                                                \
    {                                                                                                             \
        thread auto &a = scores[i].thread_elements();                                                             \
        uint j = start + i * 8 + col;                                                                             \
        a[0] = j < length ? a[0] * (1.44269504089f / sqrt(128.f)) : -INFINITY;                                    \
        a[1] = j + 1 < length ? a[1] * (1.44269504089f / sqrt(128.f)) : -INFINITY;                                \
        next = max(next, max(a[0], a[1]));                                                                        \
    }
        FOUR(MAXIMUM)
#undef MAXIMUM
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(8)));
        float old = fast::exp2(high - next);
        high = next;
        mass *= old;
#define SOFTMAX(i)                                                                                                \
    {                                                                                                             \
        thread auto &a = scores[i].thread_elements();                                                             \
        a[0] = fast::exp2(a[0] - high);                                                                           \
        a[1] = fast::exp2(a[1] - high);                                                                           \
        mass += a[0] + a[1];                                                                                      \
    }
        FOUR(SOFTMAX)
#undef SOFTMAX
#define UPDATE(j)                                                                                                 \
    {                                                                                                             \
        BF value;                                                                                                 \
        simdgroup_load(value, values + start * 128 + j * 1024 + channel, 128);                                    \
        simdgroup_multiply_accumulate(result, scores[j], value, result);                                          \
    }
#define BLEND(i)                                                                                                  \
    {                                                                                                             \
        constexpr uint channel = i * 8;                                                                           \
        F result = acc[i];                                                                                        \
        result.thread_elements()[0] *= old;                                                                       \
        result.thread_elements()[1] *= old;                                                                       \
        FOUR(UPDATE)                                                                                              \
        acc[i] = result;                                                                                          \
    }
        HEAD(BLEND)
#undef BLEND
#undef UPDATE
    }
    mass += simd_shuffle_xor(mass, ushort(1));
    mass += simd_shuffle_xor(mass, ushort(8));
    if (row >= p.queries) {
        return;
    }
#define WRITE(i)                                                                                                  \
    {                                                                                                             \
        thread auto &a = acc[i].thread_elements();                                                                \
        out[offset + 4 * i] = bfloat2(float2(a[0], a[1]) / mass);                                                 \
    }
    HEAD(WRITE)
#undef WRITE
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_attention_bf16_tiled);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || p->heads > 256 || !p->length || p->length > 65536 || p->queries > 65536 ||
        ((p->length + 31) / 32 * 32) * p->heads > UINT32_MAX / 256) {
        return REDWOOD_ERROR;
    }
    outputs[0] = inputs[0] = p->queries * p->heads * 128 * 2;
    inputs[1] = inputs[2] = p->length * p->heads * 128 * 2;
    *scratch = 2 * ((p->length + 31) / 32 * 32) * p->heads * 128 * 2;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_attention_bf16_tiled(void *const *outputs, const void *const *inputs,
                                                                void *scratch, const void *parameters,
                                                                const RedwoodKernelContext *context) {
    const Parameters *p = parameters;

    if (!p->queries) {
        return REDWOOD_OK;
    }
    const RedwoodMetalBinding pack[] = {{inputs[1], 0}, {inputs[2], 0}, {scratch, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid copy = {{32 * ((p->length + 31) / 32 * 32), p->heads, 1}, {32, 1, 1}};
    RedwoodStatus s = REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bf16_tiled, "pack", pack, copy);
    if (s != REDWOOD_OK) {
        return s;
    }
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {scratch, 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{(p->queries + 31) / 32 * 128, p->heads, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bf16_tiled, "attention", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_attention_bf16_tiled_rdl(void) {
    return "from redwood.rdl import Attention, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=False, dtype='bf16'),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    q, k, v = (c.inputs[n] for n in ('q', 'k', 'v'))\n"
           "    if (\n"
           "        len(q.shape) != 3\n"
           "        or len(k.shape) != 3\n"
           "        or q.shape[2].value != 128\n"
           "        or k.shape[1:] != q.shape[1:]\n"
           "        or k.shape != v.shape\n"
           "    ):\n"
           "        raise ValueError('requires 128-channel heads')\n"
           "    for t in (q, k, v, c.outputs[0]):\n"
           "        if t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous BF16')\n"
           "    return dict(queries=q.shape[0], length=k.shape[0], heads=q.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_attention_bf16_tiled_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"queries", "size_t", offsetof(Parameters, queries), NULL},
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
    };
    static const size_t inputs[] = {4, 8, 8}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  8};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_attention_bf16_tiled_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
