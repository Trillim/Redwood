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

using F = simdgroup_float8x8;
#define HEAD(f) f(0) f(1) f(2) f(3) f(4) f(5) f(6) f(7)
#define FOUR(f) f(0) f(1) f(2) f(3)

// Put each head in a contiguous run so neighboring query groups reuse its keys and values.
kernel void pack(device const float4 *k [[buffer(0)]], device const float4 *v [[buffer(1)]],
                 device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                 device const float4 *cs [[buffer(4)]], device const float4 *sn [[buffer(5)]],
                 uint2 id [[thread_position_in_grid]]) {
    uint t = id.x / 16, c = id.x % 16, n = (p.length + 31) / 32 * 32;
    uint index = (min(t, uint(p.length) - 1) * p.heads + id.y) * 16 + c;
    uint base = id.y * n * 128;
    uint angle = min(t, uint(p.length) - 1) * 16 + c;
    float4 key = k[index] * cs[angle] + (c < 8 ? -k[index + 8] : k[index - 8]) * sn[angle];
    reinterpret_cast<device float4 *>(out + base)[t * 16 + c] = key;
    reinterpret_cast<device float4 *>(out + base + n * 64)[t * 16 + c] = v[index];
}

kernel void attention(device const float2 *q [[buffer(0)]], device const float *kv [[buffer(1)]],
                      device float2 *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                      device const float2 *cs [[buffer(4)]], device const float2 *sn [[buffer(5)]],
                      uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    uint n = (p.length + 31) / 32 * 32;
    auto keys = kv + group.y * 128 * n;
    auto values = keys + n * 64;
    uint stride = p.heads * 64, base = group.y * 64, length = p.length;
    uint row = group.x * 32 + tid / 32 * 8 + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint offset = (min(row, uint(p.queries) - 1) * stride + base + col) / 2;
    F query[8];
    F acc[8];
#define INIT(i)                                                                                                   \
    {                                                                                                             \
        uint pos = offset + i * 4, angle = min(row, uint(p.queries) - 1) * 32 + i * 4 + col / 2;                  \
        float2 x = q[pos] * cs[angle] + (i < 4 ? -q[pos + 16] : q[pos - 16]) * sn[angle];                         \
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
        F key;                                                                                                    \
        simdgroup_load(key, keys + start * 64 + j * 512 + channel, 64, ulong2(0), true);                          \
        simdgroup_multiply_accumulate(scores[j], x, key, scores[j]);                                              \
    }
#define SCORE(i)                                                                                                  \
    {                                                                                                             \
        constexpr uint channel = i * 8;                                                                           \
        F x = query[i];                                                                                           \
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
        a[0] = j < length ? a[0] * (1.44269504089f / sqrt(64.f)) : -INFINITY;                                     \
        a[1] = j + 1 < length ? a[1] * (1.44269504089f / sqrt(64.f)) : -INFINITY;                                 \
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
        F value;                                                                                                  \
        simdgroup_load(value, values + start * 64 + j * 512 + channel, 64);                                       \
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
        out[offset + 4 * i] = float2(a[0], a[1]) / mass;                                                          \
    }
    HEAD(WRITE)
#undef WRITE
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_rotary_attention_fp32);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->queries != p->length || !p->heads || p->heads > 128 || !p->length || p->length > 65536) {
        return REDWOOD_ERROR;
    }
    outputs[0] = inputs[0] = inputs[1] = inputs[2] = p->length * p->heads * 64 * 4;
    inputs[3] = inputs[4] = p->length * 64 * 4;
    *scratch = ((p->length + 31) / 32 * 32) * p->heads * 128 * 4;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rotary_attention_fp32(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    const RedwoodMetalBinding pack[] = {{inputs[1], 0},  {inputs[2], 0}, {scratch, 0},
                                        {p, sizeof(*p)}, {inputs[3], 0}, {inputs[4], 0}};
    const RedwoodMetalGrid copy = {{16 * ((p->length + 31) / 32 * 32), p->heads, 1}, {64, 1, 1}};
    RedwoodStatus s = REDWOOD_METAL_DISPATCH(context, redwood_metal_rotary_attention_fp32, "pack", pack, copy);
    if (s != REDWOOD_OK) {
        return s;
    }
    const RedwoodMetalBinding b[] = {{inputs[0], 0},  {scratch, 0},   {outputs[0], 0},
                                     {p, sizeof(*p)}, {inputs[3], 0}, {inputs[4], 0}};
    const RedwoodMetalGrid grid = {{(p->queries + 31) / 32 * 128, p->heads, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rotary_attention_fp32, "attention", b, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rotary_attention_fp32_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, cs: Tensor, sn: Tensor) -> tuple[Tensor, ...]:\n"
           "    def rotate(x: Tensor) -> Tensor:\n"
           "        left = Slice(x, axis=2, stop=32, rank=3)\n"
           "        right = Slice(x, axis=2, start=32, rank=3)\n"
           "        y = Concat((Mul(right, -1.0), left), axis=2, rank=3)\n"
           "        return Add(Mul(x, cs), Mul(y, sn))\n"
           "\n"
           "    return (Attention(rotate(q), rotate(k), v, causal=False),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k, v, cs, sn = (ctx.inputs[a] for a in ('q', 'k', 'v', 'cs', 'sn'))\n"
           "    for x in (q, k, v, cs, sn):\n"
           "        if x.dtype != 'fp32' or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('contiguous FP32 required')\n"
           "    n, h, d = (i.value for i in q.shape)\n"
           "    if (\n"
           "        not n\n"
           "        or not h\n"
           "        or h > 128\n"
           "        or n > 65536\n"
           "        or d != 64\n"
           "        or q.shape != k.shape\n"
           "        or v.shape != k.shape\n"
           "        or cs.shape != sn.shape\n"
           "        or tuple(i.value for i in cs.shape) != (n, 1, 64)\n"
           "    ):\n"
           "        raise ValueError('requires equal length and full rotary angles')\n"
           "    return dict(queries=n, length=n, heads=h)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rotary_attention_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"queries", "size_t", offsetof(Parameters, queries), NULL},
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
    };
    static const size_t inputs[] = {8, 16, 16, 16, 16}, outputs[] = {8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 5, 1, requirements, NULL, inputs, outputs, 16};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rotary_attention_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
