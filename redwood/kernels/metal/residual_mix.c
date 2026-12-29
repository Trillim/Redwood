#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, queries, width, blocks;
    float scale;
} Parameters;

#if defined(__METAL_VERSION__)

// Only the latest block needs normalization. Fold its inverse RMS into
// its score and mixing weight so the normalized vector stays implicit.
kernel void residual_mix(
    device const packed_float4 *x [[buffer(0)]],
    device const packed_float4 *queries [[buffer(1)]],
    device const packed_float4 *a [[buffer(2)]], device const packed_float4 *b [[buffer(3)]],
    device const packed_float4 *c [[buffer(4)]], device const packed_float4 *d [[buffer(5)]],
    device packed_float4 *out [[buffer(6)]], constant Parameters &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint n = p.width / 4;
    size_t base = size_t(group.y) * n;
    queries += size_t(group.x) * n;
    device const packed_float4 *rows[] = {x + base, a + base, b + base, c + base, d + base};
    float sums[6] = {};
    for (uint i = tid; i < n; i += 256) {
        float4 q = queries[i];
        float4 v = rows[0][i];
        sums[0] += dot(v, v);
        sums[1] += dot(v, q);
        for (uint j = 1; j <= p.blocks; ++j) sums[j + 1] += dot(float4(rows[j][i]), q);
    }
    threadgroup float partial[6][8], weight[5];
    for (uint j = 0; j < p.blocks + 2; ++j) {
        float s = simd_sum(sums[j]);
        if (!lane) partial[j][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        for (uint j = 0; j < p.blocks + 2; ++j) sums[j] = simd_sum(lane < 8 ? partial[j][lane] : 0.0f);
        float inv = rsqrt(sums[0] / float(p.width) + 1e-6f);
        float score = lane <= p.blocks ? sums[lane + 1] * p.scale : -INFINITY;
        if (!lane) score *= inv;
        float prob = exp(score - simd_max(score));
        prob /= simd_sum(prob);
        if (lane <= p.blocks) weight[lane] = lane ? prob : prob * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out += (size_t(group.y) * p.queries + group.x) * n;
    for (uint i = tid; i < n; i += 256) {
        float4 result = 0;
        for (uint j = 0; j <= p.blocks; ++j) result += float4(rows[j][i]) * weight[j];
        out[i] = packed_float4(result);
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_residual_mix);

static RedwoodStatus requirements(const void *parameters, size_t *in, size_t *out, size_t *scratch) {
    const Parameters *p = parameters;
    if (!isfinite(p->scale) || !p->blocks || p->blocks > 4 || !p->width || p->width % 4 || p->width > UINT32_MAX ||
        p->tokens > UINT32_MAX || p->queries > UINT32_MAX / 256 ||
        p->tokens > SIZE_MAX / 4 / p->width || p->queries > SIZE_MAX / 4 / p->width ||
        (p->queries && p->tokens > SIZE_MAX / 4 / p->width / p->queries)) return REDWOOD_ERROR;
    for (size_t i = 0; i < 6; ++i) in[i] = (i == 1 ? p->queries : p->tokens) * p->width * sizeof(float);
    out[0] = in[0] * p->queries;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_residual_mix(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens || !p->queries) return REDWOOD_OK;
    const RedwoodMetalBinding args[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0}, {inputs[5], 0},
        {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{256 * p->queries, p->tokens, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_residual_mix, "residual_mix", args, grid);
}

REDWOOD_KERNEL const char *redwood_metal_residual_mix_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def mix(x, q, blocks, scale):\n"
           "    bank = Stack((*blocks, RMSNorm(x)), axis=1, rank=2)\n"
           "    scores = Matmul(q, Permute(bank, (0, 2, 1)))\n"
           "    return (Matmul(Softmax(Mul(scores, scale)), bank),)\n"
           "def pattern(x: Tensor, q: Tensor, a: Tensor, *, scale: float) -> tuple[Tensor, ...]:\n"
           "    return mix(x, q, (a,), scale)\n"
           "def two(x: Tensor, q: Tensor, a: Tensor, b: Tensor, *, scale: float) -> tuple[Tensor, ...]:\n"
           "    return mix(x, q, (a, b), scale)\n"
           "def three(x: Tensor, q: Tensor, a: Tensor, b: Tensor, c: Tensor, *, scale: float) -> tuple[Tensor, ...]:\n"
           "    return mix(x, q, (a, b, c), scale)\n"
           "def four(x: Tensor, q: Tensor, a: Tensor, b: Tensor, c: Tensor, d: Tensor, *, scale: float) -> tuple[Tensor, ...]:\n"
           "    return mix(x, q, (a, b, c, d), scale)\n"
           "physical_inputs = ('x','q','a','a','a','a')\n"
           "pattern_variants = {two: ('x','q','a','b','a','a'), three: ('x','q','a','b','c','a'), four: ('x','q','a','b','c','d')}\n"
           "def bind(c):\n"
           "    x, q = c.inputs['x'], c.inputs['q']\n"
           "    if len(x.shape) != 2 or len(q.shape) != 2 or q.shape[1] != x.shape[1]:\n"
           "        raise ValueError('expected queries and blocks of matching width')\n"
           "    for name, t in c.inputs.items():\n"
           "        if t.dtype != 'fp32' or (name != 'q' and t.shape != x.shape):\n"
           "            raise ValueError('expected FP32 residual blocks and queries')\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous rows')\n"
           "    out = c.outputs[0]\n"
           "    if out.dtype != 'fp32' or out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('expected contiguous FP32 mixtures')\n"
           "    if not x.shape[1].value or x.shape[1].value % 4:\n"
           "        raise ValueError('expected width divisible by four')\n"
           "    return dict(tokens=x.shape[0], queries=q.shape[0], width=x.shape[1],\n"
           "                blocks=len(c.inputs)-2, scale=c.attrs['scale'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_residual_mix_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"queries", "size_t", offsetof(Parameters, queries), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"blocks", "size_t", offsetof(Parameters, blocks), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 6, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_residual_mix_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
