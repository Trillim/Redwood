#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, width, start;
    float scale;
} Parameters;

#if defined(__METAL_VERSION__)

// Each pair of queries addresses the same two residual vectors. Write the
// four mixtures to the separate matrices consumed by their controllers.
kernel void messages(
    device const packed_ushort4 *x [[buffer(0)]], device const packed_float4 *block [[buffer(1)]],
    device const packed_float4 *left [[buffer(2)]], device const packed_float4 *right [[buffer(3)]],
    device packed_float4 *a [[buffer(4)]], device packed_float4 *b [[buffer(5)]],
    device packed_float4 *c [[buffer(6)]], device packed_float4 *d [[buffer(7)]],
    constant Parameters &p [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint n = p.width / 4;
    auto query = (group.x < 2 ? left : right) + (p.start + (group.x & 1)) * n;
    auto out = group.x == 0 ? a : group.x == 1 ? b : group.x == 2 ? c : d;
    size_t base = size_t(group.y) * n;
    float length = 0, current = 0, previous = 0;
    for (uint i = tid; i < n; i += 256) {
        float4 v = as_type<float4>(uint4(x[base + i]) << 16), q = query[i];
        length += dot(v, v);
        current += dot(v, q);
        previous += dot(float4(block[base + i]), q);
    }
    threadgroup float3 partial[8];
    float3 sums = simd_sum(float3(length, current, previous));
    if (!lane) partial[sg] = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sums = simd_sum(lane < 8 ? partial[lane] : float3(0));
    float inv = rsqrt(sums.x / float(p.width) + 1e-6f);
    float2 scores = float2(sums.y * inv, sums.z) * p.scale;
    float2 prob = exp(scores - max(scores.x, scores.y));
    prob /= prob.x + prob.y;
    for (uint i = tid; i < n; i += 256) {
        size_t j = base + i;
        out[j] = packed_float4(as_type<float4>(uint4(x[j]) << 16) * (prob.x * inv) + float4(block[j]) * prob.y);
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_residual_messages);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!isfinite(p->scale) || !p->width || p->width % 4 || p->width > UINT32_MAX || p->tokens > UINT32_MAX ||
        p->tokens > SIZE_MAX / 4 / p->width || p->start > SIZE_MAX / 4 / p->width - 2) return REDWOOD_ERROR;
    inputs[0] = p->tokens * p->width * 2;
    inputs[1] = p->tokens * p->width * 4;
    inputs[2] = inputs[3] = (p->start + 2) * p->width * 4;
    for (size_t i = 0; i < 4; ++i) outputs[i] = inputs[1];
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_residual_messages(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens) return REDWOOD_OK;
    const RedwoodMetalBinding args[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0}, {outputs[3], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{1024, p->tokens, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_residual_messages, "messages", args, grid);
}

REDWOOD_KERNEL const char *redwood_metal_residual_messages_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def ResidualMessages(\n"
           "    x: Tensor, block: Tensor, left: Tensor, right: Tensor, *, start: int, scale: float\n"
           ") -> tuple[Tensor, ...]:\n"
           "    bank = Stack((block, RMSNorm(Cast(x, \"fp32\"))), axis=1, rank=2)\n"
           "    pairs = tuple(Slice(q, axis=0, start=start, stop=start + 2, rank=2) for q in (left, right))\n"
           "    scores = Matmul(Concat(pairs, axis=0, rank=2), Permute(bank, (0, 2, 1)))\n"
           "    mixed = Matmul(Softmax(Mul(scores, scale)), bank)\n"
           "    return tuple(Take(mixed, Constant(i), axis=1, rank=3, index_rank=0) for i in range(4))\n"
           "\n"
           "def pattern(\n"
           "    x: Tensor, block: Tensor, left: Tensor, right: Tensor, *, start: int, scale: float\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return ResidualMessages(x, block, left, right, start=start, scale=scale)\n"
           "def bind(c):\n"
           "    x, block, left, right = (c.inputs[k] for k in ('x','block','left','right'))\n"
           "    if x.dtype != 'bf16' or any(t.dtype != 'fp32' for t in (block,left,right)):\n"
           "        raise ValueError('expected BF16 current state and FP32 queries and saved block')\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if len(t.shape) != 2 or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous matrices')\n"
           "    if x.shape != block.shape or left.shape != right.shape or left.shape[1] != x.shape[1]:\n"
           "        raise ValueError('incompatible residual and query shapes')\n"
           "    start = c.attrs['start']\n"
           "    if not x.shape[1].value or x.shape[1].value % 4 or not left.shape[0].value or not 0 <= start <= left.shape[0].value - 2:\n"
           "        raise ValueError('expected a valid query pair and width divisible by four')\n"
           "    return dict(tokens=x.shape[0], width=x.shape[1], start=start, scale=c.attrs['scale'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_residual_messages_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"start", "size_t", offsetof(Parameters, start), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL},
    };
    static const size_t inputs[] = {2, 4, 4, 4}, outputs[] = {4, 4, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 4, 4, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_residual_messages_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
