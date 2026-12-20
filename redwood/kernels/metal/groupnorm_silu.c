#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t channels, spatial;
} Parameters;

#if defined(__METAL_VERSION__)

static inline float2 reduce_pair(float2 v, threadgroup float2 *work, uint tid) {
    float2 sum = simd_sum(v);
    if (tid % 32 == 0) {
        work[tid / 32] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tid % 32 < 8 ? work[tid % 32] : float2(0));
}

kernel void partial(device const float *x [[buffer(0)]], device float2 *tmp [[buffer(1)]],
                    constant Parameters &p [[buffer(2)]], uint2 pos [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 work[8];
    uint size = (p.channels / 32) * p.spatial, blocks = (size + 1023) / 1024;
    uint start = pos.y * size;
    float2 sums = 0;
    // Center before accumulating to reduce cancellation in the second moment.
    float center = x[start];
    for (uint j = 0; j < 1024; j += 256) {
        uint i = pos.x * 1024 + j + tid;
        float a = i < size ? x[start + i] - center : 0;
        sums += float2(a, a * a);
    }
    sums = reduce_pair(sums, work, tid);
    if (!tid) {
        tmp[32 + pos.y * blocks + pos.x] = sums;
    }
}

kernel void reduce_stats(device const float *x [[buffer(0)]], device float2 *tmp [[buffer(1)]],
                         constant Parameters &p [[buffer(2)]], uint2 pos [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 work[8];
    uint size = (p.channels / 32) * p.spatial, blocks = (size + 1023) / 1024;
    float2 sums = 0;
    for (uint i = tid; i < blocks; i += 256) {
        sums += tmp[32 + pos.y * blocks + i];
    }
    sums = reduce_pair(sums, work, tid) / float(size);
    if (!tid) {
        tmp[pos.y] = float2(sums.x + x[pos.y * size], rsqrt(max(0.f, sums.y - sums.x * sums.x) + 1e-6f));
    }
}

kernel void apply(device const float *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                  device const bfloat *bias [[buffer(2)]], device float *out [[buffer(3)]],
                  device const float2 *tmp [[buffer(4)]], constant Parameters &p [[buffer(5)]],
                  uint2 pos [[thread_position_in_grid]]) {
    uint c = pos.y, i = c * uint(p.spatial) + pos.x;
    float2 stats = tmp[c / (uint(p.channels) / 32)];
    float v = (x[i] - stats.x) * stats.y * float(weight[c]) + float(bias[c]);
    out[i] = v / (1.f + exp(-v));
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_groupnorm_silu);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->channels || p->channels > 2048 || p->channels % 32 || !p->spatial ||
        p->spatial > UINT32_MAX / p->channels) {
        return REDWOOD_ERROR;
    }
    size_t count = p->channels * p->spatial;
    inputs[0] = outputs[0] = count * 4;
    inputs[1] = inputs[2] = p->channels * 2;
    *scratch = 32 * (1 + (count / 32 + 1023) / 1024) * 8;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_groupnorm_silu(void *const *outputs, const void *const *inputs,
                                                          void *scratch, const void *parameters,
                                                          const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    size_t count = p->spatial * p->channels;
    size_t chunks = (count / 32 + 1023) / 1024;
    const RedwoodMetalBinding reduction[] = {{inputs[0], 0}, {scratch, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid parts = {{chunks * 256, 32, 1}, {256, 1, 1}};
    RedwoodStatus status =
        REDWOOD_METAL_DISPATCH(context, redwood_metal_groupnorm_silu, "partial", reduction, parts);
    if (status != REDWOOD_OK) {
        return status;
    }
    const RedwoodMetalGrid stats = {{256, 32, 1}, {256, 1, 1}};
    status = REDWOOD_METAL_DISPATCH(context, redwood_metal_groupnorm_silu, "reduce_stats", reduction, stats);
    if (status != REDWOOD_OK) {
        return status;
    }
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0},  {inputs[1], 0}, {inputs[2], 0},
                                            {outputs[0], 0}, {scratch, 0},   {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->spatial, p->channels, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_groupnorm_silu, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_groupnorm_silu_rdl(void) {
    return "from redwood.rdl import Tensor, GroupNorm, Silu\n"
           "from redwood.compiler.kernels.bindings import _product, _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Silu(GroupNorm(x, groups=32, weight=weight, bias=bias, eps=1e-6, rank=3)),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, w, b = (c.inputs[n] for n in ('x', 'weight', 'bias'))\n"
           "    for v, d in zip((x, w, b, c.outputs[0]), ('fp32', 'bf16', 'bf16', 'fp32')):\n"
           "        if v.dtype != d or v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous FP32 and BF16 affine vectors')\n"
           "    if (\n"
           "        len(x.shape) != 3\n"
           "        or x.shape[:1] != w.shape\n"
           "        or b.shape != w.shape\n"
           "        or not x.shape[0].value\n"
           "        or x.shape[0].value > 2048 or x.shape[0].value % 32\n"
           "    ):\n"
           "        raise ValueError('requires 32 groups and a channel-first input')\n"
           "    return dict(channels=x.shape[0], spatial=_product(x.shape[1:]))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_groupnorm_silu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"spatial", "size_t", offsetof(Parameters, spatial), NULL},
    };
    static const size_t inputs[] = {4, 2, 2}, outputs[] = {4};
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_groupnorm_silu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
