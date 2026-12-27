#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)

static inline float error_function(float x) {
    // Abramowitz and Stegun 7.1.26.
    float t = 1.0f / (1.0f + 0.3275911f * abs(x));
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
               - 0.284496736f) * t + 0.254829592f) * t;
    return copysign(1.0f - p * exp(-x * x), x);
}

static inline float row_sum(float value, uint tid, uint threads, threadgroup float *totals) {
    float part = simd_sum(value);
    if (threads == 32) return part;
    uint lane = tid % 32;
    if (!lane) totals[tid / 32] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < threads / 32 ? totals[lane] : 0.0f);
}

kernel void normalize(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant Parameters &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group_size [[threads_per_threadgroup]]
) {
    uint threads = group_size.x;
    size_t offset = group.y * p.width;
    threadgroup float sums[8];
    float total = 0.0f;
    for (size_t i = tid; i < p.width; i += threads) {
        total += input[offset + i];
    }
    float mean = row_sum(total, tid, threads, sums) / float(p.width);

    threadgroup float squares[8];
    float sum = 0.0f;
    for (size_t i = tid; i < p.width; i += threads) {
        float x = input[offset + i] - mean;
        sum += x * x;
    }
    sum = row_sum(sum, tid, threads, squares);
    float denominator = sqrt(sum / float(p.width) + p.eps);
    for (size_t i = tid; i < p.width; i += threads) {
        float x = input[offset + i] - mean;
        float value = x / denominator;
        value = value * weight[group.y] + bias[group.y];
        output[offset + i] = (value * 0.5f) * (1.0f + error_function(value * 0.7071067812f));
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_groupnorm_gelu);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX / p->width ||
        !isfinite(p->eps) || p->eps < 0.0f) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = inputs[2] = p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_groupnorm_gelu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    size_t threads = p->width <= 256 ? 32 : p->width <= 1024 ? 128 : 256;
    const RedwoodMetalGrid grid = {{threads, p->rows, 1}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_groupnorm_gelu, "normalize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_groupnorm_gelu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, groups: int, rank: int = 2, eps: float = 1e-5, approximate: str = 'none') -> tuple[Tensor, ...]:\n"
           "    return (Gelu(GroupNorm(x, groups=groups, weight=weight, bias=bias, rank=rank, eps=eps), approximate=approximate),)\n"
           "def bind(c):\n"
           "    x, w, b = c.inputs['x'], c.inputs['weight'], c.inputs['bias']\n"
           "    for v in (*c.inputs.values(), *c.outputs):\n"
           "        if v.dtype != 'fp32' or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    if len(x.shape) != c.attrs.get('rank', 2) or not x.shape or x.shape[0].value != c.attrs['groups']:\n"
           "        raise ValueError('expected one group per channel')\n"
           "    if w.shape != x.shape[:1] or b.shape != w.shape or c.attrs.get('approximate', 'none') != 'none':\n"
           "        raise ValueError('expected channel vectors and erf GELU')\n"
           "    return dict(rows=x.shape[0], width=_product(x.shape[1:]), eps=c.attrs.get('eps', 1e-5))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_groupnorm_gelu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_groupnorm_gelu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
