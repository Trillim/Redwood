#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t channels, spatial;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void normalize_silu(
    device const float *x [[buffer(0)]], device const float *mean [[buffer(1)]],
    device const float *variance [[buffer(2)]], device const float *weight [[buffer(3)]],
    device const float *bias [[buffer(4)]], device float *y [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], uint index [[thread_position_in_grid]]
) {
    uint channel = index / uint(p.spatial);
    float value = (x[index] - mean[channel]) * rsqrt(variance[channel] + p.eps);
    value = value * weight[channel] + bias[channel];
    float e = exp(-abs(value));
    y[index] = value * (value >= 0.0f ? 1.0f : e) / (1.0f + e);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_batchnorm_silu);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->channels > UINT32_MAX || (p->channels && p->spatial > UINT32_MAX / p->channels)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->channels * p->spatial * sizeof(float);
    for (size_t i = 1; i < 5; ++i) inputs[i] = p->channels * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_batchnorm_silu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->channels || !p->spatial) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->channels * p->spatial, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_batchnorm_silu, "normalize_silu", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_batchnorm_silu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor, mean: Tensor, variance: Tensor, weight: Tensor, bias: Tensor, *, rank: int, eps: float = 1e-5) -> tuple[Tensor, ...]:\n"
           "    return (Silu(BatchNorm(x, running_mean=mean, running_var=variance, weight=weight, bias=bias, eps=eps, rank=rank)),)\n"
           "def bind(c):\n"
           "    x,o=c.inputs['x'],c.outputs[0]\n"
           "    if len(x.shape)<1 or c.attrs['rank']!=len(x.shape) or x.dtype!='fp32' or o.dtype!='fp32' or x.shape!=o.shape:\n"
           "        raise ValueError('batch normalization requires matching channel-first fp32 tensors')\n"
           "    if (x.strides or _contiguous_strides(x.shape))!=_contiguous_strides(x.shape) or (o.strides or _contiguous_strides(o.shape))!=_contiguous_strides(o.shape):\n"
           "        raise ValueError('batch normalization requires contiguous activations')\n"
           "    for name in ('mean','variance','weight','bias'):\n"
           "        v=c.inputs[name]\n"
           "        if v.dtype!='fp32' or v.shape!=x.shape[:1] or (v.strides or _contiguous_strides(v.shape))!=_contiguous_strides(v.shape):\n"
           "            raise ValueError('batch normalization requires contiguous fp32 channel vectors')\n"
           "    return dict(channels=x.shape[0],spatial=_product(x.shape[1:]),eps=c.attrs.get('eps',1e-5))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_batchnorm_silu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"spatial", "size_t", offsetof(Parameters, spatial), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        5, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_batchnorm_silu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
