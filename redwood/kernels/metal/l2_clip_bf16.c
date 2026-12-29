#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, width, scale_rows;
} Parameters;

#if defined(__METAL_VERSION__)

static inline ushort rounded(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

kernel void clip_rows(
    device const ushort *input [[buffer(0)]],
    device const ushort *scale [[buffer(1)]],
    device const float *limit [[buffer(2)]],
    device ushort *output [[buffer(3)]],
    constant Parameters &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const size_t base = group.y * p.width;
    const size_t offset = p.scale_rows ? group.y % p.scale_rows * p.width : 0;
    float sum = 0.0f;
    for (size_t i = lane; i < p.width; i += 32) {
        float x = as_type<float>(uint(input[base + i]) << 16);
        if (p.scale_rows) x *= as_type<float>(uint(scale[offset + i]) << 16);
        sum += x * x;
    }
    float ratio = limit[0] / (sqrt(simd_sum(sum)) + 1e-6f);
    float factor = ratio <= 1.f ? ratio : 1.f;
    for (size_t i = lane; i < p.width; i += 32) {
        float x = as_type<float>(uint(input[base + i]) << 16);
        if (p.scale_rows) x *= as_type<float>(uint(scale[offset + i]) << 16);
        output[base + i] = rounded(x * factor);
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_l2_clip_bf16);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX ||
        p->rows > SIZE_MAX / 2 / p->width ||
        (p->scale_rows && (p->rows % p->scale_rows || p->scale_rows > SIZE_MAX / 2 / p->width))) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->rows * p->width * 2;
    inputs[1] = p->scale_rows * p->width * 2;
    inputs[2] = sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_l2_clip_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{32, p->rows, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_l2_clip_bf16, "clip_rows", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_l2_clip_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def clip(x, limit):\n"
           "    length = Sqrt(Sum(Mul(x, x), axes=(-1,), keepdims=True))\n"
           "    factor = Minimum(Div(limit, Add(length, 1e-6)), 1.0)\n"
           "    return (Cast(Mul(x, factor), 'bf16'),)\n"
           "def pattern(x: Tensor, limit: Tensor, scale: Tensor) -> tuple[Tensor, ...]:\n"
           "    return clip(Mul(Cast(x, 'fp32'), Cast(scale, 'fp32')), limit)\n"
           "def plain(x: Tensor, limit: Tensor) -> tuple[Tensor, ...]:\n"
           "    return clip(Cast(x, 'fp32'), limit)\n"
           "physical_inputs = ('x', 'scale', 'limit')\n"
           "pattern_variants = {plain: ('x', 'x', 'limit')}\n"
           "def bind(c):\n"
           "    x, limit, out = c.inputs['x'], c.inputs['limit'], c.outputs[0]\n"
           "    if limit.shape or limit.dtype != 'fp32' or not x.shape or x.shape != out.shape:\n"
           "        raise ValueError('expected a scalar FP32 limit and matching rows')\n"
           "    if x.dtype != 'bf16' or out.dtype != 'bf16' or not x.shape[-1].value:\n"
           "        raise ValueError('expected fixed-width BF16 rows')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (x, out)):\n"
           "        raise ValueError('expected contiguous rows')\n"
           "    scale = c.inputs.get('scale')\n"
           "    n = 0\n"
           "    if scale is not None:\n"
           "        if scale.dtype != 'bf16' or not scale.shape or scale.shape != x.shape[-len(scale.shape):]:\n"
           "            raise ValueError('expected a BF16 scale per channel')\n"
           "        if scale.strides and scale.strides != _contiguous_strides(scale.shape):\n"
           "            raise ValueError('expected contiguous scales')\n"
           "        n = _product(scale.shape[:-1])\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], scale_rows=n)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_l2_clip_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"scale_rows", "size_t", offsetof(Parameters, scale_rows), NULL},
    };
    static const size_t inputs[] = {2, 2, 4}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 3, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_l2_clip_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
