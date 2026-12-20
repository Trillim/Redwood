#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t m, n, scales;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void similarity(device const float *cross [[buffer(0)]], device const float *square [[buffer(1)]],
                       device const float *norm [[buffer(2)]], device const float *shrink [[buffer(3)]],
                       device float *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
                       uint2 id [[thread_position_in_grid]]) {
    uint j = id.x * 4, i = id.y * p.n + j;
    if (p.n % 4 == 0) {
        float4 a = *((device const float4 *)(cross + i));
        float4 b = *((device const float4 *)(square + i));
        float4 s = *((device const float4 *)(shrink + j));
        *((device float4 *)(out + i)) = (2 * a - b - norm[id.y]) * s * 0.125f;
    } else {
        for (uint k = 0; k < 4 && j + k < p.n; k++) {
            out[i + k] = (2 * cross[i + k] - square[i + k] - norm[id.y]) * shrink[j + k] * 0.125f;
        }
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_scaled_squared_distance);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->m || p->m > 4096 || !p->n || p->n > 65536 || p->n != p->scales) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = outputs[0] = p->m * p->n * 4;
    inputs[2] = p->m * 4;
    inputs[3] = p->n * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_scaled_squared_distance(void *const *outputs, const void *const *inputs,
                                                                   void *scratch, const void *parameters,
                                                                   const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {inputs[1], 0},  {inputs[2], 0},
                                     {inputs[3], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{(p->n + 3) / 4, p->m, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_scaled_squared_distance, "similarity", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_scaled_squared_distance_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(cross: Tensor, square: Tensor, norm: Tensor, shrink: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(Mul(Sub(Sub(Mul(cross, 2.0), square), norm), Permute(shrink, (1, 0))), 0.125),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    for x in ctx.inputs.values():\n"
           "        if x.dtype != 'fp32' or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32')\n"
           "    cross, square, norm, shrink = (\n"
           "        ctx.inputs['cross'],\n"
           "        ctx.inputs['square'],\n"
           "        ctx.inputs['norm'],\n"
           "        ctx.inputs['shrink'],\n"
           "    )\n"
           "    m, n = cross.shape\n"
           "    if (\n"
           "        m.maximum > 4096\n"
           "        or n.maximum > 65536\n"
           "        or shrink.shape[0] != n\n"
           "        or square.shape != cross.shape\n"
           "        or len(norm.shape) != 2\n"
           "        or norm.shape[0] != m\n"
           "        or norm.shape[1].value != 1\n"
           "        or len(shrink.shape) != 2\n"
           "        or shrink.shape[1].value != 1\n"
           "    ):\n"
           "        raise ValueError('expected per-query norm and per-key shrinkage')\n"
           "    return dict(m=m, n=n, scales=shrink.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_scaled_squared_distance_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"scales", "size_t", offsetof(Parameters, scales), NULL},
    };
    static const size_t inputs[] = {16, 16, 4, 16}, outputs[] = {16};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 4, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_scaled_squared_distance_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
