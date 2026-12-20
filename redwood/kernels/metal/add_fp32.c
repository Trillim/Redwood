#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t count;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void sum4(device const float4 *x [[buffer(0)]], device const float4 *y [[buffer(1)]],
                 device float4 *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    out[i] = x[i] + y[i];
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_add_fp32);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->count || p->count > UINT32_MAX || p->count % 4) {
        return REDWOOD_ERROR;
    }
    outputs[0] = inputs[0] = inputs[1] = p->count * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_add_fp32(void *const *outputs, const void *const *inputs, void *scratch,
                                                    const void *parameters, const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->count / 4, 1, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_add_fp32, "sum4", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_add_fp32_rdl(void) {
    return "from math import prod\n"
           "from redwood.rdl import Add, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, y: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(x, y),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    for x in ctx.inputs.values():\n"
           "        if x.dtype != 'fp32' or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32')\n"
           "    x, y = ctx.inputs['x'], ctx.inputs['y']\n"
           "    dims = tuple(i.value for i in x.shape)\n"
           "    if not dims or not all(dims) or x.shape != y.shape:\n"
           "        raise ValueError('requires fixed matching shapes')\n"
           "    n = prod(dims)\n"
           "    if n % 4 or n > 4294967295:\n"
           "        raise ValueError('requires aligned vector lengths')\n"
           "    return dict(count=n)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_add_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
    };
    static const size_t inputs[] = {16, 16}, outputs[] = {16};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  2,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_add_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
