#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t c, h, w;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void border(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                   constant Parameters &p [[buffer(2)]], uint3 t [[thread_position_in_grid]]) {
    uint w = p.w, h = p.h;
    y[(t.z * (h + 1) + t.y) * (w + 1) + t.x] = (t.y < h && t.x < w) ? x[(t.z * h + t.y) * w + t.x] : 0.f;
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_pad_bottom_right);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->c || !p->h || !p->w || p->w > 2048 || p->h > 2048 || p->c > 2048 ||
        p->c * p->h * p->w > UINT32_MAX / 4) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->h * p->w * p->c * 4;
    outputs[0] = (p->h + 1) * (p->w + 1) * p->c * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_pad_bottom_right(void *const *outputs, const void *const *inputs,
                                                            void *scratch, const void *parameters,
                                                            const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->w + 1, p->h + 1, p->c}, {64, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_pad_bottom_right, "border", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_pad_bottom_right_rdl(void) {
    return "from redwood.rdl import Pad, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Pad(x, padding=((0, 0), (0, 1), (0, 1))),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if x.dtype != 'fp32' or len(x.shape) != 3 or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('expected a contiguous FP32 image')\n"
           "    c, h, w = (i.value for i in x.shape)\n"
           "    if not c or not h or not w or max(c, h, w) > 2048 or c * h * w >= 2**30:\n"
           "        raise ValueError('unsupported image dimensions')\n"
           "    return dict(c=c, h=h, w=w)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_pad_bottom_right_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"c", "size_t", offsetof(Parameters, c), NULL},
        {"h", "size_t", offsetof(Parameters, h), NULL},
        {"w", "size_t", offsetof(Parameters, w), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  1,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_pad_bottom_right_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
