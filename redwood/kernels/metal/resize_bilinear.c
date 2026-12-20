#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t c, h, w, scale;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void interpolate(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        constant Parameters &p [[buffer(2)]], uint3 i [[thread_position_in_grid]]) {
    uint s = p.scale, h = p.h, w = p.w;
    float2 a = (float2(i.xy) + .5f) / float(s) - .5f;
    int2 z = int2(floor(a));
    float2 t = a - float2(z);
    uint2 l = uint2(max(z, int2(0))), r = min(uint2(z + 1), uint2(w - 1, h - 1));
    x += i.z * h * w;
    float left = mix(x[l.y * w + l.x], x[r.y * w + l.x], t.y);
    float right = mix(x[l.y * w + r.x], x[r.y * w + r.x], t.y);
    y[(i.z * h * s + i.y) * w * s + i.x] = mix(left, right, t.x);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_resize_bilinear);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->c || !p->h || !p->w || p->c > 2048 || p->h > 512 || p->w > 512 || (p->scale != 2 && p->scale != 4) ||
        p->c * p->h * p->w * p->scale * p->scale > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->c * p->h * p->w * 4;
    outputs[0] = inputs[0] * p->scale * p->scale;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_resize_bilinear(void *const *outputs, const void *const *inputs,
                                                           void *scratch, const void *parameters,
                                                           const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->w * p->scale, p->h * p->scale, p->c}, {64, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_resize_bilinear, "interpolate", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_resize_bilinear_rdl(void) {
    return "from redwood.rdl import Resize, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, *, sizes: tuple[int, ...]) -> tuple[Tensor, ...]:\n"
           "    return (Resize(x, sizes=sizes, mode='linear', align_corners=False),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if (\n"
           "        len(x.shape) != 3\n"
           "        or x.dtype != 'fp32'\n"
           "        or x.strides\n"
           "        and x.strides != _contiguous_strides(x.shape)\n"
           "    ):\n"
           "        raise ValueError('needs contiguous float CHW')\n"
           "    c, h, w = (d.value for d in x.shape)\n"
           "    y, z = (d.value for d in ctx.outputs[0].shape[1:])\n"
           "    if (\n"
           "        not c\n"
           "        or not h\n"
           "        or not w\n"
           "        or c > 2048\n"
           "        or max(h, w) > 512\n"
           "        or not y\n"
           "        or not z\n"
           "        or c * y * z > 4294967295\n"
           "        or (y, z) not in ((2 * h, 2 * w), (4 * h, 4 * w))\n"
           "    ):\n"
           "        raise ValueError('expected 2x or 4x')\n"
           "    return dict(c=c, h=h, w=w, scale=y // h)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_resize_bilinear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"c", "size_t", offsetof(Parameters, c), NULL},
        {"h", "size_t", offsetof(Parameters, h), NULL},
        {"w", "size_t", offsetof(Parameters, w), NULL},
        {"scale", "size_t", offsetof(Parameters, scale), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 1, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_resize_bilinear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
