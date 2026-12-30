#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t c, h, w, oh, ow, align;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void interpolate(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                        constant Parameters &p [[buffer(2)]], uint3 i [[thread_position_in_grid]]) {
    uint2 src = uint2(p.w, p.h), dst = uint2(p.ow, p.oh);
    float2 pos = p.align ? float2(i.xy * (src - 1)) / float2(max(dst - 1, uint2(1)))
                         : (float2(i.xy) + .5f) * float2(src) / float2(dst) - .5f;
    pos = clamp(pos, float2(0), float2(src - 1));
    uint2 lo = uint2(pos), hi = min(lo + 1, src - 1);
    float2 t = pos - float2(lo);
    x += i.z * src.y * src.x;
    float left = mix(x[lo.y * src.x + lo.x], x[hi.y * src.x + lo.x], t.y);
    float right = mix(x[lo.y * src.x + hi.x], x[hi.y * src.x + hi.x], t.y);
    y[(i.z * dst.y + i.y) * dst.x + i.x] = mix(left, right, t.x);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_resize_bilinear);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!p->c || !p->h || !p->w || !p->oh || !p->ow || p->align > 1 ||
        p->h > 65535 || p->w > 65535 || p->oh > 65535 || p->ow > 65535 ||
        p->c > UINT32_MAX / p->h / p->w || p->c > UINT32_MAX / p->oh / p->ow) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->c * p->h * p->w * sizeof(float);
    outputs[0] = p->c * p->oh * p->ow * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_resize_bilinear(void *const *outputs, const void *const *inputs,
                                                           void *scratch, const void *parameters,
                                                           const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->ow, p->oh, p->c}, {64, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_resize_bilinear, "interpolate", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_resize_bilinear_rdl(void) {
    return "from redwood.rdl import Resize, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, *, sizes: tuple[int, ...], align_corners: bool = False) -> tuple[Tensor, ...]:\n"
           "    return (Resize(x, sizes=sizes, mode='linear', align_corners=align_corners),)\n"
           "\n"
           "def bind(ctx):\n"
           "    x, y = ctx.inputs['x'], ctx.outputs[0]\n"
           "    if len(ctx.attrs['sizes']) != 2 or x.shape[:1] != y.shape[:1]:\n"
           "        raise ValueError('expected two spatial sizes and unchanged channels')\n"
           "    for t in (x, y):\n"
           "        if len(t.shape) != 3 or t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 CHW images')\n"
           "    c, h, w = (d.value for d in x.shape)\n"
           "    oh, ow = (d.value for d in y.shape[1:])\n"
           "    if not all((c, h, w, oh, ow)) or max(h, w, oh, ow) > 65535 or c * max(h*w, oh*ow) > 4294967295:\n"
           "        raise ValueError('requires fixed nonempty images with 32-bit indexing')\n"
           "    return dict(c=c, h=h, w=w, oh=oh, ow=ow, align=int(ctx.attrs.get('align_corners', False)))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_resize_bilinear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"c", "size_t", offsetof(Parameters, c), NULL},
        {"h", "size_t", offsetof(Parameters, h), NULL},
        {"w", "size_t", offsetof(Parameters, w), NULL},
        {"oh", "size_t", offsetof(Parameters, oh), NULL},
        {"ow", "size_t", offsetof(Parameters, ow), NULL},
        {"align", "size_t", offsetof(Parameters, align), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 1, 1, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_resize_bilinear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
