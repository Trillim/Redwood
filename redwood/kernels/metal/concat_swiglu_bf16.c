#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, prefix, offset, width;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void combine(
    device const bfloat4 *prefix [[buffer(0)]], device const bfloat4 *projection [[buffer(1)]],
    device bfloat4 *output [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    #pragma clang fp contract(off) reassociate(off)
    uint width = p.width / 4, columns = p.prefix / 4;
    uint dst = pos.y * (columns + width) + pos.x;
    if (pos.x < columns) {
        output[dst] = prefix[pos.y * columns + pos.x];
        return;
    }
    // The projection ends in two adjacent halves. Promote both before applying SiLU.
    uint start = p.offset / 4;
    uint i = pos.y * (start + 2 * width) + start + pos.x - columns;
    float4 gate = float4(projection[i]);
    float4 up = float4(projection[i + width]);
    float4 e = exp(-abs(gate));
    float4 sigmoid = precise::divide(select(e, float4(1), gate >= 0.f), 1.f + e);
    output[dst] = bfloat4((gate * sigmoid) * up);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_concat_swiglu_bf16);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || (p->prefix | p->offset | p->width) % 4 ||
        p->width > UINT32_MAX / 2 || p->offset > UINT32_MAX - 2 * p->width ||
        p->prefix > UINT32_MAX - p->width ||
        p->rows > UINT32_MAX / (p->offset + 2 * p->width) ||
        p->rows > UINT32_MAX / (p->prefix + p->width)) return REDWOOD_ERROR;
    inputs[1] = p->rows * (p->offset + 2 * p->width) * sizeof(uint16_t);
    inputs[0] = p->prefix ? p->rows * p->prefix * sizeof(uint16_t) : inputs[1];
    outputs[0] = p->rows * (p->prefix + p->width) * sizeof(uint16_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_concat_swiglu_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{(p->prefix + p->width) / 4, p->rows, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_concat_swiglu_bf16, "combine", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_concat_swiglu_bf16_rdl(void) {
    return "from redwood.rdl import Cast, Concat, SiluMul, Slice, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def gated(x: Tensor, *, offset: int, split: int) -> tuple[Tensor, ...]:\n"
           "    a = Cast(Slice(x, axis=1, start=offset, stop=split, rank=2), 'fp32')\n"
           "    b = Cast(Slice(x, axis=1, start=split, rank=2), 'fp32')\n"
           "    return (SiluMul(a, b, dtype='bf16'),)\n"
           "def pattern(prefix: Tensor, x: Tensor, *, offset: int, split: int) -> tuple[Tensor, ...]:\n"
           "    y, = gated(x, offset=offset, split=split)\n"
           "    return (Concat((prefix, y), axis=1, rank=2),)\n"
           "pattern_variants = {gated: ('x', 'x')}\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    offset, split = c.attrs['offset'], c.attrs['split']\n"
           "    for v in (*c.inputs.values(), *c.outputs):\n"
           "        if (len(v.shape) != 2 or v.dtype != 'bf16' or v.shape[0] != x.shape[0] or\n"
           "            not v.shape[1].value or v.shape[1].value % 4 or\n"
           "            v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('requires contiguous aligned BF16 matrices')\n"
           "    if (not isinstance(offset, int) or not isinstance(split, int) or offset % 4 or split % 4\n"
           "        or not 0 <= offset < split or 2 * split - offset != x.shape[1].value):\n"
           "        raise ValueError('requires two equal, aligned slices at the end of each row')\n"
           "    prefix = c.inputs['prefix'].shape[1] if 'prefix' in c.inputs else 0\n"
           "    return dict(rows=x.shape[0], prefix=prefix, offset=offset, width=split-offset)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_concat_swiglu_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
        {"offset", "size_t", offsetof(Parameters, offset), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {8, 8}, outputs[] = {8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_concat_swiglu_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
