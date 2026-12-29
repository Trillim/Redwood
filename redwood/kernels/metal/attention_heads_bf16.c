typedef struct {
    unsigned int tokens, heads, kv, projected;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

static float clip(float squares, float limit) {
    float ratio = limit / (sqrt(simd_sum(squares)) + 1e-6f);
    return ratio <= 1.f ? ratio : 1.f;
}

#pragma clang fp contract(off)
static bfloat filter_value(
    device const bfloat *x, device const bfloat *w, device const bfloat *history,
    device const bfloat *dynamic, uint t, uint c, constant Parameters &p
) {
    uint width = p.kv * 128;
    uint index = t * width + c;
    float sum = 0;
    for (uint i = 0; i < 4; ++i) {
        uint lag = p.projected ? i : 3 - i;
        bfloat sample = t >= lag ? x[index - lag * width] : history[3 * c + 3 + t - lag];
        float tap = p.projected ? float(dynamic[4 * (index / 128) + i]) + float(w[i * width + c])
                                : float(w[4 * c + i]);
        sum += float(sample) * tap;
    }
    float y = p.projected ? precise::divide(float(x[index]) + sum, 3.f)
                          : (float(x[index]) + float(bfloat(sum))) * 0.4472135954999579f;
    return bfloat(y);
}

kernel void prepare_heads(
    device const bfloat *q [[buffer(0)]], device const bfloat *r [[buffer(1)]],
    device const bfloat *k [[buffer(2)]], device const bfloat *v [[buffer(3)]],
    device const bfloat *qs [[buffer(4)]], device const bfloat *rs [[buffer(5)]],
    device const bfloat *kw [[buffer(6)]], device const bfloat *vw [[buffer(7)]],
    device const bfloat *kh [[buffer(8)]], device const bfloat *vh [[buffer(9)]],
    device const bfloat *kd [[buffer(10)]], device const bfloat *vd [[buffer(11)]],
    device bfloat *qo [[buffer(12)]], device bfloat *ro [[buffer(13)]],
    device bfloat *ko [[buffer(14)]], device bfloat *vo [[buffer(15)]],
    device bfloat *kt [[buffer(16)]], device bfloat *vt [[buffer(17)]],
    constant Parameters &p [[buffer(18)]], constant uint &aliases [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    // One SIMD group handles a query and its shorter relative query together.
    constexpr float limit = 22.627416997969522f;
    if (group.x < p.heads) {
        uint head = group.x, index = group.y * p.heads + head;
        float sq = 0, a[4];
        for (uint i = 0; i < 4; ++i) {
            uint d = lane + i * 32;
            a[i] = float(q[index * 128 + d]) * float(qs[head * 128 + d]);
            sq += a[i] * a[i];
        }
        float b = lane < 16 ? float(r[index * 16 + lane]) * float(rs[head * 16 + lane]) : 0;
        float qf = clip(sq, limit), rf = clip(b * b, 8.f);
        for (uint i = 0; i < 4; ++i) {
            bfloat clipped = bfloat(a[i] * qf);
            qo[index * 128 + lane + i * 32] = clipped;
        }
        if (lane < 16) ro[index * 16 + lane] = bfloat(b * rf);
        return;
    }

    // Only the first group per KV head uses the old tail. It finishes all
    // three dependent rows before writing back to a possibly aliased history.
    if (group.y + 2 >= p.tokens && group.y) return;
    bool value = group.x >= p.heads + p.kv;
    uint head = group.x - p.heads - (value ? p.kv : 0);
    auto x = value ? v : k;
    auto w = value ? vw : kw;
    auto dynamic = value ? vd : kd;
    auto out = value ? vo : ko;
    auto tail = value ? vt : kt;
    device const bfloat *old = (aliases & (value ? 2u : 1u)) ? tail : (value ? vh : kh);
    uint width = p.kv * 128;
    uint first = group.y ? group.y + 2 : 0;
    uint stop = group.y ? first + 1 : min(3u, p.tokens);
    for (uint t = first; t < stop; ++t) {
        float sq = 0, a[4];
        for (uint i = 0; i < 4; ++i) {
            uint c = head * 128 + lane + i * 32;
            a[i] = float(filter_value(x, w, old, dynamic, t, c, p));
            sq += a[i] * a[i];
        }
        float factor = value ? sqrt(simd_sum(sq) / 128.f + 1e-6f) : clip(sq, limit);
        for (uint i = 0; i < 4; ++i) {
            uint c = head * 128 + lane + i * 32;
            out[t * width + c] = bfloat(value ? a[i] / factor : a[i] * factor);
        }
    }
    if (!group.y) {
        for (uint i = 0; i < 4; ++i) {
            uint c = head * 128 + lane + i * 32;
            uint last = (p.tokens - 1) * width + c;
            bfloat a = p.tokens < 3 ? old[3 * c + p.tokens] : x[last - 2 * width];
            bfloat b = p.tokens < 2 ? old[3 * c + 2] : x[last - width];
            tail[3 * c] = a;
            tail[3 * c + 1] = b;
            tail[3 * c + 2] = x[last];
        }
    }
}
#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_attention_heads_bf16);

static RedwoodStatus requirements(const void *parameters, size_t *in, size_t *out, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->tokens || !p->heads || !p->kv || p->projected > 1 ||
        p->heads > UINT32_MAX / 128 / p->tokens || p->kv > UINT32_MAX / 128 / p->tokens ||
        p->kv > UINT32_MAX / 512) return REDWOOD_ERROR;
    size_t width = p->kv * 128;
    in[4] = p->heads * 128ULL * 2;
    in[5] = p->heads * 16ULL * 2;
    in[0] = out[0] = p->tokens * in[4];
    in[1] = out[1] = p->tokens * in[5];
    in[2] = in[3] = out[2] = out[3] = p->tokens * width * 2;
    in[6] = in[7] = width * 4 * 2;
    in[8] = in[9] = out[4] = out[5] = width * 3 * 2;
    in[10] = in[11] = p->projected ? (size_t)p->tokens * p->kv * 4 * 2 : 0;
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return (output == 4 && input == 8) || (output == 5 && input == 9);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_attention_heads_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    uint32_t aliases = (outputs[4] == inputs[8]) | ((outputs[5] == inputs[9]) << 1);
    const RedwoodMetalBinding args[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0}, {inputs[5], 0},
        {inputs[6], 0}, {inputs[7], 0}, {inputs[8], 0}, {inputs[9], 0}, {inputs[10], 0}, {inputs[11], 0},
        {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0}, {outputs[3], 0}, {outputs[4], 0},
        {outputs[5], 0}, {p, sizeof(*p)}, {&aliases, sizeof(aliases)}
    };
    const RedwoodMetalGrid grid = {{32ULL * (p->heads + 2 * p->kv), p->tokens, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_heads_bf16, "prepare_heads", args, grid);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_attention_heads_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def ShortConv(\n"
           "    x: Tensor, weight: Tensor, previous: Tensor, skip: Tensor | None, *, channels: int, promote: bool\n"
           ") -> tuple[Tensor, Tensor]:\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    filtered = Conv(sequence, weight, kernel=(4,), groups=channels)\n"
           "    residual = Add(Cast(x, \"fp32\"), Permute(filtered, (1, 0)))\n"
           "    result = Cast(Mul(residual, 5 ** -0.5), \"bf16\")\n"
           "    if promote:\n"
           "        result = Cast(result, \"fp32\")\n"
           "        if skip is not None:\n"
           "            result = Add(result, skip)\n"
           "    elif skip is not None:\n"
           "        result = Cast(Add(skip, result), \"bf16\")\n"
           "    return result, Reshape(Slice(sequence, axis=1, start=-3, rank=2), (channels, 3))\n"
           "@Construct\n"
           "def DynamicConv(\n"
           "    x: Tensor, weight: Tensor, previous: Tensor, dynamic: Tensor, *, heads: int, dim: int\n"
           ") -> tuple[Tensor, Tensor]:\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    indices = Sub(Reshape(Add(Iota(Dim(x, 0)), 3), (-1, 1)), Iota(4))\n"
           "    windows = Gather(Permute(sequence, (1, 0)), indices=Reshape(indices, (-1, 4, 1)))\n"
           "    windows = Reshape(Cast(windows, \"fp32\"), (-1, 4, heads, dim))\n"
           "    dynamic = Permute(Reshape(dynamic, (-1, heads, 4, 1)), (0, 2, 1, 3))\n"
           "    taps = Add(Cast(dynamic, \"fp32\"), Reshape(weight, (4, heads, dim)))\n"
           "    filtered = Sum(Mul(windows, taps), axes=(1,))\n"
           "    residual = Add(x, Reshape(filtered, (-1, heads * dim)))\n"
           "    return Cast(Div(residual, 3.0), \"bf16\"), Reshape(Slice(sequence, axis=1, start=-3, rank=2), (heads * dim, 3))\n"
           "@Construct\n"
           "def ClipHeads(x: Tensor, limit: Tensor, scale: Tensor | None = None) -> Tensor:\n"
           "    x = Cast(x, \"fp32\")\n"
           "    if scale is not None:\n"
           "        x = Mul(x, Cast(scale, \"fp32\"))\n"
           "    length = Sqrt(Sum(Mul(x, x), axes=(-1,), keepdims=True))\n"
           "    factor = Minimum(Div(limit, Add(length, 1e-6)), 1.0)\n"
           "    return Cast(Mul(x, factor), \"bf16\")\n"
           "@Construct\n"
           "def AttentionHeads(\n"
           "    q: Tensor, r: Tensor, k: Tensor, v: Tensor, qs: Tensor, rs: Tensor,\n"
           "    kw: Tensor, vw: Tensor, kh: Tensor, vh: Tensor,\n"
           "    kd: Tensor | None, vd: Tensor | None,\n"
           "    *, heads: int, kv: int, dim: int,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    if kd is not None and vd is not None:\n"
           "        k, kt = DynamicConv(k, kw, kh, kd, heads=kv, dim=dim)\n"
           "        v, vt = DynamicConv(v, vw, vh, vd, heads=kv, dim=dim)\n"
           "    else:\n"
           "        k, kt = ShortConv(k, kw, kh, None, channels=kv * dim, promote=False)\n"
           "        v, vt = ShortConv(v, vw, vh, None, channels=kv * dim, promote=False)\n"
           "    q = ClipHeads(SplitHeads(q, heads=heads), Constant(2 * dim ** 0.5), qs)\n"
           "    r = ClipHeads(SplitHeads(r, heads=heads), Constant(8.0), rs)\n"
           "    k = ClipHeads(SplitHeads(k, heads=kv), Constant(2 * dim ** 0.5))\n"
           "    v = RMSNorm(Cast(SplitHeads(v, heads=kv), \"fp32\"), dtype=\"bf16\")\n"
           "    return q, r, k, v, kt, vt\n"
           "def pattern(\n"
           "    q: Tensor, r: Tensor, k: Tensor, v: Tensor, qs: Tensor, rs: Tensor,\n"
           "    kw: Tensor, vw: Tensor, kh: Tensor, vh: Tensor, *,\n"
           "    heads: int, kv: int, dim: int,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return AttentionHeads(q,r,k,v,qs,rs,kw,vw,kh,vh,None,None,heads=heads,kv=kv,dim=dim)\n"
           "def dynamic(\n"
           "    q: Tensor, r: Tensor, k: Tensor, v: Tensor, qs: Tensor, rs: Tensor,\n"
           "    kw: Tensor, vw: Tensor, kh: Tensor, vh: Tensor, kd: Tensor, vd: Tensor,\n"
           "    *, heads: int, kv: int, dim: int,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    if kd is None or vd is None:\n"
           "        raise ValueError('expected both dynamic filters')\n"
           "    return AttentionHeads(q,r,k,v,qs,rs,kw,vw,kh,vh,kd,vd,heads=heads,kv=kv,dim=dim)\n"
           "inputs = ('q','r','k','v','qs','rs','kw','vw','kh','vh')\n"
           "physical_inputs = (*inputs,'k','v')\n"
           "pattern_variants = {dynamic: (*inputs,'kd','vd')}\n"
           "def bind(c):\n"
           "    heads, kv, dim = (c.attrs[k] for k in ('heads','kv','dim'))\n"
           "    if heads <= 0 or kv <= 0 or dim != 128:\n"
           "        raise ValueError('expected 128-wide attention')\n"
           "    channels = kv * dim\n"
           "    projected = 'kd' in c.inputs\n"
           "    if len(c.inputs['q'].shape) != 2:\n"
           "        raise ValueError('expected flattened heads')\n"
           "    rows = c.inputs['q'].shape[0]\n"
           "    filt = (4, channels) if projected else (channels, 1, 4)\n"
           "    shapes = dict(q=(rows,heads*dim),r=(rows,heads*16),k=(rows,channels),v=(rows,channels),\n"
           "                  qs=(heads,dim),rs=(heads,16),kw=filt,vw=filt,kh=(channels,3),vh=(channels,3),\n"
           "                  kd=(rows,kv*4),vd=(rows,kv*4))\n"
           "    for name,t in c.inputs.items():\n"
           "        shape = shapes[name]\n"
           "        if len(t.shape) != len(shape) or any(d.value != e if isinstance(e,int) else d != e for d,e in zip(t.shape,shape)):\n"
           "            raise ValueError('incompatible head or filter shape')\n"
           "        if t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous BF16 inputs')\n"
           "    if any(t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape) for t in c.outputs):\n"
           "        raise ValueError('expected contiguous BF16 outputs')\n"
           "    return dict(tokens=rows,heads=heads,kv=kv,projected=int(projected))\n";
}
#pragma clang diagnostic pop

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_attention_heads_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "uint32_t", offsetof(Parameters, tokens), NULL},
        {"heads", "uint32_t", offsetof(Parameters, heads), NULL},
        {"kv", "uint32_t", offsetof(Parameters, kv), NULL},
        {"projected", "uint32_t", offsetof(Parameters, projected), NULL},
    };
    static const size_t inputs[] = {2,2,2,2,2,2,2,2,2,2,2,2}, outputs[] = {2,2,2,2,2,2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 12, 6,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_attention_heads_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}
#endif
