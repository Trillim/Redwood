enum { FILTER, PROMOTE, ACCUMULATE, FINALIZE };

typedef struct {
    unsigned int tokens, channels, dim, mode;
} Parameters;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
kernel void filter_rows(
    device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
    device const bfloat *old [[buffer(2)]], device const bfloat *extra [[buffer(3)]],
    device bfloat *result [[buffer(4)]], device bfloat *next [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], constant uint &in_place [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    // Only row zero reads history. It computes all dependent outputs before shifting the tail.
    device const bfloat *previous = in_place ? next : old;
    uint c = pos.x;
    uint first = pos.y ? pos.y + 2 : 0;
    uint stop = pos.y ? first + 1 : min(3u, p.tokens);
    for (uint t = first; t < stop; ++t) {
        uint index = t * p.channels + c;
        float sum = 0;
        for (uint k = 0; k < 4; ++k) {
            // Projected taps run newest first. Depthwise taps run oldest first.
            uint lag = p.dim ? k : 3 - k;
            bfloat value = t >= lag ? x[index - lag * p.channels] : previous[3 * c + 3 + t - lag];
            float tap;
            if (p.dim) {
                uint head = index / p.dim;
                tap = float(extra[4 * head + k]) + float(weight[k * p.channels + c]);
            } else {
                tap = float(weight[4 * c + k]);
            }
            sum += float(value) * tap;
        }
        float current = float(x[index]);
        float output = p.dim ? precise::divide(current + sum, 3.0f)
                             : (current + float(bfloat(sum))) * 0.4472135954999579f;
        // Round the convolution before either residual addition.
        bfloat rounded = bfloat(output);
        if (p.mode == PROMOTE || p.mode == ACCUMULATE) {
            float value = float(rounded);
            if (p.mode == ACCUMULATE) value += float(extra[index]);
            reinterpret_cast<device float *>(result)[index] = value;
        } else if (p.mode == FINALIZE) {
            float partial = reinterpret_cast<device const float *>(extra)[index];
            result[index] = bfloat(partial + float(rounded));
        } else {
            result[index] = rounded;
        }
    }
    if (!pos.y) {
        uint last = (p.tokens - 1) * p.channels + c;
        bfloat a = p.tokens < 3 ? previous[3 * c + p.tokens] : x[last - 2 * p.channels];
        bfloat b = p.tokens < 2 ? previous[3 * c + 2] : x[last - p.channels];
        next[3 * c] = a;
        next[3 * c + 1] = b;
        next[3 * c + 2] = x[last];
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_residual_conv_bf16);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->mode > FINALIZE || (p->dim && p->mode != FILTER) ||
        !p->channels || p->channels > UINT32_MAX / 4 || !p->tokens ||
        p->tokens > UINT32_MAX / p->channels ||
        (p->dim && (p->channels % p->dim || p->tokens * p->channels / p->dim > UINT32_MAX / 4))) {
        return REDWOOD_ERROR;
    }
    size_t elements = (size_t)p->tokens * p->channels;
    inputs[0] = elements * 2;
    outputs[0] = elements * (p->mode == PROMOTE || p->mode == ACCUMULATE ? 4 : 2);
    inputs[1] = (size_t)p->channels * 4 * 2;
    inputs[2] = outputs[1] = (size_t)p->channels * 3 * 2;
    inputs[3] = p->dim ? elements / p->dim * 4 * 2 : 0;
    if (p->mode == ACCUMULATE) inputs[3] = elements * 2;
    if (p->mode == FINALIZE) inputs[3] = elements * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 2;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_residual_conv_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const uint32_t in_place = outputs[1] == inputs[2];
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}, {&in_place, sizeof(in_place)}
    };
    const RedwoodMetalGrid grid = {{p->channels, p->tokens > 3 ? p->tokens - 2 : 1, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_residual_conv_bf16, "filter_rows", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_residual_conv_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, previous: Tensor, *, channels: int) -> tuple[Tensor, ...]:\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    filtered = Conv(sequence, weight, kernel=(4,), groups=channels)\n"
           "    residual = Add(Cast(x, 'fp32'), Permute(filtered, (1, 0)))\n"
           "    return Cast(Mul(residual, 5 ** -0.5), 'bf16'), Reshape(Slice(sequence, axis=1, start=-3, rank=2), (channels, 3))\n"
           "\n"
           "def promoted(x: Tensor, weight: Tensor, previous: Tensor, *, channels: int) -> tuple[Tensor, ...]:\n"
           "    y, tail = pattern(x, weight, previous, channels=channels)\n"
           "    return Cast(y, 'fp32'), tail\n"
           "\n"
           "def accumulated(x: Tensor, weight: Tensor, previous: Tensor, skip: Tensor, *, channels: int) -> tuple[Tensor, ...]:\n"
           "    y, tail = promoted(x, weight, previous, channels=channels)\n"
           "    return Add(y, skip), tail\n"
           "\n"
           "def finalized(x: Tensor, weight: Tensor, previous: Tensor, partial: Tensor, *, channels: int) -> tuple[Tensor, ...]:\n"
           "    y, tail = pattern(x, weight, previous, channels=channels)\n"
           "    return Cast(Add(partial, y), 'bf16'), tail\n"
           "\n"
           "def projected(x: Tensor, weight: Tensor, previous: Tensor, dynamic: Tensor,\n"
           "              *, heads: int, dim: int) -> tuple[Tensor, ...]:\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    indices = Sub(Reshape(Add(Iota(Dim(x, 0)), 3), (-1, 1)), Iota(4))\n"
           "    windows = Gather(Permute(sequence, (1, 0)), indices=Reshape(indices, (-1, 4, 1)))\n"
           "    windows = Reshape(Cast(windows, 'fp32'), (-1, 4, heads, dim))\n"
           "    dynamic = Permute(Reshape(dynamic, (-1, heads, 4, 1)), (0, 2, 1, 3))\n"
           "    taps = Add(Cast(dynamic, 'fp32'), Reshape(weight, (4, heads, dim)))\n"
           "    filtered = Sum(Mul(windows, taps), axes=(1,))\n"
           "    residual = Add(x, Reshape(filtered, (-1, heads * dim)))\n"
           "    return Cast(Div(residual, 3.0), 'bf16'), Reshape(Slice(sequence, axis=1, start=-3, rank=2), (heads * dim, 3))\n"
           "\n"
           "physical_inputs = ('x', 'weight', 'previous', 'x')\n"
           "pattern_variants = {\n"
           "    promoted: physical_inputs,\n"
           "    accumulated: ('x', 'weight', 'previous', 'skip'),\n"
           "    finalized: ('x', 'weight', 'previous', 'partial'),\n"
           "    projected: ('x', 'weight', 'previous', 'dynamic'),\n"
           "}\n"
           "\n"
           "def bind(c):\n"
           "    x, weight, previous = (c.inputs[k] for k in ('x', 'weight', 'previous'))\n"
           "    result, tail = c.outputs\n"
           "    mode = 3 if 'partial' in c.inputs else 2 if 'skip' in c.inputs else int(result.dtype == 'fp32')\n"
           "    for name, t in c.inputs.items():\n"
           "        dtype = 'fp32' if name == 'partial' else 'bf16'\n"
           "        if name in ('partial', 'skip') and t.shape != x.shape:\n"
           "            raise ValueError('residual must match the input rows')\n"
           "        if t.dtype != dtype or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous BF16 inputs and FP32 partials')\n"
           "    output = 'fp32' if mode in (1, 2) else 'bf16'\n"
           "    if len(x.shape) != 2 or result.dtype != output or tail.dtype != 'bf16':\n"
           "        raise ValueError('expected token rows and matching history')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in c.outputs):\n"
           "        raise ValueError('requires contiguous outputs')\n"
           "    channels = x.shape[1].value\n"
           "    if not channels or tuple(d.value for d in previous.shape) != (channels, 3):\n"
           "        raise ValueError('expected three history values per channel')\n"
           "    dynamic = c.inputs.get('dynamic')\n"
           "    if dynamic is None:\n"
           "        dim = 0\n"
           "        if channels != c.attrs['channels'] or tuple(d.value for d in weight.shape) != (channels, 1, 4):\n"
           "            raise ValueError('expected four depthwise taps per channel')\n"
           "    else:\n"
           "        heads, dim = c.attrs['heads'], c.attrs['dim']\n"
           "        if (heads <= 0 or dim <= 0 or channels != heads * dim or\n"
           "            tuple(d.value for d in weight.shape) != (4, channels) or\n"
           "            len(dynamic.shape) != 2 or dynamic.shape[0] != x.shape[0] or\n"
           "            dynamic.shape[1].value != heads * 4):\n"
           "            raise ValueError('expected four taps per channel and four adjustments per head')\n"
           "    return dict(tokens=x.shape[0], channels=channels, dim=dim, mode=mode)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_residual_conv_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "uint32_t", offsetof(Parameters, tokens), NULL},
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"dim", "uint32_t", offsetof(Parameters, dim), NULL},
        {"mode", "uint32_t", offsetof(Parameters, mode), NULL},
    };
    static const size_t inputs[] = {2, 2, 2, 4}, outputs[] = {4, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 4, 2,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_residual_conv_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
