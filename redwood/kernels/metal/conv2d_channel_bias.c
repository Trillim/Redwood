#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t cin, h, w, kh, cout;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void depth3(device const float *x [[buffer(0)]], device const float *weights [[buffer(1)]],
                   device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
                   constant Parameters &p [[buffer(4)]], uint3 t [[thread_position_in_grid]]) {
    uint x0 = t.x * 4, w = p.w, h = p.h, c = t.z;
    float4 a = bias[c];
#pragma unroll
    for (uint j = 0; j < 3; j++) {
        uint y = t.y + j - 1;
        if (y >= h) {
            continue;
        }
        auto row = x + (c * h + y) * w;
        uint offset = c * 9 + j * 3;
        float4 center = 0;
        if (x0 + 3 < w) {
            center = float4(*((device const packed_float4 *)(row + x0)));
        } else {
#pragma unroll
            for (uint i = 0; i < 4; i++) {
                if (x0 + i < w) {
                    center[i] = row[x0 + i];
                }
            }
        }
        float4 l = float4(x0 ? row[x0 - 1] : 0.f, center.xyz);
        float4 r = float4(center.yzw, x0 + 4 < w ? row[x0 + 4] : 0.f);
        a = fma(l, float4(weights[offset]), a);
        a = fma(center, float4(weights[offset + 1]), a);
        a = fma(r, float4(weights[offset + 2]), a);
    }
    auto dst = out + (c * h + t.y) * w + x0;
    if (x0 + 3 < w) {
        *((device packed_float4 *)dst) = packed_float4(a);
    } else {
#pragma unroll
        for (uint i = 0; i < 4; i++) {
            if (x0 + i < w) {
                dst[i] = a[i];
            }
        }
    }
}

kernel void channels(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
                     constant Parameters &p [[buffer(4)]], uint2 t [[thread_position_in_grid]]) {
    uint i = t.x, c = t.y, n = p.h * p.w, k = p.kh;
    float acc = bias[c];
    for (uint dy = 0; dy < k; dy++) {
        uint y = i / uint(p.w) + dy - k / 2;
        if (y >= p.h) {
            continue;
        }
        for (uint dx = 0; dx < k; dx++) {
            uint a = i % uint(p.w) + dx - k / 2;
            if (a < p.w) {
                acc = fma(x[c * n + y * p.w + a], w[(c * k + dy) * k + dx], acc);
            }
        }
    }
    out[c * n + i] = acc;
}
kernel void single_map(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                       device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
                       constant Parameters &p [[buffer(4)]], uint2 t [[thread_position_in_grid]]) {
    uint i = t.x, lane = t.y, n = p.h * p.w;
    float acc = 0.f;
    for (uint c = lane; c < p.cin; c += 32) {
#pragma unroll
        for (uint k = 0; k < 9; k++) {
            uint y = i / uint(p.w) + k / 3 - 1, a = i % uint(p.w) + k % 3 - 1;
            if (y < p.h && a < p.w) {
                acc = fma(x[c * n + y * p.w + a], w[c * 9 + k], acc);
            }
        }
    }
    acc = simd_sum(acc);
    if (!lane) {
        out[i] = acc + bias[0];
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_conv2d_channel_bias);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->cin || p->cin > 4096 || !p->w || p->w > 1024 || !p->h || p->h > 512 ||
        (p->cout != p->cin && p->cout != 1) || (p->kh != 3 && (p->kh != 5 || p->cout == 1))) {
        return REDWOOD_ERROR;
    }
    size_t n = p->h * p->w;
    inputs[0] = n * p->cin * 4;
    inputs[1] = p->kh * p->kh * p->cin * 4;
    inputs[2] = p->cout * 4;
    outputs[0] = n * p->cout * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_conv2d_channel_bias(void *const *outputs, const void *const *inputs,
                                                               void *scratch, const void *parameters,
                                                               const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    size_t n = p->h * p->w;
    const RedwoodMetalBinding b[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    if (p->cout == 1) {
        const RedwoodMetalGrid g = {{n, 32, 1}, {1, 32, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_channel_bias, "single_map", b, g);
    }
    if (p->kh == 3) {
        const RedwoodMetalGrid g = {{(p->w + 3) / 4, p->h, p->cout}, {32, 4, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_channel_bias, "depth3", b, g);
    }
    const RedwoodMetalGrid g = {{n, p->cout, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_channel_bias, "channels", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_conv2d_channel_bias_rdl(void) {
    return "from redwood.rdl import Conv, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    x: Tensor,\n"
           "    weight: Tensor,\n"
           "    bias: Tensor,\n"
           "    *,\n"
           "    kernel: tuple[int, ...],\n"
           "    stride=1,\n"
           "    padding=0,\n"
           "    dilation=1,\n"
           "    groups: int = 1,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return (\n"
           "        Conv(\n"
           "            x,\n"
           "            weight,\n"
           "            kernel=kernel,\n"
           "            stride=stride,\n"
           "            padding=padding,\n"
           "            dilation=dilation,\n"
           "            groups=groups,\n"
           "            bias=bias,\n"
           "        ),\n"
           "    )\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, w, b = (c.inputs[n] for n in ('x', 'weight', 'bias'))\n"
           "    y = c.outputs[0]\n"
           "    for v in (x, w, b, y):\n"
           "        if v.dtype != 'fp32' or v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous CHW')\n"
           "    if len(x.shape) != 3 or len(w.shape) != 4 or b.shape != w.shape[:1]:\n"
           "        raise ValueError('requires 2D weights')\n"
           "\n"
           "    def pair(name, default):\n"
           "        v = c.attrs.get(name, default)\n"
           "        return (v, v) if isinstance(v, int) else v\n"
           "\n"
           "    ci, h, width = (d.value for d in x.shape)\n"
           "    co, channels = (d.value for d in w.shape[:2])\n"
           "    k = c.attrs['kernel'][0]\n"
           "    if (\n"
           "        not all((ci, h, width, co, channels))\n"
           "        or ci > 4096\n"
           "        or width > 1024\n"
           "        or h > 512\n"
           "        or not k\n"
           "        or c.attrs['kernel'] != (k, k)\n"
           "        or pair('stride', 1) != (1, 1)\n"
           "        or pair('padding', 0) != (k // 2, k // 2)\n"
           "        or pair('dilation', 1) != (1, 1)\n"
           "    ):\n"
           "        raise ValueError('expected odd square same padding')\n"
           "    if not (\n"
           "        (ci == co == c.attrs.get('groups', 1) and channels == 1 and k in (3, 5) and (co != 1 or k == 3))\n"
           "        or (co == 1 and channels == ci and k == 3 and c.attrs.get('groups', 1) == 1)\n"
           "    ):\n"
           "        raise ValueError('expected channelwise or single output')\n"
           "    return dict(cin=ci, h=h, w=width, kh=k, cout=co)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_conv2d_channel_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"cin", "size_t", offsetof(Parameters, cin), NULL},   {"h", "size_t", offsetof(Parameters, h), NULL},
        {"w", "size_t", offsetof(Parameters, w), NULL},       {"kh", "size_t", offsetof(Parameters, kh), NULL},
        {"cout", "size_t", offsetof(Parameters, cout), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_conv2d_channel_bias_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
