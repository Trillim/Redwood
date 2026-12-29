typedef struct {
    unsigned int length, inputs, outputs, taps, stride;
    unsigned int dtype, activated, residual;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { REDWOOD_BF16 = 10, REDWOOD_FP32 = 11 };

static inline float read_weight(device const uchar *data, uint index, uint type) {
    if (type == REDWOOD_FP32) return reinterpret_cast<device const float *>(data)[index];
    ushort bits = reinterpret_cast<device const ushort *>(data)[index];
    return type == REDWOOD_BF16 ? as_type<float>(uint(bits) << 16) : float(as_type<half>(bits));
}

static inline float finish(
    float value, uint row, uint column, device const uchar *bias,
    device const float *residual, constant Parameters &p
) {
    value += read_weight(bias, column, p.dtype);
    if (p.residual) value += residual[column * (p.length / p.stride) + row];
    if (p.activated && value < 0.0f) value = precise::exp(value) - 1.0f;
    return value;
}

kernel void mono(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const uchar *bias [[buffer(2)]], device const float *skip [[buffer(3)]],
    device float *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint2 id [[thread_position_in_grid]]
) {
    uint start = id.x * 4, length = p.length / p.stride;
    float4 sum = 0;
    for (uint tap = 0; tap < p.taps; ++tap) {
        float weight = read_weight(w, id.y * p.taps + tap, p.dtype);
        uint offset = tap + (start + 1) * p.stride - p.taps;
        for (uint i = 0; i < 4; ++i) {
            uint t = offset + i * p.stride;
            sum[i] += (t < p.length ? x[t] : 0) * weight;
        }
    }
    for (uint i = 0; i < 4 && start + i < length; ++i)
        out[id.y * length + start + i] = finish(sum[i], start+i, id.y, bias, skip, p);
}

kernel void causal(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const uchar *bias [[buffer(2)]], device const float *skip [[buffer(3)]],
    device float *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint rows = 2, cols = 2;
    uint channel = group.y * rows * 8, start = group.x * cols * 8;
    uint width = p.inputs * p.taps, count = p.length / p.stride;
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + (lane & 1) * 2;
    // Rounded-up reciprocal division is exact because width * taps <= 65536.
    uint inv = 65535u / p.taps + 1;
    simdgroup_float8x8 sums[rows][cols];
    for (uint i = 0; i < rows; ++i)
        for (uint j = 0; j < cols; ++j) sums[i][j] = simdgroup_float8x8(0);
    for (uint depth = 0; depth < width; depth += 8) {
        simdgroup_float8x8 a[rows];
        for (uint i = 0; i < rows; ++i) {
            uint base = (channel + i * 8 + r) * width + depth + c;
            a[i].thread_elements()[0] = read_weight(w, base, p.dtype);
            a[i].thread_elements()[1] = read_weight(w, base + 1, p.dtype);
        }
        uint feature = ((depth + r) * inv) >> 16;
        uint tap = depth + r - feature * p.taps;
        for (uint j = 0; j < cols; ++j) {
            simdgroup_float8x8 b;
            uint first = (start + j * 8 + c + 1) * p.stride + tap - p.taps;
            for (uint l = 0; l < 2; ++l) {
                uint pos = first + l * p.stride;
                b.thread_elements()[l] = pos < p.length ? x[feature * p.length + pos] : 0;
            }
            for (uint i = 0; i < rows; ++i)
                simdgroup_multiply_accumulate(sums[i][j], a[i], b, sums[i][j]);
        }
    }
    for (uint i = 0; i < rows; ++i) {
        uint q = channel + i * 8 + r;
        for (uint j = 0; j < cols; ++j)
            for (uint l = 0; l < 2; ++l) {
                uint t = start + c + j * 8 + l;
                if (t < count) out[q * count + t] = finish(sums[i][j].thread_elements()[l], t, q, bias, skip, p);
            }
    }
}


#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_causal_conv_bias);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->residual > p->activated || p->activated > 1 || !p->stride || p->length < p->stride || p->taps < p->stride || p->taps > 16 || p->inputs > 4096 / p->taps ||
        !p->inputs || (p->inputs != 1 && p->inputs % 8) || !p->outputs || p->outputs % 32 ||
        p->length > UINT32_MAX / p->inputs || p->length / p->stride > UINT32_MAX / p->outputs ||
        p->taps > UINT32_MAX / p->inputs / p->outputs || !redwood_float(p->dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = (size_t)p->length * p->inputs * sizeof(float);
    inputs[1] = (size_t)p->outputs * p->inputs * p->taps * redwood_itemsize(p->dtype);
    inputs[2] = p->outputs * redwood_itemsize(p->dtype);
    outputs[0] = (size_t)(p->length / p->stride) * p->outputs * sizeof(float);
    inputs[3] = p->residual ? outputs[0] : inputs[0];
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_causal_conv_bias(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {p, sizeof(*p)}
    };
    size_t length = p->length / p->stride;
    if (p->inputs == 1) {
        const RedwoodMetalGrid grid = {{(length + 3) / 4, p->outputs, 1}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_causal_conv_bias, "mono", bindings, grid);
    }
    const RedwoodMetalGrid grid = {{((length + 15) / 16) * 32, p->outputs / 16, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_causal_conv_bias, "causal", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_causal_conv_bias_rdl(void) {
    return "from redwood.rdl import Add, Conv, Elu, Pad, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "def pattern(x: Tensor, w: Tensor, bias: Tensor, *, taps: int, stride: int) -> tuple[Tensor, ...]:\n"
           "    padded = Pad(x, padding=((0, 0), (taps - stride, 0)))\n"
           "    y = Conv(padded, w, bias=bias, kernel=(taps,), stride=stride)\n"
           "    return (y,)\n"
           "def activated(x: Tensor, w: Tensor, b: Tensor, *, taps: int, stride: int) -> tuple[Tensor, ...]:\n"
           "    y, = pattern(x, w, b, taps=taps, stride=stride)\n"
           "    return (Elu(y),)\n"
           "def residual(x: Tensor, w: Tensor, b: Tensor, skip: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Elu(Add(skip, Conv(x, w, bias=b, kernel=(1,)))),)\n"
           "physical_inputs = ('x', 'w', 'bias', 'x')\n"
           "pattern_variants = {activated: ('x', 'w', 'b', 'x'), residual: ('x', 'w', 'b', 'skip')}\n"
           "def bind(c):\n"
           "    x, w, y = c.inputs['x'], c.inputs['w'], c.outputs[0]\n"
           "    b = c.inputs['b' if 'b' in c.inputs else 'bias']\n"
           "    taps, stride = (1, 1) if 'skip' in c.inputs else (c.attrs['taps'], c.attrs['stride'])\n"
           "    if len(x.shape) != 2 or len(w.shape) != 3 or len(y.shape) != 2 or b.shape != w.shape[:1]:\n"
           "        raise ValueError('expected channel-first input and channel bias')\n"
           "    if x.dtype != 'fp32' or y.dtype != 'fp32' or w.dtype != b.dtype or w.dtype not in ('bf16','fp16','fp32'):\n"
           "        raise ValueError('expected FP32 activations and matching floating parameters')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*c.inputs.values(), y)):\n"
           "        raise ValueError('expected contiguous inputs and output')\n"
           "    if 'skip' in c.inputs and (c.inputs['skip'].shape != y.shape or c.inputs['skip'].dtype != 'fp32'):\n"
           "        raise ValueError('expected a matching residual')\n"
           "    width, outputs = x.shape[0].value, w.shape[0].value\n"
           "    if (not width or not outputs or (width != 1 and width % 8) or outputs % 32 or not 0 < stride <= taps <= 16 or width * taps > 4096\n"
           "            or w.shape[1] != x.shape[0] or y.shape[0] != w.shape[0] or w.shape[2].value != taps):\n"
           "        raise ValueError('unsupported causal convolution dimensions')\n"
           "    return dict(length=x.shape[1], inputs=width, outputs=outputs, taps=taps, stride=stride,\n"
           "                dtype=_DTYPE_IDS[w.dtype], activated=int('b' in c.inputs), residual=int('skip' in c.inputs))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_causal_conv_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"length", "uint32_t", offsetof(Parameters, length), NULL},
        {"inputs", "uint32_t", offsetof(Parameters, inputs), NULL},
        {"outputs", "uint32_t", offsetof(Parameters, outputs), NULL},
        {"taps", "uint32_t", offsetof(Parameters, taps), NULL},
        {"stride", "uint32_t", offsetof(Parameters, stride), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"activated", "uint32_t", offsetof(Parameters, activated), NULL},
        {"residual", "uint32_t", offsetof(Parameters, residual), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_causal_conv_bias_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
