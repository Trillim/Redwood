typedef struct {
    unsigned int rank, in_group, out_group, channel_stride;
    unsigned int input[3], output[3], window[3], stride[3], padding[3], dilation[3], spacing[3];
    unsigned int positions, taps, channels, channels_last;
    unsigned int x_type, w_type, y_type, compute_type, bias_type;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { FP16, BF16, FP32 };

static inline float read_value(device const uchar *data, uint index, uint type) {
    if (type == FP32) return reinterpret_cast<device const float *>(data)[index];
    ushort word = reinterpret_cast<device const ushort *>(data)[index];
    return type == FP16 ? float(as_type<half>(word)) : as_type<float>(uint(word) << 16);
}

static inline ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffff) > 0x7f800000) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

static inline float rounded(float value, uint type) {
    if (type == FP16) return float(half(value));
    if (type == BF16) return as_type<float>(uint(bf16(value)) << 16);
    return value;
}

static inline void store(
    device uchar *y, device const uchar *bias, constant Layout &p, uint channel, uint position, float value
) {
    value = rounded(value, p.compute_type);
    value += read_value(bias, channel, p.bias_type);
    if (p.compute_type == p.bias_type) value = rounded(value, p.compute_type);
    uint index = p.channels_last ? position * p.channels + channel : channel * p.positions + position;
    if (p.y_type == FP32) {
        reinterpret_cast<device float *>(y)[index] = value;
    } else {
        reinterpret_cast<device ushort *>(y)[index] = p.y_type == BF16
            ? bf16(value) : as_type<ushort>(half(value));
    }
}

static inline uint source_index(constant Layout &p, uint pos, uint tap) {
    uint offset = 0;
    for (uint i = p.rank; i > 0; --i) {
        uint d = i - 1;
        uint out = d ? pos % p.output[d] : pos;
        uint k = d ? tap % p.window[d] : tap;
        if (out + p.padding[d] < k * p.dilation[d]) return UINT_MAX;
        uint x = out + p.padding[d] - k * p.dilation[d];
        if (x % p.stride[d]) return UINT_MAX;
        x /= p.stride[d];
        if (x >= p.input[d]) return UINT_MAX;
        offset += x * p.spacing[d];
        pos /= p.output[d];
        tap /= p.window[d];
    }
    return offset;
}

kernel void direct(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    uint channel = index / p.positions, pos = index % p.positions;
    uint first = channel / p.out_group * p.in_group;
    float result = 0;
    for (uint k = 0; k < p.taps; ++k) {
        uint offset = source_index(p, pos, k);
        if (offset == UINT_MAX) continue;
        float partial = 0;
        for (uint c = first; c < first + p.in_group; ++c) {
            uint weight = (c * p.out_group + channel % p.out_group) * p.taps + k;
            float a = read_value(x, c * p.channel_stride + offset, p.x_type);
            partial += a * read_value(w, weight, p.w_type);
        }
        result = rounded(result + rounded(partial, p.compute_type), p.compute_type);
    }
    store(y, bias, p, channel, pos, result);
}

// A two-stride filter projects each sample into two adjacent output blocks.
// Flatten output channels and stride phases together to read the filters in order.
kernel void upsample(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint step = p.stride[0];
    uint fr = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint fc = ((lane & 8) >> 1) + (lane & 1) * 2;
    uint row = group.x * 32 + (simd / 2) * 16 + fr;
    uint col = group.y * 32 + (simd % 2) * 16 + fc;
    simdgroup_float8x8 sums[2][2];
    uint filters[2][2];
    for (uint j = 0; j < 2; ++j) {
        for (uint t = 0; t < 2; ++t) {
            uint f = col + j * 8 + t;
            filters[j][t] = f + (f / step) * step;
        }
        for (uint i = 0; i < 2; ++i) sums[i][j] = simdgroup_float8x8(0);
    }
    for (uint tap = 0; tap < 2; ++tap) {
        for (uint start = 0; start < p.in_group; start += 8) {
            uint k = group.z * p.in_group + start;
            simdgroup_float8x8 a[2];
            for (uint i = 0; i < 2; ++i) {
                uint pos = row + i * 8 - tap;
                for (uint t = 0; t < 2; ++t)
                    a[i].thread_elements()[t] = pos < p.input[0] ? x[(k + fc + t) * p.channel_stride + pos] : 0;
            }
            uint base = (k + fr) * p.out_group * p.taps + tap * step;
            for (uint j = 0; j < 2; ++j) {
                simdgroup_float8x8 b;
                for (uint t = 0; t < 2; ++t)
                    b.thread_elements()[t] = read_value(w, base + filters[j][t], p.w_type);
                for (uint i = 0; i < 2; ++i)
                    simdgroup_multiply_accumulate(sums[i][j], a[i], b, sums[i][j]);
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        if (row + i * 8 > p.input[0]) continue;
        for (uint j = 0; j < 2; ++j) {
            for (uint t = 0; t < 2; ++t) {
                uint f = col + j * 8 + t;
                uint pos = (row + i * 8) * step + f % step - p.padding[0];
                if (pos < p.positions)
                    store(y, bias, p, group.z * p.out_group + f / step, pos, sums[i][j].thread_elements()[t]);
            }
        }
    }
}

// Four SIMD groups compute a 32-channel by 32-position tile directly from the input.
kernel void tiled(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float activations[16 * 36], weights[32 * 20], result[32 * 32];
    uint row = (simd / 2) * 16, col = (simd % 2) * 16;
    uint channel = group.y * 32;
    // Group positions by stride phase, skipping taps that cannot contribute.
    uint step = p.stride[0], phase = group.x % step;
    uint start = group.x / step * 32;
    uint tap_start = (phase + p.padding[0]) % step;
    simdgroup_float8x8 c00(0), c01(0), c10(0), c11(0);
    for (uint k = tap_start; k < p.taps; k += step) {
        for (uint begin = 0; begin < p.in_group; begin += 16) {
            for (uint i = tid; i < 16 * 32; i += 128) {
                uint pos = start + i % 32;
                uint c = begin + i / 32;
                uint input_pos = pos + (phase + p.padding[0]) / step - k / step;
                float a = 0;
                if (input_pos < p.input[0] && c < p.in_group) {
                    uint offset = (group.z * p.in_group + c) * p.channel_stride + input_pos * p.spacing[0];
                    a = read_value(x, offset, p.x_type);
                }
                activations[(i / 32) * 36 + i % 32] = a;
                uint out = channel + i / 16;
                uint ic = begin + i % 16;
                uint weight = ((group.z * p.in_group + ic) * p.out_group + out) * p.taps + k;
                weights[(i / 16) * 20 + i % 16] = out < p.out_group && ic < p.in_group
                    ? read_value(w, weight, p.w_type) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 16; i += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, weights + row * 20 + i, 20);
                simdgroup_load(a1, weights + (row + 8) * 20 + i, 20);
                simdgroup_load(b0, activations + i * 36 + col, 36);
                simdgroup_load(b1, activations + i * 36 + col + 8, 36);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(c00, result + row * 32 + col, 32);
    simdgroup_store(c01, result + row * 32 + col + 8, 32);
    simdgroup_store(c10, result + (row + 8) * 32 + col, 32);
    simdgroup_store(c11, result + (row + 8) * 32 + col + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) {
        uint out = channel + i / 32, pos = (start + i % 32) * step + phase;
        if (out < p.out_group && pos < p.positions) {
            store(y, bias, p, group.z * p.out_group + out, pos, result[i]);
        }
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_conv_transpose_nd_bias);

typedef struct {
    size_t dimensions, channels, outputs, groups;
    const size_t *input_shape, *output_shape, *kernel, *stride, *padding, *dilation, *output_padding;
    uint32_t input_dtype, weight_dtype, bias_dtype, output_dtype, channels_last;
    size_t channel_stride;
    const size_t *input_strides;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->dimensions || p->dimensions > 3 || !p->channels || !p->outputs || !p->groups ||
        p->channels > UINT32_MAX || p->outputs > UINT32_MAX || p->channel_stride > UINT32_MAX ||
        p->channels_last > 1 ||
        p->channels % p->groups || p->outputs % p->groups || !redwood_float(p->input_dtype) ||
        !redwood_float(p->weight_dtype) || !redwood_float(p->output_dtype) || !redwood_float(p->bias_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t positions = p->outputs, weights = p->channels / p->groups * p->outputs;
    for (size_t d = 0; d < p->dimensions; ++d) {
        size_t in = p->input_shape[d], out = p->output_shape[d], taps = p->kernel[d];
        size_t pad = p->padding[d], stride = p->stride[d], dilation = p->dilation[d];
        if (!in || !out || !taps || !stride || !dilation ||
            in > UINT32_MAX || out > UINT32_MAX / positions || taps > UINT32_MAX / weights ||
            pad > UINT32_MAX || stride > UINT32_MAX || dilation > UINT32_MAX ||
            p->input_strides[d] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        size_t extent = (taps - 1) * dilation + 1;
        size_t extra = p->output_padding[d];
        if (extra > UINT32_MAX || extent > UINT32_MAX || (in - 1) * stride > UINT32_MAX ||
            out + 2 * pad != (in - 1) * stride + extent + extra || out + pad > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        positions *= out;
        weights *= taps;
    }
    size_t span;
    if (!redwood_span(p->dimensions, p->input_shape, p->input_strides, &span) ||
        span > UINT32_MAX || (p->channels - 1) * p->channel_stride > UINT32_MAX - span) {
        return REDWOOD_ERROR;
    }
    span += (p->channels - 1) * p->channel_stride;
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = weights * redwood_itemsize(p->weight_dtype);
    inputs[2] = p->outputs * redwood_itemsize(p->bias_dtype);
    outputs[0] = positions * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_conv_transpose_nd_bias(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Layout layout = {
        .rank = p->dimensions, .in_group = p->channels / p->groups,
        .out_group = p->outputs / p->groups, .channel_stride = p->channel_stride,
        .positions = 1, .taps = 1, .channels = p->outputs, .channels_last = p->channels_last,
        .x_type = p->input_dtype - REDWOOD_FP16, .w_type = p->weight_dtype - REDWOOD_FP16,
        .y_type = p->output_dtype - REDWOOD_FP16,
        .compute_type = (p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32) - REDWOOD_FP16,
        .bias_type = p->bias_dtype - REDWOOD_FP16,
    };
    for (size_t d = 0; d < p->dimensions; ++d) {
        layout.input[d] = p->input_shape[d];
        layout.output[d] = p->output_shape[d];
        layout.window[d] = p->kernel[d];
        layout.stride[d] = p->stride[d];
        layout.padding[d] = p->padding[d];
        layout.dilation[d] = p->dilation[d];
        layout.spacing[d] = p->input_strides[d];
        layout.positions *= layout.output[d];
        layout.taps *= layout.window[d];
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}, {inputs[2], 0}
    };
    if (layout.rank == 1 && layout.dilation[0] == 1 && layout.out_group >= 16 &&
        layout.in_group >= 8 && layout.positions / layout.stride[0] >= 8 &&
        layout.compute_type == REDWOOD_FP32 - REDWOOD_FP16) {
        size_t step = layout.stride[0], tile = step * 32;
        if (layout.taps == 2 * step && !p->output_padding[0] && layout.spacing[0] == 1 &&
            layout.in_group % 8 == 0 && layout.out_group * step % 32 == 0 &&
            (layout.input[0] + 1ULL) * step <= UINT32_MAX && p->input_dtype == REDWOOD_FP32) {
            const RedwoodMetalGrid grid = {
                {((layout.input[0] + 32ULL) / 32) * 128, layout.out_group * step / 32, p->groups},
                {128, 1, 1}
            };
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_transpose_nd_bias, "upsample", bindings, grid);
        }
        const RedwoodMetalGrid grid = {
            {((layout.positions + tile - 1) / tile) * step * 128, (layout.out_group + 31ULL) / 32, p->groups},
            {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_transpose_nd_bias, "tiled", bindings, grid);
    }
    const RedwoodMetalGrid grid = {{p->outputs * layout.positions, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_transpose_nd_bias, "direct", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_conv_transpose_nd_bias_rdl(void) {
    return "from redwood.rdl import Cast, ConvTranspose, DType, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _constant_expression, _expression\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *,\n"
           "            kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1,\n"
           "            dtype: DType | None=None, output_padding=0) -> tuple[Tensor, ...]:\n"
           "    result = ConvTranspose(x, weight, kernel=kernel, stride=stride,\n"
           "                  padding=padding, dilation=dilation, groups=groups, bias=bias, output_padding=output_padding)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "\n"
           "def bind(c):\n"
           "    x, w, y = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    k, groups = c.attrs['kernel'], c.attrs.get('groups', 1)\n"
           "    n = len(k)\n"
           "    if not 1 <= n <= 3 or any(v <= 0 for v in k):\n"
           "        raise ValueError('convolution requires one to three positive kernel dimensions')\n"
           "    if len(x.shape) != n + 1 or len(w.shape) != n + 2 or len(y.shape) != n + 1:\n"
           "        raise ValueError('convolution ranks differ')\n"
           "    channels = x.shape[0]\n"
           "    if groups <= 0 or channels.op != 'const' or channels.value % groups:\n"
           "        raise ValueError('convolution requires fixed divisible channels')\n"
           "    if w.shape[2:] != tuple(_constant_expression(v) for v in k):\n"
           "        raise ValueError('convolution weight kernel differs')\n"
           "    out = _expression('mul', w.shape[1], _constant_expression(groups))\n"
           "    if w.shape[0] != channels or y.shape[0] != out:\n"
           "        raise ValueError('transposed convolution channel shapes differ')\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (x, w, y)):\n"
           "        raise ValueError('convolution requires floating tensors')\n"
           "    def matches(t, expected):\n"
           "        strides = t.strides or _contiguous_strides(t.shape)\n"
           "        return all(size == _constant_expression(1) or actual == wanted\n"
           "                   for size, actual, wanted in zip(t.shape, strides, expected, strict=True))\n"
           "    if not matches(w, _contiguous_strides(w.shape)):\n"
           "        raise ValueError('convolution requires contiguous weights')\n"
           "    last = not matches(y, _contiguous_strides(y.shape))\n"
           "    if last:\n"
           "        expected = (_constant_expression(1), *_contiguous_strides((*y.shape[1:], out))[:-1])\n"
           "        if not matches(y, expected):\n"
           "            raise ValueError('convolution requires channel-first or channel-last output storage')\n"
           "    bias = c.inputs['bias']\n"
           "    if bias.shape != (out,) or bias.dtype not in ('fp16', 'bf16', 'fp32'):\n"
           "        raise ValueError('convolution requires a floating bias per output channel')\n"
           "    if not matches(bias, _contiguous_strides(bias.shape)):\n"
           "        raise ValueError('convolution requires contiguous bias')\n"
           "    def axes(name, default):\n"
           "        value = c.attrs.get(name, default)\n"
           "        values = (value,) * n if isinstance(value, int) else value\n"
           "        minimum = 0 if name in ('padding', 'output_padding') else 1\n"
           "        if not isinstance(values, tuple) or len(values) != n or any(not isinstance(v, int) or v < minimum for v in values):\n"
           "            raise ValueError('invalid convolution ' + name)\n"
           "        return values\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    return dict(dimensions=n, channels=channels, outputs=out, groups=groups,\n"
           "                input_shape=x.shape[1:], output_shape=y.shape[1:], kernel=k,\n"
           "                channel_stride=xs[0], input_strides=xs[1:], channels_last=int(last),\n"
           "                stride=axes('stride', 1), padding=axes('padding', 0),\n"
           "                dilation=axes('dilation', 1), output_padding=axes('output_padding', 0),\n"
           "                input_dtype=_DTYPE_IDS[x.dtype], weight_dtype=_DTYPE_IDS[w.dtype],\n"
           "                output_dtype=_DTYPE_IDS[y.dtype], bias_dtype=_DTYPE_IDS[bias.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_conv_transpose_nd_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"dimensions", "size_t", offsetof(Parameters, dimensions), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"groups", "size_t", offsetof(Parameters, groups), NULL},
        {"input_shape", "size_t", offsetof(Parameters, input_shape), "dimensions"},
        {"output_shape", "size_t", offsetof(Parameters, output_shape), "dimensions"},
        {"kernel", "size_t", offsetof(Parameters, kernel), "dimensions"},
        {"stride", "size_t", offsetof(Parameters, stride), "dimensions"},
        {"padding", "size_t", offsetof(Parameters, padding), "dimensions"},
        {"dilation", "size_t", offsetof(Parameters, dilation), "dimensions"},
        {"output_padding", "size_t", offsetof(Parameters, output_padding), "dimensions"},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"channels_last", "uint32_t", offsetof(Parameters, channels_last), NULL},
        {"channel_stride", "size_t", offsetof(Parameters, channel_stride), NULL},
        {"input_strides", "size_t", offsetof(Parameters, input_strides), "dimensions"},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_conv_transpose_nd_bias_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
