typedef struct {
    unsigned int rank, in_group, out_group, channel_stride;
    unsigned int input[3], output[3], window[3], stride[3], padding[3], dilation[3], spacing[3];
    unsigned int positions, taps, channels, channels_last;
    unsigned int x_type, w_type, y_type, compute_type;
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
    device uchar *y, constant Layout &p, uint channel, uint position, float value
) {
    value = rounded(value, p.compute_type);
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
        uint x = out * p.stride[d] + k * p.dilation[d] - p.padding[d];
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
    uint index [[thread_position_in_grid]]
) {
    uint channel = index / p.positions, pos = index % p.positions;
    uint first = channel / p.out_group * p.in_group;
    float result = 0;
    uint base = channel * p.in_group * p.taps;
    for (uint c = 0; c < p.in_group; ++c) {
        for (uint k = 0; k < p.taps; ++k) {
            uint offset = source_index(p, pos, k);
            if (offset == UINT_MAX) continue;
            float a = read_value(x, (first + c) * p.channel_stride + offset, p.x_type);
            float b = read_value(w, base + c * p.taps + k, p.w_type);
            result += a * b;
        }
    }
    store(y, p, channel, pos, result);
}

kernel void depthwise_rows(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device float *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint2 tile [[thread_position_in_grid]]
) {
    uint start = 4 * tile.x, c = tile.y;
    x += c * p.channel_stride + start;
    y += c * p.positions + start;
    if (p.positions - start >= 4) {
        float4 result = 0.0f;
        for (uint k = 0; k < p.taps; ++k) {
            float weight = read_value(w, c * p.taps + k, p.w_type);
            result += float4(*reinterpret_cast<device const packed_float4 *>(x + k * p.dilation[0])) * weight;
        }
        *reinterpret_cast<device packed_float4 *>(y) = result;
    } else {
        for (uint i = 0; i < p.positions - start; ++i) {
            float result = 0.0f;
            for (uint k = 0; k < p.taps; ++k) {
                result += x[i + k * p.dilation[0]] * read_value(w, c * p.taps + k, p.w_type);
            }
            y[i] = result;
        }
    }
}

// Read channels together from time-major inputs, then transpose the tile for contiguous writes.
kernel void depthwise(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tile[32 * 33];
    uint lane = tid % 32, c = group.x * 32 + lane;
    uint start = group.y * 32 + (tid / 32) * 8;
    if (c < p.channels) {
        float sums[8] = {};
        for (uint k = 0; k < p.taps; ++k) {
            float weight = read_value(w, c * p.taps + k, p.w_type);
            for (uint i = 0; i < 8; ++i) {
                uint t = (start + i) * p.stride[0] + k * p.dilation[0] - p.padding[0];
                if (t < p.input[0]) sums[i] += weight * read_value(x, c + t * p.spacing[0], p.x_type);
            }
        }
        for (uint i = 0; i < 8; ++i) tile[(start % 32 + i) * 33 + lane] = sums[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = group.y * 32 + lane;
    if (pos < p.positions) {
        for (uint i = tid / 32; i < 32; i += 4) {
            uint out = group.x * 32 + i;
            if (out < p.channels) store(y, p, out, pos, tile[lane * 33 + i]);
        }
    }
}

// Adjacent output windows form strided matrix rows when taps are contiguous.
// Load those windows directly, keeping small output tiles for long reductions.
template <uint split>
kernel void windowed(
    device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint row = group.z * p.out_group + group.y * (split == 1 ? 32 : 8) + (split == 1 ? simd * 8 : 0);
    uint col = min(group.x * 8, p.positions - 8);
    uint fr = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint fc = ((lane & 8) >> 1) + (lane & 1) * 2;
    uint width = p.in_group * p.taps;
    uint base = (row + fr) * width + fc;
    simdgroup_float8x8 sum(0);
    for (uint c = split == 1 ? 0 : simd; c < p.in_group; c += split) {
        uint input = (group.z * p.in_group + c) * p.channel_stride + col * p.stride[0];
        for (uint k = 0; k < p.taps; k += 8) {
            simdgroup_float8x8 a, b;
            uint offset = base + c * p.taps + k;
            a.thread_elements()[0] = read_value(w, offset, p.w_type);
            a.thread_elements()[1] = read_value(w, offset + 1, p.w_type);
            simdgroup_load(b, x + input + k, p.stride[0], ulong2(0), true);
            simdgroup_multiply_accumulate(sum, a, b, sum);
        }
    }
    float2 total(sum.thread_elements()[0], sum.thread_elements()[1]);
    if (split > 1) {
        threadgroup float2 partials[split][32];
        partials[simd][lane] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd) return;
        for (uint i = 1; i < split; ++i) total += partials[i][lane];
    }
    for (uint t = 0; t < 2; ++t) {
        uint pos = col + fc + t;
        if (pos >= group.x * 8) store(y, p, row + fr, pos, total[t]);
    }
}

template [[host_name("windowed")]] kernel decltype(windowed<1>) windowed<1>;
template [[host_name("split_windows")]] kernel decltype(windowed<8>) windowed<8>;

// Four SIMD groups compute a 32-channel by 32-position tile directly from the input.
kernel void tiled(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *y [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float activations[16 * 36], weights[32 * 20], result[32 * 32];
    uint row = (simd / 2) * 16, col = (simd % 2) * 16;
    uint start = group.x * 32, channel = group.y * 32;
    uint width = p.in_group * p.taps;
    simdgroup_float8x8 c00(0), c01(0), c10(0), c11(0);
    for (uint begin = 0; begin < width; begin += 16) {
        for (uint i = tid; i < 16 * 32; i += 128) {
            uint pos = start + i % 32;
            uint depth = begin + i / 32;
            float a = 0;
            if (depth < width && pos < p.positions) {
                uint offset = source_index(p, pos, depth % p.taps);
                uint c = group.z * p.in_group + depth / p.taps;
                if (offset != UINT_MAX) a = read_value(x, c * p.channel_stride + offset, p.x_type);
            }
            activations[(i / 32) * 36 + i % 32] = a;
            uint out = channel + i / 16;
            uint k = begin + i % 16;
            uint weight = (group.z * p.out_group + out) * width + k;
            weights[(i / 16) * 20 + i % 16] = out < p.out_group && k < width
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
    simdgroup_store(c00, result + row * 32 + col, 32);
    simdgroup_store(c01, result + row * 32 + col + 8, 32);
    simdgroup_store(c10, result + (row + 8) * 32 + col, 32);
    simdgroup_store(c11, result + (row + 8) * 32 + col + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) {
        uint out = channel + i / 32, pos = start + i % 32;
        if (out < p.out_group && pos < p.positions) {
            store(y, p, group.z * p.out_group + out, pos, result[i]);
        }
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_conv_nd);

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
        !redwood_float(p->weight_dtype) || !redwood_float(p->output_dtype)) {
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
        if (in + 2 * pad > UINT32_MAX || in + 2 * pad < extent ||
            out != (in + 2 * pad - extent) / stride + 1) {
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
    outputs[0] = positions * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_conv_nd(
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
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    if (layout.rank == 1 && layout.dilation[0] == 1 && !layout.padding[0] &&
        layout.spacing[0] == 1 && layout.stride[0] >= 8 && layout.taps % 8 == 0 &&
        layout.out_group % 32 == 0 && layout.positions >= 8 && p->input_dtype == REDWOOD_FP32) {
        // Split a long reduction when too few windows are available to fill the GPU.
        if (layout.in_group >= 128 && layout.in_group * layout.taps >= 4096 && layout.positions <= 256) {
            const RedwoodMetalGrid split = {
                {((layout.positions + 7ULL) / 8) * 256, layout.out_group / 8, p->groups}, {256, 1, 1}
            };
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd, "split_windows", bindings, split);
        }
        const RedwoodMetalGrid grid = {
            {((layout.positions + 7ULL) / 8) * 128, layout.out_group / 32, p->groups},
            {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd, "windowed", bindings, grid);
    }
    bool depthwise = layout.rank == 1 && layout.in_group == 1 && layout.out_group == 1 &&
        !layout.channels_last;
    if (depthwise && layout.spacing[0] == 1 && layout.stride[0] == 1 && !layout.padding[0] &&
        p->input_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 && layout.positions >= 16) {
        const RedwoodMetalGrid grid = {{(layout.positions + 3ULL) / 4, p->outputs, 1}, {0, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd, "depthwise_rows", bindings, grid);
    }
    if (depthwise && layout.channel_stride == 1 && layout.positions >= 16) {
        const RedwoodMetalGrid grid = {
            {((p->outputs + 31) / 32) * 128, (layout.positions + 31ULL) / 32, 1},
            {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd, "depthwise", bindings, grid);
    }
    if (layout.out_group >= 16 && layout.in_group >= 8 && layout.positions >= 8) {
        const RedwoodMetalGrid grid = {
            {((layout.positions + 31ULL) / 32) * 128, (layout.out_group + 31ULL) / 32, p->groups},
            {128, 1, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd, "tiled", bindings, grid);
    }
    const RedwoodMetalGrid grid = {{p->outputs * layout.positions, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv_nd, "direct", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_conv_nd_rdl(void) {
    return "from redwood.rdl import Cast, Conv, DType, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "def pattern(x: Tensor, weight: Tensor, *,\n"
           "            kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1,\n"
           "            dtype: DType | None=None) -> tuple[Tensor, ...]:\n"
           "    result = Conv(x, weight, kernel=kernel, stride=stride,\n"
           "                  padding=padding, dilation=dilation, groups=groups)\n"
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
           "    out = w.shape[0]\n"
           "    if (w.shape[1] != _constant_expression(channels.value // groups)\n"
           "            or y.shape[0] != out or out.op != 'const' or out.value % groups):\n"
           "        raise ValueError('convolution channel shapes differ')\n"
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
           "                output_dtype=_DTYPE_IDS[y.dtype], bias_dtype=_DTYPE_IDS['fp32'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_conv_nd_parameters(void) {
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
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_conv_nd_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
