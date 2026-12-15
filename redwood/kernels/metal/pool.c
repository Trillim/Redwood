typedef struct {
    unsigned int rank, positions, taps;
    unsigned int input[3], spacing[3], output[3], window[3], stride[3], padding[3], dilation[3];
    unsigned int channel_stride, average, include_padding;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void pool(
    device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
    constant Layout &p [[buffer(2)]], uint index [[thread_position_in_grid]]
) {
    uint base = index / p.positions * p.channel_stride, pos = index % p.positions;
    uint origin[3];
    for (uint i = p.rank; i > 0; --i) {
        uint d = i - 1;
        origin[d] = pos % p.output[d] * p.stride[d];
        pos /= p.output[d];
    }
    uint count = 0;
    float result = p.average ? 0.0f : -INFINITY;
    for (uint k = 0; k < p.taps; ++k) {
        uint tap = k, offset = base;
        bool valid = true, declared = true;
        for (uint i = p.rank; i > 0; --i) {
            uint d = i - 1;
            uint coordinate = origin[d] + tap % p.window[d] * p.dilation[d];
            tap /= p.window[d];
            uint input = coordinate - p.padding[d];
            valid = valid && input < p.input[d];
            declared = declared && coordinate < p.input[d] + 2 * p.padding[d];
            offset += input * p.spacing[d];
        }
        if (p.average) {
            if (valid) result += x[offset];
            count += p.include_padding ? declared : valid;
        } else {
            float value = valid ? x[offset] : -INFINITY;
            result = result >= value ? result : value;
        }
    }
    y[index] = p.average ? result / float(count) : result;
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_pool);

typedef struct {
    size_t dimensions, channels, channel_stride;
    const size_t *input_shape, *input_strides, *output_shape;
    const size_t *kernel, *stride, *padding, *dilation;
    uint32_t average, ceil_mode, count_include_pad;
} Parameters;

static bool product(size_t count, const size_t *shape, size_t *result) {
    *result = 1;
    for (size_t axis = 0; axis < count; ++axis) {
        if (!shape[axis] || *result > UINT32_MAX / shape[axis]) {
            return false;
        }
        *result *= shape[axis];
    }
    return true;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    size_t input, output, kernel;
    if (!p->dimensions || p->dimensions > 3 || !p->channels || p->average > 1 ||
        p->channel_stride > UINT32_MAX ||
        p->ceil_mode > 1 || p->count_include_pad > 1 ||
        !product(p->dimensions, p->input_shape, &input) ||
        !product(p->dimensions, p->output_shape, &output) ||
        !product(p->dimensions, p->kernel, &kernel)) {
        return REDWOOD_ERROR;
    }
    for (size_t axis = 0; axis < p->dimensions; ++axis) {
        size_t length = p->input_shape[axis], pad = p->padding[axis];
        size_t dilation = p->dilation[axis], stride = p->stride[axis], k = p->kernel[axis];
        if (!stride || !dilation || p->input_strides[axis] > UINT32_MAX || stride > UINT32_MAX || dilation > UINT32_MAX ||
            length > UINT32_MAX || pad > UINT32_MAX / 2 ||
            length > UINT32_MAX - 2 * pad || k - 1 > (UINT32_MAX - 1) / dilation) {
            return REDWOOD_ERROR;
        }
        size_t effective = dilation * (k - 1) + 1;
        size_t padded = length + 2 * pad;
        size_t rounding = p->ceil_mode ? stride - 1 : 0;
        if (padded > UINT32_MAX - rounding || padded + rounding < effective) {
            return REDWOOD_ERROR;
        }
        size_t expected = (padded + rounding - effective) / stride + 1;
        if (p->ceil_mode && (expected - 1) * stride >= length + pad) {
            --expected;
        }
        if (expected != p->output_shape[axis] || expected - 1 > UINT32_MAX / stride ||
            (expected - 1) * stride > UINT32_MAX - effective) {
            return REDWOOD_ERROR;
        }
    }
    size_t span;
    if (!redwood_span(p->dimensions, p->input_shape, p->input_strides, &span) ||
        (p->channel_stride && p->channels - 1 > (SIZE_MAX - span) / p->channel_stride)) {
        return REDWOOD_ERROR;
    }
    span += (p->channels - 1) * p->channel_stride;
    if (span > UINT32_MAX || output > UINT32_MAX / p->channels) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    outputs[0] = p->channels * output * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_pool(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Layout layout = {
        .rank = p->dimensions, .positions = 1, .taps = 1,
        .channel_stride = p->channel_stride, .average = p->average,
        .include_padding = p->count_include_pad
    };
    for (size_t d = 0; d < p->dimensions; ++d) {
        layout.input[d] = p->input_shape[d];
        layout.spacing[d] = p->input_strides[d];
        layout.output[d] = p->output_shape[d];
        layout.window[d] = p->kernel[d];
        layout.stride[d] = p->stride[d];
        layout.padding[d] = p->padding[d];
        layout.dilation[d] = p->dilation[d];
        layout.positions *= layout.output[d];
        layout.taps *= layout.window[d];
    }
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}};
    const RedwoodMetalGrid grid = {{p->channels * layout.positions, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_pool, "pool", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_pool_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, *, kernel: tuple[int, ...], mode: str = 'max', stride = None, padding = 0, dilation = 1, ceil_mode: bool = False, count_include_pad: bool = True) -> tuple[Tensor, ...]:\n"
           "    return (Pool(x, kernel=kernel, mode=mode, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode, count_include_pad=count_include_pad),)\n"
           "def bind(c):\n"
           "    x,o=c.inputs['x'],c.outputs[0]\n"
           "    k = c.attrs['kernel']\n"
           "    n = len(k)\n"
           "    if not 1<=n<=3 or any(not isinstance(v,int) or v<=0 for v in k):\n"
           "        raise ValueError('pooling requires one to three positive kernel dimensions')\n"
           "    if x.dtype!='fp32' or o.dtype!='fp32' or len(x.shape)!=n+1 or len(o.shape)!=n+1:\n"
           "        raise ValueError('pooling requires channel-first fp32 input/output')\n"
           "    if o.shape[0]!=x.shape[0] or (o.strides or _contiguous_strides(o.shape))!=_contiguous_strides(o.shape):\n"
           "        raise ValueError('pooling requires matching channels and contiguous output')\n"
           "    def axes(name,default):\n"
           "        v = c.attrs.get(name, default)\n"
           "        v = default if v is None else v\n"
           "        v=(v,)*n if isinstance(v,int) else v\n"
           "        if not isinstance(v,tuple) or len(v)!=n or any(not isinstance(a,int) or a<(0 if name=='padding' else 1) for a in v):\n"
           "            raise ValueError('invalid pooling '+name)\n"
           "        return v\n"
           "    mode=c.attrs.get('mode','max')\n"
           "    if mode not in ('max','avg'):\n"
           "        raise ValueError('invalid pooling mode')\n"
           "    xs=x.strides or _contiguous_strides(x.shape)\n"
           "    return dict(dimensions=n, channels=x.shape[0], channel_stride=xs[0],\n"
           "                input_shape=x.shape[1:], input_strides=xs[1:], output_shape=o.shape[1:],\n"
           "                kernel=k, stride=axes('stride', k), padding=axes('padding', 0),\n"
           "                dilation=axes('dilation', 1), average=int(mode == 'avg'),\n"
           "                ceil_mode=int(c.attrs.get('ceil_mode', False)),\n"
           "                count_include_pad=int(c.attrs.get('count_include_pad', True)))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_pool_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"dimensions", "size_t", offsetof(Parameters, dimensions), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"channel_stride", "size_t", offsetof(Parameters, channel_stride), NULL},
        {"input_shape", "size_t", offsetof(Parameters, input_shape), "dimensions"},
        {"input_strides", "size_t", offsetof(Parameters, input_strides), "dimensions"},
        {"output_shape", "size_t", offsetof(Parameters, output_shape), "dimensions"},
        {"kernel", "size_t", offsetof(Parameters, kernel), "dimensions"},
        {"stride", "size_t", offsetof(Parameters, stride), "dimensions"},
        {"padding", "size_t", offsetof(Parameters, padding), "dimensions"},
        {"dilation", "size_t", offsetof(Parameters, dilation), "dimensions"},
        {"average", "uint32_t", offsetof(Parameters, average), NULL},
        {"ceil_mode", "uint32_t", offsetof(Parameters, ceil_mode), NULL},
        {"count_include_pad", "uint32_t", offsetof(Parameters, count_include_pad), NULL}
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields)/sizeof(fields[0]), fields,
        1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_pool_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
