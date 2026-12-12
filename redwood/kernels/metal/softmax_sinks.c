typedef struct {
    unsigned int width, dtype, threads;
    unsigned int rank, shape[8], strides[8], sink_dtype, output_dtype;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { BF16 = 10, FP32 = 11 };

static float load_value(device const uchar *input, ulong index, uint dtype) {
    if (dtype == FP32) return ((device const float *)input)[index];
    if (dtype == BF16) return as_type<float>(uint(((device const ushort *)input)[index]) << 16);
    return float(((device const half *)input)[index]);
}

static ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static void store_value(device uchar *output, ulong index, uint dtype, float value) {
    if (dtype == FP32) ((device float *)output)[index] = value;
    else if (dtype == BF16) ((device ushort *)output)[index] = bf16(value);
    else ((device half *)output)[index] = half(value);
}

static float rounded(float value, uint dtype) {
    if (dtype == FP32) return value;
    if (dtype == BF16) return as_type<float>(uint(bf16(value)) << 16);
    return float(half(value));
}

static float numerator(float x, float maximum, uint dtype) {
    return rounded(precise::exp(rounded(x - maximum, dtype)), dtype);
}

kernel void softmax_rows(
    device const uchar *input [[buffer(0)]], device uchar *output [[buffer(1)]],
    constant Layout &p [[buffer(2)]],
    device const uchar *sinks [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[8];
    ulong start = ulong(row) * p.width;
    uint dtype = p.output_dtype;
    uint index = row, offset = 0;
    for (uint i = p.rank; i > 0; --i) {
        offset += (index % p.shape[i - 1]) * p.strides[i - 1];
        index /= p.shape[i - 1];
    }
    float sink = load_value(sinks, offset, p.sink_dtype);
    float maximum = (as_type<uint>(sink) & 0x7fffffffu) > 0x7f800000u ? INFINITY : sink;
    for (uint i = tid; i < p.width; i += p.threads) {
        float value = load_value(input, start + i, p.dtype);
        if ((as_type<uint>(value) & 0x7fffffffu) > 0x7f800000u) maximum = INFINITY;
        else maximum = max(maximum, value);
    }
    maximum = simd_max(maximum);
    if (p.threads > 32) {
        if (!lane) partials[simd] = maximum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maximum = simd_max(lane < p.threads / 32 ? partials[lane] : -INFINITY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Nonfinite rows need the scalar order since a NaN resets the running maximum.
    if (as_type<uint>(maximum) == 0x7f800000u) {
        if (!lane) {
            maximum = -INFINITY;
            bool unordered = false;
            for (uint i = 0; i < p.width; ++i) {
                float value = load_value(input, start + i, p.dtype);
                bool nan = (as_type<uint>(value) & 0x7fffffffu) > 0x7f800000u;
                if (unordered || nan || value > maximum) maximum = value;
                unordered = nan;
            }
            if (unordered || (as_type<uint>(sink) & 0x7fffffffu) > 0x7f800000u) maximum = sink;
            else maximum = max(maximum, sink);
        }
        maximum = simd_shuffle(maximum, 0);
    }
    if (as_type<uint>(maximum) == 0xff800000u) maximum = 0;
    float sum = 0;
    for (uint i = tid; i < p.width; i += p.threads) {
        sum += numerator(load_value(input, start + i, p.dtype), maximum, dtype);
    }
    sum = simd_sum(sum);
    if (p.threads > 32) {
        if (!lane) partials[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(lane < p.threads / 32 ? partials[lane] : 0.0f);
    }
    sum = rounded(sum, dtype);
    sum = rounded(sum + numerator(sink, maximum, dtype), dtype);
    float denominator = sum > 0 ? sum : 1;
    for (uint i = tid; i < p.width; i += p.threads) {
        float value = numerator(load_value(input, start + i, p.dtype), maximum, dtype);
        store_value(output, start + i, dtype, value / denominator);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_softmax_sinks);

typedef struct {
    size_t rows, width, rank;
    const size_t *shape, *sink_strides;
    uint32_t dtype, sink_dtype, output_dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    size_t span;
    if (p->width > UINT32_MAX - 256 || p->rows > UINT32_MAX / 256 ||
        !redwood_float(p->dtype) || !redwood_float(p->sink_dtype) ||
        !redwood_float(p->output_dtype) || !p->width ||
        p->rows > SIZE_MAX / sizeof(float) / p->width ||
        p->rank > 8 || !redwood_span(p->rank, p->shape, p->sink_strides, &span) ||
        span > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    size_t rows = 1;
    for (size_t axis = 0; axis < p->rank; ++axis) {
        if (p->shape[axis] > UINT32_MAX || p->sink_strides[axis] > UINT32_MAX ||
            rows * p->shape[axis] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        rows *= p->shape[axis];
    }
    if (rows != p->rows) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * redwood_itemsize(p->dtype);
    inputs[1] = span * redwood_itemsize(p->sink_dtype);
    outputs[0] = p->rows * p->width * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_softmax_sinks(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Layout layout = {
        .width = p->width, .dtype = p->dtype,
        .threads = p->width <= 128 ? 32 : p->width <= 512 ? 128 : 256
    };
    layout.rank = p->rank;
    layout.sink_dtype = p->sink_dtype;
    layout.output_dtype = p->output_dtype;
    for (size_t i = 0; i < p->rank; ++i) {
        layout.shape[i] = p->shape[i];
        layout.strides[i] = p->sink_strides[i];
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}, {inputs[1], 0}
    };
    const RedwoodMetalGrid grid = {{p->rows * layout.threads, 1, 1}, {layout.threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_softmax_sinks, "softmax_rows", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_softmax_sinks_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype, _product\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "\n"
           "def bind(context):\n"
           "    x, sinks, output = context.inputs['x'], context.inputs['sinks'], context.outputs[0]\n"
           "    axis = context.attrs.get('axis', -1)\n"
           "    if not x.shape or len(x.shape) > 9 or not isinstance(axis, int) or axis % len(x.shape) != len(x.shape) - 1:\n"
           "        raise ValueError('Softmax requires the final axis')\n"
           "    if x.dtype != output.dtype or x.dtype not in {'fp16', 'bf16', 'fp32'} or sinks.dtype not in {'fp16', 'bf16', 'fp32'} or output.shape != x.shape:\n"
           "        raise ValueError('Softmax requires floating tensors')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('Softmax requires contiguous input')\n"
           "    shape = x.shape[:-1] + (_constant_expression(1),)\n"
           "    strides = _broadcast_strides(sinks.shape, shape, sinks.strides)\n"
           "    return {'rows': _product(x.shape[:-1]), 'width': x.shape[-1], 'rank': len(shape) - 1, 'shape': shape[:-1], 'sink_strides': strides[:-1], 'dtype': _native_dtype(x.dtype), 'sink_dtype': _native_dtype(sinks.dtype), 'output_dtype': _native_dtype(output.dtype)}\n"
           "\n"
           "def pattern(x: Tensor, sinks: Tensor, *, axis: int = -1) -> tuple[Tensor, ...]:\n"
           "    return (Softmax(x, axis=axis, sinks=sinks),)\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_softmax_sinks_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"shape", "size_t", offsetof(Parameters, shape), "rank"},
        {"sink_strides", "size_t", offsetof(Parameters, sink_strides), "rank"},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"sink_dtype", "uint32_t", offsetof(Parameters, sink_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 8, fields, 2, 1,
        requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_softmax_sinks_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
