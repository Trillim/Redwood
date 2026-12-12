#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    size_t row_stride;
    size_t column_stride;
    unsigned int input_dtype;
    unsigned int weight_dtype;
    unsigned int output_dtype;
    float eps;
    float weight_offset;
} Parameters;

#if defined(__METAL_VERSION__)

enum { FP16 = 9, BF16, FP32 };

static inline float load(device const ushort *data, size_t index, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[index];
    if (dtype == FP16) return float(as_type<half>(data[index]));
    return as_type<float>(uint(data[index]) << 16);
}

static inline ushort to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static inline void store(device ushort *data, size_t index, float x, uint dtype) {
    if (dtype == FP32) {
        reinterpret_cast<device float *>(data)[index] = x;
    } else {
        data[index] = dtype == BF16 ? to_bf16(x) : as_type<ushort>(half(x));
    }
}

static inline float row_sum(float value, uint tid, uint threads, threadgroup float *totals) {
    float part = simd_sum(value);
    if (threads == 32) return part;
    uint lane = tid % 32;
    if (!lane) totals[tid / 32] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < threads / 32 ? totals[lane] : 0.0f);
}

kernel void normalize(
    device const ushort *input [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device ushort *output [[buffer(2)]],
    constant Parameters &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group_size [[threads_per_threadgroup]]
) {
    uint threads = group_size.x;
    size_t offset = group.y * p.width;
    size_t start = group.y * p.row_stride;
    threadgroup float squares[8];
    float sum = 0.0f;
    for (size_t i = tid; i < p.width; i += threads) {
        float x = load(input, start + i * p.column_stride, p.input_dtype);
        sum += x * x;
    }
    sum = row_sum(sum, tid, threads, squares);
    float denominator = sqrt(sum / float(p.width) + p.eps);
    for (size_t i = tid; i < p.width; i += threads) {
        float x = load(input, start + i * p.column_stride, p.input_dtype);
        float value = x / denominator;
        value *= load(weight, i, p.weight_dtype) + p.weight_offset;
        store(output, offset + i, value, p.output_dtype);
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_rmsnorm);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX / p->width ||
        !isfinite(p->eps) || p->eps < 0.0f ||
        !redwood_float(p->input_dtype) || !redwood_float(p->weight_dtype) ||
        !redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    const size_t shape[] = {p->rows, p->width};
    const size_t strides[] = {p->row_stride, p->column_stride};
    size_t span;
    if (!redwood_span(2, shape, strides, &span) || span > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = p->width * redwood_itemsize(p->weight_dtype);
    outputs[0] = p->rows * p->width * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || (p->input_dtype == p->output_dtype &&
           p->column_stride == 1 && p->row_stride == p->width));
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rmsnorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    size_t threads = p->width <= 256 ? 32 : p->width <= 1024 ? 128 : 256;
    const RedwoodMetalGrid grid = {{threads, p->rows, 1}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm, "normalize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rmsnorm_rdl(void) {
    return "from redwood.rdl import DType, RMSNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _expression\n"
           "def bind(c):\n"
           "    x, weight, output = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    if not x.shape or weight.shape != x.shape[-1:] or x.shape != output.shape:\n"
           "        raise ValueError('RMSNorm requires a matching channel vector')\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (x, weight, output)):\n"
           "        raise ValueError('RMSNorm requires floating tensors')\n"
           "    if weight.strides and weight.strides != _contiguous_strides(weight.shape):\n"
           "        raise ValueError('RMSNorm requires contiguous weights')\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    axes = [(d, s) for d, s in zip(x.shape[:-1], strides[:-1]) if d.op != 'const' or d.value != 1]\n"
           "    row_stride = axes[-1][1] if axes else x.shape[-1]\n"
           "    expected = row_stride\n"
           "    for dimension, stride in reversed(axes):\n"
           "        if stride != expected:\n"
           "            raise ValueError('RMSNorm rows must flatten regularly')\n"
           "        expected = _expression('mul', expected, dimension)\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], row_stride=row_stride,\n"
           "                column_stride=strides[-1], input_dtype=_DTYPE_IDS[x.dtype],\n"
           "                weight_dtype=_DTYPE_IDS[weight.dtype], output_dtype=_DTYPE_IDS[output.dtype],\n"
           "                eps=float(c.attrs.get('eps', 1e-6)), weight_offset=float(c.attrs.get('weight_offset', 0.0)))\n"
           "def pattern(x: Tensor, weight: Tensor, *, eps: float = 1e-6, weight_offset: float = 0.0, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rmsnorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"row_stride", "size_t", offsetof(Parameters, row_stride), NULL},
        {"column_stride", "size_t", offsetof(Parameters, column_stride), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rmsnorm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
