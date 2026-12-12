#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t batches;
    size_t rows;
    size_t width;
    size_t batch_stride;
    size_t row_stride;
    size_t column_stride;
    unsigned int dtype;
    float eps;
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

static inline float rounded(float x, uint dtype) {
    if (dtype == BF16) return as_type<float>(uint(to_bf16(x)) << 16);
    return dtype == FP16 ? float(half(x)) : x;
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
    device ushort *output [[buffer(1)]],
    constant Parameters &p [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 group_size [[threads_per_threadgroup]]
) {
    uint threads = group_size.x;
    size_t offset = (group.z * p.rows + group.y) * p.width;
    size_t start = group.z * p.batch_stride + group.y * p.row_stride;
    threadgroup float squares[8];
    float sum = 0.0f;
    for (size_t i = tid; i < p.width; i += threads) {
        float x = load(input, start + i * p.column_stride, p.dtype);
        sum += rounded(x * x, p.dtype);
    }
    sum = row_sum(sum, tid, threads, squares);
    float added = rounded(rounded(sum, p.dtype) + rounded(p.eps, p.dtype), p.dtype);
    float denominator = rounded(sqrt(added), p.dtype);
    for (size_t i = tid; i < p.width; i += threads) {
        float x = load(input, start + i * p.column_stride, p.dtype);
        float value = x / denominator;
        store(output, offset + i, value, p.dtype);
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_l2norm);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->batches, p->rows, p->width};
    const size_t strides[] = {p->batch_stride, p->row_stride, p->column_stride};
    size_t span;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX || p->batches > UINT32_MAX ||
        p->rows * p->batches > UINT32_MAX / p->width ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        !isfinite(p->eps) || p->eps < 0.0f || !redwood_float(p->dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->dtype);
    outputs[0] = p->batches * p->rows * p->width * redwood_itemsize(p->dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || (p->column_stride == 1 &&
           p->row_stride == p->width && (p->batches <= 1 || p->batch_stride == p->rows * p->width)));
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_l2norm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    size_t threads = p->width <= 256 ? 32 : p->width <= 1024 ? 128 : 256;
    const RedwoodMetalGrid grid = {{threads, p->rows, p->batches}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_l2norm, "normalize", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_l2norm_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    axis = context.attrs.get('axis', -1)\n"
           "    if not x.shape or not isinstance(axis, int) or axis % len(x.shape) != len(x.shape) - 1:\n"
           "        raise ValueError('L2Norm requires the final axis')\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype != x.dtype or output.shape != x.shape:\n"
           "        raise ValueError('L2Norm requires matching floating input and output')\n"
           "    if not x.strides or x.strides == _contiguous_strides(x.shape):\n"
           "        batches, rows, width = 1, _product(x.shape[:-1]), x.shape[-1]\n"
           "        strides = (0, width, 1)\n"
           "    elif len(x.shape) <= 3:\n"
           "        padding = 3 - len(x.shape)\n"
           "        batches, rows, width = (1,) * padding + x.shape\n"
           "        strides = (0,) * padding + x.strides\n"
           "    else:\n"
           "        raise ValueError('strided L2Norm requires at most three axes')\n"
           "    eps = context.attrs.get('eps', 1e-6)\n"
           "    if not isinstance(eps, (int, float)):\n"
           "        raise ValueError('invalid L2Norm epsilon')\n"
           "    return dict(batches=batches, rows=rows, width=width, batch_stride=strides[0],\n"
           "                row_stride=strides[1], column_stride=strides[2], dtype=_native_dtype(x.dtype), eps=float(eps))\n"
           "def pattern(x: Tensor, *, axis: int = -1, eps: float = 1e-6) -> tuple[Tensor, ...]:\n"
           "    return (L2Norm(x, axis=axis, eps=eps),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_l2norm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(Parameters, batches), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"batch_stride", "size_t", offsetof(Parameters, batch_stride), NULL},
        {"row_stride", "size_t", offsetof(Parameters, row_stride), NULL},
        {"column_stride", "size_t", offsetof(Parameters, column_stride), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_l2norm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
