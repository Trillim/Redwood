typedef struct {
    unsigned int rank, axis, split, width;
    unsigned int from_fp16, from_bf16;
    unsigned int infinity, quiet;
    unsigned int shape[8], a_strides[8], b_strides[8];
} ConcatLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void concatenate_rows(
    device const packed_uint4 *a [[buffer(0)]],
    device const packed_uint4 *b [[buffer(1)]],
    device packed_uint4 *output [[buffer(2)]],
    constant uint2 &columns [[buffer(3)]],
    uint2 index [[thread_position_in_grid]]
) {
    output[index.y * (columns.x + columns.y) + index.x] = index.x < columns.x
        ? a[index.y * columns.x + index.x]
        : b[index.y * columns.y + (index.x - columns.x)];
}

inline uint to_fp32(ushort bits, constant ConcatLayout &layout) {
    return layout.from_fp16 ? as_type<uint>(float(as_type<half>(bits))) : uint(bits) << 16;
}

// Transpose the second input through a padded tile so both reads and writes are contiguous.
kernel void concatenate_transposed(
    device const uint *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uint *output [[buffer(2)]],
    constant ConcatLayout &layout [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 local [[thread_position_in_threadgroup]]
) {
    threadgroup uint tile[32][33];
    uint rows = layout.shape[0], cols = layout.shape[1];
    uint row = group.y * 32 + local.x;
    for (uint i = local.y; i < 32; i += 8) {
        uint col = group.x * 32 + i;
        if (row >= rows || col >= cols) continue;
        if (col < layout.split) {
            tile[i][local.x] = a[row * layout.a_strides[0] + col * layout.a_strides[1]];
        } else {
            uint offset = (col - layout.split) * layout.b_strides[1] + row;
            tile[i][local.x] = layout.from_fp16 || layout.from_bf16
                ? to_fp32(reinterpret_cast<device const ushort *>(b)[offset], layout)
                : reinterpret_cast<device const uint *>(b)[offset];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = group.x * 32 + local.x;
    for (uint i = local.y; i < 32; i += 8) {
        uint destination = group.y * 32 + i;
        if (destination < rows && col < cols) output[destination * cols + col] = tile[local.x][i];
    }
}

kernel void concatenate(
    device const uchar *a [[buffer(0)]],
    device const uchar *b [[buffer(1)]],
    device uchar *output [[buffer(2)]],
    constant ConcatLayout &layout [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    bool first = false;
    uint left = 0, right = 0, remaining = index;
    for (uint i = layout.rank; i > 0; --i) {
        uint axis = i - 1;
        uint position = remaining % layout.shape[axis];
        remaining /= layout.shape[axis];
        if (axis == layout.axis) {
            first = position < layout.split;
            if (!first) position -= layout.split;
        }
        left += position * layout.a_strides[axis];
        right += position * layout.b_strides[axis];
    }
    device const uchar *input = first ? a : b;
    uint source = first ? left : right;
    if (!first && (layout.from_fp16 || layout.from_bf16)) {
        ushort bits = reinterpret_cast<device const ushort *>(input)[source];
        reinterpret_cast<device uint *>(output)[index] = to_fp32(bits, layout);
        return;
    }
    switch (layout.width) {
    case 8:
        reinterpret_cast<device packed_uint2 *>(output)[index] =
            reinterpret_cast<device const packed_uint2 *>(input)[source];
        break;
    case 4:
        reinterpret_cast<device uint *>(output)[index] =
            reinterpret_cast<device const uint *>(input)[source];
        break;
    case 2: {
        ushort bits = reinterpret_cast<device const ushort *>(input)[source];
        if ((bits & 0x7fff) > layout.infinity) bits |= layout.quiet;
        reinterpret_cast<device ushort *>(output)[index] = bits;
        break;
    }
    case 1: output[index] = input[source]; break;
    default: output[index] = input[source] != 0; break;
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_concat);

typedef struct {
    size_t rank, axis;
    const size_t *a_shape, *b_shape, *a_strides, *b_strides;
    uint32_t dtype, b_dtype;
} ConcatParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const ConcatParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    size_t a, b, count = 1;
    if (p->dtype != p->b_dtype &&
        (p->dtype != REDWOOD_FP32 || (p->b_dtype != REDWOOD_FP16 && p->b_dtype != REDWOOD_BF16))) {
        return REDWOOD_ERROR;
    }
    if (!bytes || p->rank > 8 || p->axis >= p->rank ||
        !redwood_span(p->rank, p->a_shape, p->a_strides, &a) ||
        !redwood_span(p->rank, p->b_shape, p->b_strides, &b) ||
        a > UINT32_MAX || b > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        size_t size = p->a_shape[i];
        if (size > UINT32_MAX || p->b_shape[i] > UINT32_MAX ||
            p->a_strides[i] > UINT32_MAX || p->b_strides[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        if (i == p->axis) size += p->b_shape[i];
        else if (size != p->b_shape[i]) return REDWOOD_ERROR;
        if (size > UINT32_MAX || count * size > UINT32_MAX) return REDWOOD_ERROR;
        count *= size;
    }
    inputs[0] = a * bytes;
    inputs[1] = b * redwood_itemsize(p->b_dtype);
    outputs[0] = count * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_concat(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const ConcatParameters *p = parameters;
    size_t left = p->a_shape[p->axis], right = p->b_shape[p->axis];
    size_t rows = 1, inner = 1;
    for (size_t i = 0; i < p->axis; ++i) rows *= p->a_shape[i];
    for (size_t i = p->axis + 1; i < p->rank; ++i) inner *= p->a_shape[i];
    if (!rows || !inner || !(left + right)) return REDWOOD_OK;
    const void *a = left ? inputs[0] : inputs[1];
    const void *b = right ? inputs[1] : inputs[0];
    uint32_t width = p->dtype == REDWOOD_BOOL ? 0 : (uint32_t)redwood_itemsize(p->dtype);
    bool narrow = p->dtype == REDWOOD_FP16 || p->dtype == REDWOOD_BF16;
    if (!narrow && p->dtype == p->b_dtype && width &&
        (left * inner * width) % 16 == 0 && (right * inner * width) % 16 == 0 &&
        !(((uintptr_t)a | (uintptr_t)b | (uintptr_t)outputs[0]) & 3) &&
        redwood_contiguous(p->rank, p->a_shape, p->a_strides) &&
        redwood_contiguous(p->rank, p->b_shape, p->b_strides)) {
        uint32_t columns[] = {
            (uint32_t)(left * inner * width / 16), (uint32_t)(right * inner * width / 16)
        };
        const RedwoodMetalBinding bindings[] = {
            {a, 0}, {b, 0}, {outputs[0], 0}, {columns, sizeof(columns)}
        };
        const RedwoodMetalGrid grid = {{columns[0] + columns[1], rows, 1}, {0, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_concat, "concatenate_rows", bindings, grid);
    }
    ConcatLayout layout = {
        .rank = (uint32_t)p->rank, .axis = (uint32_t)p->axis,
        .split = (uint32_t)left, .width = width,
        .from_fp16 = p->dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP16,
        .from_bf16 = p->dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_BF16,
        .infinity = p->dtype == REDWOOD_FP16 ? 0x7c00 : 0x7f80,
        .quiet = !narrow ? 0 : p->dtype == REDWOOD_FP16 ? 0x0200 : 0x0040
    };
    for (size_t i = 0; i < p->rank; ++i) {
        layout.shape[i] = (uint32_t)p->a_shape[i];
        layout.a_strides[i] = (uint32_t)p->a_strides[i];
        layout.b_strides[i] = (uint32_t)p->b_strides[i];
    }
    layout.shape[p->axis] += (uint32_t)right;
    const RedwoodMetalBinding bindings[] = {
        {a, 0}, {b, 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    if (p->rank == 2 && p->axis == 1 && p->dtype == REDWOOD_FP32 &&
        p->b_strides[0] == 1 && rows >= 32 && right >= 32) {
        const RedwoodMetalGrid grid = {
            {((left + right + 31) / 32) * 32, ((rows + 31) / 32) * 8, 1}, {32, 8, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_concat, "concatenate_transposed", bindings, grid);
    }
    const RedwoodMetalGrid grid = {{rows * (left + right) * inner, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_concat, "concatenate", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_concat_rdl(void) {
    return "from redwood.rdl import Concat, Tensor\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype\n"
           "def pattern(tensors: tuple[Tensor, ...], *, axis: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    if len(tensors) != 2:\n"
           "        raise ValueError('expected two inputs')\n"
           "    return (Concat(tensors, axis=axis, rank=rank),)\n"
           "def bind(c):\n"
           "    a, b = c.inputs['tensors.0'], c.inputs['tensors.1']\n"
           "    rank = len(a.shape)\n"
           "    if not rank or rank != len(b.shape) or a.dtype != c.outputs[0].dtype:\n"
           "        raise ValueError('Concat requires matching rank and native dtype')\n"
           "    axis = c.attrs['axis'] % rank\n"
           "    b_shape = (*a.shape[:axis], b.shape[axis], *a.shape[axis + 1:])\n"
           "    return {'rank': rank, 'axis': axis, 'dtype': _native_dtype(a.dtype), 'b_dtype': _native_dtype(b.dtype),\n"
           "            'a_shape': a.shape, 'b_shape': b_shape,\n"
           "            'a_strides': a.strides or _contiguous_strides(a.shape),\n"
           "            'b_strides': _broadcast_strides(b.shape, b_shape, b.strides)}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_concat_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rank", "size_t", offsetof(ConcatParameters, rank), NULL},
        {"axis", "size_t", offsetof(ConcatParameters, axis), NULL},
        {"a_shape", "size_t", offsetof(ConcatParameters, a_shape), "rank"},
        {"b_shape", "size_t", offsetof(ConcatParameters, b_shape), "rank"},
        {"a_strides", "size_t", offsetof(ConcatParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(ConcatParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(ConcatParameters, dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(ConcatParameters, b_dtype), NULL}
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(ConcatParameters), REDWOOD_ALIGNOF(ConcatParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_concat_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
