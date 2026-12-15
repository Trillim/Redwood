typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int strides[8];
    unsigned int source_offset;
    unsigned int source_rows;
    unsigned int source_columns;
    unsigned int input_dtype;
    unsigned int output_dtype;
} CastLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

struct BFloat { ushort bits; };

inline float decode(BFloat value) {
    return as_type<float>(uint(value.bits) << 16);
}

inline BFloat encode(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffff) > 0x7f800000) return {ushort((bits >> 16) | 64)};
    return {ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)};
}

// Matches the storage tags in common.h.
enum Storage {
    BOOL, INT8, UINT8, INT16, UINT16, INT32, UINT32, INT64, UINT64, FP16, BF16, FP32,
    ROW_INT8, MAT_TERNARY, GRP_INT8, GRP_INT4, GRP_INT5, DUBGRP_INT6, GRP_BINARY,
    GRP_TERNARY, MXFP4, FP8_E4M3
};

inline float unpack(device const uchar *data, uint index, constant CastLayout &layout) {
    uint rows = layout.source_rows, columns = layout.source_columns;
    uint row = index / columns, column = index % columns, type = layout.input_dtype;
    if (type == ROW_INT8) {
        device const uchar *p = data + ulong(rows) * columns + row * 2ul;
        return float(as_type<char>(data[index])) * as_type<float>(uint(p[0]) << 16 | uint(p[1]) << 24);
    }
    if (type == FP8_E4M3) {
        uint blocks = (columns - 1) / 128 + 1;
        device const uchar *p = data + ulong(rows) * columns + (row / 128 * blocks + column / 128) * 4ul;
        float scale = as_type<float>(uchar4(p[0], p[1], p[2], p[3]));
        uint bits = data[index], exponent = (bits >> 3) & 15;
        if ((bits & 127) == 127) return NAN;
        float x = exponent ? as_type<float>(((exponent + 120) << 23) | ((bits & 7) << 20))
                           : (bits & 7) * 0.001953125f;
        return (bits & 128 ? -x : x) * scale;
    }
    uint group = type == DUBGRP_INT6 ? 256 :
        (type == GRP_BINARY || type == GRP_TERNARY || type == MAT_TERNARY) ? 128 : 32;
    uint groups = (columns - 1) / group + 1;
    ulong total = ulong(rows) * groups, block = row * groups + column / group;
    uint offset = column % group;
    if (type == MAT_TERNARY || type == GRP_TERNARY) {
        uint code = (data[block * 32 + offset % 32] >> (6 - 2 * (offset / 32))) & 3;
        device const uchar *scales = data + total * 32;
        float scale = type == MAT_TERNARY ? *reinterpret_cast<device const float *>(scales)
                                         : decode(reinterpret_cast<device const BFloat *>(scales)[block]);
        return code == 3 ? NAN : float(int(code) - 1) * scale;
    }
    if (type == MXFP4) {
        constexpr float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        uint code = data[block * 16 + offset / 2] >> (4 * (offset % 2));
        uint exponent = data[total * 16 + block];
        if (exponent == 255) return NAN;
        float scale = as_type<float>(exponent ? exponent << 23 : 0x00400000u);
        return magnitudes[code & 7] * (code & 8 ? -scale : scale);
    }
    ulong scale_start = total * (type == GRP_INT8 ? 32 : type == DUBGRP_INT6 ? 128 : 16);
    float scale = decode(reinterpret_cast<device const BFloat *>(data + scale_start)[block]);
    if (type == GRP_INT8) return float(as_type<char>(data[block * 32 + offset])) * scale;
    if (type == GRP_BINARY) {
        return data[block * 16 + offset / 8] & (128 >> (offset % 8)) ? scale : -scale;
    }
    if (type == GRP_INT4 || type == GRP_INT5) {
        int code = (data[block * 16 + offset % 16] >> (offset / 16 * 4)) & 15;
        if (type == GRP_INT5) {
            code |= ((data[scale_start + total * 2 + block * 4 + offset / 8] >> (offset % 8)) & 1) << 4;
        }
        return float(code - (type == GRP_INT4 ? 8 : 16)) * scale;
    }
    uint section = offset / 128, lane = (offset % 128) / 32;
    ulong low = block * 128 + section * 64 + (lane / 2) * 32 + offset % 32;
    ulong high = scale_start + total * 2 + block * 64 + section * 32 + offset % 32;
    int code = (data[low] >> ((lane % 2) * 4)) & 15;
    code |= ((data[high] >> (lane * 2)) & 3) << 4;
    char subscale = as_type<char>(data[scale_start + total * 66 + block * 16 + offset / 16]);
    return float((code - 32) * subscale) * scale;
}

inline ulong read_integer(device const uchar *x, uint index, uint type) {
    switch (type) {
    case BOOL: case UINT8: return x[index];
    case INT8: return ulong(as_type<char>(x[index]));
    case INT16: return ulong(reinterpret_cast<device const short *>(x)[index]);
    case UINT16: return reinterpret_cast<device const ushort *>(x)[index];
    case INT32: return ulong(reinterpret_cast<device const int *>(x)[index]);
    case UINT32: return reinterpret_cast<device const uint *>(x)[index];
    default: return reinterpret_cast<device const ulong *>(x)[index];
    }
}

// Truncate and wrap modulo 2^64 without an out-of-range floating-point conversion.
inline ulong truncate_integer(float value, device atomic_uint *error) {
    uint bits = as_type<uint>(value);
    int exponent = (bits >> 23) & 255;
    if (exponent == 255) atomic_store_explicit(error, 1, memory_order_relaxed);
    int shift = exponent - 127 - 23;
    if (shift >= 64 || shift < -23) return 0;
    ulong mantissa = 0x800000u | (bits & 0x7fffffu);
    ulong magnitude = shift < 0 ? mantissa >> -shift : mantissa << shift;
    return (bits >> 31) ? 0ul - magnitude : magnitude;
}

kernel void cast_dense(
    device const uchar *x [[buffer(0)]],
    device uchar *output [[buffer(1)]],
    constant uint2 &types [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    float4 value;
    if (types.x == FP32) {
        value = reinterpret_cast<device const packed_float4 *>(x)[i];
    } else if (types.x == BF16) {
        ushort4 bits = reinterpret_cast<device const packed_ushort4 *>(x)[i];
        value = as_type<float4>(uint4(bits) << 16);
    } else {
        half4 input = reinterpret_cast<device const packed_half4 *>(x)[i];
        value = float4(input);
    }
    if (types.y == FP32) {
        reinterpret_cast<device packed_float4 *>(output)[i] = value;
    } else if (types.y == BF16) {
        uint4 bits = as_type<uint4>(value);
        uint4 rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
        uint4 high = select(rounded, (bits >> 16) | 64u, (bits & 0x7fffffffu) > 0x7f800000u);
        reinterpret_cast<device packed_ushort4 *>(output)[i] = ushort4(high);
    } else {
        reinterpret_cast<device packed_half4 *>(output)[i] = half4(value);
    }
}

kernel void cast_kernel(
    device const uchar *x [[buffer(0)]],
    device uchar *output [[buffer(1)]],
    constant CastLayout &layout [[buffer(2)]],
    device atomic_uint *error [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    uint x_index = index;
    if (layout.rank) {
        uint remaining = index;
        x_index = 0;
        for (uint i = layout.rank; i > 1; --i) {
            uint axis = i - 1;
            uint position = remaining % layout.shape[axis];
            remaining /= layout.shape[axis];
            x_index += position * layout.strides[axis];
        }
        x_index += remaining * layout.strides[0];
    }
    x_index += layout.source_offset;
    uint from = layout.input_dtype, to = layout.output_dtype;
    ulong integer = 0;
    float value = 0;
    if (from < FP16) {
        integer = read_integer(x, x_index, from);
        if (to >= FP16) {
            value = (from == INT8 || from == INT16 || from == INT32 || from == INT64)
                ? float(long(integer)) : float(integer);
        }
    } else {
        switch (from) {
        case FP32: value = reinterpret_cast<device const float *>(x)[x_index]; break;
        case BF16: value = decode(reinterpret_cast<device const BFloat *>(x)[x_index]); break;
        case FP16: value = float(reinterpret_cast<device const half *>(x)[x_index]); break;
        default: value = unpack(x, x_index, layout);
        }
        if (to == BOOL) integer = (as_type<uint>(value) & 0x7fffffff) != 0;
        else if (to < FP16) integer = truncate_integer(value, error);
    }
    switch (to) {
    case BOOL: output[index] = integer != 0; break;
    case INT8: case UINT8: output[index] = uchar(integer); break;
    case INT16: case UINT16: reinterpret_cast<device ushort *>(output)[index] = ushort(integer); break;
    case INT32: case UINT32: reinterpret_cast<device uint *>(output)[index] = uint(integer); break;
    case INT64: case UINT64: reinterpret_cast<device ulong *>(output)[index] = integer; break;
    case FP16: reinterpret_cast<device half *>(output)[index] = half(value); break;
    case BF16: reinterpret_cast<device BFloat *>(output)[index] = encode(value); break;
    case FP32: reinterpret_cast<device float *>(output)[index] = value; break;
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_cast);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *strides;
    size_t source_offset;
    size_t source_rows;
    size_t source_columns;
    size_t output_rows;
    size_t output_columns;
    uint32_t input_dtype;
    uint32_t output_dtype;
} CastParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const CastParameters *p = parameters;
    size_t span, count = 1;
    if (p->rank > 8 || !redwood_itemsize(p->output_dtype)
        || !redwood_span(p->rank, p->shape, p->strides, &span)
        || p->source_rows > UINT32_MAX || p->source_columns > UINT32_MAX
        || p->source_rows * p->source_columns > UINT32_MAX
        || span > p->source_rows * p->source_columns
        || p->source_offset > p->source_rows * p->source_columns - span
        || p->output_rows > UINT32_MAX || p->output_columns > UINT32_MAX
        || p->count != p->output_rows * p->output_columns
        || !redwood_packed_payload_size(p->source_rows, p->source_columns, p->input_dtype, &inputs[0])
        || !redwood_packed_payload_size(p->output_rows, p->output_columns, p->output_dtype, &outputs[0])) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || count * p->shape[i] > UINT32_MAX
            || p->strides[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        count *= p->shape[i];
    }
    if (count != p->count) return REDWOOD_ERROR;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_cast(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const CastParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    bool dense = redwood_contiguous(p->rank, p->shape, p->strides);
    if (dense && !p->source_offset && !(p->count % 4)
        && redwood_float(p->input_dtype) && redwood_float(p->output_dtype)
        && !(((uintptr_t)inputs[0] | (uintptr_t)outputs[0]) & 3)) {
        const uint32_t types[] = {p->input_dtype, p->output_dtype};
        const RedwoodMetalBinding bindings[] = {
            {inputs[0], 0}, {outputs[0], 0}, {types, sizeof(types)}
        };
        const RedwoodMetalGrid grid = {{p->count / 4, 1, 1}, {0, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_cast, "cast_dense", bindings, grid);
    }
    CastLayout layout = {0};
    layout.source_offset = (uint32_t)p->source_offset;
    layout.source_rows = (uint32_t)p->source_rows;
    layout.source_columns = (uint32_t)p->source_columns;
    layout.input_dtype = (uint32_t)p->input_dtype;
    layout.output_dtype = (uint32_t)p->output_dtype;
    if (!dense) {
        layout.rank = (uint32_t)p->rank;
        for (size_t i = 0; i < p->rank; ++i) {
            layout.shape[i] = (uint32_t)p->shape[i];
            layout.strides[i] = (uint32_t)p->strides[i];
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0},
        {&layout, sizeof(layout)}, {NULL, 0}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_cast, "cast_kernel", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_cast_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _cast, _native_dtype\n"
           "def pattern(x: Tensor, *, dtype: DType) -> tuple[Tensor, ...]:\n"
           "    return (Cast(x, dtype),)\n"
           "def bind(context):\n"
           "    parameters = _cast(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Cast supports rank up to eight')\n"
           "    _native_dtype(context.outputs[0].dtype)\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_cast_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(CastParameters, count), NULL},
        {"rank", "size_t", offsetof(CastParameters, rank), NULL},
        {"shape", "size_t", offsetof(CastParameters, shape), "rank"},
        {"strides", "size_t", offsetof(CastParameters, strides), "rank"},
        {"source_offset", "size_t", offsetof(CastParameters, source_offset), NULL},
        {"source_rows", "size_t", offsetof(CastParameters, source_rows), NULL},
        {"source_columns", "size_t", offsetof(CastParameters, source_columns), NULL},
        {"output_rows", "size_t", offsetof(CastParameters, output_rows), NULL},
        {"output_columns", "size_t", offsetof(CastParameters, output_columns), NULL},
        {"input_dtype", "uint32_t", offsetof(CastParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(CastParameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(CastParameters), REDWOOD_ALIGNOF(CastParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_cast_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
