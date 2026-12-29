typedef struct {
    unsigned int rows, width, groups, input_dtype, output_dtype;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { BF16 = 10, FP32, ROW_INT8, GRP_INT8 = 14, GRP_INT4, GRP_INT5, DUBGRP_INT6 };

static inline float scale_at(device const uchar *data, ulong i) {
    return as_type<float>((uint(data[i]) << 16) | (uint(data[i + 1]) << 24));
}

static inline float unpack(device const uchar *data, uint row, uint col, constant Layout &p) {
    uint type = p.input_dtype;
    if (type == ROW_INT8) {
        float scale = scale_at(data, ulong(p.rows) * p.width + 2ul * row);
        return float(as_type<char>(data[ulong(row) * p.width + col])) * scale;
    }
    uint group = type == DUBGRP_INT6 ? 256 : 32;
    ulong block = ulong(row) * p.groups + col / group;
    ulong total = ulong(p.rows) * p.groups;
    uint offset = col % group;
    ulong scales = total * (type == GRP_INT8 ? 32 : type == DUBGRP_INT6 ? 128 : 16);
    float scale = scale_at(data, scales + block * 2);
    if (type == GRP_INT8) {
        return float(as_type<char>(data[block * 32 + offset])) * scale;
    }
    ulong high = scales + total * 2;
    if (type == DUBGRP_INT6) {
        uint section = offset / 128, lane = offset % 128 / 32;
        ulong lo = block * 128 + section * 64 + lane / 2 * 32 + offset % 32;
        ulong hi = high + block * 64 + section * 32 + offset % 32;
        int code = (data[lo] >> (lane % 2 * 4)) & 15;
        code |= ((data[hi] >> (lane * 2)) & 3) << 4;
        char factor = as_type<char>(data[high + total * 64 + block * 16 + offset / 16]);
        return float((code - 32) * factor) * scale;
    }
    int code = (data[block * 16 + offset % 16] >> (offset / 16 * 4)) & 15;
    if (type == GRP_INT5) {
        code |= ((data[high + block * 4 + offset / 8] >> (offset % 8)) & 1) << 4;
        return float(code - 16) * scale;
    }
    return float(code - 8) * scale;
}

kernel void embedding(
    device const uchar *data [[buffer(0)]], device const long *indices [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Layout &p [[buffer(3)]],
    device atomic_uint *error [[buffer(4)]], uint2 pos [[thread_position_in_grid]]
) {
    ulong row = ulong(indices[pos.y]);
    if (row >= p.rows) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    ulong i = ulong(pos.y) * p.width + pos.x;
    float value = unpack(data, uint(row), pos.x, p);
    if (p.output_dtype == FP32) {
        reinterpret_cast<device float *>(out)[i] = value;
    } else if (p.output_dtype == BF16) {
        uint bits = as_type<uint>(value);
        reinterpret_cast<device ushort *>(out)[i] = (bits & 0x7fffffffu) > 0x7f800000u
            ? ushort((bits >> 16) | 64) : ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    } else {
        reinterpret_cast<device half *>(out)[i] = half(value);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_embedding_packed);

typedef struct {
    size_t rows, width, tokens;
    uint32_t input_dtype, output_dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    uint32_t type = p->input_dtype;
    if ((type != REDWOOD_GRP_INT4 && type != REDWOOD_GRP_INT5 && type != REDWOOD_DUBGRP_INT6 &&
         type != REDWOOD_GRP_INT8 && type != REDWOOD_ROW_INT8) ||
        !redwood_float(p->output_dtype) || !p->width || p->width > UINT32_MAX ||
        !p->rows || p->rows > UINT32_MAX || p->tokens > UINT32_MAX ||
        !redwood_packed_payload_size(p->rows, p->width, type, &inputs[0]) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->output_dtype, &outputs[0])) {
        return REDWOOD_ERROR;
    }
    inputs[1] = p->tokens * sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_embedding_packed(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens) return REDWOOD_OK;
    uint32_t group = p->input_dtype == REDWOOD_DUBGRP_INT6 ? 256 : 32;
    const Layout layout = {
        (uint32_t)p->rows, (uint32_t)p->width, (uint32_t)((p->width - 1) / group + 1),
        p->input_dtype, p->output_dtype
    };
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}, {NULL, 0}
    };
    const RedwoodMetalGrid grid = {{p->width, p->tokens, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_embedding_packed, "embedding", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_embedding_packed_rdl(void) {
    return "from redwood.rdl import Cast, DType, Gather, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape, _product\n"
           "def pattern(x: Tensor, indices: Tensor, *, dtype: DType, fill=0) -> tuple[Tensor, ...]:\n"
           "    return (Gather(Cast(x, dtype), indices=indices, fill=fill),)\n"
           "def bind(c):\n"
           "    x, indices = c.inputs['x'], c.inputs['indices']\n"
           "    out = c.outputs[0]\n"
           "    if x.dtype not in ('grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_int8', 'row_int8'):\n"
           "        raise ValueError('expected packed integer weights')\n"
           "    if (out.dtype not in ('bf16', 'fp16', 'fp32') or len(x.shape) != 2 or _storage_shape(x) != x.shape\n"
           "        or indices.dtype != 'int64' or not indices.shape or indices.shape[-1].value != 1\n"
           "        or out.shape != (*indices.shape[:-1], x.shape[1])):\n"
           "        raise ValueError('expected complete rows and floating output')\n"
           "    for t in (x, indices, out):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous tensors')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], tokens=_product(indices.shape[:-1]),\n"
           "                input_dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[out.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_embedding_packed_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1, 8}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_embedding_packed_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
