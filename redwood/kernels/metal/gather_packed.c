typedef struct {
    unsigned int rows;
    unsigned int tokens;
    unsigned int groups;
    unsigned int code_bytes;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void gather_groups(
    device const uchar *x [[buffer(0)]],
    device const long *indices [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Layout &p [[buffer(3)]],
    device atomic_uint *error [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    uint token = i / p.groups;
    ulong row = ulong(indices[token]);
    if (row >= p.rows) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }

    // A whole-row gather preserves group boundaries. Codes and scales occupy separate planes.
    ulong block = row * p.groups + i % p.groups;
    ulong scale_offset = ulong(p.rows) * p.groups * p.code_bytes + block * 2;
    ushort scale = ushort(x[scale_offset]) | (ushort(x[scale_offset + 1]) << 8);
    if (scale >= 0x7f80) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    device const uchar *src = x + block * p.code_bytes;
    device uchar *dst = out + ulong(i) * p.code_bytes;
    for (uint j = 0; j < p.code_bytes; ++j) {
        uchar value = src[j];
        if (p.code_bytes == 32 && (value & (value >> 1) & 0x55)) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        dst[j] = scale ? value : uchar(p.code_bytes == 32 ? 0x55 : 0xff);
    }
    ulong out_offset = ulong(p.tokens) * p.groups * p.code_bytes + ulong(i) * 2;
    out[out_offset] = uchar(scale);
    out[out_offset + 1] = uchar(scale >> 8);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gather_packed);

typedef struct {
    size_t rows;
    size_t width;
    size_t tokens;
    uint32_t dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if ((p->dtype != REDWOOD_GRP_BINARY && p->dtype != REDWOOD_GRP_TERNARY) ||
        !p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX ||
        p->tokens > UINT32_MAX / (p->width / 128 + (p->width % 128 != 0)) ||
        !redwood_packed_payload_size(p->rows, p->width, p->dtype, &inputs[0]) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->dtype, &outputs[0])) {
        return REDWOOD_ERROR;
    }
    inputs[1] = p->tokens * sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gather_packed(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const Layout layout = {
        .rows = (uint32_t)p->rows, .tokens = (uint32_t)p->tokens,
        .groups = (uint32_t)(p->width / 128 + (p->width % 128 != 0)),
        .code_bytes = p->dtype == REDWOOD_GRP_BINARY ? 16 : 32
    };
    const RedwoodMetalBinding bindings[] = {
        {p->rows ? inputs[0] : inputs[1], 0}, {inputs[1], 0}, {outputs[0], 0},
        {&layout, sizeof(layout)}, {NULL, 0}
    };
    const RedwoodMetalGrid grid = {{p->tokens * layout.groups, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gather_packed, "gather_groups", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gather_packed_rdl(void) {
    return "from redwood.rdl import Gather, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape\n"
           "def pattern(x: Tensor, indices: Tensor, *, fill=0) -> tuple[Tensor, ...]:\n"
           "    return (Gather(x, indices=indices, fill=fill),)\n"
           "def bind(context):\n"
           "    x, indices = context.inputs['x'], context.inputs['indices']\n"
           "    out = context.outputs[0]\n"
           "    if x.dtype not in ('grp_binary', 'grp_ternary') or out.dtype != x.dtype:\n"
           "        raise ValueError('expected grouped binary or ternary storage')\n"
           "    if (len(x.shape) != 2 or _storage_shape(x) != x.shape or _storage_shape(out) != out.shape\n"
           "        or len(out.shape) != 2 or out.shape[1] != x.shape[1] or indices.dtype != 'int64'\n"
           "        or len(indices.shape) != 2 or indices.shape[-1].value != 1):\n"
           "        raise ValueError('expected complete rows and a vector of row indices')\n"
           "    for tensor in (x, indices):\n"
           "        if tensor.strides and tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('packed gather requires contiguous inputs')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], tokens=out.shape[0], dtype=_DTYPE_IDS[x.dtype])";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gather_packed_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
    };
    static const size_t inputs[] = {1, 8};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gather_packed_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
