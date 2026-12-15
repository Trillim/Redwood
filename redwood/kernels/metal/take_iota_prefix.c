#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void copy_blocks(
    device const packed_uint4 *x [[buffer(0)]],
    device packed_uint4 *out [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    out[i] = x[i];
}

kernel void copy_bytes(
    device const uchar *x [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    constant uint &bytes [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    size_t start = size_t(i) * bytes;
    for (uint j = 0; j < bytes; ++j) out[start + j] = x[start + j];
}

kernel void copy_bool(
    device const uchar *x [[buffer(0)]],
    device uchar *out [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    out[i] = x[i] != 0;
}

kernel void copy_narrow(
    device const ushort *x [[buffer(0)]],
    device ushort *out [[buffer(1)]],
    constant uint &infinity [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    ushort bits = x[i];
    ushort quiet = infinity == 0x7c00 ? 0x0200 : 0x0040;
    out[i] = bits | ((bits & 0x7fff) > infinity ? quiet : 0);
}

kernel void copy_narrow_blocks(
    device const packed_ushort4 *x [[buffer(0)]],
    device packed_ushort4 *out [[buffer(1)]],
    constant uint &infinity [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    ushort4 bits = x[i];
    ushort quiet = infinity == 0x7c00 ? 0x0200 : 0x0040;
    out[i] = select(bits, bits | quiet, (bits & 0x7fff) > ushort(infinity));
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_take_iota_prefix);

typedef struct {
    size_t source_rows;
    size_t rows;
    size_t width;
    uint32_t dtype;
} Parameters;

static bool prefix_count(const Parameters *p, size_t *count) {
    size_t bytes = redwood_itemsize(p->dtype);
    if (bytes == 0 || p->rows > p->source_rows || p->rows > SIZE_MAX / sizeof(int64_t) ||
        (p->rows != 0 && p->width > UINT32_MAX / p->rows)) {
        return false;
    }
    *count = p->rows * p->width;
    return true;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t count;
    if (!prefix_count(p, &count)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = count * redwood_itemsize(p->dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_take_iota_prefix(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    size_t count;
    if (!prefix_count(p, &count)) return REDWOOD_ERROR;
    unsigned int bytes = (unsigned int)redwood_itemsize(p->dtype);
    unsigned int format = bytes;
    const char *entry = "copy_bytes";
    if (p->dtype == REDWOOD_BF16 || p->dtype == REDWOOD_FP16) {
        entry = "copy_narrow";
        if (count % 4 == 0) {
            count /= 4;
            entry = "copy_narrow_blocks";
        }
        format = p->dtype == REDWOOD_FP16 ? 0x7c00 : 0x7f80;
    } else if (p->dtype == REDWOOD_BOOL) {
        entry = "copy_bool";
    } else if ((count * bytes) % 16 == 0 &&
               ((uintptr_t)inputs[0] | (uintptr_t)outputs[0]) % 4 == 0) {
        entry = "copy_blocks";
        count = count * bytes / 16;
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {&format, sizeof(format)}
    };
    const RedwoodMetalGrid grid = {{count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_take_iota_prefix, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_take_iota_prefix_rdl(void) {
    return "from redwood.rdl import Iota, Take, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "physical_inputs = ('x',)\n"
           "def pattern(x: Tensor, stop: Tensor, start: Tensor, *, axis: int = 0, rank: int = 1, index_rank: int = 1) -> tuple[Tensor, ...]:\n"
           "    if axis != 0 or index_rank != 1:\n"
           "        raise ValueError('expected axis-zero vector indices')\n"
           "    return (Take(x, Iota(stop, start=start), axis=axis, rank=rank, index_rank=index_rank),)\n"
           "def bind(c):\n"
           "    start, stop = c.inputs['start'], c.inputs['stop']\n"
           "    if start.dtype != 'int64' or stop.dtype != 'int64' or start.shape != () or stop.shape != ():\n"
           "        raise ValueError('expected scalar int64 Iota bounds')\n"
           "    if start.values is None or len(start.values) != 1 or start.values[0].op != 'const' or start.values[0].value != 0:\n"
           "        raise ValueError('expected zero Iota start')\n"
           "    x, output = c.inputs['x'], c.outputs[0]\n"
           "    if not x.shape or x.dtype != output.dtype or x.shape[1:] != output.shape[1:]:\n"
           "        raise ValueError('expected matching prefix rows')\n"
           "    for value in (x, output):\n"
           "        if value.strides and value.strides != _contiguous_strides(value.shape):\n"
           "            raise ValueError('expected contiguous prefix rows')\n"
           "    return {'source_rows': x.shape[0], 'rows': output.shape[0], 'width': _product(x.shape[1:]), 'dtype': _native_dtype(x.dtype)}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_take_iota_prefix_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"source_rows", "size_t", offsetof(Parameters, source_rows), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
    };
    static const size_t alignments[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, alignments, alignments, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_take_iota_prefix_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
