typedef struct {
    unsigned int coordinates;
    unsigned int coordinate_stride;
    unsigned int indexed_shape[8];
    unsigned int indexed_strides[8];
    unsigned int index_rank;
    unsigned int index_shape[8];
    unsigned int index_strides[8];
    unsigned int width;
    unsigned int rank;
    unsigned int shape[8];
    unsigned int strides[8];
    unsigned int bytes;
    unsigned int infinity;
    unsigned int quiet;
    unsigned int boolean;
    unsigned int mask_strides[8];
    unsigned long fill;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

static inline uint offset(uint column, uint rank, constant uint *shape, constant uint *strides) {
    uint result = 0;
    for (uint i = rank; i > 0; --i) {
        uint dim = shape[i - 1];
        result += (column % dim) * strides[i - 1];
        column /= dim;
    }
    return result;
}

static inline void copy_value(
    device const uchar *src, device uchar *dst, constant Layout &p
) {
    if (p.bytes == 1) {
        *dst = p.boolean ? (*src != 0) : *src;
    } else if (p.bytes == 2) {
        ushort bits = *reinterpret_cast<device const ushort *>(src);
        if ((bits & 0x7fff) > p.infinity) bits |= p.quiet;
        *reinterpret_cast<device ushort *>(dst) = bits;
    } else if (p.bytes == 4) {
        *reinterpret_cast<device uint *>(dst) = *reinterpret_cast<device const uint *>(src);
    } else {
        *reinterpret_cast<device ulong *>(dst) = *reinterpret_cast<device const ulong *>(src);
    }
}

kernel void gather_rows(
    device const uchar *x [[buffer(0)]],
    device const long *indices [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Layout &p [[buffer(3)]],
    device atomic_uint *error [[buffer(4)]],
    device const uchar *mask [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    uint item = p.width ? i / p.width : i;
    if (!mask[offset(item, p.index_rank, p.index_shape, p.mask_strides)]) {
        if (p.width) {
            for (uint b = 0; b < p.bytes; ++b) out[size_t(i) * p.bytes + b] = uchar(p.fill >> (8 * b));
        }
        return;
    }
    uint base = offset(item, p.index_rank, p.index_shape, p.index_strides);
    uint src = 0;
    for (uint axis = 0; axis < p.coordinates; ++axis) {
        ulong coordinate = ulong(indices[base + axis * p.coordinate_stride]);
        if (coordinate >= p.indexed_shape[axis]) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        src += uint(coordinate) * p.indexed_strides[axis];
    }
    if (!p.width) return;
    uint column = i - item * p.width;
    src += p.rank ? offset(column, p.rank, p.shape, p.strides) : column;
    copy_value(x + size_t(src) * p.bytes, out + size_t(i) * p.bytes, p);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gather_masked);

typedef struct {
    size_t count;
    size_t items;
    size_t coordinates;
    size_t index_rank;
    size_t slice_rank;
    size_t slice_size;
    const size_t *index_shape;
    const size_t *index_strides;
    const size_t *mask_strides;
    size_t coordinate_stride;
    const size_t *indexed_shape;
    const size_t *indexed_strides;
    const size_t *output_indexed_strides;
    const size_t *slice_shape;
    const size_t *slice_strides;
    size_t values_rank;
    const size_t *values_shape;
    const size_t *values_strides;
    size_t storage_rows;
    size_t storage_columns;
    size_t output_rows;
    size_t output_columns;
    uint32_t dtype;
    uint32_t masked;
    uint32_t mode;
    uint64_t fill_bits;
    float fill_float;
} Parameters;

static bool span(size_t rank, const size_t *shape, const size_t *strides, size_t *size) {
    if (rank > 8 || !redwood_span(rank, shape, strides, size) || *size > UINT32_MAX) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] > UINT32_MAX || strides[i] > UINT32_MAX) return false;
    }
    return true;
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), index, source, slice;
    if (!bytes || p->masked != 1 || p->coordinate_stride > UINT32_MAX ||
        p->items > UINT32_MAX || p->slice_size > UINT32_MAX || p->count > UINT32_MAX ||
        p->items * p->slice_size != p->count ||
        !span(p->index_rank, p->index_shape, p->index_strides, &index) ||
        !span(p->coordinates, p->indexed_shape, p->indexed_strides, &source) ||
        !span(p->slice_rank, p->slice_shape, p->slice_strides, &slice) ||
        (p->coordinates && index + (p->coordinates - 1) * p->coordinate_stride > UINT32_MAX) ||
        (slice && source > UINT32_MAX - (slice - 1))) {
        return REDWOOD_ERROR;
    }
    inputs[0] = source && slice ? (source + slice - 1) * bytes : 0;
    inputs[1] = p->coordinates && index ?
        (index + (p->coordinates - 1) * p->coordinate_stride) * sizeof(int64_t) : 0;
    if (!span(p->index_rank, p->index_shape, p->mask_strides, &inputs[2])) return REDWOOD_ERROR;
    outputs[0] = p->count * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gather_masked(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Layout layout = {
        .coordinates = (uint32_t)p->coordinates,
        .coordinate_stride = (uint32_t)p->coordinate_stride,
        .index_rank = (uint32_t)p->index_rank, .width = (uint32_t)p->slice_size,
        .bytes = (uint32_t)redwood_itemsize(p->dtype), .boolean = p->dtype == REDWOOD_BOOL,
        .infinity = p->dtype == REDWOOD_FP16 ? 0x7c00 : 0x7f80,
        .quiet = p->dtype == REDWOOD_FP16 ? 0x0200 : p->dtype == REDWOOD_BF16 ? 0x0040 : 0,
    };
    bool empty = !p->slice_size;
    for (size_t i = 0; i < p->coordinates; ++i) {
        layout.indexed_shape[i] = (uint32_t)p->indexed_shape[i];
        layout.indexed_strides[i] = (uint32_t)p->indexed_strides[i];
        empty |= p->indexed_shape[i] == 0;
    }
    for (size_t i = 0; i < p->index_rank; ++i) {
        layout.index_shape[i] = (uint32_t)p->index_shape[i];
        layout.index_strides[i] = (uint32_t)p->index_strides[i];
        layout.mask_strides[i] = (uint32_t)p->mask_strides[i];
    }
    if (!redwood_contiguous(p->slice_rank, p->slice_shape, p->slice_strides)) {
        layout.rank = (uint32_t)p->slice_rank;
        for (size_t i = 0; i < p->slice_rank; ++i) {
            layout.shape[i] = (uint32_t)p->slice_shape[i];
            layout.strides[i] = (uint32_t)p->slice_strides[i];
        }
    }
    RedwoodValue fill = {.u = p->fill_bits};
    if (redwood_float(p->dtype)) fill.f = p->fill_float;
    redwood_store(&layout.fill, 0, p->dtype, fill);
    const RedwoodMetalBinding bindings[] = {
        {empty ? inputs[1] : inputs[0], 0}, {p->coordinates ? inputs[1] : outputs[0], 0},
        {p->slice_size ? outputs[0] : inputs[1], 0}, {&layout, sizeof(layout)}, {NULL, 0},
        {inputs[2], 0},
    };
    // Even an empty slice must validate its active coordinates.
    size_t count = p->slice_size ? p->count : (p->coordinates ? p->items : 0);
    const RedwoodMetalGrid grid = {{count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gather_masked, "gather_rows", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gather_masked_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _gather, _native_dtype\n"
           "def bind(c):\n"
           "    _native_dtype(c.outputs[0].dtype)\n"
           "    p = _gather(c)\n"
           "    if p['coordinates'] > 8 or p['index_rank'] > 8 or p['slice_rank'] > 8:\n"
           "        raise ValueError('indexing supports at most eight axes per group')\n"
           "    return p\n"
           "physical_inputs = ('x', 'indices', 'mask')\n"
           "def pattern(x: Tensor, indices: Tensor, mask: Tensor, *, fill = 0) -> tuple[Tensor, ...]:\n"
           "    return (Gather(x, indices=indices, fill=fill, mask=mask),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gather_masked_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"items", "size_t", offsetof(Parameters, items), NULL},
        {"coordinates", "size_t", offsetof(Parameters, coordinates), NULL},
        {"index_rank", "size_t", offsetof(Parameters, index_rank), NULL},
        {"slice_rank", "size_t", offsetof(Parameters, slice_rank), NULL},
        {"slice_size", "size_t", offsetof(Parameters, slice_size), NULL},
        {"index_shape", "size_t", offsetof(Parameters, index_shape), "index_rank"},
        {"index_strides", "size_t", offsetof(Parameters, index_strides), "index_rank"},
        {"mask_strides", "size_t", offsetof(Parameters, mask_strides), "index_rank"},
        {"coordinate_stride", "size_t", offsetof(Parameters, coordinate_stride), NULL},
        {"indexed_shape", "size_t", offsetof(Parameters, indexed_shape), "coordinates"},
        {"indexed_strides", "size_t", offsetof(Parameters, indexed_strides), "coordinates"},
        {"output_indexed_strides", "size_t", offsetof(Parameters, output_indexed_strides), "coordinates"},
        {"slice_shape", "size_t", offsetof(Parameters, slice_shape), "slice_rank"},
        {"slice_strides", "size_t", offsetof(Parameters, slice_strides), "slice_rank"},
        {"values_rank", "size_t", offsetof(Parameters, values_rank), NULL},
        {"values_shape", "size_t", offsetof(Parameters, values_shape), "values_rank"},
        {"values_strides", "size_t", offsetof(Parameters, values_strides), "values_rank"},
        {"storage_rows", "size_t", offsetof(Parameters, storage_rows), NULL},
        {"storage_columns", "size_t", offsetof(Parameters, storage_columns), NULL},
        {"output_rows", "size_t", offsetof(Parameters, output_rows), NULL},
        {"output_columns", "size_t", offsetof(Parameters, output_columns), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"masked", "uint32_t", offsetof(Parameters, masked), NULL},
        {"mode", "uint32_t", offsetof(Parameters, mode), NULL},
        {"fill_bits", "uint64_t", offsetof(Parameters, fill_bits), NULL},
        {"fill_float", "float", offsetof(Parameters, fill_float), NULL},
    };
    static const size_t inputs[] = {1, 8, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters),
        sizeof(fields) / sizeof(fields[0]), fields, 3, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gather_masked_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
