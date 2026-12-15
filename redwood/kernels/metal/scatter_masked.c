typedef struct {
    unsigned int rows;
    unsigned int row_stride;
    unsigned int width;
    unsigned int items;
    unsigned int index_stride;
    unsigned int rank;
    unsigned int shape[8];
    unsigned int strides[8];
    unsigned int bytes;
    unsigned int infinity;
    unsigned int quiet;
    unsigned int boolean;
    unsigned int mask_stride;
    unsigned int value_stride;
    unsigned int value_strides[8];
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

static inline uint offset(uint column, constant Layout &p, constant uint *strides) {
    if (!p.rank) return column;
    uint result = 0;
    for (uint i = p.rank; i > 0; --i) {
        uint dim = p.shape[i - 1];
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

kernel void clear_rows(device uint *rows [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    rows[i] = 0;
}

kernel void mark_rows(
    device const long *indices [[buffer(0)]],
    device atomic_uint *rows [[buffer(1)]],
    constant Layout &p [[buffer(2)]],
    device atomic_uint *error [[buffer(3)]],
    device const uchar *mask [[buffer(4)]],
    uint item [[thread_position_in_grid]]
) {
    if (!mask[item * p.mask_stride]) return;
    ulong row = ulong(indices[item * p.index_stride]);
    if (row >= p.rows || atomic_exchange_explicit(rows + row, item + 1, memory_order_relaxed)) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
    }
}

kernel void scatter_rows(
    device const uchar *x [[buffer(0)]],
    device const long *indices [[buffer(1)]],
    device const uchar *values [[buffer(2)]],
    device uchar *out [[buffer(3)]],
    device const uint *rows [[buffer(4)]],
    constant Layout &p [[buffer(5)]],
    device atomic_uint *error [[buffer(6)]],
    device const uchar *mask [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    uint row = i / p.width;
    uint column = i - row * p.width;
    uint selected = 0;
    if (p.items > 1) {
        selected = rows[row];
    } else if (p.items && mask[0]) {
        ulong target = ulong(indices[0]);
        if (target >= p.rows) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        selected = row == target;
    }
    device uchar *dst = out + size_t(i) * p.bytes;
    if (selected) {
        uint src = (selected - 1) * p.value_stride + offset(column, p, p.value_strides);
        copy_value(values + size_t(src) * p.bytes, dst, p);
    } else {
        uint src = row * p.row_stride + offset(column, p, p.strides);
        copy_value(x + size_t(src) * p.bytes, dst, p);
    }
}

kernel void update_row(
    device const long *indices [[buffer(0)]],
    device const uchar *values [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant Layout &p [[buffer(3)]],
    device atomic_uint *error [[buffer(4)]],
    device const uchar *mask [[buffer(5)]],
    uint column [[thread_position_in_grid]]
) {
    if (!mask[0]) return;
    ulong row = ulong(indices[0]);
    if (row >= p.rows) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    if (!p.width) return;
    uint src = offset(column, p, p.value_strides);
    copy_value(values + size_t(src) * p.bytes, out + (row * p.width + column) * p.bytes, p);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_scatter_masked);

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

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), slice, indices, values;
    if (!bytes || p->mode || p->masked != 1 || p->coordinates != 1 || p->index_rank > 1 ||
        p->slice_rank > 8 || p->values_rank != p->index_rank + p->slice_rank ||
        p->items > UINT32_MAX || p->slice_size > UINT32_MAX || p->count > UINT32_MAX ||
        !redwood_span(p->slice_rank, p->slice_shape, p->slice_strides, &slice) ||
        !redwood_span(p->index_rank, p->index_shape, p->index_strides, &indices) ||
        !redwood_span(p->values_rank, p->values_shape, p->values_strides, &values) ||
        slice > UINT32_MAX || indices > UINT32_MAX || values > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    size_t rows = p->indexed_shape[0], stride = p->indexed_strides[0];
    if (rows > UINT32_MAX || stride > UINT32_MAX || rows * p->slice_size != p->count ||
        (rows && (rows - 1) * stride > UINT32_MAX - slice)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = rows && slice ? ((rows - 1) * stride + slice) * bytes : 0;
    inputs[1] = indices * sizeof(int64_t);
    inputs[2] = values * bytes;
    if (!redwood_span(p->index_rank, p->index_shape, p->mask_strides, &inputs[3]) ||
        inputs[3] > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->count * bytes;
    *scratch = p->items > 1 ? rows * sizeof(uint32_t) : 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || (p->indexed_strides[0] == p->slice_size &&
        redwood_contiguous(p->slice_rank, p->slice_shape, p->slice_strides)));
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_scatter_masked(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    size_t mask_stride = p->index_rank ? p->mask_strides[0] : 0;
    size_t value_stride = p->index_rank ? p->values_strides[0] : 0;
    size_t index_stride = p->index_rank ? p->index_strides[0] : 0;
    Layout layout = {
        .rows = (uint32_t)p->indexed_shape[0], .row_stride = (uint32_t)p->indexed_strides[0],
        .items = (uint32_t)p->items, .width = (uint32_t)p->slice_size,
        .index_stride = (uint32_t)index_stride,
        .bytes = (uint32_t)redwood_itemsize(p->dtype), .boolean = p->dtype == REDWOOD_BOOL,
        .infinity = p->dtype == REDWOOD_FP16 ? 0x7c00 : 0x7f80,
        .quiet = p->dtype == REDWOOD_FP16 ? 0x0200 : p->dtype == REDWOOD_BF16 ? 0x0040 : 0,
        .mask_stride = (uint32_t)mask_stride,
        .value_stride = (uint32_t)value_stride,
    };
    if (!redwood_contiguous(p->slice_rank, p->slice_shape, p->slice_strides) ||
        !redwood_contiguous(p->slice_rank, p->slice_shape, p->values_strides + p->index_rank)) {
        layout.rank = (uint32_t)p->slice_rank;
        for (size_t i = 0; i < p->slice_rank; ++i) {
            layout.shape[i] = (uint32_t)p->slice_shape[i];
            layout.strides[i] = (uint32_t)p->slice_strides[i];
            layout.value_strides[i] = (uint32_t)p->values_strides[p->index_rank + i];
        }
    }
    if (p->items == 1 && (!p->count || outputs[0] == inputs[0])) {
        const RedwoodMetalBinding bindings[] = {
            {inputs[1], 0}, {p->slice_size ? inputs[2] : inputs[1], 0},
            {p->count ? outputs[0] : inputs[1], 0}, {&layout, sizeof(layout)}, {NULL, 0},
            {inputs[3], 0},
        };
        const RedwoodMetalGrid grid = {{p->count ? p->slice_size : 1, 1, 1}, {0, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_scatter_masked, "update_row", bindings, grid);
    }
    // Map each target row to one source item before copying so duplicate writes cannot race.
    if (p->items > 1) {
        const RedwoodMetalBinding clear[] = {{scratch, 0}};
        const RedwoodMetalGrid rows = {{p->indexed_shape[0], 1, 1}, {0, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_scatter_masked, "clear_rows", clear, rows
        );
        if (status != REDWOOD_OK) return status;
        const RedwoodMetalBinding mark[] = {
            {inputs[1], 0}, {p->indexed_shape[0] ? scratch : inputs[1], 0}, {&layout, sizeof(layout)}, {NULL, 0},
            {inputs[3], 0},
        };
        const RedwoodMetalGrid items = {{p->items, 1, 1}, {0, 1, 1}};
        status = REDWOOD_METAL_DISPATCH(context, redwood_metal_scatter_masked, "mark_rows", mark, items);
        if (status != REDWOOD_OK) return status;
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {p->items ? inputs[1] : inputs[0], 0},
        {p->items ? inputs[2] : inputs[0], 0}, {outputs[0], 0},
        {p->items > 1 ? scratch : inputs[0], 0}, {&layout, sizeof(layout)}, {NULL, 0},
        {p->items ? inputs[3] : inputs[0], 0},
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_scatter_masked, "scatter_rows", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_scatter_masked_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _scatter, _native_dtype\n"
           "def bind(c):\n"
           "    _native_dtype(c.outputs[0].dtype)\n"
           "    p = _scatter(c)\n"
           "    if p['coordinates'] != 1 or p['index_rank'] > 1 or p['slice_rank'] > 8 or p['mode']:\n"
           "        raise ValueError('expected scalar or vector row indices in replace mode')\n"
           "    return p\n"
           "physical_inputs = ('x', 'indices', 'values', 'mask')\n"
           "def pattern(x: Tensor, indices: Tensor, values: Tensor, mask: Tensor, *, mode: str = \"replace\") -> tuple[Tensor, ...]:\n"
           "    return (Scatter(x, indices=indices, values=values, mode=mode, mask=mask),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_scatter_masked_parameters(void) {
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
    static const size_t inputs[] = {1, 8, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters),
        sizeof(fields) / sizeof(fields[0]), fields, 4, 1, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_scatter_masked_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
