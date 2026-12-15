typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int strides[8];
    unsigned int width;
    unsigned int offset;
    unsigned int infinity, quiet;
} View;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void copy_view(
    device const uchar *input [[buffer(0)]],
    device uchar *output [[buffer(1)]],
    constant View &view [[buffer(2)]],
    uint index [[thread_position_in_grid]]
) {
    uint source = view.offset;
    uint remaining = index;
    for (uint i = view.rank; i > 1; --i) {
        uint size = view.shape[i - 1];
        source += remaining % size * view.strides[i - 1];
        remaining /= size;
    }
    source += remaining * view.strides[0];
    switch (view.width) {
    case 16:
        reinterpret_cast<device packed_uint4 *>(output)[index] =
            reinterpret_cast<device const packed_uint4 *>(input)[source];
        break;
    case 8: {
        uint2 pair = reinterpret_cast<device const packed_uint2 *>(input)[source];
        if (view.infinity) {
            ushort4 bits = as_type<ushort4>(pair);
            bits |= select(ushort4(0), ushort4(view.quiet), (bits & ushort(0x7fff)) > ushort(view.infinity));
            pair = as_type<uint2>(bits);
        }
        reinterpret_cast<device packed_uint2 *>(output)[index] = pair;
        break;
    }
    case 4:
        reinterpret_cast<device uint *>(output)[index] =
            reinterpret_cast<device const uint *>(input)[source];
        break;
    case 2: {
        ushort bits = reinterpret_cast<device const ushort *>(input)[source];
        if ((bits & 0x7fff) > view.infinity) bits |= view.quiet;
        reinterpret_cast<device ushort *>(output)[index] = bits;
        break;
    }
    case 1: output[index] = input[source]; break;
    default: output[index] = input[source] != 0; break;
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_copy);

typedef struct {
    size_t count, rank;
    const size_t *shape, *strides;
    size_t source_offset, source_rows, source_columns, output_rows, output_columns;
    uint32_t input_dtype, output_dtype;
} ViewParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const ViewParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->input_dtype);
    size_t span, count = 1;
    if (!bytes || p->input_dtype != p->output_dtype || p->rank > 8 ||
        !redwood_span(p->rank, p->shape, p->strides, &span) ||
        span > UINT32_MAX || p->source_offset > UINT32_MAX - span) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || p->strides[i] > UINT32_MAX ||
            count * p->shape[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        count *= p->shape[i];
    }
    if (count != p->count) return REDWOOD_ERROR;
    inputs[0] = count ? (span + p->source_offset) * bytes : 0;
    outputs[0] = count * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const ViewParameters *p = parameters;
    return p && !output && !input && !p->source_offset &&
           p->input_dtype == p->output_dtype && redwood_itemsize(p->input_dtype) &&
           redwood_contiguous(p->rank, p->shape, p->strides);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_copy(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const ViewParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    View view = {.offset = (uint32_t)p->source_offset};
    size_t bytes = redwood_itemsize(p->input_dtype);
    view.width = p->input_dtype == REDWOOD_BOOL ? 0 : (uint32_t)bytes;

    // Merge adjacent dense dimensions before computing coordinates on the GPU.
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] == 1) continue;
        if (view.rank && view.strides[view.rank - 1] == p->shape[i] * p->strides[i]) {
            view.shape[view.rank - 1] *= (uint32_t)p->shape[i];
        } else {
            view.shape[view.rank++] = (uint32_t)p->shape[i];
        }
        view.strides[view.rank - 1] = (uint32_t)p->strides[i];
    }
    if ((p->input_dtype == REDWOOD_FP16 || p->input_dtype == REDWOOD_BF16) &&
        !redwood_contiguous(p->rank, p->shape, p->strides)) {
        view.infinity = p->input_dtype == REDWOOD_FP16 ? 0x7c00 : 0x7f80;
        view.quiet = p->input_dtype == REDWOOD_FP16 ? 0x0200 : 0x0040;
    }
    size_t count = p->count;
    if (view.rank && view.width && view.strides[view.rank - 1] == 1 &&
        !(((uintptr_t)inputs[0] | (uintptr_t)outputs[0]) & 3)) {
        uint32_t last = view.rank - 1;
        uint32_t block = (view.infinity ? 8 : 16) / view.width;
        uint32_t alignment = view.shape[last] | view.offset;
        for (uint32_t i = 0; i < last; ++i) alignment |= view.strides[i];
        if (alignment % block == 0) {
            view.width *= block;
            view.offset /= block;
            view.shape[last] /= block;
            for (uint32_t i = 0; i < last; ++i) view.strides[i] /= block;
            count /= block;
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {&view, sizeof(view)}
    };
    const RedwoodMetalGrid grid = {{count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_copy, "copy_view", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_copy_rdl(void) {
    return "from redwood.rdl import Tensor\n"
           "from redwood.compiler.kernels.bindings import _cast as bind\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (x,)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_copy_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(ViewParameters, count), NULL},
        {"rank", "size_t", offsetof(ViewParameters, rank), NULL},
        {"shape", "size_t", offsetof(ViewParameters, shape), "rank"},
        {"strides", "size_t", offsetof(ViewParameters, strides), "rank"},
        {"source_offset", "size_t", offsetof(ViewParameters, source_offset), NULL},
        {"source_rows", "size_t", offsetof(ViewParameters, source_rows), NULL},
        {"source_columns", "size_t", offsetof(ViewParameters, source_columns), NULL},
        {"output_rows", "size_t", offsetof(ViewParameters, output_rows), NULL},
        {"output_columns", "size_t", offsetof(ViewParameters, output_columns), NULL},
        {"input_dtype", "uint32_t", offsetof(ViewParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(ViewParameters, output_dtype), NULL}
    };
    static const size_t alignment[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(ViewParameters), REDWOOD_ALIGNOF(ViewParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 1, 1, requirements, can_alias, alignment, alignment, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_copy_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
