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

REDWOOD_METAL_LIBRARY(redwood_metal_slice);

typedef struct {
    size_t rank;
    const size_t *shape, *strides;
    size_t axis, count, step;
    int64_t start;
    uint32_t dtype;
} SliceParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const SliceParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    size_t span;
    if (!bytes || p->rank > 8 || p->axis >= p->rank || !p->step ||
        !redwood_span(p->rank, p->shape, p->strides, &span) ||
        span > UINT32_MAX || p->count > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || p->strides[i] > UINT32_MAX) return REDWOOD_ERROR;
    }
    inputs[0] = span * bytes;
    outputs[0] = p->count * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_slice(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const SliceParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    // A subsequent reshape can change the rank but preserves the element count.
    size_t length = p->count;
    for (size_t i = 0; i < p->rank; ++i) {
        if (i == p->axis) continue;
        if (!p->shape[i] || length % p->shape[i]) return REDWOOD_ERROR;
        length /= p->shape[i];
    }
    int64_t size = (int64_t)p->shape[p->axis];
    int64_t begin = p->start < 0 ? p->start + size : p->start;
    if (begin < 0) begin = 0;
    if (begin >= size || length - 1 > (size_t)(size - 1 - begin) / p->step) {
        return REDWOOD_ERROR;
    }
    View view = {.offset = (uint32_t)((size_t)begin * p->strides[p->axis])};
    view.width = p->dtype == REDWOOD_BOOL ? 0 : (uint32_t)redwood_itemsize(p->dtype);
    if (p->dtype == REDWOOD_FP16 || p->dtype == REDWOOD_BF16) {
        view.infinity = p->dtype == REDWOOD_FP16 ? 0x7c00 : 0x7f80;
        view.quiet = p->dtype == REDWOOD_FP16 ? 0x0200 : 0x0040;
    }
    size_t count = p->count;
    for (size_t i = 0; i < p->rank; ++i) {
        size_t extent = i == p->axis ? length : p->shape[i];
        if (extent == 1) continue;
        size_t stride = p->strides[i] * (i == p->axis ? p->step : 1);
        if (view.rank && view.strides[view.rank - 1] == extent * stride) {
            view.shape[view.rank - 1] *= (uint32_t)extent;
        } else {
            view.shape[view.rank++] = (uint32_t)extent;
        }
        view.strides[view.rank - 1] = (uint32_t)stride;
    }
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
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_slice, "copy_view", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_slice_rdl(void) {
    return "from redwood.rdl import Reshape, Slice, SplitHeads, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product, _scalar_parameter\n"
           "physical_inputs = ('x',)\n"
           "def pattern(x: Tensor, *, axis: int, start=0, stop=None, step: int = 1, rank: int, shape=None, heads=None, head_dim=None) -> tuple[Tensor, ...]:\n"
           "    y = Slice(x, axis=axis, start=start, stop=stop, step=step, rank=rank)\n"
           "    if heads is not None:\n"
           "        return (SplitHeads(y, heads=heads, head_dim=head_dim),)\n"
           "    return (y if shape is None else Reshape(y, shape),)\n"
           "def bind(c):\n"
           "    x, output = c.inputs['x'], c.outputs[0]\n"
           "    rank = len(x.shape)\n"
           "    if not 1 <= rank <= 8:\n"
           "        raise ValueError('Metal slice supports input ranks 1 through 8')\n"
           "    if x.dtype != output.dtype:\n"
           "        raise ValueError('Slice requires matching native dtype')\n"
           "    axis = c.attrs['axis'] % rank\n"
           "    start = _scalar_parameter(c.attrs.get('start', 0), c.inputs.get('start'))\n"
           "    return {'rank': rank, 'shape': x.shape, 'strides': x.strides or _contiguous_strides(x.shape),\n"
           "            'axis': axis, 'count': _product(output.shape), 'step': c.attrs.get('step', 1),\n"
           "            'start': start, 'dtype': _native_dtype(x.dtype)}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_slice_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rank", "size_t", offsetof(SliceParameters, rank), NULL},
        {"shape", "size_t", offsetof(SliceParameters, shape), "rank"},
        {"strides", "size_t", offsetof(SliceParameters, strides), "rank"},
        {"axis", "size_t", offsetof(SliceParameters, axis), NULL},
        {"count", "size_t", offsetof(SliceParameters, count), NULL},
        {"step", "size_t", offsetof(SliceParameters, step), NULL},
        {"start", "int64_t", offsetof(SliceParameters, start), NULL},
        {"dtype", "uint32_t", offsetof(SliceParameters, dtype), NULL}
    };
    static const size_t alignment[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(SliceParameters), REDWOOD_ALIGNOF(SliceParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 1, 1, requirements, NULL, alignment, alignment, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_slice_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
