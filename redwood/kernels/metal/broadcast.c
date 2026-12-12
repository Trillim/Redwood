typedef struct {
    unsigned int rank;
    unsigned int source_offset;
    unsigned int shape[8];
    unsigned int strides[8];
} BroadcastLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

template <typename T>
kernel void broadcast_kernel(
    device const T *x [[buffer(0)]],
    device T *output [[buffer(1)]],
    constant BroadcastLayout &layout [[buffer(2)]],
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
    output[index] = x[layout.source_offset + x_index];
}

#define REGISTER(T) \
    template [[host_name("broadcast_" #T)]] kernel void broadcast_kernel<T>( \
        device const T *, device T *, \
        constant BroadcastLayout &, uint)
REGISTER(uchar);
REGISTER(ushort);
REGISTER(uint);
REGISTER(ulong);

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_broadcast);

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
} BroadcastParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const BroadcastParameters *p = parameters;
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
    if (p->input_dtype != p->output_dtype) return REDWOOD_ERROR;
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

REDWOOD_KERNEL RedwoodStatus redwood_metal_broadcast(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const BroadcastParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    static const char *const entries[] = {
        [REDWOOD_BOOL] = "broadcast_uchar",
        [REDWOOD_INT8] = "broadcast_uchar",
        [REDWOOD_UINT8] = "broadcast_uchar",
        [REDWOOD_INT16] = "broadcast_ushort",
        [REDWOOD_UINT16] = "broadcast_ushort",
        [REDWOOD_INT32] = "broadcast_uint",
        [REDWOOD_UINT32] = "broadcast_uint",
        [REDWOOD_INT64] = "broadcast_ulong",
        [REDWOOD_UINT64] = "broadcast_ulong",
        [REDWOOD_FP16] = "broadcast_ushort",
        [REDWOOD_BF16] = "broadcast_ushort",
        [REDWOOD_FP32] = "broadcast_uint",
    };
    BroadcastLayout layout = {.source_offset = (uint32_t)p->source_offset};
    if (!redwood_contiguous(p->rank, p->shape, p->strides)) {
        layout.rank = (uint32_t)p->rank;
        for (size_t i = 0; i < p->rank; ++i) {
            layout.shape[i] = (uint32_t)p->shape[i];
            layout.strides[i] = (uint32_t)p->strides[i];
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0},
        {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_broadcast, entries[p->input_dtype], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_broadcast_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _broadcast, _native_dtype\n"
           "physical_inputs = ('x',)\n"
           "def pattern(x: Tensor, *, shape) -> tuple[Tensor, ...]:\n"
           "    return (Broadcast(x, shape),)\n"
           "def bind(context):\n"
           "    parameters = _broadcast(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Broadcast supports rank up to eight')\n"
           "    _native_dtype(context.outputs[0].dtype)\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_broadcast_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(BroadcastParameters, count), NULL},
        {"rank", "size_t", offsetof(BroadcastParameters, rank), NULL},
        {"shape", "size_t", offsetof(BroadcastParameters, shape), "rank"},
        {"strides", "size_t", offsetof(BroadcastParameters, strides), "rank"},
        {"source_offset", "size_t", offsetof(BroadcastParameters, source_offset), NULL},
        {"source_rows", "size_t", offsetof(BroadcastParameters, source_rows), NULL},
        {"source_columns", "size_t", offsetof(BroadcastParameters, source_columns), NULL},
        {"output_rows", "size_t", offsetof(BroadcastParameters, output_rows), NULL},
        {"output_columns", "size_t", offsetof(BroadcastParameters, output_columns), NULL},
        {"input_dtype", "uint32_t", offsetof(BroadcastParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(BroadcastParameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(BroadcastParameters), REDWOOD_ALIGNOF(BroadcastParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_broadcast_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
