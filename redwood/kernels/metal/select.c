typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int condition_strides[8];
    unsigned int a_strides[8];
    unsigned int b_strides[8];
} SelectLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

template <typename T>
kernel void select_kernel(
    device const uchar *condition [[buffer(0)]],
    device const T *a [[buffer(1)]],
    device const T *b [[buffer(2)]],
    device T *output [[buffer(3)]],
    constant SelectLayout &layout [[buffer(4)]],
    uint index [[thread_position_in_grid]]
) {
    uint condition_index = index, a_index = index, b_index = index;
    if (layout.rank) {
        uint remaining = index;
        condition_index = a_index = b_index = 0;
        for (uint i = layout.rank; i > 1; --i) {
            uint axis = i - 1;
            uint position = remaining % layout.shape[axis];
            remaining /= layout.shape[axis];
            condition_index += position * layout.condition_strides[axis];
            a_index += position * layout.a_strides[axis];
            b_index += position * layout.b_strides[axis];
        }
        condition_index += remaining * layout.condition_strides[0];
        a_index += remaining * layout.a_strides[0];
        b_index += remaining * layout.b_strides[0];
    }
    output[index] = condition[condition_index] ? a[a_index] : b[b_index];
}

#define REGISTER(T) \
    template [[host_name("select_" #T)]] kernel void select_kernel<T>( \
        device const uchar *, device const T *, device const T *, device T *, \
        constant SelectLayout &, uint)
REGISTER(uchar);
REGISTER(ushort);
REGISTER(uint);
REGISTER(ulong);

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_select);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *condition_strides;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
} SelectParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const SelectParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), count = 1, condition_span, a_span, b_span;
    if (p->rank > 8 || !bytes
        || !redwood_span(p->rank, p->shape, p->condition_strides, &condition_span) || condition_span > UINT32_MAX
        || !redwood_span(p->rank, p->shape, p->a_strides, &a_span) || a_span > UINT32_MAX
        || !redwood_span(p->rank, p->shape, p->b_strides, &b_span) || b_span > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || count * p->shape[i] > UINT32_MAX
            || p->condition_strides[i] > UINT32_MAX || p->a_strides[i] > UINT32_MAX || p->b_strides[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        count *= p->shape[i];
    }
    if (count != p->count) return REDWOOD_ERROR;
    inputs[0] = condition_span;
    inputs[1] = a_span * bytes;
    inputs[2] = b_span * bytes;
    outputs[0] = count * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_select(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const SelectParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    static const char *const entries[] = {
        [REDWOOD_BOOL] = "select_uchar",
        [REDWOOD_INT8] = "select_uchar",
        [REDWOOD_UINT8] = "select_uchar",
        [REDWOOD_INT16] = "select_ushort",
        [REDWOOD_UINT16] = "select_ushort",
        [REDWOOD_INT32] = "select_uint",
        [REDWOOD_UINT32] = "select_uint",
        [REDWOOD_INT64] = "select_ulong",
        [REDWOOD_UINT64] = "select_ulong",
        [REDWOOD_FP16] = "select_ushort",
        [REDWOOD_BF16] = "select_ushort",
        [REDWOOD_FP32] = "select_uint",
    };
    SelectLayout layout = {0};
    if (!redwood_contiguous(p->rank, p->shape, p->condition_strides)
        || !redwood_contiguous(p->rank, p->shape, p->a_strides)
        || !redwood_contiguous(p->rank, p->shape, p->b_strides)) {
        layout.rank = (uint32_t)p->rank;
        for (size_t i = 0; i < p->rank; ++i) {
            layout.shape[i] = (uint32_t)p->shape[i];
            layout.condition_strides[i] = (uint32_t)p->condition_strides[i];
            layout.a_strides[i] = (uint32_t)p->a_strides[i];
            layout.b_strides[i] = (uint32_t)p->b_strides[i];
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0},
        {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_select, entries[p->dtype], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_select_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _select\n"
           "physical_inputs = ('condition', 'when_true', 'when_false')\n"
           "def pattern(condition: Tensor, when_true: Tensor, when_false: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Select(condition, when_true, when_false),)\n"
           "def bind(context):\n"
           "    parameters = _select(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Select supports rank up to eight')\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_select_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(SelectParameters, count), NULL},
        {"rank", "size_t", offsetof(SelectParameters, rank), NULL},
        {"shape", "size_t", offsetof(SelectParameters, shape), "rank"},
        {"condition_strides", "size_t", offsetof(SelectParameters, condition_strides), "rank"},
        {"a_strides", "size_t", offsetof(SelectParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(SelectParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(SelectParameters, dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(SelectParameters), REDWOOD_ALIGNOF(SelectParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_select_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
