typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int a_strides[8];
    unsigned int b_strides[8];
} AddLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void add(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant AddLayout &layout [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    uint left = 0, right = 0, remaining = index;
    for (uint i = layout.rank; i > 0; --i) {
        uint axis = i - 1;
        uint position = remaining % layout.shape[axis];
        remaining /= layout.shape[axis];
        left += position * layout.a_strides[axis];
        right += position * layout.b_strides[axis];
    }
    output[index] = a[left] + b[right];
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_add);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
} AddParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const AddParameters *p = parameters;
    size_t a, b, count = 1;
    if (p->rank > 8 || !redwood_span(p->rank, p->shape, p->a_strides, &a)
        || !redwood_span(p->rank, p->shape, p->b_strides, &b)
        || a > UINT32_MAX || b > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || p->a_strides[i] > UINT32_MAX
            || p->b_strides[i] > UINT32_MAX || count * p->shape[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        count *= p->shape[i];
    }
    if (count != p->count) return REDWOOD_ERROR;
    inputs[0] = a * sizeof(float);
    inputs[1] = b * sizeof(float);
    outputs[0] = count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_add(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const AddParameters *p = parameters;
    AddLayout layout = {.rank = (uint32_t)p->rank};
    for (size_t i = 0; i < p->rank; ++i) {
        layout.shape[i] = (uint32_t)p->shape[i];
        layout.a_strides[i] = (uint32_t)p->a_strides[i];
        layout.b_strides[i] = (uint32_t)p->b_strides[i];
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_add, "add", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_add_rdl(void) {
    return "from redwood.rdl import Add, Tensor\n"
           "from redwood.compiler.kernels.bindings import _binary\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(a, b),)\n"
           "def bind(context):\n"
           "    output = context.outputs[0]\n"
           "    if output.dtype != 'fp32' or len(output.shape) > 8:\n"
           "        raise ValueError('Metal Add requires FP32 and rank at most eight')\n"
           "    parameters = _binary(context)\n"
           "    del parameters['dtype']\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_add_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(AddParameters, count), NULL},
        {"rank", "size_t", offsetof(AddParameters, rank), NULL},
        {"shape", "size_t", offsetof(AddParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(AddParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(AddParameters, b_strides), "rank"}
    };
    static const size_t inputs[] = {4, 4};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(AddParameters), REDWOOD_ALIGNOF(AddParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_add_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
