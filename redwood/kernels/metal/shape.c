#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void shape(
    device ulong *output [[buffer(0)]],
    constant ulong *dimensions [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    output[i] = dimensions[i];
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_shape);

typedef struct {
    size_t rank;
    const size_t *shape;
} RedwoodShapeParameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    (void)inputs;
    const RedwoodShapeParameters *p = (const RedwoodShapeParameters *)parameters;
    outputs[0] = 0;
    *scratch = 0;
    if (p->rank > 4096 / sizeof(size_t) || (p->rank != 0 && p->shape == NULL)) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > INT64_MAX) {
            return REDWOOD_ERROR;
        }
    }
    outputs[0] = p->rank * sizeof(int64_t);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_shape(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)inputs;
    (void)scratch;
    const RedwoodShapeParameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {outputs[0], 0}, {p->shape, p->rank * sizeof(size_t)}
    };
    const RedwoodMetalGrid grid = {{p->rank, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_shape, "shape", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_shape_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _shape as bind\n"
           "physical_inputs = ()\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Shape(x),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_shape_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rank", "size_t", offsetof(RedwoodShapeParameters, rank), NULL},
        {"shape", "size_t", offsetof(RedwoodShapeParameters, shape), "rank"},
    };
    static const size_t outputs[] = {8};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodShapeParameters), REDWOOD_ALIGNOF(RedwoodShapeParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 0, 1, requirements, NULL, NULL, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_shape_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
