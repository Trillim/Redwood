#include "common.h"

typedef struct {
    size_t rank;
    const size_t *shape;
} RedwoodShapeParameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    (void)inputs;
    const RedwoodShapeParameters *p = (const RedwoodShapeParameters *)parameters;
    outputs[0] = 0;
    *scratch = 0;
    if (p->rank > SIZE_MAX / sizeof(int64_t) || (p->rank != 0 && p->shape == NULL)) {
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

REDWOOD_KERNEL RedwoodStatus redwood_scalar_shape(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)inputs;
    (void)scratch;
    const RedwoodShapeParameters *p = (const RedwoodShapeParameters *)parameters;
    for (size_t start = 0; start < p->rank; start += 1024) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = p->rank - start < 1024 ? p->rank : start + 1024;
        for (size_t i = start; i < end; ++i) {
            ((int64_t *)outputs[0])[i] = (int64_t)p->shape[i];
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_scalar_shape_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _shape as bind\n"
           "physical_inputs = ()\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Shape(x),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_shape_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rank", "size_t", offsetof(RedwoodShapeParameters, rank), NULL},
        {"shape", "size_t", offsetof(RedwoodShapeParameters, shape), "rank"},
    };
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodShapeParameters), REDWOOD_ALIGNOF(RedwoodShapeParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 0, 1, requirements, NULL, NULL, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_shape_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
