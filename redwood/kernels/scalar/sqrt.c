#include "common.h"
#include <math.h>

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *strides;
    uint32_t dtype;
} RedwoodUnaryParameters;

typedef struct {
    void *output;
    const void *input;
    const RedwoodUnaryParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodUnaryTask;

static inline RedwoodStatus redwood_unary_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodUnaryParameters *p = (const RedwoodUnaryParameters *)parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    size_t span;
    inputs[0] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if (!redwood_float(p->dtype) || !redwood_span(p->rank, p->shape, p->strides, &span) ||
        span > SIZE_MAX / bytes || p->count > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    if (p->count != 0) {
        inputs[0] = span * bytes;
        outputs[0] = p->count * bytes;
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_unary_task(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodUnaryTask *task = (const RedwoodUnaryTask *)opaque;
    const RedwoodUnaryParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    for (size_t index = begin; index < end; ++index) {
        RedwoodValue value = redwood_load(task->input, redwood_offset(index, p->rank, p->shape, p->strides), p->dtype);
        value.f = sqrtf(value.f);
        redwood_store(task->output, index, p->dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_sqrt(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodUnaryParameters *p = (const RedwoodUnaryParameters *)parameters;
    RedwoodUnaryTask task = {outputs[0], inputs[0], p, context};
    return context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), redwood_unary_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_sqrt_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _unary as bind\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Sqrt(x),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_sqrt_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodUnaryParameters, count), NULL},
        {"rank", "size_t", offsetof(RedwoodUnaryParameters, rank), NULL},
        {"shape", "size_t", offsetof(RedwoodUnaryParameters, shape), "rank"},
        {"strides", "size_t", offsetof(RedwoodUnaryParameters, strides), "rank"},
        {"dtype", "uint32_t", offsetof(RedwoodUnaryParameters, dtype), NULL}
    };
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodUnaryParameters), REDWOOD_ALIGNOF(RedwoodUnaryParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 1, 1,
        redwood_unary_requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_sqrt_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
