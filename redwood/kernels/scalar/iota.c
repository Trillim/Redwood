#include "common.h"

typedef struct {
    size_t count;
    int64_t start;
    int64_t step;
    uint32_t dtype;
} RedwoodIotaParameters;

typedef struct {
    void *output;
    const void *parameters;
    const RedwoodKernelContext *context;
} RedwoodGenerationTask;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    (void)inputs;
    const RedwoodIotaParameters *p = (const RedwoodIotaParameters *)parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    outputs[0] = 0;
    *scratch = 0;
    if ((p->dtype != REDWOOD_INT32 && p->dtype != REDWOOD_INT64) || p->step == 0 || p->count > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->count * bytes;
    return REDWOOD_OK;
}

static RedwoodStatus generate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodGenerationTask *task = (const RedwoodGenerationTask *)opaque;
    const RedwoodIotaParameters *p = (const RedwoodIotaParameters *)task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    for (size_t i = begin; i < end; ++i) {
        RedwoodValue value;
        value.u = (uint64_t)p->start + (uint64_t)i * (uint64_t)p->step;
        redwood_store(task->output, i, p->dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_iota(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    (void)inputs;
    (void)scratch;
    const RedwoodIotaParameters *p = (const RedwoodIotaParameters *)parameters;
    RedwoodGenerationTask task = {outputs[0], p, context};
    return context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), generate, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_iota_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _iota as bind\n"
           "physical_inputs = ()\n"
           "def pattern(stop: Tensor, *, start = 0, step: int = 1, dtype = \"int64\") -> tuple[Tensor, ...]:\n"
           "    return (Iota(stop, start=start, step=step, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_iota_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodIotaParameters, count), NULL},
        {"start", "int64_t", offsetof(RedwoodIotaParameters, start), NULL},
        {"step", "int64_t", offsetof(RedwoodIotaParameters, step), NULL},
        {"dtype", "uint32_t", offsetof(RedwoodIotaParameters, dtype), NULL},
    };
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodIotaParameters), REDWOOD_ALIGNOF(RedwoodIotaParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 0, 1, requirements, NULL, NULL, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_iota_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
