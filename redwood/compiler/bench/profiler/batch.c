#include "common.h"

// The CLI worker configures the adapter on the same thread that enters redwood_run.
static _Thread_local RedwoodKernel target;
static _Thread_local const RedwoodParameterSchema *schema;
static _Thread_local const RedwoodCapabilities *capabilities;
static _Thread_local size_t batch;
static _Thread_local void (*reset_events)(void);

REDWOOD_KERNEL void redwood_bench_configure(
    RedwoodKernel kernel, const RedwoodParameterSchema *(*parameters)(void),
    const RedwoodCapabilities *(*features)(void), size_t calls, void (*reset)(void)
) {
    target = kernel;
    schema = parameters();
    capabilities = features();
    batch = calls;
    reset_events = reset;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_bench_batch_parameters(void) {
    return schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_bench_batch_capabilities(void) {
    return capabilities;
}

REDWOOD_KERNEL RedwoodStatus redwood_bench_batch(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (reset_events) reset_events();
    for (size_t i = 0; i < batch; i++) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        RedwoodStatus status = target(outputs, inputs, scratch, parameters, context);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}
