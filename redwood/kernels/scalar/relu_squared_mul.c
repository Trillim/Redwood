#include "common.h"
#include <math.h>

typedef struct { size_t count; } RedwoodActivationParameters;

typedef struct {
    float *output;
    const float *gate;
    const float *up;
    const RedwoodActivationParameters *parameters;
    const RedwoodKernelContext *context;
    bool silu;
} RedwoodActivationTask;

static inline RedwoodStatus redwood_activation_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if (p->count > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * sizeof(float);
    inputs[1] = inputs[0];
    outputs[0] = inputs[0];
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_activation_task(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodActivationTask *task = (const RedwoodActivationTask *)opaque;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = task->parameters->count - begin < 1024 ? task->parameters->count : begin + 1024;
    for (size_t i = begin; i < end; ++i) {
        float gate = task->gate[i];
        float value;
        if (task->silu) {
            float e = expf(-fabsf(gate));
            float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
            value = gate * sigmoid;
        } else {
            value = gate >= 0.0f ? gate : 0.0f;
            value *= value;
        }
        task->output[i] = value * task->up[i];
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input < 2;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_relu_squared_mul(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    RedwoodActivationTask task = {(float *)outputs[0], (const float *)inputs[0],
        (const float *)inputs[1], p, context, false};
    return context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), redwood_activation_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_relu_squared_mul_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _activation as bind\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(ReluSquared(a), b),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_relu_squared_mul_parameters(void) {
    static const RedwoodParameter fields[] = {{"count", "size_t", offsetof(RedwoodActivationParameters, count), NULL}};
    static const size_t inputs[] = {4, 4};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodActivationParameters), REDWOOD_ALIGNOF(RedwoodActivationParameters),
        1, fields, 2, 1, redwood_activation_requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_relu_squared_mul_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
