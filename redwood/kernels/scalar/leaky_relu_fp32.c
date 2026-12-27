#include "common.h"

enum { TILE = 8192 };

typedef struct {
    size_t count;
} Parameters;

typedef struct {
    float *output;
    const float *input;
    float slope;
    size_t count;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->count > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->count * sizeof(float);
    inputs[1] = sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static RedwoodStatus activate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t start = tile * TILE;
    size_t end = task->count - start < TILE ? task->count : start + TILE;
    for (size_t i = start; i < end; ++i) {
        float value = task->input[i], scaled = value * task->slope;
        task->output[i] = value >= scaled ? value : scaled;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_leaky_relu_fp32(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->count) {
        return REDWOOD_OK;
    }
    Task task = {outputs[0], inputs[0], *(const float *)inputs[1], p->count, context};
    size_t tiles = (p->count + TILE - 1) / TILE;
    if (tiles == 1) {
        return activate(&task, 0, 0);
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, tiles, activate, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_leaky_relu_fp32_rdl(void) {
    return "from redwood.rdl import Maximum, Mul, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "\n"
           "def pattern(x: Tensor, slope: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Maximum(x, Mul(x, slope)),)\n"
           "\n"
           "def bind(context):\n"
           "    x, slope = context.inputs['x'], context.inputs['slope']\n"
           "    output, = context.outputs\n"
           "    if slope.shape or slope.dtype != 'fp32' or output.shape != x.shape:\n"
           "        raise ValueError('expected scalar FP32 slope and matching shapes')\n"
           "    for t in (x, output):\n"
           "        if t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 activations')\n"
           "    return {'count': _product(x.shape)}\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_leaky_relu_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 2, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_leaky_relu_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &caps;
}
