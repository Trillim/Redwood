#include "common.h"
#include <arm_neon.h>

enum { TILE = 16384 };

typedef struct {
    size_t count;
} Parameters;

typedef struct {
    const float *x;
    float *y;
    size_t count;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->count > SIZE_MAX / sizeof(float)) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;

    size_t i = tile * TILE;
    size_t end = task->count - i < TILE ? task->count : i + TILE;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 4 <= end; i += 4) {
        float32x4_t x = vld1q_f32(task->x + i);
        // Match Select(x >= 0, x, 0) for negative zero and NaN.
        vst1q_f32(task->y + i, vbslq_f32(vcgeq_f32(x, zero), x, zero));
    }
    for (; i < end; ++i) {
        float x = task->x[i];
        task->y[i] = x >= 0.0f ? x : 0.0f;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_relu_fp32(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    Task task = {inputs[0], outputs[0], p->count, context};
    if (p->count <= TILE) return compute(&task, 0, 0);
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t tiles = p->count / TILE + (p->count % TILE != 0);
    return pool->run(pool->context, tiles, compute, &task);
}

REDWOOD_KERNEL const char *redwood_neon_relu_fp32_rdl(void) {
    return "from redwood.rdl import Relu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Relu(x),)\n"
           "def bind(ctx):\n"
           "    x, y = ctx.inputs['x'], ctx.outputs[0]\n"
           "    if x.shape != y.shape:\n"
           "        raise ValueError('ReLU requires matching input and output shapes')\n"
           "    for t in (x, y):\n"
           "        if t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    return dict(count=_product(x.shape))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_relu_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
    };
    static const size_t alignments[] = {REDWOOD_ALIGNOF(float)};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 1, 1,
        requirements, can_alias, alignments, alignments, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_relu_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
