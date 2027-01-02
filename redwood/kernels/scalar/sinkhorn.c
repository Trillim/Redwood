#include "common.h"

typedef struct {
    unsigned int rows;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->rows > UINT32_MAX / 16) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->rows * 16 * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const RedwoodKernelContext *context;
    const float *input;
    float *output;
    size_t rows;
} Task;

static RedwoodStatus balance(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    for (size_t n = tile * 32; n < task->rows && n < tile * 32 + 32; ++n) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        const float *x = task->input + n * 16;
        float *p = task->output + n * 16;
        for (size_t i = 0; i < 16; i += 4) {
            float maximum = x[i];
            for (size_t j = 1; j < 4; ++j) maximum = fmaxf(maximum, x[i + j]);
            for (size_t j = 0; j < 4; ++j) p[i + j] = expf(x[i + j] - maximum);
        }
        for (size_t step = 0; step < 20; ++step) {
            for (size_t i = 0; i < 16; i += 4) {
                float sum = p[i] + p[i + 1] + p[i + 2] + p[i + 3] + 1e-6f;
                for (size_t j = 0; j < 4; ++j) {
                    p[i + j] /= sum;
                    if (!step) p[i + j] += 1e-6f;
                }
            }
            for (size_t j = 0; j < 4; ++j) {
                float sum = p[j] + p[j + 4] + p[j + 8] + p[j + 12] + 1e-6f;
                for (size_t i = 0; i < 16; i += 4) p[i + j] /= sum;
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_sinkhorn(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    Task task = {context, inputs[0], outputs[0], p->rows};
    const RedwoodThreadPool *pool = context->thread_pool;
    return p->rows <= 32 ? balance(&task, 0, 0) :
           pool->run(pool->context, (task.rows + 31) / 32, balance, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_sinkhorn_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(z: Tensor) -> tuple[Tensor, ...]:\n"
           "    def divide(a, axis):\n"
           "        return Div(a, Add(Sum(a, axes=(axis,), keepdims=True), 1e-6))\n"
           "    p = Exp(Sub(z, Max(z, axes=(2,), keepdims=True)))\n"
           "    p = divide(Add(divide(p, 2), 1e-6), 1)\n"
           "    for _ in range(19):\n"
           "        p = divide(divide(p, 2), 1)\n"
           "    return (p,)\n"
           "\n"
           "def bind(ctx):\n"
           "    z = ctx.inputs['z']\n"
           "    if len(z.shape) != 3 or tuple(d.value for d in z.shape[1:]) != (4, 4):\n"
           "        raise ValueError('expected a batch of 4x4 matrices')\n"
           "    for x in (z, *ctx.outputs):\n"
           "        if x.dtype != 'fp32' or x.shape != z.shape or x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32 matrices')\n"
           "    return dict(rows=z.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_sinkhorn_parameters(void) {
    static const RedwoodParameter fields[] = {{"rows", "uint32_t", offsetof(Parameters, rows), NULL}};
    static const size_t align[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 1, 1, requirements, NULL, align, align, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_sinkhorn_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
