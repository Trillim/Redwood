#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t rows, width, hidden;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *x, *up, *down, *residual;
    float *output, *hidden;
    size_t panel;
    bool second;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = inputs[3] = outputs[0] = *scratch = 0;
    if (p->rows > 512 || !p->width || p->width > 4096 || p->width % 8 ||
        !p->hidden || p->hidden > 4096 || p->hidden % 8 ||
        p->rows > SIZE_MAX / sizeof(float) / p->width ||
        p->rows > SIZE_MAX / sizeof(float) / p->hidden ||
        p->hidden > SIZE_MAX / sizeof(float) / p->width) return REDWOOD_ERROR;
    inputs[0] = inputs[3] = outputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = inputs[2] = p->hidden * p->width * sizeof(float);
    *scratch = p->rows * p->hidden * sizeof(float);
    return REDWOOD_OK;
}

__attribute__((target("avx2"))) static RedwoodStatus block(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodKernelContext *ctx = t->context;
    const RedwoodBlas *blas = redwood_blas(ctx);
    size_t column = tile * t->panel;
    size_t width = t->second ? t->p->width : t->p->hidden;
    size_t depth = t->second ? t->p->hidden : t->p->width;
    size_t count = width - column < t->panel ? width - column : t->panel;
    const float *x = t->second ? t->hidden : t->x;
    const float *weight = (t->second ? t->down : t->up) + column * depth;
    float *y = (t->second ? t->output : t->hidden) + column;
    for (size_t start = 0; start < depth; start += 1024) {
        if (ctx->is_cancelled(ctx->cancellation_context)) return REDWOOD_CANCELLED;
        size_t k = depth - start < 1024 ? depth - start : 1024;
        blas->sgemm(101, 111, 112, (int)t->p->rows, (int)count, (int)k, 1, x + start,
                    (int)depth, weight + start, (int)depth, start ? 1 : 0, y, (int)width);
    }
    for (size_t row = 0; row < t->p->rows; ++row) {
        for (size_t j = 0; j < count; j += 8) {
            size_t i = row * width + j;
            __m256 v = _mm256_loadu_ps(y + i);
            v = t->second ? _mm256_add_ps(v, _mm256_loadu_ps(t->residual + column + i))
                          : _mm256_and_ps(v, _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_GE_OQ));
            _mm256_storeu_ps(y + i, v);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_relu_ffn_blas(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->rows) return REDWOOD_OK;
    size_t count = context->thread_pool->worker_count;
    if (!count) return REDWOOD_ERROR;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], scratch, 0, false};
    for (size_t step = 0; step < 2; ++step) {
        task.second = step == 1;
        size_t n = task.second ? p->width : p->hidden;
        size_t columns = 1 + (n - 1) / count;
        task.panel = (columns + 15) / 16 * 16;
        if (task.panel > 64) task.panel = 64;
        RedwoodStatus status = redwood_run_blas(context, (n + task.panel - 1) / task.panel, block, &task);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_relu_ffn_blas_rdl(void) {
    return "from redwood.rdl import Add, Linear, Relu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, up: Tensor, down: Tensor, residual: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(residual, Linear(Relu(Linear(x, up)), down)),)\n"
           "def bind(c):\n"
           "    x, up, down, res = (c.inputs[k] for k in ('x', 'up', 'down', 'residual'))\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or len(t.shape) != 2 or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 matrices')\n"
           "    if up.shape[1] != x.shape[1] or down.shape != up.shape[::-1] or res.shape != x.shape or c.outputs[0].shape != x.shape:\n"
           "        raise ValueError('expected matching projection and residual dimensions')\n"
           "    if any(not d.value or d.value > 4096 or d.value % 8 for d in up.shape) or not x.shape[0].value or not 16 <= x.shape[0].value <= 512:\n"
           "        raise ValueError('requires a batch of rows and aligned hidden dimensions')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], hidden=up.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_relu_ffn_blas_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"hidden", "size_t", offsetof(Parameters, hidden), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 4, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_relu_ffn_blas_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_PLATFORM_BLAS | REDWOOD_CAP_X86_AVX2};
    return &caps;
}
