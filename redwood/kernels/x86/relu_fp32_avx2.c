#include "common.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    size_t count;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->count || p->count > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    outputs[0] = inputs[0] = p->count * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

__attribute__((target("avx2"))) static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t start = tile * 16384, end = t->p->count - start < 16384 ? t->p->count : start + 16384;
    const float *x = t->in[0];
    float *y = t->out[0];
    size_t j = start;
    for (; j + 8 <= end; j += 8) {
        _mm256_storeu_ps(y + j, _mm256_max_ps(_mm256_loadu_ps(x + j), _mm256_setzero_ps()));
    }
    for (; j < end; ++j) {
        y[j] = x[j] > 0 ? x[j] : 0;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_relu_fp32_avx2(void *const *outputs, const void *const *inputs,
                                                        void *scratch, const void *parameters,
                                                        const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs, inputs, parameters, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, (task.p->count + 16383) / 16384, compute, &task);
}

REDWOOD_KERNEL const char *redwood_x86_relu_fp32_avx2_rdl(void) {
    return "from math import prod\n"
           "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Relu(x),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    for x in ctx.inputs.values():\n"
           "        if x.dtype != 'fp32' or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32')\n"
           "    x = ctx.inputs['x']\n"
           "    dims = tuple(i.value for i in x.shape)\n"
           "    if not dims or not all(dims):\n"
           "        raise ValueError('requires fixed matching shapes')\n"
           "    n = prod(dims)\n"
           "    if n > 4294967295:\n"
           "        raise ValueError('requires aligned vector lengths')\n"
           "    return dict(count=n)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_relu_fp32_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 1, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_relu_fp32_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &caps;
}
