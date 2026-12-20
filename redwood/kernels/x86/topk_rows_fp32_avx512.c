#include "common.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    size_t rows, width, k;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width > 65536 || p->rows > 65536 || !p->k || p->k > 128 || p->k > p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * 4;
    outputs[0] = p->rows * p->k * 4;
    outputs[1] = p->rows * p->k * 8;
    *scratch = 0;
    return REDWOOD_OK;
}

__attribute__((target("avx512f"))) static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t k = t->p->k, width = t->p->width;
    const float *x = (const float *)t->in[0] + row * width;
    float *scores = (float *)t->out[0] + row * k;
    int64_t *idx = (int64_t *)t->out[1] + row * k;
    size_t run = 0;
    for (size_t i = 0; i < width;) {
        if (!(i % 256) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        if (run == k && i % 16 == 0 && width - i >= 16) {
            __m512 v = _mm512_loadu_ps(x + i);
            if (_mm512_cmp_ps_mask(v, _mm512_set1_ps(scores[k - 1]), _CMP_LE_OQ) == 0xffff) {
                i += 16;
                continue;
            }
        }
        float v = x[i];
        // A NaN resets Argmax. Its suffix ranks before all earlier candidates.
        bool nan = isnan(v);
        size_t j = nan ? 0 : run;
        while (j && v > scores[j - 1]) {
            --j;
        }
        if (j < k) {
            for (size_t t = i < k ? i : k - 1; t > j; --t) {
                scores[t] = scores[t - 1];
                idx[t] = idx[t - 1];
            }
            scores[j] = v;
            idx[j] = (int64_t)i;
            run = nan ? 0 : (run < k ? run + 1 : k);
        }
        ++i;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_topk_rows_fp32_avx512(void *const *outputs, const void *const *inputs,
                                                               void *scratch, const void *parameters,
                                                               const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs, inputs, parameters, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, task.p->rows, compute, &task);
}

REDWOOD_KERNEL const char *redwood_x86_topk_rows_fp32_avx512_rdl(void) {
    return "from redwood.rdl import Tensor, TopK\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    return TopK(x, k=k, rank=rank)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if (\n"
           "        len(x.shape) != 2\n"
           "        or x.dtype != 'fp32'\n"
           "        or x.strides\n"
           "        and x.strides != _contiguous_strides(x.shape)\n"
           "    ):\n"
           "        raise ValueError('expected contiguous FP32 rows')\n"
           "    if (\n"
           "        x.maximum_shape[0] > 65536\n"
           "        or not x.maximum_shape[1]\n"
           "        or x.maximum_shape[1] > 65536\n"
           "        or ctx.outputs[1].dtype != 'int64'\n"
           "    ):\n"
           "        raise ValueError('row too long or invalid indices')\n"
           "    if ctx.outputs[0].shape[-1].value not in range(1, 129):\n"
           "        raise ValueError('supports k from 1 to 128')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], k=ctx.outputs[0].shape[-1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_topk_rows_fp32_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4, 8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 2, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_topk_rows_fp32_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX512F};
    return &caps;
}
