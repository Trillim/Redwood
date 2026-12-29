#include "common.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    size_t rows, width, k, normalize;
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
    enum { LANES = 16 };
    for (size_t base = 0; base < width; base += LANES) {
        if (!(base % 256) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = width - base < LANES ? width - base : LANES;
        unsigned all = (1u << count) - 1;
        unsigned pending = all;
        if (run == k && count == LANES) {
            __m512 v = _mm512_loadu_ps(x + base);
            pending = _mm512_cmp_ps_mask(v, _mm512_set1_ps(scores[k - 1]), _CMP_NLE_UQ);
        }
        while (pending) {
            unsigned lane = (unsigned)__builtin_ctz(pending);
            pending &= pending - 1;
            size_t i = base + lane;
            float v = x[i];
            bool nan = isnan(v);
            // NaN resets the ordered maximum. Reconsider every following lane.
            if (nan) pending = all & (~0u << (lane + 1));
            size_t j = nan ? 0 : run;
            while (j && v > scores[j - 1]) {
                --j;
            }
            if (j == k) continue;
            for (size_t pos = i < k ? i : k - 1; pos > j; --pos) {
                scores[pos] = scores[pos - 1];
                idx[pos] = idx[pos - 1];
            }
            scores[j] = v;
            idx[j] = (int64_t)i;
            run = nan ? 0 : (run < k ? run + 1 : k);
        }
    }
    if (t->p->normalize) {
        float maximum = scores[0];
        for (size_t j = 1; j < k; ++j) {
            maximum = maximum >= scores[j] ? maximum : scores[j];
        }
        if (maximum == -INFINITY) maximum = 0;
        float sum = 0;
        for (size_t j = 0; j < k; ++j) {
            scores[j] = expf(scores[j] - maximum);
            sum += scores[j];
        }
        if (sum > 0) {
            for (size_t j = 0; j < k; ++j) scores[j] /= sum;
        }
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
    return "from redwood.rdl import Construct, Softmax, Tensor, TopK\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    return TopK(x, k=k, rank=rank)\n"
           "\n"
           "\n"
           "@Construct\n"
           "def route(logits: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    scores, indices = TopK(logits, k=k, rank=rank)\n"
           "    return Softmax(scores), indices\n"
           "def routing(logits: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    return route(logits, k=k, rank=rank)\n"
           "pattern_variants = {routing: ('logits',)}\n"
           "def bind(ctx):\n"
           "    normalize = 'logits' in ctx.inputs\n"
           "    x = ctx.inputs['logits' if normalize else 'x']\n"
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
           "        or ctx.outputs[0].dtype != 'fp32'\n"
           "        or ctx.outputs[1].dtype != 'int64'\n"
           "        or any(v.strides and v.strides != _contiguous_strides(v.shape) for v in ctx.outputs)\n"
           "    ):\n"
           "        raise ValueError('row too long or invalid output layout')\n"
           "    if ctx.outputs[0].shape[-1].value not in range(1, 129):\n"
           "        raise ValueError('supports k from 1 to 128')\n"
           "    k = ctx.outputs[0].shape[-1]\n"
           "    if normalize and (x.maximum_shape[1] > 512 or k.value > 32):\n"
           "        raise ValueError('routing requires up to 512 candidates and 32 winners')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], k=k, normalize=int(normalize))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_topk_rows_fp32_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"normalize", "size_t", offsetof(Parameters, normalize), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4, 8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 1, 2, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_topk_rows_fp32_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_LIBM};
    return &caps;
}
