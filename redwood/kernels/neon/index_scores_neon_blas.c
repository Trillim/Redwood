#include "common.h"
#include <math.h>

typedef struct {
    size_t groups, rows;
} Layout;

static RedwoodStatus requirements(const void *params, size_t *in, size_t *out, size_t *scratch) {
    const Layout *p = params;
    if (p->rows > UINT32_MAX / 512 || p->groups > UINT32_MAX / 128 ||
        (p->rows && p->groups > UINT32_MAX / p->rows)) {
        return REDWOOD_ERROR;
    }
    in[0] = p->rows * 512 * sizeof(float);
    in[1] = p->groups * 128 * sizeof(float);
    out[0] = p->rows * p->groups * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const Layout *p;
    const float *queries;
    const float *keys;
    float *out;
    const RedwoodKernelContext *context;
} Job;

enum { ROWS = 16, KEYS = 128 };

static RedwoodStatus score(void *data, size_t index, size_t worker) {
    (void)worker;
    const Job *job = data;
    const Layout *p = job->p;
    if (job->context->is_cancelled(job->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const size_t tiles = (p->groups + KEYS - 1) / KEYS;
    const size_t row = index / tiles * ROWS;
    const size_t col = index % tiles * KEYS;
    const size_t m = p->rows - row < ROWS ? p->rows - row : ROWS;
    const size_t n = p->groups - col < KEYS ? p->groups - col : KEYS;
    const float *q = job->queries + row * 512;
    const float *k = job->keys + col * 128;
    float scores[ROWS * 4 * KEYS];
    redwood_blas(job->context)->sgemm(101, 111, 112, (int)m * 4, (int)n, 128, 1.0f,
                                     q, 128, k, 128, 0.0f, scores, KEYS);
    for (size_t i = 0; i < m; ++i) {
        const float *heads = scores + i * 4 * KEYS;
        for (size_t j = 0; j < n; ++j) {
            float sum = 0;
            for (size_t h = 0; h < 4; ++h) {
                sum += fmaxf(heads[h * KEYS + j], 0.0f);
            }
            job->out[(row + i) * p->groups + col + j] = sum;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_index_scores(void *const *outputs, const void *const *inputs,
        void *scratch, const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    const Layout *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->rows || !p->groups) {
        return REDWOOD_OK;
    }
    Job job = {p, inputs[0], inputs[1], outputs[0], context};
    size_t count = ((p->rows + ROWS - 1) / ROWS) * ((p->groups + KEYS - 1) / KEYS);
    return redwood_run_blas(context, count, score, &job);
}

REDWOOD_KERNEL const char *redwood_neon_index_scores_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, bank: Tensor) -> tuple[Tensor, ...]:\n"
           "    rows, groups = Dim(x, 0), Dim(bank, 0)\n"
           "    logits = Linear(Reshape(x, (-1, 128)), bank)\n"
           "    scores = Reshape(Maximum(logits, 0.0), (rows, 4, groups))\n"
           "    heads = [Reshape(Slice(scores, axis=1, start=i, stop=i+1, rank=3), (rows, groups)) for i in range(4)]\n"
           "    return (Add(Add(Add(heads[0], heads[1]), heads[2]), heads[3]),)\n"
           "\n"
           "def bind(ctx):\n"
           "    for name, width in ((\"x\", 512), (\"bank\", 128)):\n"
           "        tensor = ctx.inputs[name]\n"
           "        if tensor.dtype != \"fp32\" or len(tensor.shape) != 2 or tensor.shape[1].value != width:\n"
           "            raise ValueError(\"expected four 128-wide query heads and 128-wide keys\")\n"
           "        if tensor.strides and tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError(\"expected contiguous index inputs\")\n"
           "    return dict(groups=ctx.inputs[\"bank\"].shape[0], rows=ctx.inputs[\"x\"].shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_index_scores_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"groups", "size_t", offsetof(Layout, groups), NULL},
        {"rows", "size_t", offsetof(Layout, rows), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Layout), REDWOOD_ALIGNOF(Layout), 2, fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_index_scores_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_PLATFORM_BLAS | REDWOOD_CAP_LIBM
    };
    return &capabilities;
}
