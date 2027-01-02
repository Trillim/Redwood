#include "common.h"

typedef struct {
    unsigned int queries;
    unsigned int heads;
    unsigned int width;
    unsigned int count;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || p->heads % 8 || !p->width || p->width > 1024 || p->width % 8 || p->count > UINT32_MAX / p->width ||
        p->queries > UINT32_MAX / p->width / p->heads || (p->count && p->queries > UINT32_MAX / p->count))
        return REDWOOD_ERROR;
    inputs[0] = p->queries * p->heads * p->width * sizeof(float);
    inputs[1] = p->count * p->width * sizeof(float);
    inputs[2] = p->queries * p->heads * sizeof(float);
    outputs[0] = p->queries * p->count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *queries, *keys, *factors;
    float *output;
} Task;

// Reduce each tile over heads before committing it to the score matrix.
static RedwoodStatus score(void *opaque, size_t job, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    const RedwoodBlas *blas = redwood_blas(context);
    size_t tiles = (p->count + 127) / 128;
    size_t row = job / tiles;
    size_t first = job % tiles * 128;
    size_t count = p->count - first < 128 ? p->count - first : 128;
    const float *q = task->queries + row * p->heads * p->width;
    const float *keys = task->keys + first * p->width;
    float *out = task->output + row * p->count + first;
    float tile[32 * 128];
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    memset(out, 0, count * sizeof(float));
    for (size_t h = 0; h < p->heads; h += 32) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t heads = p->heads - h < 32 ? p->heads - h : 32;
        blas->sgemm(101, 111, 112, (int)heads, (int)count, (int)p->width, 1,
                    q + h * p->width, (int)p->width, keys, (int)p->width, 0, tile, 128);
        for (size_t i = 0; i < heads; ++i) {
            float factor = task->factors[row * p->heads + h + i];
            for (size_t j = 0; j < count; ++j) {
                float value = tile[i * 128 + j];
                out[j] += factor * (value < 0 ? 0 : value);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_index_scores_blas(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[3], result, temporary;
    RedwoodStatus status = requirements(p, sizes, &result, &temporary);
    if (status != REDWOOD_OK || !result) return status;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], outputs[0]};
    return redwood_run_blas(context, (size_t)p->queries * ((p->count + 127) / 128), score, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_index_scores_blas_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def IndexScores(q: Tensor, keys: Tensor, factors: Tensor):\n"
           "    rows, heads, depth = Dim(q, 0), Dim(q, 1), Dim(q, 2)\n"
           "    products = Matmul(Reshape(q, (-1, depth)), Permute(keys, (1, 0)))\n"
           "    scores = Reshape(Relu(products), (rows, heads, Dim(keys, 0)))\n"
           "    return Sum(Mul(scores, Reshape(factors, (rows, heads, 1))), axes=(1,))\n"
           "\n"
           "def pattern(q: Tensor, keys: Tensor, factors: Tensor):\n"
           "    return (IndexScores(q, keys, factors),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    q, keys, factors = (c.inputs[n] for n in ('q', 'keys', 'factors'))\n"
           "    rows, heads, width = q.shape\n"
           "    if (not heads.value or heads.value % 8 or not width.value or width.value > 1024 or width.value % 8 or\n"
           "        keys.shape[1:] != (width,) or factors.shape != (rows, heads) or c.outputs[0].shape != (rows, keys.shape[0])):\n"
           "        raise ValueError('expected matching rows and multiples of eight heads and channels')\n"
           "    return dict(queries=rows, heads=heads, width=width, count=keys.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_index_scores_blas_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"queries", "uint32_t", offsetof(Parameters, queries), NULL},
        {"heads", "uint32_t", offsetof(Parameters, heads), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"count", "uint32_t", offsetof(Parameters, count), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_index_scores_blas_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
