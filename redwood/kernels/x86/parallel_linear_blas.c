#include "common.h"
#include <limits.h>
#include <immintrin.h>

typedef struct {
    size_t rows, width, a, b, c, biases;
} Projections;

typedef struct {
    const Projections *p;
    const RedwoodKernelContext *context;
    void *const *out;
    const void *const *in;
    size_t columns[3], panel, panels;
} Task;

enum { ROWS = 192, DEPTH = 768 };

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Projections *p = parameters;
    const size_t columns[] = {p->a, p->b, p->c};
    if (p->biases > 3 || !p->width || p->width > INT_MAX || p->rows > SIZE_MAX / sizeof(float) / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    for (size_t i = 0; i < 3; ++i) {
        size_t n = columns[i];
        if (!n || n % 8 || n > INT_MAX || p->rows > SIZE_MAX / sizeof(float) / n ||
            p->width > SIZE_MAX / sizeof(float) / n) {
            return REDWOOD_ERROR;
        }
        inputs[i + 1] = n * p->width * sizeof(float);
        inputs[i + 4] = i < p->biases ? n * sizeof(float) : inputs[0];
        outputs[i] = n * p->rows * sizeof(float);
    }
    *scratch = 0;
    return REDWOOD_OK;
}

__attribute__((target("avx2"))) static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Projections *p = task->p;
    const RedwoodKernelContext *ctx = task->context;
    const RedwoodBlas *blas = redwood_blas(ctx);
    const float *x = task->in[0];
    // All three projections participate in one pool submission with independent widths.
    size_t row = tile / task->panels * ROWS;
    size_t column = tile % task->panels * task->panel;
    size_t index = 0;
    while (column >= task->columns[index]) {
        column -= ((task->columns[index] + task->panel - 1) / task->panel) * task->panel;
        ++index;
    }
    size_t n = task->columns[index];
    size_t m = p->rows - row < ROWS ? p->rows - row : ROWS;
    size_t width = n - column < task->panel ? n - column : task->panel;
    const float *w = task->in[1 + index];
    float *out = (float *)task->out[index] + row * n + column;
    for (size_t offset = 0; offset < p->width; offset += DEPTH) {
        if (ctx->is_cancelled(ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t k = p->width - offset < DEPTH ? p->width - offset : DEPTH;
        blas->sgemm(101, 111, 112, (int)m, (int)width, (int)k, 1.0f,
                    x + row * p->width + offset, (int)p->width, w + column * p->width + offset,
                    (int)p->width, offset ? 1.0f : 0.0f, out, (int)n);
    }
    if (index < p->biases) {
        const float *bias = (const float *)task->in[index + 4] + column;
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < width; j += 8) {
                float *y = out + i * n + j;
                _mm256_storeu_ps(y, _mm256_add_ps(_mm256_loadu_ps(y), _mm256_loadu_ps(bias + j)));
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_parallel_linear_blas(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Projections *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    size_t panel = p->rows < 32 ? 32 : 192;
    size_t total = p->a + p->b + p->c;
    size_t workers = context->thread_pool->worker_count;
    if (p->rows <= ROWS && total / (2 * panel) < workers) {
        size_t width = 1 + (total - 1) / workers;
        panel = width <= 32 ? 32 : width <= 64 ? 64 : 128;
    }
    size_t groups = (p->rows + ROWS - 1) / ROWS;
    if (groups > 2 && groups * ((p->a + p->b + p->c) / 384) >= 2 * context->thread_pool->worker_count) {
        panel = 384;
    }
    Task task = {p, context, outputs, inputs, {p->a, p->b, p->c}, panel, 0};
    for (size_t i = 0; i < 3; ++i) {
        task.panels += (task.columns[i] + panel - 1) / panel;
    }
    return redwood_run_blas(context, task.panels * groups, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_parallel_linear_blas_rdl(void) {
    return "from redwood.rdl import Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor, a: Tensor, b: Tensor, c: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a), Linear(x, b), Linear(x, c)\n"
           "def one_bias(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b), Linear(x, c)\n"
           "def two_biases(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b, bias=bb), Linear(x, c)\n"
           "def biased(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor, bc: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b, bias=bb), Linear(x, c, bias=bc)\n"
           "operands = ('x', 'a', 'b', 'c')\n"
           "physical_inputs = (*operands, 'x', 'x', 'x')\n"
           "# The matcher permutes sibling projections, so biased outputs can come first.\n"
           "pattern_variants = {one_bias: (*operands, 'ba', 'x', 'x'),\n"
           "                    two_biases: (*operands, 'ba', 'bb', 'x'),\n"
           "                    biased: (*operands, 'ba', 'bb', 'bc')}\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if not x.shape or not x.shape[-1].value or x.shape[-1].value % 16:\n"
           "        raise ValueError('requires aligned input depth')\n"
           "    for v in (*ctx.inputs.values(), *ctx.outputs):\n"
           "        if v.dtype != 'fp32' or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('requires contiguous FP32 operands')\n"
           "    params = dict(rows=_product(x.shape[:-1]), width=x.shape[-1], biases=len(ctx.inputs) - 4)\n"
           "    for name, out in zip(('a', 'b', 'c'), ctx.outputs, strict=True):\n"
           "        w = ctx.inputs[name]\n"
           "        if len(w.shape) != 2 or w.shape[1] != x.shape[-1] or not w.shape[0].value or w.shape[0].value % 8:\n"
           "            raise ValueError('requires aligned weights')\n"
           "        if out.shape != x.shape[:-1] + w.shape[:1]:\n"
           "            raise ValueError('invalid projection output')\n"
           "        if 'b' + name in ctx.inputs and ctx.inputs['b' + name].shape != w.shape[:1]:\n"
           "            raise ValueError('requires a bias vector per projection')\n"
           "        params[name] = w.shape[0]\n"
           "    return params\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_parallel_linear_blas_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Projections, rows), NULL},
        {"width", "size_t", offsetof(Projections, width), NULL},
        {"a", "size_t", offsetof(Projections, a), NULL},
        {"b", "size_t", offsetof(Projections, b), NULL},
        {"c", "size_t", offsetof(Projections, c), NULL},
        {"biases", "size_t", offsetof(Projections, biases), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 4}, outputs[] = {4, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Projections), REDWOOD_ALIGNOF(Projections), sizeof(fields) / sizeof(fields[0]),
        fields, 7, 3, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_parallel_linear_blas_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_PLATFORM_BLAS | REDWOOD_CAP_X86_AVX2};
    return &caps;
}
