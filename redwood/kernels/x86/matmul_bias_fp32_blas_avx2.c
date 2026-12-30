#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t rows, width, channels, bias_stride;
} Parameters;
typedef struct {
    float *output;
    const float *input, *weight, *bias;
    Parameters p;
    size_t panel;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->rows || p->rows > 8192 || p->width > 4096 || !p->width || !p->channels || p->channels > 4096 ||
        p->channels % 8 || (p->bias_stride && p->bias_stride != p->channels)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->channels * p->width * sizeof(float);
    inputs[2] = ((p->rows - 1) * p->bias_stride + p->channels) * sizeof(float);
    outputs[0] = p->rows * p->channels * sizeof(float);
    return REDWOOD_OK;
}

__attribute__((target("avx2"))) static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodBlas *blas = redwood_blas(t->ctx);
    size_t n = t->p.channels, k = t->p.width;
    size_t cols = (n + t->panel - 1) / t->panel;
    size_t row = tile / cols * 192, col = tile % cols * t->panel;
    size_t m = t->p.rows - row < 192 ? t->p.rows - row : 192;
    size_t c = n - col < t->panel ? n - col : t->panel;
    float *out = t->output + row * n + col;
    for (size_t start = 0; start < k; start += 768) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t depth = k - start < 768 ? k - start : 768;
        blas->sgemm(101, 111, 112, (int)m, (int)c, (int)depth, 1, t->input + row * k + start, (int)k,
                    t->weight + col * k + start, (int)k, start ? 1 : 0, out, (int)n);
    }
    for (size_t i = 0; i < m; ++i) {
        const float *bias = t->bias + (row + i) * t->p.bias_stride + col;
        for (size_t j = 0; j < c; j += 8) {
            __m256 v = _mm256_loadu_ps(out + i * n + j);
            _mm256_storeu_ps(out + i * n + j, _mm256_add_ps(v, _mm256_loadu_ps(bias + j)));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_matmul_bias_fp32_blas_avx2(void *const *outputs,
                                                                    const void *const *inputs, void *scratch,
                                                                    const void *parameters,
                                                                    const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t panel = 384;
    size_t workers = context->thread_pool->worker_count;
    if (p->rows >= 16 && p->rows <= 192 && p->channels / panel < workers) {
        size_t width = 1 + (p->channels - 1) / workers;
        panel = (width + 15) / 16 * 16;
    }
    Task t = {outputs[0], inputs[0], inputs[1], inputs[2], *p, panel, context};
    return redwood_run_blas(context, ((p->rows + 191) / 192) * ((p->channels + panel - 1) / panel), project, &t);
}

REDWOOD_KERNEL const char *redwood_x86_matmul_bias_fp32_blas_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(bias, Matmul(x, Permute(weight, (1, 0)))),)\n"
           "\n"
           "\n"
           "def residual(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(bias, Linear(x, weight)),)\n"
           "pattern_variants = {residual: ('x', 'weight', 'bias')}\n"
           "def bind(c):\n"
           "    x, w, b = (c.inputs[k] for k in ('x', 'weight', 'bias'))\n"
           "    for t in (x, w, b, c.outputs[0]):\n"
           "        if (\n"
           "            t.dtype != 'fp32'\n"
           "            or (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape)\n"
           "            or any(v.op != 'const' for v in t.shape)\n"
           "        ):\n"
           "            raise ValueError('requires static contiguous FP32')\n"
           "    if (\n"
           "        len(x.shape) != 2\n"
           "        or len(w.shape) != 2\n"
           "        or c.outputs[0].shape != (x.shape[0], w.shape[0])\n"
           "        or x.shape[1] != w.shape[1]\n"
           "        or b.shape not in ((w.shape[0],), (x.shape[0], w.shape[0]))\n"
           "        or w.shape[0].value % 8\n"
           "        or not 1 <= w.shape[0].value <= 4096\n"
           "        or not 1 <= x.shape[1].value <= 4096\n"
           "        or not 1 <= x.shape[0].value <= 8192 or (len(b.shape) == 2 and x.shape[0].value < 16)\n"
           "    ):\n"
           "        raise ValueError('unsupported projection shape')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], channels=w.shape[0], bias_stride=w.shape[0] if len(b.shape) == 2 else 0)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_matmul_bias_fp32_blas_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {{"rows", "size_t", offsetof(Parameters, rows), NULL},
                                              {"width", "size_t", offsetof(Parameters, width), NULL},
                                              {"channels", "size_t", offsetof(Parameters, channels), NULL},
                                              {"bias_stride", "size_t", offsetof(Parameters, bias_stride), NULL}};
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_matmul_bias_fp32_blas_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
