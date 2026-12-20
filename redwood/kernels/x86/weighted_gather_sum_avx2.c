#include "common.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    size_t rows, queries, width, k;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->rows > 65536 || !p->width || p->width % 4 || p->width > 16384 ||
        p->queries > 65536 || p->k > 256) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->queries * p->k * sizeof(int64_t);
    inputs[2] = p->queries * p->k * sizeof(float);
    outputs[0] = p->queries * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma"))) static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    float *out = (float *)t->out[0] + row * t->p->width;
    if (!t->p->k) {
        memset(out, 0, t->p->width * sizeof(float));
        return REDWOOD_OK;
    }
    const float *bank = t->in[0], *w = (const float *)t->in[2] + row * t->p->k;
    const int64_t *ix = (const int64_t *)t->in[1] + row * t->p->k;
    const float *source[256];
    for (size_t j = 0; j < t->p->k; ++j) {
        if ((uint64_t)ix[j] >= t->p->rows) {
            return REDWOOD_ERROR;
        }
        source[j] = bank + ix[j] * t->p->width;
    }
    for (size_t c = 0; c < t->p->width; c += 64) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t n = t->p->width - c < 64 ? t->p->width - c : 64;
        __m256 sum[8] = {0};
        __m128 tail = _mm_setzero_ps();
        for (size_t j = 0; j < t->p->k; ++j) {
            __m256 weight = _mm256_set1_ps(w[j]);
            for (size_t i = 0; i < n / 8; ++i) {
                sum[i] = _mm256_fmadd_ps(weight, _mm256_loadu_ps(source[j] + c + i * 8), sum[i]);
            }
            if (n % 8) {
                tail = _mm_fmadd_ps(_mm256_castps256_ps128(weight), _mm_loadu_ps(source[j] + c + n - 4), tail);
            }
        }
        for (size_t i = 0; i < n / 8; ++i) {
            _mm256_storeu_ps(out + c + i * 8, sum[i]);
        }
        if (n % 8) {
            _mm_storeu_ps(out + c + n - 4, tail);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_weighted_gather_sum_avx2(void *const *outputs, const void *const *inputs,
                                                                  void *scratch, const void *parameters,
                                                                  const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs, inputs, parameters, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, task.p->queries, compute, &task);
}

REDWOOD_KERNEL const char *redwood_x86_weighted_gather_sum_avx2_rdl(void) {
    return "from redwood.rdl import Tensor, Sum, Mul, Gather\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(bank: Tensor, idx: Tensor, w: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Sum(Mul(Gather(bank, indices=idx), w), axes=(1,)),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    bank, idx, w = (ctx.inputs[n] for n in ('bank', 'idx', 'w'))\n"
           "    for x, dt in zip((bank, idx, w), ('fp32', 'int64', 'fp32')):\n"
           "        if x.dtype != dt or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32 values and int64 indices')\n"
           "    if len(bank.shape) != 2 or bank.maximum_shape[0] > 65536:\n"
           "        raise ValueError('expected a bounded matrix')\n"
           "    if len(idx.shape) != 3 or idx.shape[-1].value != 1 or idx.shape != w.shape:\n"
           "        raise ValueError('expected [queries, k, 1] indices and weights')\n"
           "    width = bank.shape[1].value\n"
           "    if (\n"
           "        not width\n"
           "        or width % 4\n"
           "        or width > 16384\n"
           "        or idx.maximum_shape[0] > 65536\n"
           "        or idx.maximum_shape[1] > 256\n"
           "    ):\n"
           "        raise ValueError('unsupported row size or number of matches')\n"
           "    return dict(rows=bank.shape[0], queries=idx.shape[0], width=bank.shape[1], k=idx.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_weighted_gather_sum_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"queries", "size_t", offsetof(Parameters, queries), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
    };
    static const size_t inputs[] = {4, 8, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_weighted_gather_sum_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
