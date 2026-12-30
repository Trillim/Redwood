#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t count, affine;
} Parameters;

typedef struct {
    const float *x;
    float *y;
    const Parameters *p;
    const RedwoodKernelContext *context;
    float multiplier, offset;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->count > SIZE_MAX / sizeof(float) || p->affine > 1) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->count * sizeof(float);
    inputs[1] = inputs[2] = p->affine ? sizeof(float) : inputs[0];
    *scratch = 0;
    return REDWOOD_OK;
}

enum { TILE = 8192 };

__attribute__((target("avx2"))) static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
    size_t i = tile * TILE;
    size_t end = i + TILE < t->p->count ? i + TILE : t->p->count;
    __m256 zero = _mm256_setzero_ps(), three = _mm256_set1_ps(3), six = _mm256_set1_ps(6);
    for (; i + 8 <= end; i += 8) {
        __m256 x = _mm256_loadu_ps(t->x + i);
        __m256 inner = _mm256_max_ps(_mm256_sub_ps(three, x), zero);
        __m256 outer = _mm256_max_ps(_mm256_sub_ps(six, inner), zero);
        __m256 y = _mm256_mul_ps(x, _mm256_mul_ps(outer, _mm256_set1_ps(1.0f / 6)));
        if (t->p->affine) {
            y = _mm256_sub_ps(_mm256_mul_ps(y, _mm256_set1_ps(t->multiplier)), _mm256_set1_ps(t->offset));
        }
        _mm256_storeu_ps(t->y + i, y);
    }
    for (; i < end; ++i) {
        float x = t->x[i], inner = 3 - x;
        float outer = 6 - (inner > 0 ? inner : 0);
        float y = x * ((outer > 0 ? outer : 0) * (1.0f / 6));
        t->y[i] = t->p->affine ? y * t->multiplier - t->offset : y;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_hard_swish_avx2(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    Task task = {inputs[0], outputs[0], p, context, 1, 0};
    if (p->affine) {
        task.multiplier = *(const float *)inputs[1];
        task.offset = *(const float *)inputs[2];
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, (p->count + TILE - 1) / TILE, compute, &task);
}

REDWOOD_KERNEL const char *redwood_x86_hard_swish_avx2_rdl(void) {
    return "from redwood.rdl import Constant, Mul, Relu, Sub, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def hard_swish(x):\n"
           "    gate = Relu(Sub(Constant(6.0), Relu(Sub(Constant(3.0), x))))\n"
           "    return Mul(x, Mul(gate, 1.0 / 6))\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (hard_swish(x),)\n"
           "def affine(x: Tensor, scale: Tensor, offset: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Sub(Mul(hard_swish(x), scale), offset),)\n"
           "physical_inputs = ('x', 'x', 'x')\n"
           "pattern_variants = {affine: ('x', 'scale', 'offset')}\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    if c.outputs[0].shape != x.shape:\n"
           "        raise ValueError('expected matching activation and output shapes')\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32')\n"
           "    if any(d.value != 1 for k, t in c.inputs.items() if k != 'x' for d in t.shape):\n"
           "        raise ValueError('expected one multiplier and one offset')\n"
           "    return dict(count=_product(x.shape), affine=int('scale' in c.inputs))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_hard_swish_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"affine", "size_t", offsetof(Parameters, affine), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_hard_swish_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &caps;
}
