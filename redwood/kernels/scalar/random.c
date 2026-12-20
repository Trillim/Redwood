#include "common.h"
#include <math.h>

typedef struct {
    size_t count;
    uint64_t seed;
    uint64_t offset;
    uint32_t distribution;
    uint32_t dtype;
} RedwoodRandomParameters;

typedef struct {
    void *output;
    const void *parameters;
    const RedwoodKernelContext *context;
} RedwoodGenerationTask;

static inline uint64_t redwood_random_hash(uint64_t value) {
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    (void)inputs;
    const RedwoodRandomParameters *p = (const RedwoodRandomParameters *)parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    outputs[0] = 0;
    *scratch = 0;
    if (!redwood_float(p->dtype) || p->distribution > 1 || p->count > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->count * bytes;
    return REDWOOD_OK;
}

static RedwoodStatus generate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodGenerationTask *task = (const RedwoodGenerationTask *)opaque;
    const RedwoodRandomParameters *p = (const RedwoodRandomParameters *)task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    for (size_t i = begin; i < end; ++i) {
        uint64_t counter = p->offset + (uint64_t)i;
        uint64_t first = redwood_random_hash(p->seed ^ (counter * 2));
        RedwoodValue value;
        if (p->distribution == 0) {
            value.f = (float)(first >> 40) * 0x1p-24f;
            float maximum = p->dtype == REDWOOD_FP16 ? 0x1.ffcp-1f :
                (p->dtype == REDWOOD_BF16 ? 0x1.fep-1f : 0x1.fffffep-1f);
            value.f = fminf(value.f, maximum);
        } else {
            uint64_t second = redwood_random_hash(p->seed ^ (counter * 2 + 1));
            double u = ((double)(first >> 11) + 0.5) * 0x1p-53;
            double v = ((double)(second >> 11) + 0.5) * 0x1p-53;
            value.f = (float)(sqrt(-2.0 * log(u)) * cos(6.2831853071795864769 * v));
        }
        redwood_store(task->output, i, p->dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_random(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    (void)inputs;
    (void)scratch;
    const RedwoodRandomParameters *p = (const RedwoodRandomParameters *)parameters;
    RedwoodGenerationTask task = {outputs[0], p, context};
    return context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), generate, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_random_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _random as bind\n"
           "physical_inputs = ()\n"
           "def pattern(*, shape, seed, offset = 0, distribution = \"uniform\", dtype = \"fp32\") -> tuple[Tensor, ...]:\n"
           "    return (Random(shape, seed=seed, offset=offset, distribution=distribution, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_random_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodRandomParameters, count), NULL},
        {"seed", "uint64_t", offsetof(RedwoodRandomParameters, seed), NULL},
        {"offset", "uint64_t", offsetof(RedwoodRandomParameters, offset), NULL},
        {"distribution", "uint32_t", offsetof(RedwoodRandomParameters, distribution), NULL},
        {"dtype", "uint32_t", offsetof(RedwoodRandomParameters, dtype), NULL},
    };
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodRandomParameters), REDWOOD_ALIGNOF(RedwoodRandomParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 0, 1, requirements, NULL, NULL, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_random_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
