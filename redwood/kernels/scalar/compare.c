#include "common.h"

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
} RedwoodBinaryParameters;

static inline RedwoodStatus redwood_binary_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodBinaryParameters *p = (const RedwoodBinaryParameters *)parameters;
    size_t bytes = redwood_itemsize(p->dtype), a, b;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if (bytes == 0 || !redwood_span(p->rank, p->shape, p->a_strides, &a) || !redwood_span(p->rank, p->shape, p->b_strides, &b)) {
        return REDWOOD_ERROR;
    }
    size_t elements = 1;
    for (size_t i = 0;i<p->rank;++i) {
        if (p->shape[i] != 0 && elements>SIZE_MAX/p->shape[i]) {
            return REDWOOD_ERROR;
        }
        elements *= p->shape[i];
    }
    if (elements != p->count) {
        return REDWOOD_ERROR;
    }
    if (p->count == 0) {
        return REDWOOD_OK;
    }
    if (a > SIZE_MAX/bytes || b > SIZE_MAX/bytes || p->count > SIZE_MAX/bytes) {
        return REDWOOD_ERROR;
    }
    inputs[0] = a*bytes;
    inputs[1] = b*bytes;
    outputs[0] = p->count*bytes;
    return REDWOOD_OK;
}

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
    uint32_t predicate;
} RedwoodCompareParameters;

typedef struct {
    void *output;
    const void *const *inputs;
    const void *parameters;
    const RedwoodKernelContext *context;
} RedwoodSelectionTask;

static inline bool redwood_compare(RedwoodValue a, RedwoodValue b, uint32_t dtype, uint32_t predicate) {
    bool equal, less;
    if (redwood_float(dtype)) {
        equal = a.f == b.f;
        less = a.f < b.f;
        switch (predicate) {
        case 0: return equal;
        case 1: return !equal;
        case 2: return less;
        case 3: return a.f <= b.f;
        case 4: return a.f > b.f;
        default: return a.f >= b.f;
        }
    }
    equal = a.u == b.u;
    less = redwood_unsigned(dtype) ? a.u < b.u : a.i < b.i;
    switch (predicate) {
    case 0: return equal;
    case 1: return !equal;
    case 2: return less;
    case 3: return less || equal;
    case 4: return !less && !equal;
    default: return !less;
    }
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodCompareParameters *p = (const RedwoodCompareParameters *)parameters;
    RedwoodBinaryParameters binary = {p->count, p->rank, p->shape, p->a_strides, p->b_strides, p->dtype};
    RedwoodStatus status = redwood_binary_requirements(&binary, inputs, outputs, scratch);
    outputs[0] = p->count;
    return p->predicate < 6 ? status : REDWOOD_ERROR;
}

static RedwoodStatus compare_task(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodSelectionTask *task = (const RedwoodSelectionTask *)opaque;
    const RedwoodCompareParameters *p = (const RedwoodCompareParameters *)task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    for (size_t i = begin; i < end; ++i) {
        RedwoodValue a = redwood_load(task->inputs[0], redwood_offset(i, p->rank, p->shape, p->a_strides), p->dtype);
        RedwoodValue b = redwood_load(task->inputs[1], redwood_offset(i, p->rank, p->shape, p->b_strides), p->dtype);
        ((uint8_t *)task->output)[i] = redwood_compare(a, b, p->dtype, p->predicate);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_compare(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    (void)scratch;
    const RedwoodCompareParameters *p = (const RedwoodCompareParameters *)parameters;
    RedwoodSelectionTask task = {outputs[0], inputs, p, context};
    return context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), compare_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_compare_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _compare as bind\n"
           "def pattern(a: Tensor, b: Tensor, *, predicate: str) -> tuple[Tensor, ...]:\n"
           "    return (Compare(a, b, predicate=predicate),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_compare_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodCompareParameters, count), NULL},
        {"rank", "size_t", offsetof(RedwoodCompareParameters, rank), NULL},
        {"shape", "size_t", offsetof(RedwoodCompareParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(RedwoodCompareParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(RedwoodCompareParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(RedwoodCompareParameters, dtype), NULL},
        {"predicate", "uint32_t", offsetof(RedwoodCompareParameters, predicate), NULL}
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodCompareParameters), REDWOOD_ALIGNOF(RedwoodCompareParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_compare_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
