#include "common.h"

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
} RedwoodBinaryParameters;

typedef struct {
    void *output;
    const void *a;
    const void *b;
    const RedwoodBinaryParameters *p;
    const RedwoodKernelContext *context;
} RedwoodBinaryTask;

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

static inline RedwoodStatus redwood_binary_task(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodBinaryTask *task = (const RedwoodBinaryTask *)opaque;
    const RedwoodBinaryParameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    if (p->dtype == REDWOOD_FP32 && p->rank &&
        (((uintptr_t)task->a | (uintptr_t)task->b | (uintptr_t)task->output) & 3) == 0) {
        const float *a = task->a, *b = task->b;
        float *output = task->output;
        size_t last = p->rank - 1, width = p->shape[last];
        for (size_t index = begin; index < end;) {
            size_t remaining = width - index % width;
            size_t stop = end - index < remaining ? end : index + remaining;
            size_t left = redwood_offset(index, p->rank, p->shape, p->a_strides);
            size_t right = redwood_offset(index, p->rank, p->shape, p->b_strides);
            for (; index < stop; ++index) {
                output[index] = a[left] + b[right];
                left += p->a_strides[last];
                right += p->b_strides[last];
            }
        }
        return REDWOOD_OK;
    }
    for (size_t index = begin; index < end; ++index) {
        RedwoodValue a = redwood_load(task->a, redwood_offset(index, p->rank, p->shape, p->a_strides), p->dtype);
        RedwoodValue b = redwood_load(task->b, redwood_offset(index, p->rank, p->shape, p->b_strides), p->dtype);
        RedwoodValue result;
        if (redwood_float(p->dtype)) {
            result.f = a.f + b.f;
        } else {
            result.u = a.u + b.u;
        }
        redwood_store(task->output, index, p->dtype, result);
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (parameters == NULL) {
        return output == 0 && input < 2;
    }
    const RedwoodBinaryParameters *p = (const RedwoodBinaryParameters *)parameters;
    return output == 0 && input < 2 && redwood_contiguous(
        p->rank, p->shape, input == 0 ? p->a_strides : p->b_strides);
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_add(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodBinaryParameters *p = (const RedwoodBinaryParameters *)parameters;
    RedwoodBinaryTask task = {outputs[0], inputs[0], inputs[1], p, context};
    return context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), redwood_binary_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_add_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _binary as bind\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(a, b),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_add_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodBinaryParameters, count), NULL},
        {"rank", "size_t", offsetof(RedwoodBinaryParameters, rank), NULL},
        {"shape", "size_t", offsetof(RedwoodBinaryParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(RedwoodBinaryParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(RedwoodBinaryParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(RedwoodBinaryParameters, dtype), NULL}
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodBinaryParameters), REDWOOD_ALIGNOF(RedwoodBinaryParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1,
        redwood_binary_requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_add_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
