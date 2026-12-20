#include "common.h"

enum { SELECT_TILE = 1024, SELECT_DENSE_TILE = 8192 };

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
    const size_t *condition_strides;
} RedwoodSelectParameters;

typedef struct {
    void *output;
    const void *const *inputs;
    const void *parameters;
    const RedwoodKernelContext *context;
    size_t condition_period;
    size_t dense_arm;
} RedwoodSelectionTask;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodSelectParameters *p = (const RedwoodSelectParameters *)parameters;
    RedwoodBinaryParameters binary = {p->count, p->rank, p->shape, p->a_strides, p->b_strides, p->dtype};
    RedwoodStatus status = redwood_binary_requirements(&binary, inputs + 1, outputs, scratch);
    size_t condition_span;
    if (!redwood_span(p->rank, p->shape, p->condition_strides, &condition_span)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count == 0 ? 0 : condition_span;
    return status;
}

static RedwoodStatus select_task(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodSelectionTask *task = (const RedwoodSelectionTask *)opaque;
    const RedwoodSelectParameters *p = (const RedwoodSelectParameters *)task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * SELECT_TILE;
    size_t end = p->count - begin < SELECT_TILE ? p->count : begin + SELECT_TILE;
    for (size_t i = begin; i < end; ++i) {
        size_t index = redwood_offset(i, p->rank, p->shape, p->condition_strides);
        bool condition = ((const uint8_t *)task->inputs[0])[index] != 0;
        size_t source = condition ? 1 : 2;
        const size_t *strides = condition ? p->a_strides : p->b_strides;
        RedwoodValue value = redwood_load(task->inputs[source], redwood_offset(i, p->rank, p->shape, strides), p->dtype);
        redwood_store(task->output, i, p->dtype, value);
    }
    return REDWOOD_OK;
}

static size_t repeat_period(const RedwoodSelectParameters *p, const size_t *strides) {
    size_t period = 1;
    bool repeating = false;
    for (size_t axis = p->rank; axis-- > 0;) {
        if (p->shape[axis] <= 1) {
            continue;
        }
        if (strides[axis] == 0) {
            repeating = true;
        } else if (repeating || strides[axis] != period) {
            return 0;
        } else {
            period *= p->shape[axis];
        }
    }
    return period;
}

static RedwoodStatus select_dense(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodSelectionTask *task = opaque;
    const RedwoodSelectParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * SELECT_DENSE_TILE;
    size_t end = p->count - begin < SELECT_DENSE_TILE ? p->count : begin + SELECT_DENSE_TILE;
    bool when_true = task->dense_arm == 1;
    const uint8_t *dense = task->inputs[task->dense_arm];
    const uint8_t *constant = task->inputs[3 - task->dense_arm];
    uint8_t *restrict output = task->output;
    while (begin < end) {
        size_t offset = begin % task->condition_period;
        size_t count = task->condition_period - offset;
        if (count > end - begin) {
            count = end - begin;
        }
        const uint8_t *condition = (const uint8_t *)task->inputs[0] + offset;
        if (p->dtype == REDWOOD_BOOL) {
            bool fallback = *constant != 0;
            for (size_t i = 0; i < count; ++i) {
                bool value = dense[begin + i] != 0;
                output[begin + i] = ((condition[i] != 0) == when_true) ? value : fallback;
            }
        } else {
            /* Select FP32 bit patterns directly, including signed zero and NaNs. */
            uint32_t fallback;
            memcpy(&fallback, constant, sizeof(fallback));
            for (size_t i = 0; i < count; ++i) {
                size_t index = (begin + i) * sizeof(uint32_t);
                uint32_t value;
                memcpy(&value, dense + index, sizeof(value));
                uint32_t chosen = ((condition[i] != 0) == when_true) ? value : fallback;
                memcpy(output + index, &chosen, sizeof(chosen));
            }
        }
        begin += count;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_select(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    (void)scratch;
    const RedwoodSelectParameters *p = (const RedwoodSelectParameters *)parameters;
    RedwoodSelectionTask task = {outputs[0], inputs, p, context, 0, 0};
    if (p->count > 1 && (p->dtype == REDWOOD_FP32 || p->dtype == REDWOOD_BOOL)) {
        size_t a_period = repeat_period(p, p->a_strides);
        size_t b_period = repeat_period(p, p->b_strides);
        if ((a_period == p->count && b_period == 1) ||
            (a_period == 1 && b_period == p->count)) {
            task.condition_period = repeat_period(p, p->condition_strides);
            if (task.condition_period > 1) {
                task.dense_arm = a_period == p->count ? 1 : 2;
                return context->thread_pool->run(context->thread_pool->context,
                    p->count / SELECT_DENSE_TILE + (p->count % SELECT_DENSE_TILE != 0),
                    select_dense, &task);
            }
        }
    }
    return context->thread_pool->run(context->thread_pool->context,
        p->count / SELECT_TILE + (p->count % SELECT_TILE != 0), select_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_select_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _select as bind\n"
           "physical_inputs = ('condition', 'when_true', 'when_false')\n"
           "def pattern(condition: Tensor, when_true: Tensor, when_false: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Select(condition, when_true, when_false),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_select_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodSelectParameters, count), NULL},
        {"rank", "size_t", offsetof(RedwoodSelectParameters, rank), NULL},
        {"shape", "size_t", offsetof(RedwoodSelectParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(RedwoodSelectParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(RedwoodSelectParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(RedwoodSelectParameters, dtype), NULL},
        {"condition_strides", "size_t", offsetof(RedwoodSelectParameters, condition_strides), "rank"}
    };
    static const size_t inputs[] = {1, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodSelectParameters), REDWOOD_ALIGNOF(RedwoodSelectParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_select_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
