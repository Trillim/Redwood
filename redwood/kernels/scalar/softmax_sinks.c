#include "common.h"
#include <math.h>

typedef struct {
    size_t rows, width, rank;
    const size_t *shape, *sink_strides;
    uint32_t dtype, sink_dtype, output_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input, *sinks;
    float *scratch;
    const Parameters *p;
    const RedwoodKernelContext *context;
    size_t rows_per_task;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    size_t span;
    if (!redwood_float(p->dtype) || !redwood_float(p->sink_dtype) ||
        !redwood_float(p->output_dtype) || !p->width ||
        p->rows > SIZE_MAX / sizeof(float) / p->width ||
        !redwood_span(p->rank, p->shape, p->sink_strides, &span) ||
        span > SIZE_MAX / redwood_itemsize(p->sink_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t rows = 1;
    for (size_t axis = 0; axis < p->rank; ++axis) {
        if (p->shape[axis] && rows > SIZE_MAX / p->shape[axis]) {
            return REDWOOD_ERROR;
        }
        rows *= p->shape[axis];
    }
    if (rows != p->rows) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * redwood_itemsize(p->dtype);
    inputs[1] = span * redwood_itemsize(p->sink_dtype);
    outputs[0] = p->rows * p->width * redwood_itemsize(p->output_dtype);
    *scratch = p->rows * p->width * sizeof(float);
    return REDWOOD_OK;
}

static float round_dtype(float value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    return value;
}

static RedwoodStatus softmax(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t start = row * p->width;
    float maximum = -INFINITY;
    for (size_t column = 0; column < p->width; ++column) {
        if ((column & 1023) == 0 &&
            task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float value = redwood_load(task->input, start + column, p->dtype).f;
        maximum = maximum >= value ? maximum : value;
    }
    float sink = redwood_load(task->sinks,
                              redwood_offset(row, p->rank, p->shape, p->sink_strides),
                              p->sink_dtype).f;
    maximum = maximum >= sink ? maximum : sink;
    if (maximum == -INFINITY) {
        maximum = 0.0f;
    }
    float sum = 0.0f;
    for (size_t column = 0; column < p->width; ++column) {
        if ((column & 1023) == 0 &&
            task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float difference = round_dtype(redwood_load(task->input, start + column, p->dtype).f - maximum, p->output_dtype);
        float numerator = round_dtype(expf(difference), p->output_dtype);
        task->scratch[start + column] = numerator;
        sum += numerator;
    }
    sum = round_dtype(sum, p->output_dtype);
    float sink_difference = round_dtype(sink - maximum, p->output_dtype);
    float sink_numerator = round_dtype(expf(sink_difference), p->output_dtype);
    sum = round_dtype(sum + sink_numerator, p->output_dtype);
    float denominator = sum > 0.0f ? sum : 1.0f;
    for (size_t column = 0; column < p->width; ++column) {
        if ((column & 1023) == 0 &&
            task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        RedwoodValue value = {.f = task->scratch[start + column] / denominator};
        redwood_store(task->output, start + column, p->output_dtype, value);
    }
    return REDWOOD_OK;
}

static RedwoodStatus softmax_tile(void *opaque, size_t tile, size_t worker) {
    Task *task = opaque;
    size_t first = tile * task->rows_per_task;
    size_t count = task->p->rows - first;
    if (count > task->rows_per_task) count = task->rows_per_task;
    for (size_t row = first; row < first + count; ++row) {
        RedwoodStatus status = softmax(task,row,worker);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_softmax_sinks(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs[0], inputs[0], inputs[1], scratch, p, context, 1};
    if (p->rows == 1) {
        return softmax(&task, 0, 0);
    }
    if (!p->rows || !p->width) return REDWOOD_OK;
    size_t batch = p->width <= 1024 ? 1024 / p->width : 1;
    size_t workers = context->thread_pool->worker_count;
    size_t per_worker = workers ? p->rows / workers : 0;
    if (per_worker && batch > per_worker) batch = per_worker;
    task.rows_per_task = batch;
    return context->thread_pool->run(context->thread_pool->context,
        p->rows / batch + (p->rows % batch != 0), softmax_tile, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_softmax_sinks_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype, _product\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "\n"
           "def bind(context):\n"
           "    x, sinks, output = context.inputs['x'], context.inputs['sinks'], context.outputs[0]\n"
           "    axis = context.attrs.get('axis', -1)\n"
           "    if not x.shape or not isinstance(axis, int) or axis % len(x.shape) != len(x.shape) - 1:\n"
           "        raise ValueError('Softmax requires the final axis')\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or sinks.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype not in {'fp16', 'bf16', 'fp32'} or output.shape != x.shape:\n"
           "        raise ValueError('Softmax requires floating tensors')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('Softmax requires contiguous input')\n"
           "    shape = x.shape[:-1] + (_constant_expression(1),)\n"
           "    strides = _broadcast_strides(sinks.shape, shape, sinks.strides)\n"
           "    return {'rows': _product(x.shape[:-1]), 'width': x.shape[-1], 'rank': len(shape) - 1, 'shape': shape[:-1], 'sink_strides': strides[:-1], 'dtype': _native_dtype(x.dtype), 'sink_dtype': _native_dtype(sinks.dtype), 'output_dtype': _native_dtype(output.dtype)}\n"
           "\n"
           "def pattern(x: Tensor, sinks: Tensor, *, axis: int = -1) -> tuple[Tensor, ...]:\n"
           "    return (Softmax(x, axis=axis, sinks=sinks),)\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_softmax_sinks_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"shape", "size_t", offsetof(Parameters, shape), "rank"},
        {"sink_strides", "size_t", offsetof(Parameters, sink_strides), "rank"},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"sink_dtype", "uint32_t", offsetof(Parameters, sink_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 8, fields, 2, 1,
        requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_softmax_sinks_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM
    };
    return &capabilities;
}
