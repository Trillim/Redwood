#include "common.h"
#include <arm_neon.h>

typedef struct {
    size_t outputs;
    size_t output_rank;
    size_t reduce_rank;
    size_t reduce_count;
    const size_t *output_shape;
    const size_t *output_strides;
    const size_t *reduce_shape;
    const size_t *reduce_strides;
    size_t storage_rows;
    size_t storage_columns;
    uint32_t input_dtype;
    uint32_t output_dtype;
} RedwoodReductionParameters;


typedef struct {
    void *output;
    const void *input;
    const RedwoodReductionParameters *parameters;
    const RedwoodKernelContext *context;
    size_t tiles_per_task;
} RedwoodReductionTask;

static bool shape_product(size_t rank, const size_t *shape, size_t *product) {
    if (rank && !shape) {
        return false;
    }
    for (size_t axis = 0; axis < rank; ++axis) {
        if (!shape[axis]) {
            *product = 0;
            return true;
        }
    }
    size_t result = 1;
    for (size_t axis = 0; axis < rank; ++axis) {
        if (result > SIZE_MAX / shape[axis]) {
            return false;
        }
        result *= shape[axis];
    }
    *product = result;
    return true;
}

static inline RedwoodStatus redwood_reduction_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodReductionParameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    size_t bytes = redwood_itemsize(p->output_dtype);
    size_t output_count, reduce_count;
    if (!redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        (p->output_rank && !p->output_strides) || (p->reduce_rank && !p->reduce_strides) ||
        !shape_product(p->output_rank, p->output_shape, &output_count) ||
        !shape_product(p->reduce_rank, p->reduce_shape, &reduce_count) ||
        output_count != p->outputs || reduce_count != p->reduce_count ||
        p->outputs > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->outputs * bytes;
    if (p->outputs && p->reduce_count) {
        size_t outer_span, inner_span;
        if ((p->storage_columns && p->storage_rows > SIZE_MAX / p->storage_columns) ||
            !redwood_span(p->output_rank, p->output_shape, p->output_strides, &outer_span) ||
            !redwood_span(p->reduce_rank, p->reduce_shape, p->reduce_strides, &inner_span)) {
            return REDWOOD_ERROR;
        }
        size_t capacity = p->storage_rows * p->storage_columns;
        if (!outer_span || !inner_span || outer_span - 1 > SIZE_MAX - inner_span ||
            outer_span - 1 + inner_span > capacity ||
            outer_span - 1 + inner_span > SIZE_MAX / redwood_itemsize(p->input_dtype)) {
            return REDWOOD_ERROR;
        }
        inputs[0] = (outer_span - 1 + inner_span) * redwood_itemsize(p->input_dtype);
    }
    return REDWOOD_OK;
}

static float32x4_t load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static void store4(void *data, size_t index, uint32_t dtype, float32x4_t value) {
    if (dtype == REDWOOD_FP32) {
        vst1q_f32((float *)data + index, value);
    } else if (dtype == REDWOOD_FP16) {
        vst1_u16((uint16_t *)data + index,
                 vreinterpret_u16_f16(vcvt_f16_f32(value)));
    } else {
        uint32x4_t bits = vreinterpretq_u32_f32(value);
        uint32x4_t upper = vshrq_n_u32(bits, 16);
        uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff),
                                   vandq_u32(upper, vdupq_n_u32(1)));
        uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
        uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)),
                                  vdupq_n_u32(0x7f800000));
        rounded = vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded);
        vst1_u16((uint16_t *)data + index, vmovn_u32(rounded));
    }
}


static RedwoodStatus sum_float(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodReductionTask *task = opaque;
    const RedwoodReductionParameters *p = task->parameters;
    size_t base = redwood_offset(index, p->output_rank, p->output_shape, p->output_strides);
    float sum = 0.0f;
    size_t k = 0;
    if (p->reduce_rank == 1 && p->reduce_strides[0] == 1) {
        for (; p->reduce_count - k >= 4; k += 4) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t values = load4(task->input, base + k, p->input_dtype);
            sum += vgetq_lane_f32(values, 0);
            sum += vgetq_lane_f32(values, 1);
            sum += vgetq_lane_f32(values, 2);
            sum += vgetq_lane_f32(values, 3);
        }
    }
    for (; k < p->reduce_count; ++k) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t offset = p->reduce_rank == 1 ? k * p->reduce_strides[0] :
            redwood_offset(k, p->reduce_rank, p->reduce_shape, p->reduce_strides);
        sum += redwood_load(task->input, base + offset, p->input_dtype).f;
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    RedwoodValue value = {.f = sum};
    redwood_store(task->output, index, p->output_dtype, value);
    return REDWOOD_OK;
}

static RedwoodStatus sum_tile(const RedwoodReductionTask *task, size_t tile, size_t columns, size_t tiles) {
    const RedwoodReductionParameters *p = task->parameters;
    size_t first = tile % tiles * 64;
    size_t count = columns - first < 64 ? columns - first : 64;
    size_t output = tile / tiles * columns + first;
    size_t base = redwood_offset(output, p->output_rank, p->output_shape, p->output_strides);
    if (count == 64 && p->reduce_rank == 1 && p->input_dtype == REDWOOD_FP32 &&
        p->output_dtype == REDWOOD_FP32 && p->reduce_count <= 128) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t sums[16] = {0};
        for (size_t k = 0; k < p->reduce_count; ++k) {
            const float *row = (const float *)task->input + base + k * p->reduce_strides[0];
            for (size_t lane = 0; lane < 16; ++lane) {
                sums[lane] = vaddq_f32(sums[lane], vld1q_f32(row + lane * 4));
            }
        }
        for (size_t lane = 0; lane < 16; ++lane) {
            vst1q_f32((float *)task->output + output + lane * 4, sums[lane]);
        }
        return REDWOOD_OK;
    }
    size_t vectors = count / 4;
    float32x4_t sums[16];
    float tail[3] = {0};
    for (size_t lane = 0; lane < vectors; ++lane) {
        sums[lane] = vdupq_n_f32(0.0f);
    }
    for (size_t k = 0; k < p->reduce_count; ++k) {
        if ((k & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t offset = p->reduce_rank == 1 ? k * p->reduce_strides[0] :
            redwood_offset(k, p->reduce_rank, p->reduce_shape, p->reduce_strides);
        for (size_t lane = 0; lane < vectors; ++lane) {
            sums[lane] = vaddq_f32(sums[lane], load4(task->input, base + offset + lane * 4, p->input_dtype));
        }
        for (size_t lane = vectors * 4; lane < count; ++lane) {
            tail[lane - vectors * 4] += redwood_load(task->input, base + offset + lane, p->input_dtype).f;
        }
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    for (size_t lane = 0; lane < vectors; ++lane) {
        store4(task->output, output + lane * 4, p->output_dtype, sums[lane]);
    }
    for (size_t lane = vectors * 4; lane < count; ++lane) {
        RedwoodValue value = {.f = tail[lane - vectors * 4]};
        redwood_store(task->output, output + lane, p->output_dtype, value);
    }
    return REDWOOD_OK;
}

static RedwoodStatus sum_columns(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodReductionTask *task = opaque;
    const RedwoodReductionParameters *p = task->parameters;
    size_t columns = p->output_shape[p->output_rank - 1];
    size_t tiles = columns / 64 + (columns % 64 != 0);
    size_t total = p->outputs / columns * tiles;
    size_t first = index * task->tiles_per_task;
    size_t end = total - first < task->tiles_per_task ? total : first + task->tiles_per_task;
    for (size_t tile = first; tile < end; ++tile) {
        RedwoodStatus status = sum_tile(task, tile, columns, tiles);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

enum { SUM_BATCH = 64 };

static RedwoodStatus sum_batch(void *opaque, size_t tile, size_t worker) {
    const RedwoodReductionTask *task = opaque;
    size_t outputs = task->parameters->outputs;
    size_t first = tile * SUM_BATCH;
    size_t end = outputs - first < SUM_BATCH ? outputs : first + SUM_BATCH;
    for (size_t i = first; i < end; ++i) {
        RedwoodStatus status = sum_float(opaque, i, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_reduce_sum(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodReductionParameters *p = parameters;
    if (!p->outputs) {
        return REDWOOD_OK;
    }
    RedwoodReductionTask task = {outputs[0], inputs[0], p, context, 1};
    if (p->output_rank && p->output_strides[p->output_rank - 1] == 1) {
        size_t columns = p->output_shape[p->output_rank - 1];
        size_t tiles = columns / 64 + (columns % 64 != 0);
        size_t tasks = p->outputs / columns * tiles;
        size_t workers = context->thread_pool->worker_count;
        if (p->input_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
            p->reduce_rank == 1 && p->reduce_count <= 16384 / p->outputs) {
            task.tiles_per_task = tasks;
            return sum_columns(&task, 0, 0);
        }
        if (workers && tasks / workers >= 8) {
            task.tiles_per_task = tasks / workers / 4;
            tasks = tasks / task.tiles_per_task + (tasks % task.tiles_per_task != 0);
        }
        return tasks == 1 ? sum_columns(&task, 0, 0) :
            context->thread_pool->run(context->thread_pool->context, tasks, sum_columns, &task);
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    if (p->outputs >= SUM_BATCH && p->reduce_count <= 1024 &&
        p->outputs / SUM_BATCH >= pool->worker_count) {
        size_t tasks = p->outputs / SUM_BATCH + (p->outputs % SUM_BATCH != 0);
        return pool->run(pool->context, tasks, sum_batch, &task);
    }
    return p->outputs == 1 ? sum_float(&task, 0, 0) :
        pool->run(pool->context, p->outputs, sum_float, &task);
}

REDWOOD_KERNEL const char *redwood_neon_reduce_sum_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _bind_reduction, _contiguous_strides\n"
           "def bind(c):\n"
           "    y = c.outputs[0]\n"
           "    if any(t.dtype not in ('fp16', 'bf16', 'fp32') for t in (*c.inputs.values(), y)):\n"
           "        raise ValueError('requires floating operands')\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous output')\n"
           "    return _bind_reduction(c)\n"
           "def pattern(x: Tensor, *, axes: tuple[int, ...], keepdims: bool = False) -> tuple[Tensor, ...]:\n"
           "    return (Sum(x, axes=axes, keepdims=keepdims),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_reduce_sum_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"outputs", "size_t", offsetof(RedwoodReductionParameters, outputs), NULL},
        {"output_rank", "size_t", offsetof(RedwoodReductionParameters, output_rank), NULL},
        {"reduce_rank", "size_t", offsetof(RedwoodReductionParameters, reduce_rank), NULL},
        {"reduce_count", "size_t", offsetof(RedwoodReductionParameters, reduce_count), NULL},
        {"output_shape", "size_t", offsetof(RedwoodReductionParameters, output_shape), "output_rank"},
        {"output_strides", "size_t", offsetof(RedwoodReductionParameters, output_strides), "output_rank"},
        {"reduce_shape", "size_t", offsetof(RedwoodReductionParameters, reduce_shape), "reduce_rank"},
        {"reduce_strides", "size_t", offsetof(RedwoodReductionParameters, reduce_strides), "reduce_rank"},
        {"storage_rows", "size_t", offsetof(RedwoodReductionParameters, storage_rows), NULL},
        {"storage_columns", "size_t", offsetof(RedwoodReductionParameters, storage_columns), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodReductionParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodReductionParameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {4};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodReductionParameters), REDWOOD_ALIGNOF(RedwoodReductionParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 1, 1,
        redwood_reduction_requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_reduce_sum_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_NEON
    };
    return &capabilities;
}
