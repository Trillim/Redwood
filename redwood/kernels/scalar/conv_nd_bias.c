#include "common.h"
#include <limits.h>

#define TRANSPOSED 0
#define BIASED 1
#define USE_NEON 0

#if USE_NEON
#include <arm_neon.h>
#endif

typedef struct {
    size_t dimensions, channels, outputs, groups;
    const size_t *input_shape, *output_shape, *kernel, *stride, *padding, *dilation, *output_padding;
    uint32_t input_dtype, weight_dtype, bias_dtype, output_dtype;
    size_t channel_stride;
    const size_t *input_strides;
} Parameters;

typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const Parameters *p;
    size_t input_volume, output_volume, kernel_volume;
    bool spatial_contiguous;
    const RedwoodKernelContext *context;
} Task;

static bool product(size_t a, size_t b, size_t *result) {
    if (b && a > SIZE_MAX / b) {
        return false;
    }
    *result = a * b;
    return true;
}

static bool volume(size_t dimensions, const size_t *shape, size_t *result) {
    *result = 1;
    for (size_t axis = 0; axis < dimensions; ++axis) {
        if (!product(*result, shape[axis], result)) {
            return false;
        }
    }
    return true;
}

#define CONV_POSITIONS 16
#define CONV_OUTPUTS 4
#define CONV_LANES 16

static size_t tiled_lanes(const Parameters *p) {
    if (p->dimensions != 1 || !p->outputs || p->input_dtype != REDWOOD_FP32 ||
        p->output_dtype != REDWOOD_FP32 || !redwood_float(p->weight_dtype) ||
        p->stride[0] != 1 || p->padding[0] != 0 || p->dilation[0] != 1 ||
        !p->groups || p->channels / p->groups < 16 ||
        p->kernel[0] == 0 || p->channels / p->groups > 8192 / p->kernel[0]) {
        return 0;
    }
    size_t positions = p->output_shape[0];
    size_t tiles = positions / CONV_POSITIONS + (positions % CONV_POSITIONS != 0);
    return tiles > CONV_LANES / p->groups ? CONV_LANES : tiles * p->groups;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
#if BIASED
    inputs[2] = 0;
#endif
    if (!p->dimensions || p->dimensions > 3 || !p->channels || !p->groups ||
        p->channels % p->groups || p->outputs % p->groups ||
        !redwood_float(p->input_dtype) || p->weight_dtype < REDWOOD_FP16 || p->weight_dtype > REDWOOD_MXFP4 ||
        !redwood_float(p->output_dtype)
#if BIASED
        || !redwood_float(p->bias_dtype)
#endif
    ) {
        return REDWOOD_ERROR;
    }
    for (size_t axis = 0; axis < p->dimensions; ++axis) {
        size_t input = p->input_shape[axis], output = p->output_shape[axis];
        size_t kernel = p->kernel[axis], stride = p->stride[axis], padding = p->padding[axis];
        size_t dilation = p->dilation[axis], extra = p->output_padding[axis], effective, spread;
        if (!input || !output || !kernel || !stride || !dilation ||
            input > INT64_MAX || output > INT64_MAX || stride > INT64_MAX || dilation > INT64_MAX ||
            padding > INT64_MAX / 2 ||
            !product(kernel - 1, dilation, &effective) || effective >= INT64_MAX) {
            return REDWOOD_ERROR;
        }
        ++effective;
#if TRANSPOSED
        if (!product(input - 1, stride, &spread) || spread > INT64_MAX - effective ||
            extra > INT64_MAX - spread - effective || spread + effective + extra <= 2 * padding ||
            output != spread + effective + extra - 2 * padding ||
            output - 1 > INT64_MAX - padding) {
            return REDWOOD_ERROR;
        }
#else
        (void)extra;
        if (input > INT64_MAX - 2 * padding || input + 2 * padding < effective ||
            output != (input + 2 * padding - effective) / stride + 1 ||
            !product(output - 1, stride, &spread) || spread > INT64_MAX - effective) {
            return REDWOOD_ERROR;
        }
#endif
    }
    size_t input_volume, output_volume, kernel_volume, count;
    if (!volume(p->dimensions, p->input_shape, &input_volume) ||
        !volume(p->dimensions, p->output_shape, &output_volume) ||
        !volume(p->dimensions, p->kernel, &kernel_volume) ||
#if TRANSPOSED
        !product(p->outputs / p->groups, kernel_volume, &count) ||
        !redwood_packed_payload_size(p->channels, count, p->weight_dtype, &inputs[1]) ||
#else
        !product(p->channels / p->groups, kernel_volume, &count) ||
        !redwood_packed_payload_size(p->outputs, count, p->weight_dtype, &inputs[1]) ||
#endif
        !product(p->outputs, output_volume, &count) ||
        !product(count, redwood_itemsize(p->output_dtype), &outputs[0])) {
        return REDWOOD_ERROR;
    }
    size_t span;
    if (!product(p->channels - 1, p->channel_stride, &span)) {
        return REDWOOD_ERROR;
    }
    for (size_t axis = 0; axis < p->dimensions; ++axis) {
        size_t extent;
        if (!product(p->input_shape[axis] - 1, p->input_strides[axis], &extent) || extent > SIZE_MAX - span) {
            return REDWOOD_ERROR;
        }
        span += extent;
    }
    if (span == SIZE_MAX || !product(span + 1, redwood_itemsize(p->input_dtype), &inputs[0])) {
        return REDWOOD_ERROR;
    }
#if BIASED
    if (!product(p->outputs, redwood_itemsize(p->bias_dtype), &inputs[2])) {
        return REDWOOD_ERROR;
    }
#endif
    size_t lanes = tiled_lanes(p);
    if (lanes) {
        *scratch = lanes * (p->channels / p->groups) * p->kernel[0] * CONV_POSITIONS * sizeof(float);
    }
    return REDWOOD_OK;
}

static float rounded(float value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    return value;
}

static void coordinates(size_t position, size_t dimensions, const size_t *shape, size_t *result) {
    if (dimensions == 1) {
        result[0] = position;
        return;
    }
    for (size_t axis = dimensions; axis-- > 0;) {
        result[axis] = position % shape[axis];
        position /= shape[axis];
    }
}

static bool source_position(const Parameters *p, const size_t *out, const size_t *offset, size_t lane, size_t *position) {
    *position = 0;
    for (size_t axis = 0; axis < p->dimensions; ++axis) {
        size_t coordinate = out[axis] + (axis + 1 == p->dimensions ? lane : 0);
#if TRANSPOSED
        int64_t index = (int64_t)(coordinate + p->padding[axis]) -
            (int64_t)(offset[axis] * p->dilation[axis]);
        if (index < 0 || (uint64_t)index % p->stride[axis]) {
            return false;
        }
        size_t input = (uint64_t)index / p->stride[axis];
#else
        int64_t index = (int64_t)(coordinate * p->stride[axis] + offset[axis] * p->dilation[axis]) -
            (int64_t)p->padding[axis];
        if (index < 0) {
            return false;
        }
        size_t input = (size_t)index;
#endif
        if (input >= p->input_shape[axis]) {
            return false;
        }
        *position += input * p->input_strides[axis];
    }
    return true;
}

static size_t weight_position(const Task *task, size_t output, size_t channel, size_t offset) {
    const Parameters *p = task->p;
#if TRANSPOSED
    size_t input_group = p->channels / p->groups, output_group = p->outputs / p->groups;
    size_t input = output / output_group * input_group + channel;
    return (input * output_group + output % output_group) * task->kernel_volume + offset;
#else
    return (output * (p->channels / p->groups) + channel) * task->kernel_volume + offset;
#endif
}

static inline float weight_value(const Task *task, size_t index) {
    const Parameters *p = task->p;
    if (redwood_float(p->weight_dtype)) {
        return redwood_load(task->weight, index, p->weight_dtype).f;
    }
#if TRANSPOSED
    size_t rows = p->channels, columns = p->outputs / p->groups * task->kernel_volume;
#else
    size_t rows = p->outputs, columns = p->channels / p->groups * task->kernel_volume;
#endif
    return redwood_packed_read_float(task->weight, index, p->weight_dtype, rows, columns);
}

static void store(const Task *task, size_t output, size_t position, float sum) {
    const Parameters *p = task->p;
    uint32_t compute = p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32;
    sum = rounded(sum, compute);
#if BIASED
    sum += redwood_load(task->bias, output, p->bias_dtype).f;
    sum = rounded(sum, compute == p->bias_dtype ? compute : REDWOOD_FP32);
#endif
    RedwoodValue value = {.f = sum};
    redwood_store(task->output, output * task->output_volume + position, p->output_dtype, value);
}

#if USE_NEON
static float32x4_t load4(const void *data, size_t position, uint32_t dtype, size_t step) {
    if (dtype == REDWOOD_FP32) {
        const float *values = (const float *)data + position;
        return step == 1 ? vld1q_f32(values) : vld2q_f32(values).val[0];
    }
    const uint16_t *source = (const uint16_t *)data + position;
    uint16x4_t values = step == 1 ? vld1_u16(source) : vld2_u16(source).val[0];
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(values));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(values, 16));
}

#if TRANSPOSED
static float32x4_t round4(float32x4_t values, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return values;
    }
    float lanes[4];
    vst1q_f32(lanes, values);
    for (size_t lane = 0; lane < 4; ++lane) {
        lanes[lane] = rounded(lanes[lane], dtype);
    }
    return vld1q_f32(lanes);
}

#endif

static RedwoodStatus convolve4(const Task *task, size_t output, size_t position, const size_t *out, size_t step) {
    const Parameters *p = task->p;
    size_t input_group = p->channels / p->groups, offset[3], indices[4];
    size_t group_base = output / (p->outputs / p->groups) * input_group;
    float32x4_t sum = vdupq_n_f32(0);
#if TRANSPOSED
    uint32_t compute = p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32;
    for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
        if ((kernel & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        coordinates(kernel, p->dimensions, p->kernel, offset);
        uint32_t valid[4];
        for (size_t lane = 0; lane < 4; ++lane) {
            valid[lane] = source_position(p, out, offset, lane * step, &indices[lane]) ? UINT32_MAX : 0;
        }
        if (!(valid[0] | valid[1] | valid[2] | valid[3])) {
            continue;
        }
        float32x4_t partial = vdupq_n_f32(0);
        for (size_t channel = 0; channel < input_group; ++channel) {
            if ((channel & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t base = (group_base + channel) * p->channel_stride;
            float32x4_t input;
            if (valid[0] && valid[1] && valid[2] && valid[3]) {
                input = load4(task->input, base + indices[0], p->input_dtype, 1);
            } else {
                float values[4];
                for (size_t lane = 0; lane < 4; ++lane) {
                    values[lane] = valid[lane] ? redwood_load(task->input, base + indices[lane], p->input_dtype).f : 0;
                }
                input = vld1q_f32(values);
            }
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            partial = vfmaq_n_f32(partial, input, weight);
        }
        partial = vbslq_f32(vld1q_u32(valid), round4(partial, compute), vdupq_n_f32(0));
        sum = round4(vaddq_f32(sum, partial), compute);
    }
#else
    size_t cached_indices[64][4];
    unsigned cached_valid[64];
    bool cached = task->kernel_volume <= 64;
    if (cached) {
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            coordinates(kernel, p->dimensions, p->kernel, offset);
            cached_valid[kernel] = 0;
            for (size_t lane = 0; lane < 4; ++lane) {
                if (source_position(p, out, offset, lane * step, &cached_indices[kernel][lane])) {
                    cached_valid[kernel] |= 1u << lane;
                }
            }
        }
    }
    for (size_t channel = 0; channel < input_group; ++channel) {
        if ((channel & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            unsigned valid;
            const size_t *source;
            if (cached) {
                valid = cached_valid[kernel];
                source = cached_indices[kernel];
            } else {
                if ((kernel & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                coordinates(kernel, p->dimensions, p->kernel, offset);
                valid = 0;
                for (size_t lane = 0; lane < 4; ++lane) {
                    if (source_position(p, out, offset, lane * step, &indices[lane])) {
                        valid |= 1u << lane;
                    }
                }
                source = indices;
            }
            size_t base = (group_base + channel) * p->channel_stride;
            float32x4_t values;
            size_t stride = p->stride[p->dimensions - 1] * p->input_strides[p->dimensions - 1];
            if (valid == 15 && (stride == 1 || (stride == 2 && source[3] + 1 < task->input_volume))) {
                values = load4(task->input, base + source[0], p->input_dtype, stride);
            } else {
                float lanes[4];
                for (size_t lane = 0; lane < 4; ++lane) {
                    lanes[lane] = (valid & (1u << lane)) ?
                        redwood_load(task->input, base + source[lane], p->input_dtype).f : 0;
                }
                values = vld1q_f32(lanes);
            }
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            sum = vfmaq_n_f32(sum, values, weight);
        }
    }
#endif
    float values[4];
    vst1q_f32(values, sum);
    for (size_t lane = 0; lane < 4; ++lane) {
        store(task, output, position + lane * step, values[lane]);
    }
    return REDWOOD_OK;
}
#endif

static RedwoodStatus convolve1(const Task *task, size_t output, size_t position, const size_t *out) {
    const Parameters *p = task->p;
    size_t input_group = p->channels / p->groups;
    size_t group_base = output / (p->outputs / p->groups) * input_group;
    uint32_t compute = p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32;
    size_t offset[3];
    float sum = 0;
#if TRANSPOSED
    for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
        coordinates(kernel, p->dimensions, p->kernel, offset);
        size_t index;
        if (!source_position(p, out, offset, 0, &index)) {
            continue;
        }
        float partial = 0;
        for (size_t channel = 0; channel < input_group; ++channel) {
            if ((channel & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float input = redwood_load(task->input, (group_base + channel) * p->channel_stride + index, p->input_dtype).f;
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            partial += input * weight;
        }
        sum = rounded(sum + rounded(partial, compute), compute);
    }
#else
    (void)compute;
    size_t cached_indices[64];
    bool cached_valid[64];
    bool cached = task->kernel_volume <= 64;
    if (cached) {
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            coordinates(kernel, p->dimensions, p->kernel, offset);
            cached_valid[kernel] = source_position(p, out, offset, 0, &cached_indices[kernel]);
        }
    }
    for (size_t channel = 0; channel < input_group; ++channel) {
        if ((channel & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            size_t index;
            bool valid;
            if (cached) {
                valid = cached_valid[kernel];
                index = cached_indices[kernel];
            } else {
                if ((kernel & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                coordinates(kernel, p->dimensions, p->kernel, offset);
                valid = source_position(p, out, offset, 0, &index);
            }
            float input = valid ? redwood_load(task->input, (group_base + channel) * p->channel_stride + index, p->input_dtype).f : 0;
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            sum += input * weight;
        }
    }
#endif
    store(task, output, position, sum);
    return REDWOOD_OK;
}

static RedwoodStatus convolve(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = task->output_volume / 64 + (task->output_volume % 64 != 0);
    size_t output = tile / tiles, begin = tile % tiles * 64;
    size_t end = task->output_volume - begin < 64 ? task->output_volume : begin + 64;
#if USE_NEON && TRANSPOSED
    size_t step = p->stride[p->dimensions - 1];
    for (size_t row = begin; row < end;) {
        size_t row_end = row + p->output_shape[p->dimensions - 1] - row % p->output_shape[p->dimensions - 1];
        if (row_end > end) {
            row_end = end;
        }
        size_t residues = row_end - row < step ? row_end - row : step;
        for (size_t residue = 0; residue < residues; ++residue) {
            for (size_t position = row + residue; position < row_end;) {
                if (task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t out[3];
                coordinates(position, p->dimensions, p->output_shape, out);
                RedwoodStatus status;
                if ((row_end - position - 1) / step >= 3) {
                    status = convolve4(task, output, position, out, step);
                    position += 4 * step;
                } else {
                    status = convolve1(task, output, position, out);
                    position += step;
                }
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
        }
        row = row_end;
    }
#else
    for (size_t position = begin; position < end;) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t out[3];
        coordinates(position, p->dimensions, p->output_shape, out);
#if USE_NEON
        if (end - position >= 4 && p->output_shape[p->dimensions - 1] - out[p->dimensions - 1] >= 4) {
            RedwoodStatus status = convolve4(task, output, position, out, 1);
            if (status != REDWOOD_OK) {
                return status;
            }
            position += 4;
            continue;
        }
#endif
        RedwoodStatus status = convolve1(task, output, position, out);
        if (status != REDWOOD_OK) {
            return status;
        }
        ++position;
    }
#endif
    return REDWOOD_OK;
}

static RedwoodStatus convolve_batch(void *opaque, size_t batch, size_t worker) {
    const Task *task = opaque;
    size_t tiles = task->output_volume / 64 + (task->output_volume % 64 != 0);
    size_t count = task->p->outputs * tiles, first = batch * 32;
    size_t end = count - first < 32 ? count : first + 32;
    for (size_t tile = first; tile < end; ++tile) {
        RedwoodStatus status = convolve(opaque, tile, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

typedef struct {
    const Task *task;
    float *scratch;
    size_t tiles, lanes, width;
} TiledConvolution;

static void multiply_tile(const Task *task, const float *input, size_t width,
                          size_t output, size_t rows, size_t position, size_t columns,
                          uint32_t weight_dtype) {
#if USE_NEON
    float32x4_t sums[CONV_OUTPUTS][CONV_POSITIONS / 4] = {0};
#else
    float sums[CONV_OUTPUTS][CONV_POSITIONS] = {0};
#endif
    for (size_t k = 0; k < width; ++k) {
#if USE_NEON
        float32x4_t samples[CONV_POSITIONS / 4];
        for (size_t i = 0; i < CONV_POSITIONS / 4; ++i) {
            samples[i] = vld1q_f32(input + k * CONV_POSITIONS + i * 4);
        }
#endif
        for (size_t row = 0; row < rows; ++row) {
            size_t index = (output + row) * width + k;
            float weight = weight_dtype == REDWOOD_FP32 ?
                ((const float *)task->weight)[index] :
                weight_dtype == REDWOOD_BF16 ?
                    redwood_bf16(((const uint16_t *)task->weight)[index]) :
                    redwood_fp16(((const uint16_t *)task->weight)[index]);
#if USE_NEON
            for (size_t i = 0; i < CONV_POSITIONS / 4; ++i) {
                sums[row][i] = vfmaq_n_f32(sums[row][i], samples[i], weight);
            }
#else
            for (size_t i = 0; i < CONV_POSITIONS; ++i) {
                sums[row][i] += input[k * CONV_POSITIONS + i] * weight;
            }
#endif
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        float bias = redwood_load(task->bias, output + row, task->p->bias_dtype).f;
        float *destination = (float *)task->output + (output + row) * task->output_volume + position;
#if USE_NEON
        float values[CONV_POSITIONS];
        for (size_t i = 0; i < CONV_POSITIONS / 4; ++i) {
            vst1q_f32(values + i * 4, vaddq_f32(sums[row][i], vdupq_n_f32(bias)));
        }
#else
        float *values = sums[row];
        for (size_t i = 0; i < columns; ++i) {
            values[i] += bias;
        }
#endif
        memcpy(destination, values, columns * sizeof(float));
    }
}

static RedwoodStatus convolve_tiled(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const TiledConvolution *tile = opaque;
    const Task *task = tile->task;
    const Parameters *p = task->p;
    const float *input = task->input;
    const size_t input_group = p->channels / p->groups, output_group = p->outputs / p->groups;
    float *packed = tile->scratch + lane * tile->width * CONV_POSITIONS;
    size_t jobs = p->groups * tile->tiles;
    for (size_t job = lane; job < jobs; job += tile->lanes) {
        size_t group = job / tile->tiles, first = (job % tile->tiles) * CONV_POSITIONS;
        size_t count = task->output_volume - first;
        if (count > CONV_POSITIONS) {
            count = CONV_POSITIONS;
        }
        /* Reuse the packed input tile across all outputs in the group. */
        for (size_t channel = 0; channel < input_group; ++channel) {
            if ((channel & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const float *source = input + (group * input_group + channel) * p->channel_stride;
            for (size_t tap = 0; tap < task->kernel_volume; ++tap) {
                float *row = packed + (channel * task->kernel_volume + tap) * CONV_POSITIONS;
                const float *values = source + (first + tap) * p->input_strides[0];
                if (p->input_strides[0] == 1) {
                    memcpy(row, values, count * sizeof(float));
                } else {
                    for (size_t i = 0; i < count; ++i) {
                        row[i] = values[i * p->input_strides[0]];
                    }
                }
                memset(row + count, 0, (CONV_POSITIONS - count) * sizeof(float));
            }
        }
        for (size_t output = 0; output < output_group; output += CONV_OUTPUTS) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t rows = output_group - output < CONV_OUTPUTS ? output_group - output : CONV_OUTPUTS;
            multiply_tile(task, packed, tile->width, group * output_group + output, rows,
                          first, count, p->weight_dtype);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_conv_nd_bias(void *const *outputs, const void *const *inputs, void *scratch,
                                                  const void *parameters, const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs[0], inputs[0], inputs[1], NULL, p, 0, 0, 0, false, context};
#if BIASED
    task.bias = inputs[2];
#endif
    if (!volume(p->dimensions, p->input_shape, &task.input_volume) ||
        !volume(p->dimensions, p->output_shape, &task.output_volume) ||
        !volume(p->dimensions, p->kernel, &task.kernel_volume)) {
        return REDWOOD_ERROR;
    }
    task.spatial_contiguous = true;
    size_t spacing = 1;
    for (size_t axis = p->dimensions; axis-- > 0;) {
        if (p->input_shape[axis] > 1 && p->input_strides[axis] != spacing) {
            task.spatial_contiguous = false;
        }
        spacing *= p->input_shape[axis];
    }
    size_t lanes = tiled_lanes(p);
    if (lanes &&
        (uintptr_t)task.input % sizeof(float) == 0 &&
        (uintptr_t)task.weight % redwood_itemsize(p->weight_dtype) == 0 &&
        (uintptr_t)task.output % sizeof(float) == 0) {
        size_t tiles = task.output_volume / CONV_POSITIONS + (task.output_volume % CONV_POSITIONS != 0);
        TiledConvolution tiled = {&task, scratch, tiles, lanes, p->channels / p->groups * task.kernel_volume};
        return context->thread_pool->run(context->thread_pool->context, lanes, convolve_tiled, &tiled);
    }
    size_t tiles = task.output_volume / 64 + (task.output_volume % 64 != 0);
    size_t count = p->outputs * tiles;
    if (task.output_volume <= 4 && p->channels == p->groups) {
        return context->thread_pool->run(context->thread_pool->context,
            count / 32 + (count % 32 != 0), convolve_batch, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, count, convolve, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_conv_nd_bias_rdl(void) {
    return            "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape, _product\n"
           "from redwood.compiler.passes.infer import _constant_expression, _expression\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, kernel: tuple[int, ...] = (3,), stride=1, padding=0, dilation=1, groups: int=1, dtype: DType | None=None) -> tuple[Tensor, ...]:\n"
           "    result=Conv(x, weight, kernel=kernel, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "def bind(c):\n"
           "    x,w,o=c.inputs['x'],c.inputs['weight'],c.outputs[0]\n"
           "    k=c.attrs.get('kernel',(3,))\n"
           "    if not isinstance(k,tuple) or not 1<=len(k)<=3 or any(not isinstance(v,int) or v<=0 for v in k):\n"
           "        raise ValueError('convolution requires one to three positive kernel dimensions')\n"
           "    n=len(k)\n"
           "    def axes(name,default):\n"
           "        v=c.attrs.get(name,default)\n"
           "        v=(v,)*n if isinstance(v,int) else v\n"
           "        if not isinstance(v,tuple) or len(v)!=n or any(not isinstance(a,int) or a<(0 if name in ('padding','output_padding') else 1) for a in v):\n"
           "            raise ValueError('invalid convolution '+name)\n"
           "        return v\n"
           "    s,p,d,e=axes('stride',1),axes('padding',0),axes('dilation',1),axes('output_padding',0)\n"
           "    g=c.attrs.get('groups',1)\n"
           "    if not isinstance(g,int) or g<=0 or len(x.shape)!=n+1 or len(w.shape)!=n+2 or len(o.shape)!=n+1:\n"
           "        raise ValueError('convolution ranks or groups differ')\n"
           "    if x.shape[0].op!='const' or x.shape[0].value is None or x.shape[0].value%g:\n"
           "        raise ValueError('convolution requires fixed divisible channels')\n"
           "    if any(a!=_constant_expression(b) for a,b in zip(w.shape[2:],k)):\n"
           "        raise ValueError('convolution weight kernel differs')\n"
           "    out=w.shape[0]\n"
           "    if w.shape[1]!=_constant_expression(x.shape[0].value//g) or o.shape[0]!=out or out.op!='const' or out.value is None or out.value%g:\n"
           "        raise ValueError('convolution channel shapes differ')\n"
           "    if c.inputs['bias'].shape!=(out,):\n"
           "        raise ValueError('convolution bias shape differs')\n"
           "    if x.dtype not in ('fp16','bf16','fp32'):\n"
           "        raise ValueError('convolution requires floating input')\n"
           "    if _DTYPE_IDS[w.dtype]<_DTYPE_IDS['fp16'] or o.dtype not in ('fp16','bf16','fp32'):\n"
           "        raise ValueError('convolution requires floating outputs and floating or packed weights')\n"
           "    ws=w.strides or _contiguous_strides(w.shape)\n"
           "    if any(size!=_constant_expression(1) and stride!=expected for size,stride,expected in zip(w.shape,ws,_contiguous_strides(w.shape),strict=True)) or (_DTYPE_IDS[w.dtype]>=_DTYPE_IDS['row_int8'] and _storage_shape(w)!=(w.shape[0],_product(w.shape[1:]))):\n"
           "        raise ValueError('convolution requires a complete contiguous weight tensor')\n"
           "    for t in (o,c.inputs['bias']):\n"
           "        if t.dtype not in ('fp16','bf16','fp32') or (t.strides or _contiguous_strides(t.shape))!=_contiguous_strides(t.shape):\n"
           "            raise ValueError('convolution requires contiguous floating tensors')\n"
           "    xs=x.strides or _contiguous_strides(x.shape)\n"
           "    return dict(channel_stride=xs[0],input_strides=xs[1:],dimensions=n,channels=x.shape[0],outputs=out,groups=g,input_shape=x.shape[1:],output_shape=o.shape[1:],kernel=k,stride=s,padding=p,dilation=d,output_padding=e,input_dtype=_DTYPE_IDS[x.dtype],weight_dtype=_DTYPE_IDS[w.dtype],output_dtype=_DTYPE_IDS[o.dtype],bias_dtype=_DTYPE_IDS[c.inputs['bias'].dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_conv_nd_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"dimensions", "size_t", offsetof(Parameters, dimensions), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"groups", "size_t", offsetof(Parameters, groups), NULL},
        {"input_shape", "size_t", offsetof(Parameters, input_shape), "dimensions"},
        {"output_shape", "size_t", offsetof(Parameters, output_shape), "dimensions"},
        {"kernel", "size_t", offsetof(Parameters, kernel), "dimensions"},
        {"stride", "size_t", offsetof(Parameters, stride), "dimensions"},
        {"padding", "size_t", offsetof(Parameters, padding), "dimensions"},
        {"dilation", "size_t", offsetof(Parameters, dilation), "dimensions"},
        {"output_padding", "size_t", offsetof(Parameters, output_padding), "dimensions"},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"channel_stride", "size_t", offsetof(Parameters, channel_stride), NULL},
        {"input_strides", "size_t", offsetof(Parameters, input_strides), "dimensions"},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        BIASED ? 3 : 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_conv_nd_bias_capabilities(void) {
    /* NEON is part of the AArch64 baseline. Optional instructions are not used. */
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &caps;
}
