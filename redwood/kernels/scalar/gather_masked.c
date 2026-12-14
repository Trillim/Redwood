#include "common.h"
#include <math.h>
#include <string.h>

static inline bool redwood_payload_size(size_t rows, size_t columns, uint32_t dtype, size_t *bytes) {
    size_t itemsize = redwood_itemsize(dtype);
    if (columns != 0 && rows > SIZE_MAX / columns) {
        return false;
    }
    size_t count = rows * columns;
    if (itemsize != 0) {
        if (count > SIZE_MAX / itemsize) {
            return false;
        }
        *bytes = count * itemsize;
        return true;
    }
    if (dtype == REDWOOD_ROW_INT8) {
        if (rows > (SIZE_MAX - count) / 2) {
            return false;
        }
        *bytes = count + rows * 2;
        return true;
    }
    size_t group;
    size_t record;
    switch (dtype) {
    case REDWOOD_MAT_TERNARY: group = 128; record = 32; break;
    case REDWOOD_GRP_INT8: group = 32; record = 34; break;
    case REDWOOD_GRP_INT4: group = 32; record = 18; break;
    case REDWOOD_GRP_INT5: group = 32; record = 22; break;
    case REDWOOD_DUBGRP_INT6: group = 256; record = 210; break;
    case REDWOOD_GRP_BINARY: group = 128; record = 18; break;
    case REDWOOD_GRP_TERNARY: group = 128; record = 34; break;
    case REDWOOD_MXFP4: group = 32; record = 17; break;
    default: return false;
    }
    size_t groups = columns / group + (columns % group != 0);
    if (rows != 0 && groups > SIZE_MAX / record / rows) {
        return false;
    }
    *bytes = rows * groups * record;
    if (dtype == REDWOOD_MAT_TERNARY) {
        if (*bytes > SIZE_MAX - sizeof(float)) {
            return false;
        }
        *bytes += sizeof(float);
    }
    return true;
}

static inline float redwood_read_float(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    if (redwood_itemsize(dtype) != 0) {
        RedwoodValue value = redwood_load(data, index, dtype);
        if (redwood_float(dtype)) {
            return value.f;
        }
        return redwood_unsigned(dtype) ? (float)value.u : (float)value.i;
    }
    const uint8_t *values = (const uint8_t *)data;
    size_t row = index / columns;
    size_t column = index % columns;
    if (dtype == REDWOOD_ROW_INT8) {
        uint16_t bits;
        int8_t code;
        memcpy(&bits, values + rows * columns + row * 2, 2);
        memcpy(&code, values + index, 1);
        return (float)code * redwood_bf16(bits);
    }
    size_t group = dtype == REDWOOD_DUBGRP_INT6 ? 256 :
        ((dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_BINARY ||
          dtype == REDWOOD_GRP_TERNARY) ? 128 : 32);
    size_t groups = columns / group + (columns % group != 0);
    size_t total = rows * groups;
    size_t block = row * groups + column / group;
    size_t offset = column % group;
    if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        size_t code = (values[block * 32 + offset % 32] >> (6 - (offset / 32) * 2)) & 3;
        float scale;
        if (dtype == REDWOOD_MAT_TERNARY) {
            memcpy(&scale, values + total * 32, sizeof(scale));
        } else {
            uint16_t bits;
            memcpy(&bits, values + total * 32 + block * 2, 2);
            scale = redwood_bf16(bits);
        }
        return code == 3 ? NAN : (float)((int32_t)code - 1) * scale;
    }
    if (dtype == REDWOOD_MXFP4) {
        static const float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        uint8_t code = (values[block * 16 + offset / 2] >> ((offset % 2) * 4)) & 15;
        uint8_t exponent = values[total * 16 + block];
        float value = magnitudes[code & 7];
        if ((code & 8) != 0) {
            value = -value;
        }
        return exponent == 255 ? NAN : ldexpf(value, (int)exponent - 127);
    }
    size_t value_width = dtype == REDWOOD_GRP_INT8 ? 32 :
        (dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16);
    size_t scale_start = total * value_width;
    uint16_t bits;
    memcpy(&bits, values + scale_start + block * 2, 2);
    float scale = redwood_bf16(bits);
    if (dtype == REDWOOD_GRP_INT8) {
        int8_t code;
        memcpy(&code, values + block * 32 + offset, 1);
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_BINARY) {
        int32_t code = ((values[block * 16 + offset / 8] >> (7 - offset % 8)) & 1) ? 1 : -1;
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
        int32_t code = (values[block * 16 + offset % 16] >> ((offset / 16) * 4)) & 15;
        if (dtype == REDWOOD_GRP_INT5) {
            code |= ((values[scale_start + total * 2 + block * 4 + offset / 8] >> (offset % 8)) & 1) << 4;
        }
        return (float)(code - (dtype == REDWOOD_GRP_INT4 ? 8 : 16)) * scale;
    }
    size_t half = offset / 128;
    size_t lane = (offset % 128) / 32;
    size_t low = block * 128 + half * 64 + (lane / 2) * 32 + offset % 32;
    size_t high = scale_start + total * 2 + block * 64 + half * 32 + offset % 32;
    int32_t code = (values[low] >> ((lane % 2) * 4)) & 15;
    code |= ((values[high] >> (lane * 2)) & 3) << 4;
    int8_t subscale;
    memcpy(&subscale, values + scale_start + total * (2 + 64) + block * 16 + offset / 16, 1);
    return (float)((code - 32) * subscale) * scale;
}

static inline float redwood_round_even(float value) {
    float lower = floorf(value);
    float fraction = value - lower;
    if (fraction < 0.5f || (fraction == 0.5f && fmodf(lower, 2.0f) == 0.0f)) {
        return lower;
    }
    return lower + 1.0f;
}

static inline int32_t redwood_quantize(float value, float scale, int32_t bound) {
    float normalized = scale == 0.0f ? value : value / scale;
    normalized = fminf((float)(bound - 1), fmaxf((float)-bound, normalized));
    return (int32_t)redwood_round_even(normalized);
}

static inline RedwoodStatus redwood_encode_quant(
    const float *source, size_t rows, size_t columns, uint32_t dtype,
    void *output, const RedwoodKernelContext *context
) {
    size_t bytes;
    if (!redwood_payload_size(rows, columns, dtype, &bytes) || redwood_itemsize(dtype) != 0) {
        return REDWOOD_ERROR;
    }
    uint8_t *values = (uint8_t *)output;
    for (size_t offset = 0; offset < bytes; offset += 1024) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = bytes - offset < 1024 ? bytes - offset : 1024;
        memset(values + offset, 0, count);
    }
    float gamma = 0.0f;
    for (size_t start = 0; start < rows * columns; start += 1024) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = rows * columns - start < 1024 ? rows * columns : start + 1024;
        for (size_t index = start; index < end; ++index) {
            if (!isfinite(source[index])) {
                return REDWOOD_ERROR;
            }
            gamma = fmaxf(gamma, fabsf(source[index]));
        }
    }
    if (dtype == REDWOOD_ROW_INT8) {
        for (size_t row = 0; row < rows; ++row) {
            float maximum = 1e-5f;
            for (size_t column = 0; column < columns; ++column) {
                if ((column & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                maximum = fmaxf(maximum, fabsf(source[row * columns + column]));
            }
            uint16_t scale = redwood_to_bf16(maximum / 127.0f);
            memcpy(values + rows * columns + row * 2, &scale, 2);
            float multiplier = 127.0f / maximum;
            for (size_t column = 0; column < columns; ++column) {
                if ((column & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float q = redwood_round_even(source[row * columns + column] * multiplier);
                int8_t code = (int8_t)fminf(127.0f, fmaxf(-127.0f, q));
                memcpy(values + row * columns + column, &code, 1);
            }
        }
        return REDWOOD_OK;
    }
    size_t group = dtype == REDWOOD_DUBGRP_INT6 ? 256 :
        ((dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY ||
          dtype == REDWOOD_GRP_BINARY) ? 128 : 32);
    size_t groups = columns / group + (columns % group != 0);
    size_t total = rows * groups;
    size_t value_width = dtype == REDWOOD_GRP_INT8 || dtype == REDWOOD_MAT_TERNARY ||
        dtype == REDWOOD_GRP_TERNARY ? 32 : (dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16);
    if (dtype == REDWOOD_MAT_TERNARY) {
        memcpy(values + total * 32, &gamma, sizeof(gamma));
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t part = 0; part < groups; ++part) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t block = row * groups + part;
            float input[256];
            float maximum = 0.0f;
            float absolute_sum = 0.0f;
            for (size_t i = 0; i < group; ++i) {
                size_t column = part * group + i;
                input[i] = column < columns ? source[row * columns + column] : 0.0f;
                maximum = fmaxf(maximum, fabsf(input[i]));
                absolute_sum += fabsf(input[i]);
            }
            float scale = maximum;
            int32_t bound = dtype == REDWOOD_GRP_INT4 ? 8 :
                (dtype == REDWOOD_GRP_INT5 ? 16 : 128);
            int8_t subscales[16];
            int exponent = 0;
            if (dtype == REDWOOD_GRP_INT8 || dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
                scale = maximum / (dtype == REDWOOD_GRP_INT8 ? 127.0f : (float)bound);
            } else if (dtype == REDWOOD_GRP_BINARY) {
                scale = absolute_sum / 128.0f;
            } else if (dtype == REDWOOD_DUBGRP_INT6) {
                float ideal[16];
                float master = 0.0f;
                for (size_t sub = 0; sub < 16; ++sub) {
                    float submax = 0.0f;
                    for (size_t i = 0; i < 16; ++i) {
                        submax = fmaxf(submax, fabsf(input[sub * 16 + i]));
                    }
                    ideal[sub] = submax / 31.0f;
                    master = fmaxf(master, ideal[sub]);
                }
                scale = master / 127.0f;
                for (size_t sub = 0; sub < 16; ++sub) {
                    float value = scale == 0.0f ? ideal[sub] : ideal[sub] / scale;
                    subscales[sub] = (int8_t)fminf(127.0f, redwood_round_even(value));
                }
                memcpy(values + total * (128 + 2 + 64) + block * 16, subscales, 16);
            } else if (dtype == REDWOOD_MXFP4) {
                if (maximum != 0.0f) {
                    frexpf(maximum, &exponent);
                    exponent -= 3;
                    exponent = exponent < -127 ? -127 : (exponent > 127 ? 127 : exponent);
                }
                values[total * 16 + block] = (uint8_t)(exponent + 127);
            }
            if (dtype != REDWOOD_MAT_TERNARY && dtype != REDWOOD_MXFP4) {
                uint16_t bits = redwood_to_bf16(scale);
                memcpy(values + total * value_width + block * 2, &bits, 2);
            }
            for (size_t i = 0; i < group; ++i) {
                if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
                    float magnitude = dtype == REDWOOD_MAT_TERNARY ? gamma : maximum;
                    float normalized = magnitude == 0.0f ? 0.0f : input[i] / magnitude;
                    int32_t code;
                    if (dtype == REDWOOD_MAT_TERNARY) {
                        code = (int32_t)redwood_round_even(fminf(1.0f, fmaxf(-1.0f, normalized))) + 1;
                    } else {
                        code = normalized >= 0.5f ? 2 : (normalized <= -0.5f ? 0 : 1);
                    }
                    values[block * 32 + i % 32] |= (uint8_t)(code << (6 - (i / 32) * 2));
                } else if (dtype == REDWOOD_GRP_BINARY) {
                    values[block * 16 + i / 8] |= (uint8_t)((input[i] >= 0.0f) << (7 - i % 8));
                } else if (dtype == REDWOOD_MXFP4) {
                    static const float midpoints[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
                    float magnitude = fabsf(ldexpf(input[i], -exponent));
                    uint8_t code = 0;
                    while (code < 7 && magnitude > midpoints[code]) {
                        ++code;
                    }
                    if (code < 7 && magnitude == midpoints[code] && (code & 1)) {
                        ++code;
                    }
                    code |= signbit(input[i]) ? 8 : 0;
                    values[block * 16 + i / 2] |= (uint8_t)(code << ((i % 2) * 4));
                } else if (dtype == REDWOOD_DUBGRP_INT6) {
                    float effective = scale * subscales[i / 16];
                    uint8_t code = (uint8_t)(redwood_quantize(input[i], effective, 32) + 32);
                    size_t half = i / 128;
                    size_t lane = (i % 128) / 32;
                    values[block * 128 + half * 64 + (lane / 2) * 32 + i % 32] |= (uint8_t)((code & 15) << ((lane % 2) * 4));
                    values[total * (128 + 2) + block * 64 + half * 32 + i % 32] |= (uint8_t)((code >> 4) << (lane * 2));
                } else {
                    int32_t quantized = redwood_quantize(input[i], scale, bound);
                    if (dtype == REDWOOD_GRP_INT8) {
                        int8_t code = (int8_t)(quantized < -127 ? -127 : quantized);
                        memcpy(values + block * 32 + i, &code, 1);
                    } else {
                        uint8_t code = (uint8_t)(quantized + bound);
                        values[block * 16 + i % 16] |= (uint8_t)((code & 15) << ((i / 16) * 4));
                        if (dtype == REDWOOD_GRP_INT5) {
                            values[total * (16 + 2) + block * 4 + i / 8] |= (uint8_t)((code >> 4) << (i % 8));
                        }
                    }
                }
            }
        }
    }
    return REDWOOD_OK;
}

typedef struct {
    size_t count;
    size_t items;
    size_t coordinates;
    size_t index_rank;
    size_t slice_rank;
    size_t slice_size;
    const size_t *index_shape;
    const size_t *index_strides;
    const size_t *mask_strides;
    size_t coordinate_stride;
    const size_t *indexed_shape;
    const size_t *indexed_strides;
    const size_t *output_indexed_strides;
    const size_t *slice_shape;
    const size_t *slice_strides;
    size_t values_rank;
    const size_t *values_shape;
    const size_t *values_strides;
    size_t storage_rows;
    size_t storage_columns;
    size_t output_rows;
    size_t output_columns;
    uint32_t dtype;
    uint32_t masked;
    uint32_t mode;
    uint64_t fill_bits;
    float fill_float;
} RedwoodIndexParameters;

typedef struct {
    void *output;
    const void *const *inputs;
    float *scratch;
    const RedwoodIndexParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodIndexTask;

static inline bool redwood_index_table_size(size_t items, size_t *capacity) {
    size_t result = 1;
    if (items > SIZE_MAX / 2) {
        return false;
    }
    while (result < items * 2) {
        if (result > SIZE_MAX / 2) {
            return false;
        }
        result *= 2;
    }
    *capacity = result;
    return result <= SIZE_MAX / sizeof(size_t);
}

static inline RedwoodStatus redwood_index_requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch,
    bool scatter, bool masked
) {
    const RedwoodIndexParameters *p = (const RedwoodIndexParameters *)parameters;
    size_t count = scatter ? (masked ? 4 : 3) : (masked ? 3 : 2);
    for (size_t i = 0; i < count; ++i) {
        inputs[i] = 0;
    }
    outputs[0] = 0;
    *scratch = 0;
    if (p->masked != (uint32_t)masked || p->mode > 1 ||
        !redwood_payload_size(p->storage_rows, p->storage_columns, p->dtype, &inputs[0]) ||
        !redwood_payload_size(p->output_rows, p->output_columns, p->dtype, &outputs[0])) {
        return REDWOOD_ERROR;
    }
    if (p->items != 0) {
        size_t span;
        if (!redwood_span(p->index_rank, p->index_shape, p->index_strides, &span)) {
            return REDWOOD_ERROR;
        }
        if (p->coordinates != 0) {
            if (p->coordinate_stride != 0 && p->coordinates - 1 > (SIZE_MAX - span) / p->coordinate_stride) {
                return REDWOOD_ERROR;
            }
            span += (p->coordinates - 1) * p->coordinate_stride;
            if (span > SIZE_MAX / sizeof(int64_t)) {
                return REDWOOD_ERROR;
            }
            inputs[1] = span * sizeof(int64_t);
        }
        if (masked) {
            if (!redwood_span(p->index_rank, p->index_shape, p->mask_strides, &span)) {
                return REDWOOD_ERROR;
            }
            inputs[scatter ? 3 : 2] = span;
        }
        if (scatter && p->slice_size != 0) {
            size_t bytes = redwood_itemsize(p->dtype);
            if (bytes == 0 || !redwood_span(p->values_rank, p->values_shape, p->values_strides, &span) || span > SIZE_MAX / bytes) {
                return REDWOOD_ERROR;
            }
            inputs[2] = span * bytes;
        }
    }
    if (scatter && p->mode == 0 && p->items != 0) {
        size_t capacity;
        if (!redwood_index_table_size(p->items, &capacity)) {
            return REDWOOD_ERROR;
        }
        *scratch = capacity * sizeof(size_t);
    }
    if (redwood_itemsize(p->dtype) == 0) {
        if (p->count > SIZE_MAX / sizeof(float)) {
            return REDWOOD_ERROR;
        }
        *scratch = p->count * sizeof(float);
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_coordinates(
    const RedwoodIndexTask *task, size_t item, size_t *source, size_t *destination, size_t *key, bool *active
) {
    const RedwoodIndexParameters *p = task->parameters;
    *source = 0;
    *destination = 0;
    *key = 0;
    *active = true;
    if (p->masked != 0) {
        size_t index = redwood_offset(item, p->index_rank, p->index_shape, p->mask_strides);
        if (((const uint8_t *)task->inputs[2])[index] == 0) {
            *active = false;
            return REDWOOD_OK;
        }
    }
    size_t base = redwood_offset(item, p->index_rank, p->index_shape, p->index_strides);
    for (size_t axis = 0; axis < p->coordinates; ++axis) {
        if ((axis & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int64_t coordinate;
        memcpy(&coordinate, (const uint8_t *)task->inputs[1] + (base + axis * p->coordinate_stride) * sizeof(int64_t), sizeof(coordinate));
        if (coordinate < 0 || (uint64_t)coordinate >= p->indexed_shape[axis]) {
            return REDWOOD_ERROR;
        }
        if (p->indexed_shape[axis] != 0 && *key > (SIZE_MAX - (size_t)coordinate) / p->indexed_shape[axis]) {
            return REDWOOD_ERROR;
        }
        *key = *key * p->indexed_shape[axis] + (size_t)coordinate;
        *source += (size_t)coordinate * p->indexed_strides[axis];
        *destination += (size_t)coordinate * p->output_indexed_strides[axis];
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_gather_task(void *opaque, size_t item, size_t worker) {
    (void)worker;
    const RedwoodIndexTask *task = (const RedwoodIndexTask *)opaque;
    const RedwoodIndexParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t source, destination, key;
    bool active;
    RedwoodStatus status = redwood_coordinates(task, item, &source, &destination, &key, &active);
    if (status != REDWOOD_OK) {
        return status;
    }
    for (size_t begin = 0; begin < p->slice_size; begin += 1024) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = p->slice_size - begin < 1024 ? p->slice_size : begin + 1024;
        if (p->dtype == REDWOOD_FP32 && p->slice_rank == 1) {
            uint8_t *out = (uint8_t *)task->output + (item * p->slice_size + begin) * sizeof(float);
            if (!active) {
                for (size_t i = begin; i < end; ++i) {
                    memcpy(out + (i - begin) * sizeof(float), &p->fill_float, sizeof(float));
                }
            } else if (p->slice_strides[0] == 1) {
                memcpy(out, (const uint8_t *)task->inputs[0] + (source + begin) * sizeof(float),
                       (end - begin) * sizeof(float));
            } else {
                const uint8_t *in = (const uint8_t *)task->inputs[0] + source * sizeof(float);
                size_t stride = p->slice_strides[0] * sizeof(float);
                for (size_t i = begin; i < end; ++i) {
                    memcpy(out + (i - begin) * sizeof(float), in + i * stride, sizeof(float));
                }
            }
            continue;
        }
        for (size_t i = begin; i < end; ++i) {
            size_t output_index = item * p->slice_size + i;
            size_t input_index = source + redwood_offset(i, p->slice_rank, p->slice_shape, p->slice_strides);
            if (redwood_itemsize(p->dtype) == 0) {
                task->scratch[output_index] = active ?
                    redwood_read_float(task->inputs[0], input_index, p->dtype, p->storage_rows, p->storage_columns) : p->fill_float;
            } else {
                RedwoodValue value;
                if (active) {
                    value = redwood_load(task->inputs[0], input_index, p->dtype);
                } else if (redwood_float(p->dtype)) {
                    value.f = p->fill_float;
                } else {
                    value.u = p->fill_bits;
                }
                redwood_store(task->output, output_index, p->dtype, value);
            }
        }
    }
    return REDWOOD_OK;
}

static inline size_t redwood_gather_batch_size(const RedwoodIndexParameters *p) {
    size_t elements = p->dtype == REDWOOD_FP32 && p->slice_rank == 1 && p->count >= 65536 ? 4096 : 256;
    return p->slice_size && p->slice_size < elements ? elements / p->slice_size : 1;
}

static RedwoodStatus redwood_gather_batch(void *opaque, size_t batch, size_t worker) {
    const RedwoodIndexTask *task = opaque;
    const RedwoodIndexParameters *p = task->parameters;
    size_t size = redwood_gather_batch_size(p);
    size_t begin = batch * size;
    size_t end = p->items - begin < size ? p->items : begin + size;
    for (size_t item = begin; item < end; ++item) {
        RedwoodStatus status = redwood_gather_task(opaque, item, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    return redwood_index_requirements(parameters, inputs, outputs, scratch, false, true);
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_gather_masked(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodIndexParameters *p = (const RedwoodIndexParameters *)parameters;
    RedwoodIndexTask task = {outputs[0], inputs, (float *)scratch, p, context};
    size_t batch_size = redwood_gather_batch_size(p);
    size_t batches = p->items / batch_size + (p->items % batch_size != 0);
    RedwoodStatus status = batches == 1 ? redwood_gather_batch(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, batches, redwood_gather_batch, &task);
    if (status != REDWOOD_OK || p->count == 0 || redwood_itemsize(p->dtype) != 0) {
        return status;
    }
    return redwood_encode_quant((const float *)scratch, p->output_rows, p->output_columns, p->dtype, outputs[0], context);
}

REDWOOD_KERNEL const char *redwood_scalar_gather_masked_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _gather as bind\n"
           "physical_inputs = ('x', 'indices', 'mask')\n"
           "def pattern(x: Tensor, indices: Tensor, mask: Tensor, *, fill = 0) -> tuple[Tensor, ...]:\n"
           "    return (Gather(x, indices=indices, fill=fill, mask=mask),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_gather_masked_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodIndexParameters, count), NULL},
        {"items", "size_t", offsetof(RedwoodIndexParameters, items), NULL},
        {"coordinates", "size_t", offsetof(RedwoodIndexParameters, coordinates), NULL},
        {"index_rank", "size_t", offsetof(RedwoodIndexParameters, index_rank), NULL},
        {"slice_rank", "size_t", offsetof(RedwoodIndexParameters, slice_rank), NULL},
        {"slice_size", "size_t", offsetof(RedwoodIndexParameters, slice_size), NULL},
        {"index_shape", "size_t", offsetof(RedwoodIndexParameters, index_shape), "index_rank"},
        {"index_strides", "size_t", offsetof(RedwoodIndexParameters, index_strides), "index_rank"},
        {"mask_strides", "size_t", offsetof(RedwoodIndexParameters, mask_strides), "index_rank"},
        {"coordinate_stride", "size_t", offsetof(RedwoodIndexParameters, coordinate_stride), NULL},
        {"indexed_shape", "size_t", offsetof(RedwoodIndexParameters, indexed_shape), "coordinates"},
        {"indexed_strides", "size_t", offsetof(RedwoodIndexParameters, indexed_strides), "coordinates"},
        {"output_indexed_strides", "size_t", offsetof(RedwoodIndexParameters, output_indexed_strides), "coordinates"},
        {"slice_shape", "size_t", offsetof(RedwoodIndexParameters, slice_shape), "slice_rank"},
        {"slice_strides", "size_t", offsetof(RedwoodIndexParameters, slice_strides), "slice_rank"},
        {"values_rank", "size_t", offsetof(RedwoodIndexParameters, values_rank), NULL},
        {"values_shape", "size_t", offsetof(RedwoodIndexParameters, values_shape), "values_rank"},
        {"values_strides", "size_t", offsetof(RedwoodIndexParameters, values_strides), "values_rank"},
        {"storage_rows", "size_t", offsetof(RedwoodIndexParameters, storage_rows), NULL},
        {"storage_columns", "size_t", offsetof(RedwoodIndexParameters, storage_columns), NULL},
        {"output_rows", "size_t", offsetof(RedwoodIndexParameters, output_rows), NULL},
        {"output_columns", "size_t", offsetof(RedwoodIndexParameters, output_columns), NULL},
        {"dtype", "uint32_t", offsetof(RedwoodIndexParameters, dtype), NULL},
        {"masked", "uint32_t", offsetof(RedwoodIndexParameters, masked), NULL},
        {"mode", "uint32_t", offsetof(RedwoodIndexParameters, mode), NULL},
        {"fill_bits", "uint64_t", offsetof(RedwoodIndexParameters, fill_bits), NULL},
        {"fill_float", "float", offsetof(RedwoodIndexParameters, fill_float), NULL},
    };
    static const size_t inputs[] = {1, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodIndexParameters), REDWOOD_ALIGNOF(RedwoodIndexParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 3, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(size_t)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_gather_masked_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
