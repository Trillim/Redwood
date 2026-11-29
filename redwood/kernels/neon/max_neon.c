#include "common.h"
#include <math.h>
#include <arm_neon.h>

#if defined(__APPLE__) && defined(__aarch64__)
#define REDWOOD_NEON_REQUIRED UINT64_C(0)
#else
#define REDWOOD_NEON_REQUIRED REDWOOD_CAP_NEON
#endif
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

static inline RedwoodStatus redwood_convert(RedwoodValue input, uint32_t from, uint32_t to, RedwoodValue *output) {
    if (redwood_float(to)) {
        output->f = redwood_float(from) ? input.f :
            (redwood_unsigned(from) ? (float)input.u : (float)input.i);
    } else if (to == REDWOOD_BOOL) {
        output->u = redwood_float(from) ? input.f != 0.0f : input.u != 0;
    } else if (redwood_float(from)) {
        if (!isfinite(input.f)) {
            return REDWOOD_ERROR;
        }
        size_t bits = redwood_itemsize(to) * 8;
        long double modulus = ldexpl(1.0L, (int)bits);
        long double value = fmodl(truncl((long double)input.f), modulus);
        if (value < 0.0L) {
            value += modulus;
        }
        output->u = (uint64_t)value;
    } else {
        output->u = input.u;
    }
    return REDWOOD_OK;
}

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
    bool contiguous;
    size_t count;
    size_t block;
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
    if (!bytes || p->input_dtype > REDWOOD_MXFP4 ||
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
            !redwood_payload_size(p->storage_rows, p->storage_columns, p->input_dtype, &inputs[0])) {
            return REDWOOD_ERROR;
        }
    }
    return REDWOOD_OK;
}

static inline bool redwood_greater_equal(RedwoodValue a, RedwoodValue b, uint32_t dtype) {
    if (redwood_float(dtype)) {
        return a.f >= b.f;
    }
    return redwood_unsigned(dtype) ? a.u >= b.u : a.i >= b.i;
}

static size_t effective_count(const RedwoodReductionParameters *p) {
    if (!p->reduce_count) {
        return 0;
    }
    for (size_t axis = 0; axis < p->reduce_rank; ++axis) {
        if (p->reduce_shape[axis] > 1 && p->reduce_strides[axis] != 0) {
            return p->reduce_count;
        }
    }
    return 1;
}

static inline RedwoodStatus redwood_reduction_task(void *opaque, size_t output_index, size_t worker) {
    (void)worker;
    const RedwoodReductionTask *task = (const RedwoodReductionTask *)opaque;
    const RedwoodReductionParameters *p = task->parameters;
    size_t base = redwood_offset(output_index, p->output_rank, p->output_shape, p->output_strides);
    RedwoodValue accumulator;
    accumulator.u = 0;
    if (redwood_float(p->output_dtype)) {
        accumulator.f = 0.0f;
    }
    bool valid = false;
    uint32_t compare_dtype = redwood_itemsize(p->input_dtype) == 0 ? REDWOOD_FP32 : p->input_dtype;
    for (size_t start = 0; start < task->count;) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = task->count - start < 1024 ? task->count : start + 1024;
        for (size_t index = start; index < end; ++index) {
            size_t source = base + redwood_offset(index, p->reduce_rank, p->reduce_shape, p->reduce_strides);
            RedwoodValue value;
            if (redwood_itemsize(p->input_dtype) == 0) {
                value.f = redwood_read_float(task->input, source, p->input_dtype, p->storage_rows, p->storage_columns);
            } else {
                value = redwood_load(task->input, source, p->input_dtype);
            }
            if (!valid || !redwood_greater_equal(accumulator, value, compare_dtype)) {
                accumulator = value;
            }
            valid = true;
        }
        start = end;
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (valid) {
        RedwoodValue converted;
        RedwoodStatus status = redwood_convert(accumulator, compare_dtype, p->output_dtype, &converted);
        if (status != REDWOOD_OK) {
            return status;
        }
        accumulator = converted;
    }
    redwood_store(task->output, output_index, p->output_dtype, accumulator);
    return REDWOOD_OK;
}

static float native_float(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        float value;
        memcpy(&value, (const uint8_t *)data + index * sizeof(value), sizeof(value));
        return value;
    }
    uint16_t value;
    memcpy(&value, (const uint8_t *)data + index * sizeof(value), sizeof(value));
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(value);
    }
#if defined(__aarch64__) && defined(__FLT16_MANT_DIG__)
    if ((value & 0x7c00) != 0x7c00) {
        __extension__ _Float16 half;
        memcpy(&half, &value, sizeof(half));
        return (float)half;
    }
#endif
    return redwood_fp16(value);
}

static RedwoodStatus max_sequence(const RedwoodReductionTask *task, size_t index, size_t base) {
    const RedwoodReductionParameters *p = task->parameters;
    float maximum = task->count ? native_float(task->input, base, p->input_dtype) : 0.0f;
    for (size_t k = 1; k < task->count; ++k) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t offset = task->contiguous ? k : (p->reduce_rank == 1 ? k * p->reduce_strides[0] :
            redwood_offset(k, p->reduce_rank, p->reduce_shape, p->reduce_strides));
        float value = native_float(task->input, base + offset, p->input_dtype);
        maximum = maximum >= value ? maximum : value;
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    RedwoodValue result = {.f = maximum};
    redwood_store(task->output, index, p->output_dtype, result);
    return REDWOOD_OK;
}

static RedwoodStatus max_float(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodReductionTask *task = opaque;
    const RedwoodReductionParameters *p = task->parameters;
    size_t base = redwood_offset(index, p->output_rank, p->output_shape, p->output_strides);
    if (!task->contiguous || task->count < 4) {
        return max_sequence(task, index, base);
    }
    float maxima[4];
    unsigned has_nan = 0;
    for (size_t lane = 0; lane < 4; ++lane) {
        maxima[lane] = native_float(task->input, base + lane, p->input_dtype);
        has_nan |= isnan(maxima[lane]);
    }
    size_t k = 4;
    for (; task->count - k >= 4; k += 4) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t lane = 0; lane < 4; ++lane) {
            float value = native_float(task->input, base + k + lane, p->input_dtype);
            has_nan |= isnan(value);
            maxima[lane] = maxima[lane] >= value ? maxima[lane] : value;
        }
    }
    float maximum = maxima[0];
    for (size_t lane = 1; lane < 4; ++lane) {
        maximum = maximum >= maxima[lane] ? maximum : maxima[lane];
    }
    for (; k < task->count; ++k) {
        float value = native_float(task->input, base + k, p->input_dtype);
        has_nan |= isnan(value);
        maximum = maximum >= value ? maximum : value;
    }
    if (has_nan) {
        return max_sequence(task, index, base);
    }
    if (maximum == 0.0f) {
        for (size_t i = 0; i < task->count; ++i) {
            if ((i & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float value = native_float(task->input, base + i, p->input_dtype);
            if (value == 0.0f) {
                maximum = value;
                break;
            }
        }
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    RedwoodValue result = {.f = maximum};
    redwood_store(task->output, index, p->output_dtype, result);
    return REDWOOD_OK;
}

static RedwoodStatus max_columns(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodReductionTask *task = opaque;
    const RedwoodReductionParameters *p = task->parameters;
    size_t columns = p->output_shape[p->output_rank - 1];
    size_t tiles = columns / 64 + (columns % 64 != 0);
    size_t first = tile % tiles * 64;
    size_t count = columns - first < 64 ? columns - first : 64;
    size_t output = tile / tiles * columns + first;
    size_t base = redwood_offset(output, p->output_rank, p->output_shape, p->output_strides);
    float maxima[64];
    for (size_t lane = 0; lane < count; ++lane) {
        maxima[lane] = task->count ? native_float(task->input, base + lane, p->input_dtype) : 0.0f;
    }
    for (size_t k = 1; k < task->count; ++k) {
        if ((k & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t offset = p->reduce_rank == 1 ? k * p->reduce_strides[0] :
            redwood_offset(k, p->reduce_rank, p->reduce_shape, p->reduce_strides);
        for (size_t lane = 0; lane < count; ++lane) {
            float value = native_float(task->input, base + offset + lane, p->input_dtype);
            maxima[lane] = maxima[lane] >= value ? maxima[lane] : value;
        }
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    for (size_t lane = 0; lane < count; ++lane) {
        RedwoodValue result = {.f = maxima[lane]};
        redwood_store(task->output, output + lane, p->output_dtype, result);
    }
    return REDWOOD_OK;
}

static inline __attribute__((always_inline)) float32x4_t load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        float32x4_t value;
        memcpy(&value, (const uint8_t *)data + index * sizeof(float), sizeof(value));
        return value;
    }
    uint16x4_t value;
    memcpy(&value, (const uint8_t *)data + index * sizeof(uint16_t), sizeof(value));
    if (dtype == REDWOOD_BF16) {
        return vreinterpretq_f32_u32(vshll_n_u16(value, 16));
    }
    float32x4_t converted = vcvt_f32_f16(vreinterpret_f16_u16(value));
    uint16x4_t magnitude = vand_u16(value, vdup_n_u16(0x7fff));
    if (vmaxv_u16(magnitude) > 0x7c00) {
        /* Preserve signalling NaN payloads when promoting FP16 to FP32. */
        uint32x4_t bits = vmovl_u16(value);
        uint32x4_t sign = vshlq_n_u32(vandq_u32(bits, vdupq_n_u32(0x8000)), 16);
        uint32x4_t fraction = vshlq_n_u32(vandq_u32(bits, vdupq_n_u32(1023)), 13);
        uint32x4_t special = vorrq_u32(vorrq_u32(sign, fraction), vdupq_n_u32(0x7f800000));
        uint32x4_t nan = vcgtq_u32(vmovl_u16(magnitude), vdupq_n_u32(0x7c00));
        converted = vbslq_f32(nan, vreinterpretq_f32_u32(special), converted);
    }
    return converted;
}

static inline __attribute__((always_inline)) void store4(void *data, size_t index, uint32_t dtype, float32x4_t value) {
    if (dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)data + index * sizeof(float), &value, sizeof(value));
        return;
    }
    float values[4];
    vst1q_f32(values, value);
    for (size_t lane = 0; lane < 4; ++lane) {
        RedwoodValue result = {.f = values[lane]};
        redwood_store(data, index + lane, dtype, result);
    }
}

static RedwoodStatus max_row_neon(void *opaque, size_t index, size_t worker) {
    const RedwoodReductionTask *task = opaque;
    const RedwoodReductionParameters *p = task->parameters;
    if (!task->contiguous || task->count < 16) {
        return max_float(opaque, index, worker);
    }
    size_t base = redwood_offset(index, p->output_rank, p->output_shape, p->output_strides);
    float32x4_t m0 = load4(task->input, base + 0, p->input_dtype);
    uint32x4_t valid0 = vceqq_f32(m0, m0);
    float32x4_t m1 = load4(task->input, base + 4, p->input_dtype);
    uint32x4_t valid1 = vceqq_f32(m1, m1);
    float32x4_t m2 = load4(task->input, base + 8, p->input_dtype);
    uint32x4_t valid2 = vceqq_f32(m2, m2);
    float32x4_t m3 = load4(task->input, base + 12, p->input_dtype);
    uint32x4_t valid3 = vceqq_f32(m3, m3);
    size_t k = 16;
    for (; task->count - k >= 16; k += 16) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t v0 = load4(task->input, base + k + 0, p->input_dtype);
        valid0 = vandq_u32(valid0, vceqq_f32(v0, v0));
        m0 = vmaxq_f32(m0, v0);
        float32x4_t v1 = load4(task->input, base + k + 4, p->input_dtype);
        valid1 = vandq_u32(valid1, vceqq_f32(v1, v1));
        m1 = vmaxq_f32(m1, v1);
        float32x4_t v2 = load4(task->input, base + k + 8, p->input_dtype);
        valid2 = vandq_u32(valid2, vceqq_f32(v2, v2));
        m2 = vmaxq_f32(m2, v2);
        float32x4_t v3 = load4(task->input, base + k + 12, p->input_dtype);
        valid3 = vandq_u32(valid3, vceqq_f32(v3, v3));
        m3 = vmaxq_f32(m3, v3);
    }
    float32x4_t maximum = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    uint32x4_t valid = vandq_u32(vandq_u32(valid0, valid1), vandq_u32(valid2, valid3));
    for (; task->count - k >= 4; k += 4) {
        float32x4_t value = load4(task->input, base + k, p->input_dtype);
        valid = vandq_u32(valid, vceqq_f32(value, value));
        maximum = vmaxq_f32(maximum, value);
    }
    if (vminvq_u32(valid) != UINT32_MAX) {
        return max_sequence(task, index, base);
    }
    float result = vmaxvq_f32(maximum);
    for (; k < task->count; ++k) {
        float value = native_float(task->input, base + k, p->input_dtype);
        if (isnan(value)) {
            return max_sequence(task, index, base);
        }
        result = result >= value ? result : value;
    }
    if (result == 0.0f) {
        for (size_t i = 0; i < task->count; ++i) {
            if ((i & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float value = native_float(task->input, base + i, p->input_dtype);
            if (value == 0.0f) {
                result = value;
                break;
            }
        }
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    RedwoodValue value = {.f = result};
    redwood_store(task->output, index, p->output_dtype, value);
    return REDWOOD_OK;
}

static RedwoodStatus max_columns_neon(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodReductionTask *task = opaque;
    const RedwoodReductionParameters *p = task->parameters;
    size_t columns = p->output_shape[p->output_rank - 1];
    size_t tiles = columns / 64 + (columns % 64 != 0);
    size_t first = tile % tiles * 64;
    size_t count = columns - first < 64 ? columns - first : 64;
    if (count < 4) {
        return max_columns(opaque, tile, worker);
    }
    size_t output = tile / tiles * columns + first;
    size_t base = redwood_offset(output, p->output_rank, p->output_shape, p->output_strides);
    size_t lane = 0;
    for (; count - lane >= 32; lane += 32) {
        float32x4_t m0 = task->count ? load4(task->input, base + lane + 0, p->input_dtype) : vdupq_n_f32(0.0f);
        float32x4_t m1 = task->count ? load4(task->input, base + lane + 4, p->input_dtype) : vdupq_n_f32(0.0f);
        float32x4_t m2 = task->count ? load4(task->input, base + lane + 8, p->input_dtype) : vdupq_n_f32(0.0f);
        float32x4_t m3 = task->count ? load4(task->input, base + lane + 12, p->input_dtype) : vdupq_n_f32(0.0f);
        float32x4_t m4 = task->count ? load4(task->input, base + lane + 16, p->input_dtype) : vdupq_n_f32(0.0f);
        float32x4_t m5 = task->count ? load4(task->input, base + lane + 20, p->input_dtype) : vdupq_n_f32(0.0f);
        float32x4_t m6 = task->count ? load4(task->input, base + lane + 24, p->input_dtype) : vdupq_n_f32(0.0f);
        float32x4_t m7 = task->count ? load4(task->input, base + lane + 28, p->input_dtype) : vdupq_n_f32(0.0f);
        for (size_t k = 1; k < task->count; ++k) {
            if ((k & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t offset = p->reduce_rank == 1 ? k * p->reduce_strides[0] :
                redwood_offset(k, p->reduce_rank, p->reduce_shape, p->reduce_strides);
            float32x4_t v0 = load4(task->input, base + offset + lane + 0, p->input_dtype);
            m0 = vbslq_f32(vcgeq_f32(m0, v0), m0, v0);
            float32x4_t v1 = load4(task->input, base + offset + lane + 4, p->input_dtype);
            m1 = vbslq_f32(vcgeq_f32(m1, v1), m1, v1);
            float32x4_t v2 = load4(task->input, base + offset + lane + 8, p->input_dtype);
            m2 = vbslq_f32(vcgeq_f32(m2, v2), m2, v2);
            float32x4_t v3 = load4(task->input, base + offset + lane + 12, p->input_dtype);
            m3 = vbslq_f32(vcgeq_f32(m3, v3), m3, v3);
            float32x4_t v4 = load4(task->input, base + offset + lane + 16, p->input_dtype);
            m4 = vbslq_f32(vcgeq_f32(m4, v4), m4, v4);
            float32x4_t v5 = load4(task->input, base + offset + lane + 20, p->input_dtype);
            m5 = vbslq_f32(vcgeq_f32(m5, v5), m5, v5);
            float32x4_t v6 = load4(task->input, base + offset + lane + 24, p->input_dtype);
            m6 = vbslq_f32(vcgeq_f32(m6, v6), m6, v6);
            float32x4_t v7 = load4(task->input, base + offset + lane + 28, p->input_dtype);
            m7 = vbslq_f32(vcgeq_f32(m7, v7), m7, v7);
        }
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        store4(task->output, output + lane + 0, p->output_dtype, m0);
        store4(task->output, output + lane + 4, p->output_dtype, m1);
        store4(task->output, output + lane + 8, p->output_dtype, m2);
        store4(task->output, output + lane + 12, p->output_dtype, m3);
        store4(task->output, output + lane + 16, p->output_dtype, m4);
        store4(task->output, output + lane + 20, p->output_dtype, m5);
        store4(task->output, output + lane + 24, p->output_dtype, m6);
        store4(task->output, output + lane + 28, p->output_dtype, m7);
    }
    for (; count - lane >= 4; lane += 4) {
        float32x4_t maximum = task->count ? load4(task->input, base + lane, p->input_dtype) : vdupq_n_f32(0.0f);
        for (size_t k = 1; k < task->count; ++k) {
            if ((k & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t offset = p->reduce_rank == 1 ? k * p->reduce_strides[0] :
                redwood_offset(k, p->reduce_rank, p->reduce_shape, p->reduce_strides);
            float32x4_t value = load4(task->input, base + offset + lane, p->input_dtype);
            maximum = vbslq_f32(vcgeq_f32(maximum, value), maximum, value);
        }
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        store4(task->output, output + lane, p->output_dtype, maximum);
    }
    for (; lane < count; ++lane) {
        RedwoodStatus status = max_sequence(task, output + lane, base + lane);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus max_rows(void *opaque, size_t tile, size_t worker) {
    const RedwoodReductionTask *task = opaque;
    const RedwoodReductionParameters *p = task->parameters;
    size_t first = tile * task->block;
    size_t end = p->outputs - first < task->block ? p->outputs : first + task->block;
    for (size_t row = first; row < end; ++row) {
        RedwoodStatus status = max_row_neon(opaque, row, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_max_neon(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodReductionParameters *p = (const RedwoodReductionParameters *)parameters;
    RedwoodReductionTask task = {outputs[0], inputs[0], p, context,
        redwood_contiguous(p->reduce_rank, p->reduce_shape, p->reduce_strides), effective_count(p), 1};
    if (!p->outputs) {
        return REDWOOD_OK;
    }
    bool small = !task.count || p->outputs <= 8192 / task.count;
    RedwoodTask function = redwood_reduction_task;
    size_t tasks = p->outputs;
    if (redwood_float(p->input_dtype) && redwood_float(p->output_dtype)) {
        size_t block = task.count ? 16384 / task.count : 32;
        size_t workers = context->thread_pool->worker_count;
        size_t parallel = workers > 1 ? p->outputs / workers / 4 : 32;
        if (block > 32) {
            block = 32;
        }
        if (block > parallel) {
            block = parallel;
        }
        if (!block) {
            block = 1;
        }
        task.block = small ? p->outputs : block;
        tasks = p->outputs / task.block + (p->outputs % task.block != 0);
        function = max_rows;
        if (p->output_rank && p->output_strides[p->output_rank - 1] == 1) {
            size_t columns = p->output_shape[p->output_rank - 1];
            size_t tiles = columns / 64 + (columns % 64 != 0);
            tasks = p->outputs / columns * tiles;
            function = max_columns_neon;
        }
    }
    if (small) {
        for (size_t i = 0; i < tasks; ++i) {
            RedwoodStatus status = function(&task, i, 0);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return REDWOOD_OK;
    }
    return tasks == 1 ? function(&task, 0, 0)
                      : context->thread_pool->run(context->thread_pool->context, tasks, function, &task);
}

REDWOOD_KERNEL const char *redwood_neon_max_neon_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _bind_reduction as bind\n"
           "def pattern(x: Tensor, *, axes: tuple[int, ...], keepdims: bool = False) -> tuple[Tensor, ...]:\n"
           "    return (Max(x, axes=axes, keepdims=keepdims),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_max_neon_parameters(void) {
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
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodReductionParameters), REDWOOD_ALIGNOF(RedwoodReductionParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 1, 1,
        redwood_reduction_requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_max_neon_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_NEON_REQUIRED | REDWOOD_CAP_LIBM};
    return &capabilities;
}
