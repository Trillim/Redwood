#include "common.h"
#include <math.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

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

typedef enum {
    REDWOOD_ADD, REDWOOD_SUB, REDWOOD_MUL, REDWOOD_DIV,
    REDWOOD_FLOOR_DIV, REDWOOD_MOD, REDWOOD_EXP, REDWOOD_LOG,
    REDWOOD_SQRT, REDWOOD_SIN, REDWOOD_COS, REDWOOD_ERF
} RedwoodElementwiseOperation;

static inline RedwoodStatus redwood_binary_value(
    RedwoodElementwiseOperation operation, RedwoodValue a, RedwoodValue b,
    uint32_t dtype, RedwoodValue *result
) {
    if (redwood_float(dtype)) {
        switch (operation) {
        case REDWOOD_ADD: result->f = a.f + b.f; break;
        case REDWOOD_SUB: result->f = a.f - b.f; break;
        case REDWOOD_MUL: result->f = a.f * b.f; break;
        case REDWOOD_DIV: result->f = a.f / b.f; break;
        default: return REDWOOD_ERROR;
        }
    } else {
        switch (operation) {
        case REDWOOD_ADD: result->u = a.u + b.u; break;
        case REDWOOD_SUB: result->u = a.u - b.u; break;
        case REDWOOD_MUL: result->u = a.u * b.u; break;
        case REDWOOD_FLOOR_DIV: case REDWOOD_MOD:
            if (b.u == 0) {
                return REDWOOD_ERROR;
            }
            if (redwood_unsigned(dtype)) {
                result->u = operation == REDWOOD_MOD ? a.u % b.u : a.u / b.u;
            } else if (a.i == INT64_MIN && b.i == -1) {
                result->i = operation == REDWOOD_MOD ? 0 : INT64_MIN;
            } else {
                int64_t quotient = a.i / b.i;
                int64_t remainder = a.i % b.i;
                if (remainder != 0 && (remainder < 0) != (b.i < 0)) {
                    --quotient;
                    remainder += b.i;
                }
                result->i = operation == REDWOOD_MOD ? remainder : quotient;
            }
            break;
        default: return REDWOOD_ERROR;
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
    const void *const *inputs;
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

static bool shape_matches(size_t rank, const size_t *shape, size_t count) {
    if (rank && !shape) {
        return false;
    }
    for (size_t axis = 0; axis < rank; ++axis) {
        if (!shape[axis]) {
            return !count;
        }
        if (count % shape[axis]) {
            return false;
        }
        count /= shape[axis];
    }
    return count == 1;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodIndexParameters *p = parameters;
    inputs[1] = outputs[0] = *scratch = 0;
    size_t indices, indexed_span, slice_span;
    if (p->masked != 0 || p->mode > 1 ||
        !redwood_payload_size(p->storage_rows, p->storage_columns, p->dtype, &inputs[0]) ||
        !redwood_payload_size(p->output_rows, p->output_columns, p->dtype, &outputs[0]) ||
        p->output_rows * p->output_columns != p->count ||
        !shape_matches(p->index_rank, p->index_shape, p->items) ||
        !shape_matches(p->slice_rank, p->slice_shape, p->slice_size) ||
        (p->slice_size && p->items > SIZE_MAX / p->slice_size) ||
        (p->coordinates && !p->output_indexed_strides) ||
        !redwood_span(p->index_rank, p->index_shape, p->index_strides, &indices) ||
        !redwood_span(p->coordinates, p->indexed_shape, p->indexed_strides, &indexed_span) ||
        !redwood_span(p->slice_rank, p->slice_shape, p->slice_strides, &slice_span)) {
        return REDWOOD_ERROR;
    }
    size_t capacity = p->storage_rows * p->storage_columns;
    if (indexed_span && slice_span &&
        (indexed_span > capacity || slice_span - 1 > capacity - indexed_span)) {
        return REDWOOD_ERROR;
    }
    if (p->items && p->coordinates) {
        if (p->coordinate_stride && p->coordinates - 1 > (SIZE_MAX - indices) / p->coordinate_stride) {
            return REDWOOD_ERROR;
        }
        indices += (p->coordinates - 1) * p->coordinate_stride;
        if (indices > SIZE_MAX / sizeof(int64_t)) {
            return REDWOOD_ERROR;
        }
        inputs[1] = indices * sizeof(int64_t);
    }
    size_t count = p->slice_size;
    for (size_t axis = p->coordinates; axis-- > 0;) {
        size_t extent = p->indexed_shape[axis];
        if ((extent > 1 && p->output_indexed_strides[axis] != count) ||
            (extent && count > SIZE_MAX / extent)) {
            return REDWOOD_ERROR;
        }
        count *= extent;
    }
    size_t bytes = redwood_itemsize(p->dtype), values;
    if (count != p->count || !bytes ||
        !shape_matches(p->values_rank, p->values_shape, p->items * p->slice_size) ||
        !redwood_span(p->values_rank, p->values_shape, p->values_strides, &values) ||
        values > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    inputs[2] = values * bytes;
    if (p->mode == 0 && p->items) {
        size_t table;
        if (!redwood_index_table_size(p->items, &table)) {
            return REDWOOD_ERROR;
        }
        *scratch = table * sizeof(size_t);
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
        if (((const uint8_t *)task->inputs[3])[index] == 0) {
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

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const RedwoodIndexParameters *p = parameters;
    return output == 0 && input == 0 && (p == NULL || redwood_itemsize(p->dtype) != 0);
}

static bool raw_copy_dtype(uint32_t dtype) {
    /* Bool and low precision stores canonicalize their encodings. */
    return dtype > REDWOOD_BOOL && dtype != REDWOOD_FP16 && dtype != REDWOOD_BF16 &&
        redwood_itemsize(dtype) != 0;
}

static RedwoodStatus copy_run(void *output, size_t destination, const void *input,
                             size_t source, size_t step, size_t count, uint32_t dtype,
                             const RedwoodKernelContext *context) {
    size_t bytes = redwood_itemsize(dtype);
    uint64_t pattern = 0;
    if (!count) {
        return REDWOOD_OK;
    }
    uintptr_t target_address = (uintptr_t)((uint8_t *)output + destination * bytes);
    uintptr_t source_address = (uintptr_t)((const uint8_t *)input + source * bytes);
    size_t target_bytes = count * bytes;
    size_t source_bytes = step == 0 ? bytes : target_bytes;
    bool disjoint = target_address <= source_address ?
        source_address - target_address >= target_bytes :
        target_address - source_address >= source_bytes;
    bool bulk_copy = step == 1 && raw_copy_dtype(dtype) && disjoint;
    bool broadcast = step == 0 && disjoint;
    if (step == 1 && raw_copy_dtype(dtype) && target_address == source_address) {
        return context->is_cancelled(context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
    }
    if (broadcast) {
        redwood_store(&pattern, 0, dtype, redwood_load(input, source, dtype));
    }
    for (size_t begin = 0; begin < count; begin += 4096) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t length = count - begin < 4096 ? count - begin : 4096;
        uint8_t *target = (uint8_t *)output + (destination + begin) * bytes;
        if (bulk_copy) {
            memcpy(target, (const uint8_t *)input + (source + begin) * bytes, length * bytes);
        } else if (broadcast && pattern == 0) {
            memset(target, 0, length * bytes);
        } else if (broadcast) {
            switch (bytes) {
            case 1:
                memset(target, ((const uint8_t *)&pattern)[0], length);
                break;
            case 2: {
                uint16_t value;
                memcpy(&value, &pattern, sizeof(value));
                for (size_t i = 0; i < length; ++i) {
                    memcpy(target + i * 2, &value, sizeof(value));
                }
                break;
            }
            case 4: {
                uint32_t value;
                memcpy(&value, &pattern, sizeof(value));
                for (size_t i = 0; i < length; ++i) {
                    memcpy(target + i * 4, &value, sizeof(value));
                }
                break;
            }
            case 8:
                for (size_t i = 0; i < length; ++i) {
                    memcpy(target + i * 8, &pattern, sizeof(pattern));
                }
                break;
            default:
                return REDWOOD_ERROR;
            }
        } else if (dtype == REDWOOD_FP32 || dtype == REDWOOD_UINT32 || dtype == REDWOOD_INT32) {
            const uint8_t *from = (const uint8_t *)input + (source + begin * step) * 4;
            size_t i = 0;
#ifdef __ARM_NEON
            if (step == 3) {
                uintptr_t from_address = (uintptr_t)from;
                uintptr_t to_address = (uintptr_t)target;
                const size_t span = (length - 1) * 12 + sizeof(uint32_t);
                const bool nonoverlap = from_address <= to_address ?
                    to_address - from_address >= span : from_address - to_address >= length * 4;
                if (nonoverlap) {
                    /* A deinterleaved load also reads the two neighboring streams. */
                    for (; length - i >= 5; i += 4) {
                        uint32x4x3_t values = vld3q_u32((const uint32_t *)(from + i * 12));
                        vst1q_u32((uint32_t *)(target + i * 4), values.val[0]);
                    }
                }
            }
#endif
            for (; i < length; ++i) {
                uint32_t bits;
                memcpy(&bits, from + i * step * 4, sizeof(bits));
                memcpy(target + i * 4, &bits, sizeof(bits));
            }
        } else {
            for (size_t i = 0; i < length; ++i) {
                RedwoodValue value = redwood_load(input, source + (begin + i) * step, dtype);
                redwood_store(output, destination + begin + i, dtype, value);
            }
        }
    }
    return REDWOOD_OK;
}

static bool initial_layout(const RedwoodIndexParameters *p, bool *uniform) {
    *uniform = true;
    bool contiguous = redwood_contiguous(p->slice_rank, p->slice_shape, p->slice_strides);
    size_t count = p->slice_size;
    for (size_t axis = 0; axis < p->slice_rank; ++axis) {
        if (p->slice_shape[axis] > 1 && p->slice_strides[axis] != 0) {
            *uniform = false;
        }
    }
    for (size_t axis = p->coordinates; axis > 0; --axis) {
        size_t i = axis - 1;
        if (p->indexed_shape[i] > 1) {
            if (p->indexed_strides[i] != 0) {
                *uniform = false;
            }
            if (p->indexed_strides[i] != count) {
                contiguous = false;
            }
        }
        if (p->indexed_shape[i] && count > SIZE_MAX / p->indexed_shape[i]) {
            return false;
        }
        count *= p->indexed_shape[i];
    }
    return count == p->count && (*uniform || contiguous);
}

typedef struct {
    void *output;
    const RedwoodIndexTask *task;
} ReplaceTask;

static bool disjoint(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    uintptr_t first = (uintptr_t)a, second = (uintptr_t)b;
    return first <= second ? second - first >= a_bytes : first - second >= b_bytes;
}

static bool parallel_replace(const void *output, const RedwoodIndexTask *task) {
    const RedwoodIndexParameters *p = task->parameters;
    size_t bytes = redwood_itemsize(p->dtype), count = p->slice_size;
    if (p->masked || p->mode || !bytes || !p->items || !p->slice_size || p->count < 32768 ||
        p->items > SIZE_MAX / p->slice_size) {
        return false;
    }
    if (p->items == 1 && p->slice_size < p->count && p->slice_size <= 65536 / bytes &&
        redwood_contiguous(p->values_rank, p->values_shape, p->values_strides)) {
        return false;
    }
    for (size_t axis = p->coordinates; axis-- > 0;) {
        if (p->indexed_shape[axis] > 1 && p->output_indexed_strides[axis] != count) {
            return false;
        }
        if (p->indexed_shape[axis] && count > SIZE_MAX / p->indexed_shape[axis]) {
            return false;
        }
        count *= p->indexed_shape[axis];
    }
    size_t values, indices;
    if (count != p->count || count > SIZE_MAX / bytes ||
        !redwood_span(p->values_rank, p->values_shape, p->values_strides, &values) ||
        values > SIZE_MAX / bytes ||
        !redwood_span(p->index_rank, p->index_shape, p->index_strides, &indices)) {
        return false;
    }
    if (p->coordinates) {
        if (p->coordinate_stride && p->coordinates - 1 > (SIZE_MAX - indices) / p->coordinate_stride) {
            return false;
        }
        indices += (p->coordinates - 1) * p->coordinate_stride;
    } else {
        indices = 0;
    }
    return indices <= SIZE_MAX / sizeof(int64_t) &&
        disjoint(output, count * bytes, task->inputs[1], indices * sizeof(int64_t)) &&
        disjoint(output, count * bytes, task->inputs[2], values * bytes);
}

enum { INITIAL_TILE = 32768 };

typedef struct {
    void *output;
    const RedwoodIndexTask *task;
    size_t stride;
} InitialTask;

static RedwoodStatus initialize_tile(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const InitialTask *copy = opaque;
    const RedwoodIndexTask *task = copy->task;
    const RedwoodIndexParameters *p = task->parameters;
    size_t first = tile * INITIAL_TILE;
    size_t count = p->count - first < INITIAL_TILE ? p->count - first : INITIAL_TILE;
    return copy_run(copy->output, first, task->inputs[0], first * copy->stride, copy->stride,
                    count, p->dtype, task->context);
}

static RedwoodStatus replace_tile(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const ReplaceTask *copy = opaque;
    const RedwoodIndexTask *task = copy->task;
    const RedwoodIndexParameters *p = task->parameters;
    size_t first = tile * 1024, count = p->items * p->slice_size;
    size_t end = count - first < 1024 ? count : first + 1024;
    size_t width = p->values_rank ? p->values_shape[p->values_rank - 1] : 1;
    size_t step = p->values_rank ? p->values_strides[p->values_rank - 1] : 0;
    while (first < end) {
        size_t item = first / p->slice_size, offset = first % p->slice_size;
        size_t source, destination, key;
        bool active;
        RedwoodStatus status = redwood_coordinates(task, item, &source, &destination, &key, &active);
        if (status != REDWOOD_OK) {
            return status;
        }
        size_t length = width - first % width;
        if (length > end - first) {
            length = end - first;
        }
        if (length > p->slice_size - offset) {
            length = p->slice_size - offset;
        }
        source = redwood_offset(first, p->values_rank, p->values_shape, p->values_strides);
        status = copy_run(copy->output, destination + offset, task->inputs[2], source,
                          step, length, p->dtype, task->context);
        if (status != REDWOOD_OK) {
            return status;
        }
        first += length;
    }
    return REDWOOD_OK;
}

static bool consecutive_replace(const RedwoodIndexTask *task, void *output,
                                size_t *destination, bool *interleaved) {
    const RedwoodIndexParameters *p = task->parameters;
    if (p->masked || p->mode || p->dtype != REDWOOD_FP32 || p->coordinates != 1 ||
        p->index_rank != 1 || p->index_strides[0] != 1 || p->items < 2 ||
        p->indexed_shape[0] < p->items || p->index_shape[0] != p->items ||
        p->slice_size == 0 || p->output_indexed_strides[0] != p->slice_size ||
        p->indexed_shape[0] != p->count / p->slice_size || p->count % p->slice_size != 0 ||
        p->count > SIZE_MAX / sizeof(float)) {
        return false;
    }
    size_t length = p->items * p->slice_size;
    *interleaved = false;
#ifdef __ARM_NEON
    *interleaved = p->items == 3 && p->values_rank == 2 && p->values_shape[0] == p->items &&
        p->values_shape[1] == p->slice_size && p->values_strides[0] == 1 &&
        p->values_strides[1] == p->items;
#endif
    if (!*interleaved && (!redwood_contiguous(p->values_rank, p->values_shape, p->values_strides) ||
        p->items > 4096)) {
        return false;
    }
    size_t span;
    if (!redwood_span(p->values_rank, p->values_shape, p->values_strides, &span) || span != length ||
        !disjoint(output, p->count * sizeof(float), task->inputs[2], length * sizeof(float)) ||
        !disjoint(output, p->count * sizeof(float), task->inputs[1], p->items * sizeof(int64_t))) {
        return false;
    }
    const uint8_t *indices = task->inputs[1];
    int64_t first;
    memcpy(&first, indices, sizeof(first));
    if (first < 0 || (uint64_t)first > p->indexed_shape[0] - p->items ||
        p->items - 1 > (uint64_t)INT64_MAX - (uint64_t)first) {
        return false;
    }
    for (size_t item = 1; item < p->items; ++item) {
        int64_t index;
        memcpy(&index, indices + item * sizeof(index), sizeof(index));
        if (index != first + (int64_t)item) {
            return false;
        }
    }
    *destination = (size_t)first * p->slice_size;
    return true;
}

#ifdef __ARM_NEON
static RedwoodStatus replace_interleaved_three(void *output, const void *input,
                                                size_t width, const RedwoodKernelContext *context) {
    const uint8_t *source = input;
    uint8_t *target = output;
    for (size_t first = 0; first < width;) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const size_t end = width - first > 1024 ? first + 1024 : width;
        for (; end - first >= 4; first += 4) {
            const uint32x4x3_t values = vld3q_u32((const uint32_t *)(source + first * 12));
            vst1q_u32((uint32_t *)(target + first * 4), values.val[0]);
            vst1q_u32((uint32_t *)(target + (width + first) * 4), values.val[1]);
            vst1q_u32((uint32_t *)(target + (2 * width + first) * 4), values.val[2]);
        }
        for (; first < end; ++first) {
            memcpy(target + first * 4, source + first * 12, 4);
            memcpy(target + (width + first) * 4, source + first * 12 + 4, 4);
            memcpy(target + (2 * width + first) * 4, source + first * 12 + 8, 4);
        }
    }
    return REDWOOD_OK;
}
#endif

REDWOOD_KERNEL RedwoodStatus redwood_scalar_scatter(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodIndexParameters *p = (const RedwoodIndexParameters *)parameters;
    RedwoodIndexTask task = {inputs, p, context};
    RedwoodStatus status;
    size_t destination;
    bool interleaved;
    bool consecutive = consecutive_replace(&task, outputs[0], &destination, &interleaved);
    bool parallel = !consecutive && parallel_replace(outputs[0], &task);
    /* Valid, distinct replacements cover every destination element. */
    bool full_replace = (parallel || consecutive) && p->items * p->slice_size == p->count;
    bool uniform;
    bool fast_initial = redwood_itemsize(p->dtype) != 0 && initial_layout(p, &uniform);
    if (!full_replace && outputs[0] != inputs[0] && p->slice_size != 0 && fast_initial) {
        size_t bytes = redwood_itemsize(p->dtype);
        const RedwoodThreadPool *pool = context->thread_pool;
        if (pool && pool->worker_count > 1 &&
            p->count >= 524288 / bytes && p->count <= SIZE_MAX / bytes &&
            disjoint(outputs[0], p->count * bytes, inputs[0], uniform ? bytes : p->count * bytes)) {
            InitialTask initialize = {outputs[0], &task, uniform ? 0 : 1};
            size_t tiles = p->count / INITIAL_TILE + (p->count % INITIAL_TILE != 0);
            status = pool->run(pool->context, tiles, initialize_tile, &initialize);
        } else {
            status = copy_run(outputs[0], 0, inputs[0], 0, uniform ? 0 : 1,
                              p->count, p->dtype, context);
        }
        if (status != REDWOOD_OK) {
            return status;
        }
    } else if (!full_replace && outputs[0] != inputs[0] && p->slice_size != 0) {
        for (size_t begin = 0; begin < p->count; begin += 1024) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
            for (size_t i = begin; i < end; ++i) {
                size_t source = redwood_offset(i / p->slice_size, p->coordinates, p->indexed_shape, p->indexed_strides) +
                    redwood_offset(i % p->slice_size, p->slice_rank, p->slice_shape, p->slice_strides);
                RedwoodValue value = redwood_load(inputs[0], source, p->dtype);
                redwood_store(outputs[0], i, p->dtype, value);
            }
        }
    }
    if (consecutive) {
#ifdef __ARM_NEON
        if (interleaved) {
            return replace_interleaved_three((uint8_t *)outputs[0] + destination * sizeof(float),
                                              inputs[2], p->slice_size, context);
        }
#endif
        return copy_run(outputs[0], destination, inputs[2], 0, 1,
                        p->items * p->slice_size, p->dtype, context);
    }
    size_t table_capacity = 0;
    size_t *table = (size_t *)scratch;
    if (p->mode == 0 && p->items != 0) {
        if (!redwood_index_table_size(p->items, &table_capacity)) {
            return REDWOOD_ERROR;
        }
        for (size_t begin = 0; begin < table_capacity; begin += 128) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = table_capacity - begin < 128 ? table_capacity - begin : 128;
            memset(table + begin, 255, count * sizeof(size_t));
        }
    }
    for (size_t item = 0; item < p->items; ++item) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t source, destination, key;
        bool active;
        status = redwood_coordinates(&task, item, &source, &destination, &key, &active);
        if (status != REDWOOD_OK) {
            return status;
        }
        if (!active) {
            continue;
        }
        if (p->mode == 0) {
            if (key == SIZE_MAX) {
                return REDWOOD_ERROR;
            }
            size_t slot = (key * (size_t)UINT64_C(0x9e3779b97f4a7c15)) & (table_capacity - 1);
            size_t probes = 0;
            while (table[slot] != SIZE_MAX) {
                if ((probes++ & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                if (table[slot] == key) {
                    return REDWOOD_ERROR;
                }
                slot = (slot + 1) & (table_capacity - 1);
            }
            table[slot] = key;
        }
        if (parallel) {
            continue;
        }
        if (p->mode == 0 && redwood_itemsize(p->dtype) != 0) {
            size_t first = item * p->slice_size;
            if (redwood_contiguous(p->values_rank, p->values_shape, p->values_strides)) {
                status = copy_run(outputs[0], destination, inputs[2], first, 1,
                                  p->slice_size, p->dtype, context);
                if (status != REDWOOD_OK) {
                    return status;
                }
                continue;
            }
            size_t width = p->values_rank ? p->values_shape[p->values_rank - 1] : 1;
            size_t step = p->values_rank ? p->values_strides[p->values_rank - 1] : 0;
            for (size_t i = 0; i < p->slice_size;) {
                size_t length = width - (first + i) % width;
                if (length > p->slice_size - i) {
                    length = p->slice_size - i;
                }
                size_t index = redwood_offset(first + i, p->values_rank, p->values_shape, p->values_strides);
                status = copy_run(outputs[0], destination + i, inputs[2], index, step,
                                  length, p->dtype, context);
                if (status != REDWOOD_OK) {
                    return status;
                }
                i += length;
            }
            continue;
        }
        for (size_t begin = 0; begin < p->slice_size; begin += 1024) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t end = p->slice_size - begin < 1024 ? p->slice_size : begin + 1024;
            for (size_t i = begin; i < end; ++i) {
                size_t index = redwood_offset(item * p->slice_size + i, p->values_rank, p->values_shape, p->values_strides);
                RedwoodValue value = redwood_load(inputs[2], index, p->dtype);
                if (p->mode != 0) {
                    RedwoodValue previous = redwood_load(outputs[0], destination + i, p->dtype);
                    status = redwood_binary_value(REDWOOD_ADD, previous, value, p->dtype, &value);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                }
                redwood_store(outputs[0], destination + i, p->dtype, value);
            }
        }
    }
    if (parallel) {
        size_t count = p->items * p->slice_size;
        ReplaceTask copy = {outputs[0], &task};
        return context->thread_pool->run(context->thread_pool->context,
            count / 1024 + (count % 1024 != 0), replace_tile, &copy);
    }
    if (p->count == 0 || redwood_itemsize(p->dtype) != 0) {
        return REDWOOD_OK;
    }
    return redwood_encode_quant((const float *)scratch, p->output_rows, p->output_columns, p->dtype, outputs[0], context);
}

REDWOOD_KERNEL const char *redwood_scalar_scatter_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _scatter as bind\n"
           "physical_inputs = ('x', 'indices', 'values')\n"
           "def pattern(x: Tensor, indices: Tensor, values: Tensor, *, mode: str = \"replace\") -> tuple[Tensor, ...]:\n"
           "    return (Scatter(x, indices=indices, values=values, mode=mode),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_scatter_parameters(void) {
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
        sizeof(fields) / sizeof(fields[0]), fields, 3, 1, requirements, can_alias, inputs, outputs, REDWOOD_ALIGNOF(size_t)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_scatter_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
