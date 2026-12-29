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
    size_t rank;
    const size_t *shape;
    const size_t *strides;
    size_t source_offset;
    size_t source_rows;
    size_t source_columns;
    size_t output_rows;
    size_t output_columns;
    uint32_t input_dtype;
    uint32_t output_dtype;
} RedwoodCastParameters;

typedef struct {
    void *output;
    const void *input;
    float *scratch;
    const RedwoodCastParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodCastTask;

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
        // Negate after conversion so adding 2^64 cannot round away the low bits.
        uint64_t magnitude = (uint64_t)fmodf(fabsf(input.f), 0x1p64f);
        output->u = input.f < 0.0f ? -magnitude : magnitude;
    } else {
        output->u = input.u;
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_cast_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodCastParameters *p = (const RedwoodCastParameters *)parameters;
    inputs[0] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if (p->count == 0) {
        return REDWOOD_OK;
    }
    size_t span;
    if (p->source_columns == 0 || p->output_columns == 0 ||
        p->source_rows > SIZE_MAX / p->source_columns ||
        p->output_rows > SIZE_MAX / p->output_columns ||
        p->count != p->output_rows * p->output_columns ||
        !redwood_span(p->rank, p->shape, p->strides, &span) ||
        !span || span > p->source_rows * p->source_columns ||
        p->source_offset > p->source_rows * p->source_columns - span ||
        !redwood_payload_size(p->source_rows, p->source_columns, p->input_dtype, &inputs[0]) ||
        !redwood_payload_size(p->output_rows, p->output_columns, p->output_dtype, &outputs[0])) {
        return REDWOOD_ERROR;
    }
    if (redwood_itemsize(p->output_dtype) == 0) {
        if (p->count > SIZE_MAX / sizeof(float)) {
            return REDWOOD_ERROR;
        }
        *scratch = p->count * sizeof(float);
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_cast_task(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodCastTask *task = (const RedwoodCastTask *)opaque;
    const RedwoodCastParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    // Contiguous inner runs only need one strided address calculation each.
    if (p->input_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        p->rank && p->strides[p->rank - 1] == 1 && p->shape[p->rank - 1] >= 4) {
        size_t width = p->shape[p->rank - 1];
        for (size_t i = begin; i < end;) {
            size_t count = width - i % width;
            if (count > end - i) count = end - i;
            size_t source = p->source_offset + redwood_offset(i, p->rank, p->shape, p->strides);
            memcpy((uint8_t *)task->output + i * sizeof(float),
                   (const uint8_t *)task->input + source * sizeof(float), count * sizeof(float));
            i += count;
        }
        return REDWOOD_OK;
    }
    for (size_t index = begin; index < end; ++index) {
        size_t source_index = p->source_offset + redwood_offset(index, p->rank, p->shape, p->strides);
        if (redwood_itemsize(p->output_dtype) == 0) {
            task->scratch[index] = redwood_read_float(task->input, source_index, p->input_dtype, p->source_rows, p->source_columns);
        } else {
            RedwoodValue input;
            uint32_t input_dtype = p->input_dtype;
            if (redwood_itemsize(input_dtype) == 0) {
                input.f = redwood_read_float(task->input, source_index, input_dtype, p->source_rows, p->source_columns);
                input_dtype = REDWOOD_FP32;
            } else {
                input = redwood_load(task->input, source_index, input_dtype);
            }
            RedwoodValue output;
            RedwoodStatus status = redwood_convert(input, input_dtype, p->output_dtype, &output);
            if (status != REDWOOD_OK) {
                return status;
            }
            redwood_store(task->output, index, p->output_dtype, output);
        }
    }
    return REDWOOD_OK;
}

enum { LAYOUT_ROWS = 8, LAYOUT_COLUMNS = 32, LAYOUT_CONTIGUOUS = 32768 };

typedef struct {
    RedwoodCastTask task;
    size_t rows, columns, stripe;
} RedwoodLayoutTask;

static bool dense_layout(const RedwoodCastParameters *p, size_t *rows, size_t *columns) {
    size_t span;
    if (redwood_contiguous(p->rank, p->shape, p->strides) &&
        redwood_span(p->rank, p->shape, p->strides, &span) && span == p->count) {
        *rows = 1;
        *columns = p->count;
        return true;
    }
    if (p->rank < 2) {
        return false;
    }
    /* Flatten the dense leading axes into the rows of a transposed matrix. */
    size_t outer_rank = p->rank - 1;
    *columns = p->shape[outer_rank];
    if (*columns < 2 || p->count % *columns != 0 ||
        !redwood_contiguous(outer_rank, p->shape, p->strides) ||
        !redwood_span(outer_rank, p->shape, p->strides, &span) ||
        span != p->count / *columns || p->strides[outer_rank] != span) {
        return false;
    }
    *rows = span;
    return true;
}

/* BF16 load/store preserves the payload and quiets signaling NaNs. */
static inline uint16_t quiet_bf16(uint16_t bits) {
    return bits | ((bits & 0x7fff) > 0x7f80 ? 0x40 : 0);
}

static RedwoodStatus reshape_dense(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodLayoutTask *layout = opaque;
    const RedwoodCastTask *task = &layout->task;
    uint8_t *output = task->output;
    const RedwoodCastParameters *p = task->parameters;
    size_t bytes = redwood_itemsize(p->input_dtype);
    const uint8_t *input = (const uint8_t *)task->input + p->source_offset * bytes;
    size_t first = tile * LAYOUT_CONTIGUOUS;
    size_t remaining = p->count - first;
    size_t length = remaining < LAYOUT_CONTIGUOUS ? remaining : LAYOUT_CONTIGUOUS;
    for (size_t offset = 0; offset < length;) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t begin = first + offset;
        size_t count = length - offset < 4096 ? length - offset : 4096;
        if (p->input_dtype == REDWOOD_FP32) {
            memcpy(output + begin * bytes, input + begin * bytes, count * bytes);
        } else {
            for (size_t i = begin; i < begin + count; ++i) {
                uint16_t bits;
                memcpy(&bits, input + i * sizeof(bits), sizeof(bits));
                bits = quiet_bf16(bits);
                memcpy(output + i * sizeof(bits), &bits, sizeof(bits));
            }
        }
        offset += count;
    }
    return REDWOOD_OK;
}

static RedwoodStatus reshape_transpose(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodLayoutTask *layout = opaque;
    const RedwoodCastTask *task = &layout->task;
    const RedwoodCastParameters *p = task->parameters;
    size_t rows = layout->rows, columns = layout->columns;
    size_t bytes = redwood_itemsize(p->input_dtype);
    const uint8_t *input = (const uint8_t *)task->input + p->source_offset * bytes;
    uint8_t *output = task->output;
    size_t first = tile * layout->stripe;
    size_t row_end = rows - first < layout->stripe ? rows : first + layout->stripe;
    for (size_t row = first; row < row_end;) {
        size_t height = row_end - row < LAYOUT_ROWS ? row_end - row : LAYOUT_ROWS;
        for (size_t column = 0; column < columns;) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t width = columns - column < LAYOUT_COLUMNS ? columns - column : LAYOUT_COLUMNS;
            if (p->input_dtype == REDWOOD_FP32) {
                uint32_t values[LAYOUT_COLUMNS][LAYOUT_ROWS];
                for (size_t c = 0; c < width; ++c) {
                    const uint8_t *source = input + ((column + c) * rows + row) * sizeof(uint32_t);
                    memcpy(values[c], source, height * sizeof(uint32_t));
                }
                for (size_t r = 0; r < height; ++r) {
                    uint8_t *target = output + ((row + r) * columns + column) * sizeof(uint32_t);
                    for (size_t c = 0; c < width; ++c) {
                        memcpy(target + c * sizeof(uint32_t), &values[c][r], sizeof(uint32_t));
                    }
                }
            } else {
                uint16_t values[LAYOUT_COLUMNS][LAYOUT_ROWS];
                for (size_t c = 0; c < width; ++c) {
                    const uint8_t *source = input + ((column + c) * rows + row) * sizeof(uint16_t);
                    memcpy(values[c], source, height * sizeof(uint16_t));
                }
                for (size_t r = 0; r < height; ++r) {
                    uint8_t *target = output + ((row + r) * columns + column) * sizeof(uint16_t);
                    for (size_t c = 0; c < width; ++c) {
                        uint16_t bits = quiet_bf16(values[c][r]);
                        memcpy(target + c * sizeof(bits), &bits, sizeof(bits));
                    }
                }
            }
            column += width;
        }
        row += height;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_reshape(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodCastParameters *p = (const RedwoodCastParameters *)parameters;
    RedwoodCastTask task = {outputs[0], inputs[0], (float *)scratch, p, context};
    size_t rows, columns;
    if (p->count >= 16 && p->input_dtype == p->output_dtype &&
        (p->input_dtype == REDWOOD_FP32 || p->input_dtype == REDWOOD_BF16) &&
        dense_layout(p, &rows, &columns)) {
        size_t stripe = p->count <= 4096 ? rows : LAYOUT_ROWS;
        /* Batch narrow transposes so a pool task covers about 1,024 elements. */
        if (p->count > 4096 && columns < 128) {
            stripe = (128 / columns) * LAYOUT_ROWS;
        }
        size_t work = rows == 1 ? p->count : rows;
        size_t step = rows == 1 ? LAYOUT_CONTIGUOUS : stripe;
        size_t tiles = work / step + (work % step != 0);
        RedwoodLayoutTask layout = {task, rows, columns, stripe};
        RedwoodTask operation = rows == 1 ? reshape_dense : reshape_transpose;
        if (tiles == 1) {
            return operation(&layout, 0, 0);
        }
        const RedwoodThreadPool *pool = context->thread_pool;
        return pool->run(pool->context, tiles, operation, &layout);
    }
    RedwoodStatus status = context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), redwood_cast_task, &task);
    if (status != REDWOOD_OK || p->count == 0 || redwood_itemsize(p->output_dtype) != 0) {
        return status;
    }
    return redwood_encode_quant((const float *)scratch, p->output_rows, p->output_columns,
        p->output_dtype, outputs[0], context);
}

REDWOOD_KERNEL const char *redwood_scalar_reshape_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _cast, _contiguous_strides\n"
           "def bind(c):\n"
           "    y = c.outputs[0]\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous output')\n"
           "    return _cast(c)\n"
           "physical_inputs = ('x',)\n"
           "def pattern(x: Tensor, *, shape) -> tuple[Tensor, ...]:\n"
           "    return (Reshape(x, shape),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_reshape_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodCastParameters, count), NULL},
        {"rank", "size_t", offsetof(RedwoodCastParameters, rank), NULL},
        {"shape", "size_t", offsetof(RedwoodCastParameters, shape), "rank"},
        {"strides", "size_t", offsetof(RedwoodCastParameters, strides), "rank"},
        {"source_offset", "size_t", offsetof(RedwoodCastParameters, source_offset), NULL},
        {"source_rows", "size_t", offsetof(RedwoodCastParameters, source_rows), NULL},
        {"source_columns", "size_t", offsetof(RedwoodCastParameters, source_columns), NULL},
        {"output_rows", "size_t", offsetof(RedwoodCastParameters, output_rows), NULL},
        {"output_columns", "size_t", offsetof(RedwoodCastParameters, output_columns), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodCastParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodCastParameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodCastParameters), REDWOOD_ALIGNOF(RedwoodCastParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 1, 1, redwood_cast_requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_reshape_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
