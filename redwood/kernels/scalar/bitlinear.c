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

static inline float redwood_round_even(float value) {
    float magnitude = fabsf(value);
    int32_t code = (int32_t)magnitude;
    float fraction = magnitude - (float)code;
    if (fraction > 0.5f || (fraction == 0.5f && (code & 1))) {
        ++code;
    }
    return value < 0.0f ? -(float)code : (float)code;
}

typedef struct {
    size_t tokens;
    size_t width;
    size_t outputs;
} RedwoodBitLinearParameters;

typedef struct {
    float *output;
    const float *input;
    const uint8_t *weight;
    uint8_t *scratch;
    const RedwoodBitLinearParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodScalarBitLinearTask;

static inline RedwoodStatus redwood_bitlinear_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodBitLinearParameters *p = (const RedwoodBitLinearParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if (p->tokens == 0 || p->outputs == 0) {
        return REDWOOD_OK;
    }
    if (p->width == 0 || p->width > INT64_MAX / 127 || p->width > SIZE_MAX - 8 ||
        p->tokens > SIZE_MAX / sizeof(float) / p->width || p->tokens > SIZE_MAX / sizeof(float) / p->outputs ||
        p->tokens > SIZE_MAX / (p->width + 8) ||
        !redwood_payload_size(p->outputs, p->width, REDWOOD_MAT_TERNARY, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width * sizeof(float);
    outputs[0] = p->tokens * p->outputs * sizeof(float);
    *scratch = p->tokens * (p->width + 8);
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_bitlinear_quantize_scalar(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const RedwoodScalarBitLinearTask *task = (const RedwoodScalarBitLinearTask *)opaque;
    const RedwoodBitLinearParameters *p = task->parameters;
    const float *source = task->input + row * p->width;
    uint8_t *storage = task->scratch + row * (p->width + 8);
    float maximum = 1e-5f;
    for (size_t column = 0; column < p->width; ++column) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        if (!isfinite(source[column])) {
            return REDWOOD_ERROR;
        }
        maximum = fmaxf(maximum, fabsf(source[column]));
    }
    float multiplier = 127.0f / maximum;
    float scale = 1.0f / multiplier;
    for (size_t column = 0; column < p->width; ++column) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float value = fminf(127.0f, fmaxf(-128.0f, source[column] * multiplier));
        int8_t code = (int8_t)redwood_round_even(value);
        memcpy(storage + column, &code, 1);
    }
    memcpy(storage + p->width, &scale, sizeof(scale));
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_bitlinear_project_scalar(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodScalarBitLinearTask *task = (const RedwoodScalarBitLinearTask *)opaque;
    const RedwoodBitLinearParameters *p = task->parameters;
    size_t tiles = p->outputs / 32 + (p->outputs % 32 != 0);
    size_t row = index / tiles;
    size_t begin = (index % tiles) * 32;
    size_t end = p->outputs - begin < 32 ? p->outputs : begin + 32;
    size_t packed_row = (p->width / 128 + (p->width % 128 != 0)) * 32;
    const uint8_t *storage = task->scratch + row * (p->width + 8);
    const int8_t *input = (const int8_t *)storage;
    float scale, gamma;
    memcpy(&scale, storage + p->width, sizeof(scale));
    memcpy(&gamma, task->weight + p->outputs * packed_row, sizeof(gamma));
    for (size_t column = begin; column < end; ++column) {
        int64_t sum = 0;
        size_t k = 0;
        for (; p->width - k >= 128; k += 128) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const uint8_t *weight = task->weight + column * packed_row + (k / 128) * 32;
            const int8_t *codes = input + k;
            int32_t partial = 0;
            uint32_t invalid = 0;
            for (size_t i = 0; i < 32; ++i) {
                uint32_t packed = weight[i];
                invalid |= packed & (packed >> 1) & UINT32_C(0x55);
                partial += (int32_t)codes[i] * ((int32_t)(packed >> 6) - 1);
                partial += (int32_t)codes[i + 32] * ((int32_t)((packed >> 4) & 3) - 1);
                partial += (int32_t)codes[i + 64] * ((int32_t)((packed >> 2) & 3) - 1);
                partial += (int32_t)codes[i + 96] * ((int32_t)(packed & 3) - 1);
            }
            if (invalid != 0) {
                return REDWOOD_ERROR;
            }
            sum += partial;
        }
        for (; k < p->width; ++k) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            uint8_t packed = task->weight[column * packed_row + (k / 128) * 32 + k % 32];
            int32_t code = (packed >> (6 - ((k % 128) / 32) * 2)) & 3;
            if (code == 3) {
                return REDWOOD_ERROR;
            }
            sum += (int64_t)input[k] * (code - 1);
        }
        task->output[row * p->outputs + column] = (float)sum * scale * gamma;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_bitlinear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodBitLinearParameters *p = (const RedwoodBitLinearParameters *)parameters;
    if (p->tokens == 0 || p->outputs == 0) {
        return REDWOOD_OK;
    }
    RedwoodScalarBitLinearTask task = {(float *)outputs[0], (const float *)inputs[0],
        (const uint8_t *)inputs[1], (uint8_t *)scratch, p, context};
    RedwoodStatus status = context->thread_pool->run(context->thread_pool->context,
        p->tokens, redwood_bitlinear_quantize_scalar, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    size_t columns = p->outputs / 32 + (p->outputs % 32 != 0);
    return context->thread_pool->run(context->thread_pool->context,
        p->tokens * columns, redwood_bitlinear_project_scalar, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_bitlinear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _bitlinear as bind\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (BitLinear(x, weight),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_bitlinear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(RedwoodBitLinearParameters, tokens), NULL},
        {"width", "size_t", offsetof(RedwoodBitLinearParameters, width), NULL},
        {"outputs", "size_t", offsetof(RedwoodBitLinearParameters, outputs), NULL}
    };
    static const size_t inputs[] = {4, 1};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodBitLinearParameters), REDWOOD_ALIGNOF(RedwoodBitLinearParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1,
        redwood_bitlinear_requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_bitlinear_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
