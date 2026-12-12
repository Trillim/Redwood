#include "common.h"
#include <math.h>
#include <arm_neon.h>

#if defined(__APPLE__) && defined(__aarch64__)
/* AArch64 NEON is baseline; the macOS catalog does not read CPU feature flags. */
#define REDWOOD_NEON_REQUIRED UINT64_C(0)
#else
#define REDWOOD_NEON_REQUIRED REDWOOD_CAP_NEON
#endif


typedef struct {
    size_t tokens;
    size_t width;
    uint32_t input_dtype;
} QuantizeParameters;

typedef struct {
    int8_t *codes;
    float *scales;
    const void *input;
    const QuantizeParameters *parameters;
    const RedwoodKernelContext *context;
    size_t rows_per_tile;
} QuantizeTask;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const QuantizeParameters *p = parameters;
    inputs[0] = outputs[0] = outputs[1] = *scratch = 0;
    size_t bytes = redwood_itemsize(p->input_dtype);
    if (!redwood_float(p->input_dtype) || (p->tokens && !p->width) ||
        p->tokens > SIZE_MAX / sizeof(float) ||
        (p->width && p->tokens > SIZE_MAX / bytes / p->width)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width * bytes;
    outputs[0] = p->tokens * p->width;
    outputs[1] = p->tokens * sizeof(float);
    return REDWOOD_OK;
}

static inline float32x4_t load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline int32x4_t round4(float32x4_t values, float32x4_t scale) {
    /* The per-row scale bounds the rounded magnitude by 127. */
    return vcvtnq_s32_f32(vmulq_f32(values, scale));
}

static RedwoodStatus quantize_row(const QuantizeTask *task, size_t row) {
    const QuantizeParameters *p = task->parameters;
    size_t start = row * p->width;
    size_t column = 0;
    float maximum = 1e-5f;
    if (p->input_dtype == REDWOOD_BF16 || p->input_dtype == REDWOOD_FP16) {
        /* Positive half and bfloat encodings have unsigned integer order. */
        uint16x8_t peak = vdupq_n_u16(0);
        const uint16_t *bits = (const uint16_t *)task->input + start;
        uint16x8_t peak1 = peak, peak2 = peak, peak3 = peak;
        uint16x8_t mask = vdupq_n_u16(0x7fff);
        for (; p->width - column >= 32; column += 32) {
            if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            peak = vmaxq_u16(peak, vandq_u16(vld1q_u16(bits + column), mask));
            peak1 = vmaxq_u16(peak1, vandq_u16(vld1q_u16(bits + column + 8), mask));
            peak2 = vmaxq_u16(peak2, vandq_u16(vld1q_u16(bits + column + 16), mask));
            peak3 = vmaxq_u16(peak3, vandq_u16(vld1q_u16(bits + column + 24), mask));
        }
        peak = vmaxq_u16(vmaxq_u16(peak, peak1), vmaxq_u16(peak2, peak3));
        for (; p->width - column >= 8; column += 8) {
            if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            peak = vmaxq_u16(peak, vandq_u16(vld1q_u16(bits + column), mask));
        }
        uint16_t largest = vmaxvq_u16(peak);
        float value = redwood_load(&largest, 0, p->input_dtype).f;
        if (!isfinite(value)) {
            return REDWOOD_ERROR;
        }
        maximum = fmaxf(maximum, value);
    } else {
        float32x4_t peak = vdupq_n_f32(maximum);
        for (; p->width - column >= 4; column += 4) {
            if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            peak = vmaxq_f32(peak, vabsq_f32(load4(task->input, start + column, p->input_dtype)));
        }
        maximum = vmaxvq_f32(peak);
        if (!isfinite(maximum)) {
            return REDWOOD_ERROR;
        }
    }
    for (; column < p->width; ++column) {
        float value = redwood_load(task->input, start + column, p->input_dtype).f;
        if (!isfinite(value)) {
            return REDWOOD_ERROR;
        }
        maximum = fmaxf(maximum, fabsf(value));
    }
    float scale = 127.0f / maximum;
    task->scales[row] = scale;
    float32x4_t multiplier = vdupq_n_f32(scale);
    uint32_t dtype = p->input_dtype;
    const void *input = task->input;
    int8_t *codes = task->codes;
    column = 0;
    for (; p->width - column >= 16; column += 16) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int32x4_t a = round4(load4(input, start + column, dtype), multiplier);
        int32x4_t b = round4(load4(input, start + column + 4, dtype), multiplier);
        int32x4_t c = round4(load4(input, start + column + 8, dtype), multiplier);
        int32x4_t d = round4(load4(input, start + column + 12, dtype), multiplier);
        int16x8_t low = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
        int16x8_t high = vcombine_s16(vmovn_s32(c), vmovn_s32(d));
        vst1q_s8(codes + start + column, vcombine_s8(vmovn_s16(low), vmovn_s16(high)));
    }
    for (; column < p->width; ++column) {
        float value = redwood_load(task->input, start + column, p->input_dtype).f * scale;
        float magnitude = fminf(fabsf(value), 127.0f);
        int32_t code = (int32_t)magnitude;
        float fraction = magnitude - (float)code;
        if (fraction > 0.5f || (fraction == 0.5f && (code & 1))) {
            ++code;
        }
        task->codes[start + column] = (int8_t)(value < 0 ? -code : code);
    }
    return REDWOOD_OK;
}

static RedwoodStatus quantize(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const QuantizeTask *task = opaque;
    size_t start = tile * task->rows_per_tile;
    size_t end = start + task->rows_per_tile;
    if (end > task->parameters->tokens) end = task->parameters->tokens;
    for (size_t row = start; row < end; ++row) {
        RedwoodStatus status = quantize_row(task, row);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_quantize_int8(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const QuantizeParameters *p = parameters;
    if (!p->tokens) return REDWOOD_OK;
    if (!p->width) return REDWOOD_ERROR;
    size_t grain = p->width < 4096 ? 4096 / p->width : 1;
    size_t tiles = p->tokens / grain + (p->tokens % grain != 0);
    QuantizeTask task = {outputs[0], outputs[1], inputs[0], p, context, grain};
    return tiles == 1 ? quantize(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, tiles, quantize, &task);
}

REDWOOD_KERNEL const char *redwood_neon_quantize_int8_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _quantize_int8 as bind\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(x)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_quantize_int8_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(QuantizeParameters, tokens), NULL},
        {"width", "size_t", offsetof(QuantizeParameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(QuantizeParameters, input_dtype), NULL}
    };
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(QuantizeParameters), REDWOOD_ALIGNOF(QuantizeParameters),
        3, fields, 1, 2, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_quantize_int8_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_NEON_REQUIRED | REDWOOD_CAP_LIBM};
    return &capabilities;
}
