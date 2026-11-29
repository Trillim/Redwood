#include "common.h"
#include <math.h>
#include <arm_neon.h>

typedef struct {
    size_t count;
    uint32_t dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->dtype) || p->count > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * redwood_itemsize(p->dtype);
    outputs[0] = p->count * redwood_itemsize(p->dtype);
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


static float apply(float value, uint32_t dtype) {
    float e = round_dtype(expf(-fabsf(value)), dtype);
    float added = round_dtype(e + 1.0f, dtype);
    float logarithm = round_dtype(logf(added), dtype);
    float positive = value >= 0.0f ? value : 0.0f;
    return round_dtype(positive + logarithm, dtype);
}

static float32x4_t exp4(float32x4_t x) {
    if (vminvq_u32(vandq_u32(vcgeq_f32(x, vdupq_n_f32(-87.0f)),
                              vcleq_f32(x, vdupq_n_f32(0.0f)))) != UINT32_MAX) {
        float lanes[4];
        vst1q_f32(lanes, x);
        for (size_t lane = 0; lane < 4; ++lane) {
            lanes[lane] = expf(lanes[lane]);
        }
        return vld1q_f32(lanes);
    }
    /* Cody-Waite reduction leaves |r| <= log(2)/2 for the degree-seven series. */
    int32x4_t power = vcvtnq_s32_f32(vmulq_n_f32(x, 1.4426950408889634f));
    float32x4_t integer = vcvtq_f32_s32(power);
    float32x4_t r = vfmaq_n_f32(x, integer, -0.693145751953125f);
    r = vfmaq_n_f32(r, integer, -1.428606765330187e-6f);
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t exponent = vshlq_n_s32(vaddq_s32(power, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exponent));
}


static float32x4_t log_unit4(float32x4_t value) {
    /* log(y) = 2 * atanh((y-1)/(y+1)); here 1 <= y <= 2. */
    float32x4_t z = vdivq_f32(vsubq_f32(value, vdupq_n_f32(1.0f)),
                              vaddq_f32(value, vdupq_n_f32(1.0f)));
    float32x4_t square = vmulq_f32(z, z);
    float32x4_t p = vdupq_n_f32(1.0f / 15.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 13.0f), p, square);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 11.0f), p, square);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 9.0f), p, square);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 7.0f), p, square);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 5.0f), p, square);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f), p, square);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, square);
    return vmulq_f32(vmulq_n_f32(z, 2.0f), p);
}

static float32x4_t apply4(float32x4_t value) {
    /* Beyond |x|=17, FP32 1+exp(-|x|) rounds to one. */
    float32x4_t exponent = vmaxq_f32(vnegq_f32(vabsq_f32(value)), vdupq_n_f32(-17.0f));
    float32x4_t e = exp4(exponent);
    float32x4_t logarithm = log_unit4(vaddq_f32(e, vdupq_n_f32(1.0f)));
    float32x4_t positive = vbslq_f32(vcgeq_f32(value, vdupq_n_f32(0.0f)),
                                     value, vdupq_n_f32(0.0f));
    return vaddq_f32(positive, logarithm);
}

static RedwoodStatus activate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = p->count - begin < 1024 ? p->count : begin + 1024;
    size_t i = begin;
    if (p->dtype == REDWOOD_FP32) {
        for (; end - i >= 4; i += 4) {
            vst1q_f32((float *)task->output + i,
                       apply4(vld1q_f32((const float *)task->input + i)));
        }
    }
    for (; i < end; ++i) {
        RedwoodValue value = {.f = apply(redwood_load(task->input, i, p->dtype).f, p->dtype)};
        redwood_store(task->output, i, p->dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_activation_softplus(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs[0], inputs[0], p, context};
    size_t tiles = p->count / 1024 + (p->count % 1024 != 0);
    if (tiles == 1) {
        return activate(&task, 0, 0);
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, activate, &task);
}

REDWOOD_KERNEL const char *redwood_neon_activation_softplus_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype != x.dtype or output.shape != x.shape:\n"
           "        raise ValueError('Softplus requires native floating tensors')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('Softplus requires contiguous input')\n"
           "    return {'count': _product(x.shape), 'dtype': _native_dtype(x.dtype)}\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Softplus(x),)\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_activation_softplus_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}
    };
    static const size_t inputs[] = {1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 1, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_activation_softplus_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION,
#if defined(__APPLE__) && defined(__aarch64__)
        /* AArch64 NEON is baseline; macOS catalog hardware flags are unavailable. */
        REDWOOD_CAP_LIBM
#else
        REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM
#endif
    };
    return &capabilities;
}
