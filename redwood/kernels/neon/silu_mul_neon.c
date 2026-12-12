#include "common.h"
#include <arm_neon.h>
#include <math.h>
#if defined(__APPLE__)
#include <pthread.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
/* AArch64 NEON is baseline; the macOS catalog does not read CPU feature flags. */
#define REDWOOD_NEON_REQUIRED UINT64_C(0)
#else
#define REDWOOD_NEON_REQUIRED REDWOOD_CAP_NEON
#endif

typedef struct {
    size_t count;
    uint32_t input_dtype, output_dtype;
} RedwoodActivationParameters;

typedef struct {
    void *output;
    const void *gate;
    const void *up;
    const RedwoodActivationParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodActivationTask;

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

static inline void store4(void *data, size_t index, uint32_t dtype, float32x4_t value) {
    if (dtype == REDWOOD_FP32) {
        vst1q_f32((float *)data + index, value);
        return;
    }
    if (dtype == REDWOOD_FP16) {
        vst1_u16((uint16_t *)data + index, vreinterpret_u16_f16(vcvt_f16_f32(value)));
        return;
    }
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
    uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
    uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    rounded = vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded);
    vst1_u16((uint16_t *)data + index, vmovn_u32(rounded));
}

static inline float32x4_t exp_negative(float32x4_t x) {
    float32x4_t original = x;
    x = vmaxq_f32(vdupq_n_f32(-104.0f), vminq_f32(x, vdupq_n_f32(0)));
    float32x4_t n = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmaq_f32(r, n, vdupq_n_f32(0.00021219444005469058f));
    /* Range reduction bounds |r| by ln(2)/2 for the degree-seven polynomial. */
    float32x4_t value = vdupq_n_f32(1.0f / 5040.0f);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(0.5f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    int32x4_t exponent = vcvtq_s32_f32(n);
    int32x4_t low = vminq_s32(vaddq_s32(exponent, vdupq_n_s32(126)), vdupq_n_s32(0));
    int32x4_t high = vsubq_s32(exponent, low);
    float32x4_t main_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(high, vdupq_n_s32(127)), 23));
    float32x4_t tail_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(low, vdupq_n_s32(127)), 23));
    value = vmulq_f32(vmulq_f32(value, main_scale), tail_scale);
    return vbslq_f32(vceqq_f32(original, original), value, original);
}

static inline float32x4_t round4(float32x4_t value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) return vcvt_f32_f16(vcvt_f16_f32(value));
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
    uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
    uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    rounded = vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded);
    return vreinterpretq_f32_u32(vshlq_n_u32(rounded, 16));
}

static inline float round_scalar(float value, uint32_t dtype) {
    return dtype == REDWOOD_FP16 ? redwood_fp16(redwood_to_fp16(value)) : redwood_bf16(redwood_to_bf16(value));
}

static inline uint32x4_t rounding_sensitive(float32x4_t value, uint32_t dtype) {
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    if (dtype == REDWOOD_BF16) {
        uint32x4_t fraction = vandq_u32(bits, vdupq_n_u32(0xffff));
        return vcleq_u32(vsubq_u32(fraction, vdupq_n_u32(0x8000 - 16)), vdupq_n_u32(32));
    }
    uint32x4_t fraction = vandq_u32(bits, vdupq_n_u32(0x1fff));
    uint32x4_t tie = vcleq_u32(vsubq_u32(fraction, vdupq_n_u32(0x1000 - 16)), vdupq_n_u32(32));
    uint32x4_t subnormal = vcltq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x38800000));
    return vorrq_u32(tie, subnormal);
}

#if defined(__APPLE__)
static float bf16_silu[1u << 16];
static pthread_once_t silu_once = PTHREAD_ONCE_INIT;

/* BF16 has few enough values to tabulate the gate, including its intermediate rounding. */
static void initialize_silu(void) {
    for (unsigned i = 0; i <= UINT16_MAX; ++i) {
        float gate = redwood_bf16((uint16_t)i);
        float e = round_scalar(expf(-fabsf(gate)), REDWOOD_BF16);
        float denominator = round_scalar(1.0f + e, REDWOOD_BF16);
        float probability = gate >= 0.0f ? 1.0f / denominator : round_scalar(e / denominator, REDWOOD_BF16);
        bf16_silu[i] = gate * probability;
    }
}

static RedwoodStatus multiply_bf16(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodActivationTask *task = opaque;
    const uint16_t *gates = task->gate;
    size_t count = task->parameters->count;
    size_t i = tile * 4096;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (count - i > 4096) count = i + 4096;
    for (; count - i >= 4; i += 4) {
        float32x4_t gate = {bf16_silu[gates[i]], bf16_silu[gates[i + 1]],
                            bf16_silu[gates[i + 2]], bf16_silu[gates[i + 3]]};
        float32x4_t up = load4(task->up, i, REDWOOD_BF16);
        store4(task->output, i, task->parameters->output_dtype, vmulq_f32(gate, up));
    }
    for (; i < count; ++i) {
        float value = bf16_silu[gates[i]] * redwood_load(task->up, i, REDWOOD_BF16).f;
        redwood_store(task->output, i, task->parameters->output_dtype, (RedwoodValue){.f = value});
    }
    return REDWOOD_OK;
}
#endif

static inline RedwoodStatus redwood_activation_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                            size_t *scratch) {
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    size_t bytes = redwood_itemsize(p->input_dtype), output_bytes = redwood_itemsize(p->output_dtype);
    if ((p->input_dtype != REDWOOD_FP32 && p->input_dtype != REDWOOD_BF16 && p->input_dtype != REDWOOD_FP16) ||
        (p->output_dtype != REDWOOD_FP32 && p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP16) ||
        p->count > SIZE_MAX / bytes || p->count > SIZE_MAX / output_bytes) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * bytes;
    inputs[1] = inputs[0];
    outputs[0] = p->count * output_bytes;
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_activation_task_neon(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodActivationTask *task = (const RedwoodActivationTask *)opaque;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 4096;
    size_t end = task->parameters->count - begin < 4096 ? task->parameters->count : begin + 4096;
    size_t i = begin;
    for (; end - i >= 4; i += 4) {
        float32x4_t gate = load4(task->gate, i, task->parameters->input_dtype);
        float32x4_t e = exp_negative(vnegq_f32(vabsq_f32(gate)));
        if (task->parameters->input_dtype != REDWOOD_FP32) {
            uint32x4_t sensitive = rounding_sensitive(e, task->parameters->input_dtype);
            if (vmaxvq_u32(sensitive) != 0) {
                uint32_t mask[4];
                float lanes[4], gates[4];
                vst1q_u32(mask, sensitive);
                vst1q_f32(lanes, e);
                vst1q_f32(gates, gate);
                for (size_t lane = 0; lane < 4; ++lane) {
                    if (mask[lane]) lanes[lane] = expf(-fabsf(gates[lane]));
                }
                e = vld1q_f32(lanes);
            }
            e = round4(e, task->parameters->input_dtype);
        }
        float32x4_t denominator = vaddq_f32(vdupq_n_f32(1.0f), e);
        if (task->parameters->input_dtype != REDWOOD_FP32) denominator = round4(denominator, task->parameters->input_dtype);
        float32x4_t positive = vdivq_f32(vdupq_n_f32(1), denominator);
        float32x4_t negative = vdivq_f32(e, denominator);
        if (task->parameters->input_dtype != REDWOOD_FP32) negative = round4(negative, task->parameters->input_dtype);
        float32x4_t probability = vbslq_f32(vcgeq_f32(gate, vdupq_n_f32(0)), positive, negative);
        float32x4_t value = vmulq_f32(gate, probability);
        value = vmulq_f32(value, load4(task->up, i, task->parameters->input_dtype));
        if (task->parameters->input_dtype == REDWOOD_FP32 && task->parameters->output_dtype != REDWOOD_FP32) {
            uint32x4_t sensitive = rounding_sensitive(value, task->parameters->output_dtype);
            if (vmaxvq_u32(sensitive) != 0) {
                /* Resolve near-ties with libm before rounding to a lower precision. */
                uint32_t mask[4];
                float lanes[4];
                vst1q_u32(mask, sensitive);
                vst1q_f32(lanes, value);
                for (size_t lane = 0; lane < 4; ++lane) {
                    if (mask[lane]) {
                        float x = redwood_load(task->gate, i + lane, task->parameters->input_dtype).f;
                        float e = expf(-fabsf(x));
                        float sigmoid = x >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
                        lanes[lane] = (x * sigmoid) * redwood_load(task->up, i + lane, task->parameters->input_dtype).f;
                    }
                }
                value = vld1q_f32(lanes);
            }
        }
        store4(task->output, i, task->parameters->output_dtype, value);
    }
    for (; i < end; ++i) {
        float gate = redwood_load(task->gate, i, task->parameters->input_dtype).f;
        float e = expf(-fabsf(gate));
        float denominator;
        float probability;
        if (task->parameters->input_dtype != REDWOOD_FP32) {
            e = round_scalar(e, task->parameters->input_dtype);
            denominator = round_scalar(1.0f + e, task->parameters->input_dtype);
            probability = gate >= 0.0f ? 1.0f / denominator : round_scalar(e / denominator, task->parameters->input_dtype);
        } else {
            denominator = 1.0f + e;
            probability = gate >= 0.0f ? 1.0f / denominator : e / denominator;
        }
        float value = gate * probability;
        RedwoodValue output = {.f = value * redwood_load(task->up, i, task->parameters->input_dtype).f};
        redwood_store(task->output, i, task->parameters->output_dtype, output);
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (!parameters) return false;
    const RedwoodActivationParameters *p = parameters;
    return output == 0 && input < 2 && p->input_dtype == p->output_dtype;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_silu_mul(void *const *outputs, const void *const *inputs, void *scratch,
                                                       const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    RedwoodActivationTask task = {outputs[0], inputs[0], inputs[1], p, context};
    RedwoodTask multiply = redwood_activation_task_neon;
#if defined(__APPLE__)
    if (p->input_dtype == REDWOOD_BF16 && p->count >= 256 &&
        (((uintptr_t)task.gate | (uintptr_t)task.up | (uintptr_t)task.output) & 3) == 0) {
        uint64_t fpcr;
        __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
        if (fpcr == 0) {
            pthread_once(&silu_once, initialize_silu);
            multiply = multiply_bf16;
        }
    }
#endif
    size_t tiles = p->count / 4096 + (p->count % 4096 != 0);
    if (p->count <= 16384 || context->thread_pool->worker_count == 1) {
        for (size_t tile = 0; tile < tiles; ++tile) {
            RedwoodStatus status = multiply(&task, tile, 0);
            if (status != REDWOOD_OK) return status;
        }
        return REDWOOD_OK;
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, multiply, &task);
}

REDWOOD_KERNEL const char *redwood_neon_silu_mul_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _product, _contiguous_strides, _DTYPE_IDS\n"
           "def floating(*values):\n"
           "    for v in values:\n"
           "        if v.dtype not in ('fp16', 'bf16', 'fp32') or (v.strides or _contiguous_strides(v.shape)) != _contiguous_strides(v.shape):\n"
           "            raise ValueError('kernel requires contiguous floating tensors')\n"
           "def bind(c):\n"
           "    a, b, o = c.inputs['a'], c.inputs['b'], c.outputs[0]\n"
           "    floating(a,b,o)\n"
           "    if a.shape != b.shape or a.shape != o.shape or a.dtype != b.dtype:\n"
           "        raise ValueError('SiLU gate requires matching floating inputs')\n"
           "    return dict(count=_product(o.shape),input_dtype=_DTYPE_IDS[a.dtype],output_dtype=_DTYPE_IDS[o.dtype])\n"
           "def pattern(a: Tensor, b: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (SiluMul(a,b,dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_silu_mul_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodActivationParameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodActivationParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodActivationParameters, output_dtype), NULL}};
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(RedwoodActivationParameters),
                                                  REDWOOD_ALIGNOF(RedwoodActivationParameters),
                                                  3,
                                                  fields,
                                                  2,
                                                  1,
                                                  redwood_activation_requirements,
                                                  can_alias,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_silu_mul_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_NEON_REQUIRED | REDWOOD_CAP_LIBM};
    return &capabilities;
}
