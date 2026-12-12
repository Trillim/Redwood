#include "common.h"
#include <arm_neon.h>
#include <math.h>

typedef struct {
    size_t groups, channels, spatial;
    uint32_t dtype;
    float eps;
} Parameters;

typedef struct {
    float *output;
    const float *input;
    const void *weight, *bias;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->groups || !p->channels || p->channels % p->groups || !p->spatial ||
        p->channels > SIZE_MAX / sizeof(float) / p->spatial ||
        !redwood_float(p->dtype) || !isfinite(p->eps) || p->eps < 0.0f) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->channels * p->spatial * sizeof(float);
    inputs[1] = inputs[2] = p->channels * redwood_itemsize(p->dtype);
    return REDWOOD_OK;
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

static float32x4_t silu(float32x4_t x) {
    float32x4_t e = exp4(vnegq_f32(vabsq_f32(x)));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t numerator = vbslq_f32(vcgeq_f32(x, vdupq_n_f32(0)), one, e);
    return vmulq_f32(x, vdivq_f32(numerator, vaddq_f32(one, e)));
}

static inline float reduce(const float *input, size_t length, bool variance, float mean) {
    float32x4_t sum = vdupq_n_f32(0);
    size_t i = 0;
    for (; length - i >= 4; i += 4) {
        float32x4_t x = vld1q_f32(input + i);
        if (variance) {
            x = vsubq_f32(x, vdupq_n_f32(mean));
            sum = vfmaq_f32(sum, x, x);
        } else {
            sum = vaddq_f32(sum, x);
        }
    }
    float total = vaddvq_f32(sum);
    for (; i < length; ++i) {
        float x = input[i] - mean;
        total += variance ? x * x : x;
    }
    return total;
}

enum { CHUNK = 1024 };

static RedwoodStatus normalize(void *opaque, size_t group, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t channels = p->channels / p->groups;
    size_t length = channels * p->spatial;
    const float *input = task->input + group * length;
    float mean = 0, variance = 0;
    for (size_t i = 0; i < length; i += CHUNK) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        mean += reduce(input + i, length - i < CHUNK ? length - i : CHUNK, false, 0);
    }
    mean /= (float)length;
    for (size_t i = 0; i < length; i += CHUNK) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        variance += reduce(input + i, length - i < CHUNK ? length - i : CHUNK, true, mean);
    }
    float divisor = sqrtf(variance / (float)length + p->eps);
    for (size_t channel = group * channels; channel < (group + 1) * channels; ++channel) {
        float scale = redwood_load(task->weight, channel, p->dtype).f / divisor;
        float bias = redwood_load(task->bias, channel, p->dtype).f;
        const float *src = task->input + channel * p->spatial;
        float *dst = task->output + channel * p->spatial;
        for (size_t first = 0; first < p->spatial; first += CHUNK) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t end = p->spatial - first < CHUNK ? p->spatial : first + CHUNK;
            size_t i = first;
            for (; end - i >= 4; i += 4) {
                float32x4_t centered = vsubq_f32(vld1q_f32(src + i), vdupq_n_f32(mean));
                float32x4_t x = vfmaq_n_f32(vdupq_n_f32(bias), centered, scale);
                vst1q_f32(dst + i, silu(x));
            }
            for (; i < end; ++i) {
                float x = (src[i] - mean) * scale + bias;
                float e = expf(-fabsf(x));
                dst[i] = x * ((x >= 0 ? 1.0f : e) / (1.0f + e));
            }
        }
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_groupnorm_silu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context};
    return p->groups == 1 ? normalize(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, p->groups, normalize, &task);
}

REDWOOD_KERNEL const char *redwood_neon_groupnorm_silu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, groups: int, rank: int = 3, eps: float = 1e-5) -> tuple[Tensor, ...]:\n"
           "    return (Silu(GroupNorm(x, groups=groups, weight=weight, bias=bias, eps=eps, rank=rank)),)\n"
           "def bind(c):\n"
           "    x, w, b, y = c.inputs['x'], c.inputs['weight'], c.inputs['bias'], c.outputs[0]\n"
           "    if not x.shape or len(x.shape) != c.attrs.get('rank', 3) or x.shape != y.shape or x.dtype != 'fp32' or y.dtype != x.dtype:\n"
           "        raise ValueError('group normalization requires matching channel-first FP32 tensors')\n"
           "    groups = c.attrs['groups']\n"
           "    if groups <= 0 or x.shape[0].op != 'const' or not x.shape[0].value or x.shape[0].value % groups:\n"
           "        raise ValueError('group normalization requires an integral number of channels per group')\n"
           "    if w.dtype not in {'bf16', 'fp16', 'fp32'} or b.dtype != w.dtype or w.shape != x.shape[:1] or b.shape != w.shape:\n"
           "        raise ValueError('group normalization requires floating point channel vectors')\n"
           "    for v in (x, w, b, y):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('group normalization requires contiguous tensors')\n"
           "    return dict(groups=groups, channels=x.shape[0], spatial=_product(x.shape[1:]), dtype=_native_dtype(w.dtype), eps=c.attrs.get('eps', 1e-5))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_groupnorm_silu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"groups", "size_t", offsetof(Parameters, groups), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"spatial", "size_t", offsetof(Parameters, spatial), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
    };
    static const size_t inputs[] = {4, 1, 1}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_groupnorm_silu_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
#if defined(__APPLE__) && defined(__aarch64__)
        REDWOOD_CAP_LIBM
#else
        REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM
#endif
    };
    return &caps;
}
