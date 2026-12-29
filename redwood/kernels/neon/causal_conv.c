#include "common.h"
#include <arm_neon.h>

enum { CHANNEL_TILE = 128 };

typedef struct {
    size_t tokens, channels, taps, token_stride, biased;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *x, *weight, *previous, *bias;
    float *result, *next;
} Task;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->tokens, p->channels}, strides[] = {p->token_stride, 1};
    size_t span;
    if (!p->channels || p->taps < 2 || p->channels > SIZE_MAX / sizeof(float) / p->taps ||
        p->tokens > SIZE_MAX / sizeof(float) / p->channels ||
        !redwood_span(2, shape, strides, &span) || span > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = p->biased ? p->channels * sizeof(float) : 0;
    inputs[0] = span * sizeof(float);
    inputs[1] = p->channels * p->taps * sizeof(float);
    inputs[2] = outputs[1] = p->channels * (p->taps - 1) * sizeof(float);
    outputs[0] = p->tokens * p->channels * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 2;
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

static inline float32x4_t silu(float32x4_t value) {
    float32x4_t e = exp4(vnegq_f32(vabsq_f32(value)));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t numerator = vbslq_f32(vcgeq_f32(value, vdupq_n_f32(0)), one, e);
    return vmulq_f32(value, vdivq_f32(numerator, vaddq_f32(e, one)));
}

static RedwoodStatus four_taps(const Task *task, size_t first, size_t end) {
    const Parameters *p = task->p;
    /* Process nearby channels before crossing too many token rows. */
    for (size_t start = 0; start < p->tokens; start += 32) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t stop = p->tokens - start < 32 ? p->tokens : start + 32;
        const float *previous = start ? task->next : task->previous;
        for (size_t c = first; c < end; c += 4) {
            float32x4x4_t w = vld4q_f32(task->weight + c * 4);
            float32x4x3_t h = vld3q_f32(previous + c * 3);
            for (size_t t = start; t < stop; ++t) {
                float32x4_t x = vld1q_f32(task->x + t * p->token_stride + c);
                float32x4_t sum = vmulq_f32(h.val[0], w.val[0]);
                sum = vfmaq_f32(sum, h.val[1], w.val[1]);
                sum = vfmaq_f32(sum, h.val[2], w.val[2]);
                sum = vfmaq_f32(sum, x, w.val[3]);
                if (task->bias) sum = vaddq_f32(sum, vld1q_f32(task->bias + c));
                vst1q_f32(task->result + t * p->channels + c, silu(sum));
                h.val[0] = h.val[1];
                h.val[1] = h.val[2];
                h.val[2] = x;
            }
            vst3q_f32(task->next + c * 3, h);
        }
    }
    return REDWOOD_OK;
}

static inline float sample(const Task *task, size_t channel, size_t time) {
    size_t history = task->p->taps - 1;
    if (time < history) {
        return task->previous[channel * history + time];
    }
    return task->x[(time - history) * task->p->token_stride + channel];
}

static RedwoodStatus convolve(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    size_t first = tile * CHANNEL_TILE;
    size_t end = p->channels - first < CHANNEL_TILE ? p->channels : first + CHANNEL_TILE;
    if (p->taps == 4 && p->tokens) {
        size_t vector_end = end / 4 * 4;
        RedwoodStatus status = four_taps(task, first, vector_end);
        if (status != REDWOOD_OK) {
            return status;
        }
        first = vector_end;
    }
    for (size_t c = first; c < end; ++c) {
        for (size_t t = 0; t < p->tokens; ++t) {
            float sum = 0;
            for (size_t k = 0; k < p->taps; ++k) {
                if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                sum += sample(task, c, t + k) * task->weight[c * p->taps + k];
            }
            if (task->bias) sum += task->bias[c];
            float e = expf(-fabsf(sum));
            task->result[t * p->channels + c] = sum * ((sum >= 0 ? 1.0f : e) / (1.0f + e));
        }
        for (size_t k = 0; k < p->taps - 1; ++k) {
            if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            task->next[c * (p->taps - 1) + k] = sample(task, c, p->tokens + k);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_causal_conv(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t sizes[4], spans[2], workspace;
    RedwoodStatus status = requirements(p, sizes, spans, &workspace);
    if (status != REDWOOD_OK) {
        return status;
    }
    Task task = {p, context, inputs[0], inputs[1], inputs[2], p->biased ? inputs[3] : NULL, outputs[0], outputs[1]};
    size_t tiles = (p->channels + CHANNEL_TILE - 1) / CHANNEL_TILE;
    const RedwoodThreadPool *pool = context->thread_pool;
    return tiles == 1 ? convolve(&task, 0, 0) : pool->run(pool->context, tiles, convolve, &task);
}

REDWOOD_KERNEL const char *redwood_neon_causal_conv_rdl(void) {
    return "from redwood.rdl import Add, Concat, Conv, Permute, Silu, Slice, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, weight: Tensor, previous: Tensor, *, kernel: tuple, groups: int):\n"
           "    if len(kernel) != 1 or kernel[0] < 2:\n"
           "        raise ValueError('causal convolution requires history')\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    activated = Silu(Permute(result, (1, 0)))\n"
           "    tail = Slice(sequence, axis=1, start=-(kernel[0] - 1), rank=2)\n"
           "    return activated, tail\n"
           "def biased(x: Tensor, weight: Tensor, previous: Tensor, bias: Tensor, *, kernel: tuple, groups: int):\n"
           "    if len(kernel) != 1 or kernel[0] < 2:\n"
           "        raise ValueError('causal convolution requires history')\n"
           "    x = Slice(x, axis=1, stop=groups, rank=2)\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    activated = Silu(Add(Permute(result, (1, 0)), bias))\n"
           "    tail = Slice(sequence, axis=1, start=-(kernel[0] - 1), rank=2)\n"
           "    return activated, tail\n"
           "physical_inputs = ('x', 'weight', 'previous', 'weight')\n"
           "pattern_variants = {biased: ('x', 'weight', 'previous', 'bias')}\n"
           "def bind(c):\n"
           "    x, w, previous = (c.inputs[k] for k in ('x', 'weight', 'previous'))\n"
           "    groups, taps = c.attrs['groups'], c.attrs['kernel'][0]\n"
           "    if (len(x.shape) != 2 or (x.shape[1].value or 0) < groups or\n"
           "        tuple(d.value for d in w.shape) != (groups, 1, taps) or\n"
           "        tuple(d.value for d in previous.shape) != (groups, taps - 1)):\n"
           "        raise ValueError('expected depthwise weights and matching history')\n"
           "    if 'bias' not in c.inputs and x.shape[1].value != groups:\n"
           "        raise ValueError('expected one filter per channel')\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    if x.dtype != 'fp32' or xs[1].value != 1:\n"
           "        raise ValueError('expected FP32 input with contiguous channels')\n"
           "    if 'bias' in c.inputs and c.inputs['bias'].shape != w.shape[:1]:\n"
           "        raise ValueError('expected one bias per channel')\n"
           "    for v in (w, previous, c.inputs.get('bias', w)):\n"
           "        if v.dtype != 'fp32' or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('expected contiguous FP32 weights and history')\n"
           "    if any(v.dtype != 'fp32' or v.strides and v.strides != _contiguous_strides(v.shape) for v in c.outputs):\n"
           "        raise ValueError('expected contiguous FP32 outputs')\n"
           "    return dict(tokens=x.shape[0], channels=groups, taps=taps, token_stride=xs[0], biased=int('bias' in c.inputs))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_causal_conv_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"taps", "size_t", offsetof(Parameters, taps), NULL},
        {"token_stride", "size_t", offsetof(Parameters, token_stride), NULL},
        {"biased", "size_t", offsetof(Parameters, biased), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 4, 2,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_causal_conv_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
    return &caps;
}
