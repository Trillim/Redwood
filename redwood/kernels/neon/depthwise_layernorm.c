#include "common.h"
#include <arm_neon.h>

typedef struct {
    uint32_t height, width, channels, taps;
    float eps;
} Parameters;

typedef struct {
    const Parameters *p;
    const float *x, *filter, *bias, *scale, *offset;
    float *output;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->channels || p->channels % 16 || p->channels > 4096 ||
        !isfinite(p->eps) || p->eps < 0 || (p->taps != 3 && p->taps != 5 && p->taps != 7)) {
        return REDWOOD_ERROR;
    }
    if (p->width && p->height > SIZE_MAX / sizeof(float) / p->width / p->channels) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = (size_t)p->height * p->width * p->channels * sizeof(float);
    *scratch = 0;
    inputs[1] = p->channels * p->taps * p->taps * sizeof(float);
    inputs[2] = inputs[3] = inputs[4] = p->channels * sizeof(float);
    return REDWOOD_OK;
}

static void normalize(const Task *task, float *row) {
    size_t channels = task->p->channels;
    float32x4_t sum = vdupq_n_f32(0);
    for (size_t i = 0; i < channels; i += 4) sum = vaddq_f32(sum, vld1q_f32(row + i));
    float32x4_t mean = vdupq_n_f32(vaddvq_f32(sum) / (float)channels);
    float32x4_t variance = vdupq_n_f32(0);
    for (size_t i = 0; i < channels; i += 4) {
        float32x4_t centered = vsubq_f32(vld1q_f32(row + i), mean);
        variance = vfmaq_f32(variance, centered, centered);
    }
    float denom = sqrtf(vaddvq_f32(variance) / (float)channels + task->p->eps);
    for (size_t i = 0; i < channels; i += 4) {
        float32x4_t centered = vsubq_f32(vld1q_f32(row + i), mean);
        float32x4_t value = vdivq_f32(centered, vdupq_n_f32(denom));
        vst1q_f32(row + i, vfmaq_f32(vld1q_f32(task->offset + i), value, vld1q_f32(task->scale + i)));
    }
}

static RedwoodStatus convolve(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    size_t channels = p->channels, pad = p->taps / 2, area = p->taps * p->taps;
    size_t channel = tile % (channels / 16) * 16;
    size_t begin = tile / (channels / 16) * 16;
    size_t end = begin + 16 < p->height ? begin + 16 : p->height;
    float filter[49][16];
    for (size_t c = 0; c < 16; ++c) {
        const float *w = task->filter + (channel + c) * area;
        for (size_t k = 0; k < area; ++k) filter[k][c] = w[k];
    }
    for (size_t y = begin; y < end; ++y) {
        size_t top = y < pad ? pad - y : 0;
        size_t bottom = y + pad < p->height ? p->taps : p->height - y + pad;
        for (size_t x = 0; x < p->width; ++x) {
            if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            // Reuse each channel vector across four adjacent windows in the interior.
            if (x >= pad && x + pad + 4 <= p->width) {
                float32x4_t accum[4][4] = {0};
                for (size_t i = top; i < bottom; ++i) {
                    const float *row = task->x + ((y + i - pad) * p->width + x - pad) * channels + channel;
                    for (size_t j = 0; j < p->taps; ++j) {
                        const float *w = filter[i * p->taps + j];
                        for (size_t q = 0; q < 4; ++q) {
                            const float *v = row + (j + q) * channels;
                            for (size_t k = 0; k < 4; ++k) {
                                accum[q][k] = vfmaq_f32(accum[q][k], vld1q_f32(v + k * 4), vld1q_f32(w + k * 4));
                            }
                        }
                    }
                }
                for (size_t q = 0; q < 4; ++q) {
                    float *v = task->output + (y * p->width + x + q) * channels + channel;
                    for (size_t k = 0; k < 4; ++k) {
                        vst1q_f32(v + k * 4, vaddq_f32(accum[q][k], vld1q_f32(task->bias + channel + k * 4)));
                    }
                }
                x += 3;
                continue;
            }
            size_t left = x < pad ? pad - x : 0;
            size_t right = x + pad < p->width ? p->taps : p->width - x + pad;
            float32x4_t sums[4] = {0};
            for (size_t i = top; i < bottom; ++i) {
                for (size_t j = left; j < right; ++j) {
                    const float *v = task->x + ((y + i - pad) * p->width + x + j - pad) * channels + channel;
                    const float *w = filter[i * p->taps + j];
                    for (size_t k = 0; k < 4; ++k) {
                        sums[k] = vfmaq_f32(sums[k], vld1q_f32(v + 4 * k), vld1q_f32(w + 4 * k));
                    }
                }
            }
            float *row = task->output + (y * p->width + x) * channels + channel;
            for (size_t k = 0; k < 4; ++k) {
                vst1q_f32(row + 4 * k, vaddq_f32(sums[k], vld1q_f32(task->bias + channel + 4 * k)));
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus normalize_rows(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const RedwoodKernelContext *context = task->context;
    size_t pixels = (size_t)task->p->height * task->p->width;
    size_t end = tile * 8 + 8;
    if (end > pixels) end = pixels;
    for (size_t i = tile * 8; i < end; ++i) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        normalize(task, task->output + i * task->p->channels);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_depthwise_layernorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->height || !p->width) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], outputs[0], context};
    const RedwoodThreadPool *pool = context->thread_pool;
    RedwoodStatus status = pool->run(pool->context, (p->channels / 16) * (((size_t)p->height + 15) / 16), convolve, &task);
    if (status != REDWOOD_OK) return status;
    size_t pixels = (size_t)p->height * p->width;
    return pool->run(pool->context, (pixels + 7) / 8, normalize_rows, &task);
}

REDWOOD_KERNEL const char *redwood_neon_depthwise_layernorm_rdl(void) {
    return "import math\n"
           "from redwood.rdl import Conv, LayerNorm, Permute, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, offset: Tensor, *,\n"
           "            kernel: tuple[int, ...], padding: int, groups: int, eps: float) -> tuple[Tensor, ...]:\n"
           "    y = Conv(Permute(x, (2, 0, 1)), weight, bias=bias, kernel=kernel, padding=padding, groups=groups)\n"
           "    return (LayerNorm(Permute(y, (1, 2, 0)), weight=scale, bias=offset, eps=eps),)\n"
           "def bind(context):\n"
           "    x, w = context.inputs['x'], context.inputs['weight']\n"
           "    if len(x.shape) != 3 or context.outputs[0].shape != x.shape:\n"
           "        raise ValueError('requires HWC images of the same shape')\n"
           "    for t in (*context.inputs.values(), *context.outputs):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32')\n"
           "    channels = x.shape[2].value\n"
           "    kernel = context.attrs['kernel']\n"
           "    if not channels or channels > 4096 or channels % 16 or context.attrs['groups'] != channels:\n"
           "        raise ValueError('requires depthwise groups of 16 aligned channels')\n"
           "    if kernel not in ((3, 3), (5, 5), (7, 7)) or context.attrs['padding'] != kernel[0] // 2:\n"
           "        raise ValueError('requires odd square filters with same padding')\n"
           "    if tuple(d.value for d in w.shape) != (channels, 1, *kernel):\n"
           "        raise ValueError('requires one filter per input channel')\n"
           "    if any(context.inputs[k].shape != x.shape[-1:] for k in ('bias', 'scale', 'offset')):\n"
           "        raise ValueError('requires one coefficient per channel')\n"
           "    if not math.isfinite(context.attrs['eps']) or context.attrs['eps'] < 0:\n"
           "        raise ValueError('invalid epsilon')\n"
           "    return dict(height=x.shape[0], width=x.shape[1], channels=channels, kernel=kernel[0], eps=context.attrs['eps'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_depthwise_layernorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"height", "uint32_t", offsetof(Parameters, height), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"kernel", "uint32_t", offsetof(Parameters, taps), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 5, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_depthwise_layernorm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
