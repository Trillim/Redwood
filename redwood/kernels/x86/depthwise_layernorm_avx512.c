#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx512f,fma")))
enum { CHANNELS = 16, PIXELS = 4 };

typedef struct {
    uint32_t height, width, channels, taps;
    float eps;
} Parameters;

typedef struct {
    const Parameters *p;
    const float *input, *weights, *bias, *scale, *offset;
    float *output;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->height || !p->width || !p->channels || p->channels % CHANNELS ||
        p->height > UINT32_MAX / p->width / p->channels || !isfinite(p->eps) || p->eps < 0 ||
        !(p->taps % 2) || p->taps > 15) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = (size_t)p->height * p->width * p->channels * sizeof(float);
    inputs[1] = *scratch = (size_t)p->channels * p->taps * p->taps * sizeof(float);
    inputs[2] = inputs[3] = inputs[4] = (size_t)p->channels * sizeof(float);
    return REDWOOD_OK;
}

SIMD static RedwoodStatus normalize(const Task *t, float *out) {
    size_t channels = t->p->channels;
    __m512 total = _mm512_setzero_ps();
    for (size_t i = 0; i < channels; i += CHANNELS) {
        if (!(i % 16384) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        total = _mm512_add_ps(total, _mm512_loadu_ps(out + i));
    }
    __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(total) / (float)channels);
    total = _mm512_setzero_ps();
    for (size_t i = 0; i < channels; i += CHANNELS) {
        if (!(i % 16384) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        __m512 centered = _mm512_sub_ps(_mm512_loadu_ps(out + i), mean);
        total = _mm512_fmadd_ps(centered, centered, total);
    }
    float variance = _mm512_reduce_add_ps(total) / (float)channels;
    __m512 inv = _mm512_set1_ps(1.0f / sqrtf(variance + t->p->eps));
    for (size_t i = 0; i < channels; i += CHANNELS) {
        if (!(i % 16384) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        __m512 centered = _mm512_sub_ps(_mm512_loadu_ps(out + i), mean);
        __m512 x = _mm512_mul_ps(centered, inv);
        _mm512_storeu_ps(out + i, _mm512_fmadd_ps(x, _mm512_loadu_ps(t->scale + i), _mm512_loadu_ps(t->offset + i)));
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t groups = (p->width + PIXELS - 1) / PIXELS;
    size_t y = tile / groups, x = tile % groups * PIXELS;
    size_t count = p->width - x < PIXELS ? p->width - x : PIXELS;
    size_t channels = p->channels, pad = p->taps / 2;
    float *out = t->output + (y * p->width + x) * channels;
    for (size_t c = 0; c < channels; c += CHANNELS) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        __m512 sums[PIXELS];
        for (size_t j = 0; j < PIXELS; ++j) sums[j] = _mm512_loadu_ps(t->bias + c);
        for (size_t ky = 0; ky < p->taps; ++ky) {
            size_t row = y + ky - pad;
            if (row >= p->height) continue;
            const float *src = t->input + row * p->width * channels + c;
            for (size_t kx = 0; kx < p->taps; ++kx) {
                size_t col = x + kx - pad;
                __m512 w = _mm512_loadu_ps(t->weights + (ky * p->taps + kx) * channels + c);
                for (size_t j = 0; j < PIXELS; ++j) {
                    if (col + j < p->width) {
                        __m512 v = _mm512_loadu_ps(src + (col + j) * channels);
                        sums[j] = _mm512_fmadd_ps(v, w, sums[j]);
                    }
                }
            }
        }
        for (size_t j = 0; j < count; ++j) _mm512_storeu_ps(out + j * channels + c, sums[j]);
    }
    for (size_t j = 0; j < count; ++j) {
        RedwoodStatus status = normalize(t, out + j * channels);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_depthwise_layernorm_avx512(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    const float *weights = inputs[1];
    float *packed = scratch;
    size_t taps = p->taps * p->taps;
    for (size_t j = 0; j < taps; ++j) {
        for (size_t c = 0; c < p->channels; ++c) {
            if (!(c % 8192) && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            packed[j * p->channels + c] = weights[c * taps + j];
        }
    }
    Task t = {p, inputs[0], packed, inputs[2], inputs[3], inputs[4], outputs[0], context};
    size_t tiles = p->height * ((p->width + PIXELS - 1) / PIXELS);
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, tiles, compute, &t);
}

REDWOOD_KERNEL const char *redwood_x86_depthwise_layernorm_avx512_rdl(void) {
    return "from redwood.rdl import Conv, LayerNorm, Permute, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, offset: Tensor, *,\n"
           "            kernel: tuple[int, ...], padding: int, groups: int, eps: float) -> tuple[Tensor, ...]:\n"
           "    y = Conv(Permute(x, (2, 0, 1)), weight, bias=bias, kernel=kernel, padding=padding, groups=groups)\n"
           "    return (LayerNorm(Permute(y, (1, 2, 0)), weight=scale, bias=offset, eps=eps),)\n"
           "def bind(c):\n"
           "    x, w = c.inputs['x'], c.inputs['weight']\n"
           "    if len(x.shape) != 3 or c.outputs[0].shape != x.shape:\n"
           "        raise ValueError('requires HWC images of the same shape')\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32')\n"
           "    channels = x.shape[2].value\n"
           "    kernel = c.attrs['kernel']\n"
           "    if not channels or channels % 16 or c.attrs['groups'] != channels:\n"
           "        raise ValueError('requires depthwise groups of 16 aligned channels')\n"
           "    if len(kernel) != 2 or kernel[0] != kernel[1] or kernel[0] not in range(1, 16, 2) or c.attrs['padding'] != kernel[0] // 2:\n"
           "        raise ValueError('requires odd square filters with same padding')\n"
           "    if tuple(d.value for d in w.shape) != (channels, 1, *kernel):\n"
           "        raise ValueError('requires one filter per input channel')\n"
           "    if any(c.inputs[k].shape != x.shape[-1:] for k in ('bias', 'scale', 'offset')):\n"
           "        raise ValueError('requires one coefficient per channel')\n"
           "    return dict(height=x.shape[0], width=x.shape[1], channels=channels, kernel=kernel[0], eps=c.attrs['eps'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_depthwise_layernorm_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"height", "uint32_t", offsetof(Parameters, height), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"kernel", "uint32_t", offsetof(Parameters, taps), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 5, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_depthwise_layernorm_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM};
    return &caps;
}
