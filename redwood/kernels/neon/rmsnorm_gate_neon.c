#include "common.h"
#include <math.h>
#include <arm_neon.h>

typedef struct {
    size_t rows;
    size_t width;
    float eps;
    float weight_offset;
    uint32_t silu;
} Parameters;

typedef struct {
    float *output;
    const float *input;
    const float *weight;
    const float *gate;
    const Parameters *p;
    size_t grain;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > SIZE_MAX / sizeof(float) ||
        p->rows > SIZE_MAX / sizeof(float) / p->width ||
        !isfinite(p->eps) || p->eps < 0.0f || p->silu > 1) {
        return REDWOOD_ERROR;
    }
    inputs[1] = p->width * sizeof(float);
    inputs[0] = inputs[2] = outputs[0] = p->rows * inputs[1];
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && (input == 0 || input == 2);
}

static float32x4_t exp_reduced4(float32x4_t x) {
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
    return exp_reduced4(x);
}

static float32x4_t sigmoid4(float32x4_t value) {
    float32x4_t e = exp4(vnegq_f32(vabsq_f32(value)));
    float32x4_t denominator = vaddq_f32(e, vdupq_n_f32(1.0f));
    float32x4_t numerator = vbslq_f32(vcgeq_f32(value, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f), e);
    return vdivq_f32(numerator, denominator);
}

static RedwoodStatus normalize_gate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    if (t->context->is_cancelled(t->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t width = p->width;
    size_t aligned = width - width % 4;
    size_t begin = tile * t->grain;
    size_t end = begin + t->grain;
    if (end > p->rows) end = p->rows;
    for (size_t row = begin; row < end; ++row) {
        const float *x = t->input + row * width;
        const float *gate = t->gate + row * width;
        float *output = t->output + row * width;
        size_t i = 0;
        float32x4_t accum = vdupq_n_f32(0.0f);
        while (i < aligned) {
            if (i && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t limit = aligned - i < 4096 ? aligned : i + 4096;
            for (; i < limit; i += 4) {
                float32x4_t v = vld1q_f32(x + i);
                accum = vfmaq_f32(accum, v, v);
            }
        }
        float sum = vaddvq_f32(accum);
        for (; i < width; ++i) {
            sum += x[i] * x[i];
        }
        float inverse = 1.0f / sqrtf(sum / (float)width + p->eps);
        i = 0;
        while (i < aligned) {
            if (i && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t limit = aligned - i < 4096 ? aligned : i + 4096;
            for (; i < limit; i += 4) {
                float32x4_t w = vaddq_f32(vld1q_f32(t->weight + i), vdupq_n_f32(p->weight_offset));
                float32x4_t value = vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), inverse), w);
                float32x4_t g = vld1q_f32(gate + i);
                float32x4_t scale = sigmoid4(g);
                if (p->silu) scale = vmulq_f32(scale, g);
                vst1q_f32(output + i, vmulq_f32(value, scale));
            }
        }
        for (; i < width; ++i) {
            float e = expf(-fabsf(gate[i]));
            float scale = (gate[i] >= 0.0f ? 1.0f : e) / (1.0f + e);
            if (p->silu) scale *= gate[i];
            output[i] = (x[i] * inverse) * (t->weight[i] + p->weight_offset) * scale;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_rmsnorm_gate(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t grain = 1 + 2047 / p->width;
    size_t tiles = p->rows / grain + (p->rows % grain != 0);
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, grain, context};
    if (tiles <= 1) {
        return normalize_gate(&task, 0, 0);
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, normalize_gate, &task);
}

REDWOOD_KERNEL const char *redwood_neon_rmsnorm_gate_rdl(void) {
    return "from redwood.rdl import Mul, Reshape, RMSNorm, Sigmoid, Silu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "physical_inputs = ('x', 'weight', 'gate')\n"
           "def bind(c):\n"
           "    silu = 'silu_gate' in c.inputs\n"
           "    x, w, g = c.inputs['x'], c.inputs['weight'], c.inputs['silu_gate' if silu else 'gate']\n"
           "    if not x.shape or w.shape != x.shape[-1:] or g.shape != c.outputs[0].shape:\n"
           "        raise ValueError('gated RMSNorm requires channel weights and an unbroadcast gate')\n"
           "    if _product(x.shape) != _product(g.shape) or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('gated RMSNorm requires matching element counts and FP32 output')\n"
           "    for t in (x, w, g, c.outputs[0]):\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('gated RMSNorm requires contiguous FP32 tensors')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], silu=int(silu),\n"
           "                eps=float(c.attrs.get('eps', 1e-6)), weight_offset=float(c.attrs.get('weight_offset', 0.0)))\n"
           "def pattern(x: Tensor, weight: Tensor, gate: Tensor, *, eps: float, weight_offset: float = 0.0) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset)\n"
           "    return (Mul(y, Sigmoid(gate)),)\n"
           "def merged(x: Tensor, weight: Tensor, gate: Tensor, *, shape: tuple) -> tuple[Tensor, ...]:\n"
           "    y = Reshape(RMSNorm(x, weight=weight), shape)\n"
           "    return (Mul(y, Sigmoid(gate)),)\n"
           "def swish(x: Tensor, weight: Tensor, silu_gate: Tensor, *, eps: float, weight_offset: float = 0.0) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset)\n"
           "    return (Mul(y, Silu(silu_gate)),)\n"
           "pattern_variants = {merged: physical_inputs, swish: ('x', 'weight', 'silu_gate')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_rmsnorm_gate_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL},
        {"silu", "uint32_t", offsetof(Parameters, silu), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_rmsnorm_gate_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
    return &caps;
}
