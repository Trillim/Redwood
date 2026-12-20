#include "common.h"
#include <arm_neon.h>
#include <math.h>

typedef struct {
    size_t rows, width;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width > 16384 || p->rows > 65536 || p->width % 16) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * 4;
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

static float bf(float x) {
    return redwood_bf16(redwood_to_bf16(x));
}

static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t width = t->p->width;
    const uint16_t *src = (const uint16_t *)t->in[0] + row * 2 * width;
    float temp[16384], peak = 1e-5f;
    for (size_t i = 0; i < width; ++i) {
        if (!(i % 512) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float v;
        float x = redwood_bf16(src[i]);
        float y = redwood_bf16(src[i + width]);
        float e = bf(expf(-fabsf(x))), d = bf(1.f + e);
        v = (x * (x >= 0 ? 1.f / d : bf(e / d))) * y;
        if (!isfinite(v)) {
            return REDWOOD_ERROR;
        }
        peak = fmaxf(peak, fabsf(v));
        temp[i] = v;
    }
    float scale = 127.f / peak;
    ((float *)t->out[1])[row] = scale;
    int8_t *dst = (int8_t *)t->out[0] + row * width;
    for (size_t i = 0; i < width; i += 8) {
        int16x4_t lo = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(temp + i), scale)));
        int16x4_t hi = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(temp + i + 4), scale)));
        vst1_s8(dst + i, vmovn_s16(vcombine_s16(lo, hi)));
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_swiglu_quantize(void *const *outputs, const void *const *inputs,
                                                          void *scratch, const void *parameters,
                                                          const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    Task task = {outputs, inputs, p, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->rows, compute, &task);
}

REDWOOD_KERNEL const char *redwood_neon_swiglu_quantize_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(SwiGLU(x))\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    if (\n"
           "        len(x.shape) != 2\n"
           "        or not x.shape[1].value\n"
           "        or x.shape[1].value % 32\n"
           "        or x.shape[1].value > 32768\n"
           "        or x.maximum_shape[0] > 65536\n"
           "        or x.dtype != 'bf16'\n"
           "        or x.strides\n"
           "        and x.strides != _contiguous_strides(x.shape)\n"
           "    ):\n"
           "        raise ValueError('requires aligned BF16 gated input')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1].value // 2)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_swiglu_quantize_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {8}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  1,
                                                  2,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_swiglu_quantize_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
    return &caps;
}
