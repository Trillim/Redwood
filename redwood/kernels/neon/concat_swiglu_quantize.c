#include "common.h"
#include <arm_neon.h>
#include <math.h>

typedef struct {
    size_t rows, width, prefix;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
    float *silu;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width > 16384 || p->prefix >= p->width || p->rows > 65536 || p->width % 16 ||
        p->prefix % 16 || !p->prefix) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->prefix * 2;
    inputs[1] = p->rows * (2 * p->width + p->prefix) * 2;
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * 4;
    *scratch = p->rows * p->width >= 262144 ? 65536 * sizeof(float) : 0;
    return REDWOOD_OK;
}

static float bf(float x) {
    return redwood_bf16(redwood_to_bf16(x));
}

static float silu(uint16_t bits) {
    float x = redwood_bf16(bits);
    if (!isfinite(x)) return x;
    float e = bf(expf(-fabsf(x))), d = bf(1.f + e);
    return x * (x >= 0 ? 1.f / d : bf(e / d));
}

// Reuse the exact FP32 result for each BF16 gate across the whole batch.
static RedwoodStatus tabulate(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
    for (size_t i = tile * 512; i < (tile + 1) * 512; ++i) {
        t->silu[i] = silu((uint16_t)i);
    }
    return REDWOOD_OK;
}

static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t prefix = t->p->prefix, width = t->p->width;
    const uint16_t *src = (const uint16_t *)t->in[1] + row * (2 * width + prefix) + 3 * prefix;
    float temp[16384], peak = 1e-5f;
    for (size_t i = 0; i < width; ++i) {
        if (!(i % 512) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float v;
        if (i < prefix) {
            v = redwood_bf16(((const uint16_t *)t->in[0])[row * prefix + i]);
        } else {
            uint16_t x = src[i - prefix];
            float y = redwood_bf16(src[i - prefix + width - prefix]);
            v = (t->silu ? t->silu[x] : silu(x)) * y;
            v = bf(v);
        }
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
        if (!(i % 2048) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int16x4_t lo = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(temp + i), scale)));
        int16x4_t hi = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(temp + i + 4), scale)));
        vst1_s8(dst + i, vmovn_s16(vcombine_s16(lo, hi)));
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_concat_swiglu_quantize(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    Task task = {outputs, inputs, p, context, p->rows * p->width >= 262144 ? scratch : NULL};
    const RedwoodThreadPool *pool = context->thread_pool;
    if (task.silu) {
        RedwoodStatus status = pool->run(pool->context, 128, tabulate, &task);
        if (status != REDWOOD_OK) return status;
    }
    return pool->run(pool->context, p->rows, compute, &task);
}

REDWOOD_KERNEL const char *redwood_neon_concat_swiglu_quantize_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(attention: Tensor, projected: Tensor) -> tuple[Tensor, ...]:\n"
           "    mlp = Cast(SwiGLU(Slice(projected, axis=1, start=Mul(Dim(attention, 1), 3), rank=2)), 'bf16')\n"
           "    joined = Concat((attention, mlp), axis=1, rank=2)\n"
           "    return QuantizeInt8(Reshape(Reshape(joined, (-1,)), (Dim(projected, 0), -1)))\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    a, p = c.inputs['attention'], c.inputs['projected']\n"
           "    for v in (a, p):\n"
           "        if (\n"
           "            len(v.shape) != 2\n"
           "            or not v.shape[1].value\n"
           "            or v.shape[0] != p.shape[0]\n"
           "            or v.dtype != 'bf16'\n"
           "            or v.strides\n"
           "            and v.strides != _contiguous_strides(v.shape)\n"
           "        ):\n"
           "            raise ValueError('requires matching contiguous BF16 rows')\n"
           "    prefix = a.shape[1].value\n"
           "    tail = p.shape[1].value - 3 * prefix\n"
           "    if tail <= 0 or tail % 32 or prefix % 16 or prefix + tail // 2 > 16384 or p.maximum_shape[0] > 65536:\n"
           "        raise ValueError('expected aligned QKV and gated projection')\n"
           "    return dict(rows=p.shape[0], width=prefix + tail // 2, prefix=prefix)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_concat_swiglu_quantize_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
    };
    static const size_t inputs[] = {8, 8}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  2,
                                                  2,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_concat_swiglu_quantize_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
    return &caps;
}
