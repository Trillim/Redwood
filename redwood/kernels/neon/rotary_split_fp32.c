#include "common.h"
#include <arm_neon.h>

typedef struct {
    size_t rows, heads;
} Parameters;

typedef struct {
    float *output;
    size_t heads;
    const void *const *in;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->rows || p->rows > 65536 || !p->heads || p->heads > 256) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->heads * 64 * sizeof(float);
    inputs[1] = p->rows * 64 * sizeof(float);
    inputs[2] = p->rows * 64 * sizeof(float);
    outputs[0] = inputs[0];
    *scratch = 0;
    return REDWOOD_OK;
}

static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const float *cosine = (const float *)t->in[1] + row * 64;
    const float *sine = (const float *)t->in[2] + row * 64;
    for (size_t h = 0; h < t->heads; ++h) {
        size_t offset = (row * t->heads + h) * 64;
        const float *x = (const float *)t->in[0] + offset;
        float *out = t->output + offset;
        for (int i = 0; i < 32; i += 4) {
            float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + 32 + i);
            vst1q_f32(out + i, vsubq_f32(vmulq_f32(a, vld1q_f32(cosine + i)), vmulq_f32(b, vld1q_f32(sine + i))));
            vst1q_f32(out + 32 + i,
                      vaddq_f32(vmulq_f32(b, vld1q_f32(cosine + 32 + i)), vmulq_f32(a, vld1q_f32(sine + 32 + i))));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_rotary_split_fp32(void *const *outputs, const void *const *inputs,
                                                            void *scratch, const void *parameters,
                                                            const RedwoodKernelContext *context) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task t = {outputs[0], p->heads, inputs, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->rows, compute, &t);
}

REDWOOD_KERNEL const char *redwood_neon_rotary_split_fp32_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def require(x, shape):\n"
           "    if (\n"
           "        x.dtype != 'fp32'\n"
           "        or tuple(d.value for d in x.shape) != shape\n"
           "        or (x.strides and x.strides != _contiguous_strides(x.shape))\n"
           "    ):\n"
           "        raise ValueError('expected static contiguous FP32')\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, ...]:\n"
           "    left = Slice(x, axis=2, stop=32, rank=3)\n"
           "    right = Slice(x, axis=2, start=32, rank=3)\n"
           "    y = Concat((Mul(right, -1.0), left), axis=2, rank=3)\n"
           "    return (Add(Mul(x, cosine), Mul(y, sine)),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    n, h, d = (v.value for v in x.shape)\n"
           "    if not n or n > 65536 or not h or h > 256 or d != 64:\n"
           "        raise ValueError('expected 64-channel heads')\n"
           "    require(x, (n, h, d))\n"
           "    for name in ('cosine', 'sine'):\n"
           "        require(c.inputs[name], (n, 1, d))\n"
           "    return dict(rows=n, heads=h)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_rotary_split_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_rotary_split_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
