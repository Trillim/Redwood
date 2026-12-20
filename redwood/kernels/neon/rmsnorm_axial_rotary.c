#include "common.h"
#include <arm_neon.h>
#include <math.h>

typedef struct {
    size_t rows, heads, prefix, positions;
} Parameters;

typedef struct {
    void *const *out;
    const void *const *in;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

static inline float32x4_t load4(const uint16_t *x) {
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x), 16));
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    for (size_t i = 0; i < 5; ++i) {
        inputs[i] = 0;
    }
    *scratch = outputs[0] = 0;
    if (!p->heads || p->heads > 256 || p->prefix > p->rows || p->rows > 65536 || p->positions != p->rows) {
        return REDWOOD_ERROR;
    }
    size_t bytes = p->heads * 128 * 2;
    inputs[0] = (p->rows - p->prefix) * bytes;
    inputs[1] = inputs[4] = 128 * 2;
    inputs[2] = p->rows * 4 * sizeof(int32_t);
    inputs[3] = p->prefix ? p->prefix * bytes : inputs[0];
    outputs[0] = p->rows * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

static const float freq[16] = {1.0f,
                               0.6218499541282654f,
                               0.386697381734848f,
                               0.24046777188777924f,
                               0.14953488111495972f,
                               0.0929882600903511f,
                               0.057824745774269104f,
                               0.035958316177129745f,
                               0.022360678762197495f,
                               0.01390498410910368f,
                               0.00864681601524353f,
                               0.005377023946493864f,
                               0.0033437013626098633f,
                               0.0020792800933122635f,
                               0.0012930005323141813f,
                               0.0008040525717660785f};

static RedwoodStatus compute(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    bool text = row < p->prefix;
    size_t offset = (text ? row : row - p->prefix) * p->heads * 128;
    const uint16_t *src = (const uint16_t *)t->in[text ? 3 : 0] + offset;
    const uint16_t *weight = t->in[text ? 4 : 1];
    const int32_t *pos = (const int32_t *)t->in[2] + row * 4;
    uint16_t *out = (uint16_t *)t->out[0] + row * p->heads * 128;
    float c[128], s[128];
    for (size_t j = 0; j < 64; ++j) {
        float angle = (float)pos[j / 16] * freq[j % 16];
        c[2 * j] = c[2 * j + 1] = cosf(angle);
        s[2 * j + 1] = sinf(angle);
        s[2 * j] = -s[2 * j + 1];
    }
    for (size_t h = 0; h < p->heads; ++h) {
        const uint16_t *x = src + h * 128;
        float32x4_t sum = vdupq_n_f32(0);
        for (int i = 0; i < 128; i += 4) {
            float32x4_t v = load4(x + i);
            sum = vfmaq_f32(sum, v, v);
        }
        float inv = 1.f / sqrtf(vaddvq_f32(sum) / 128 + 1e-5f);
        for (int i = 0; i < 128; i += 4) {
            float32x4_t v = vmulq_f32(vmulq_n_f32(load4(x + i), inv), load4(weight + i));
            float32x4_t z = vfmaq_f32(vmulq_f32(v, vld1q_f32(c + i)), vrev64q_f32(v), vld1q_f32(s + i));
            for (int j = 0; j < 4; j++) {
                out[h * 128 + i + j] = redwood_to_bf16(z[j]);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_rmsnorm_axial_rotary(void *const *outputs, const void *const *inputs,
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

REDWOOD_KERNEL const char *redwood_neon_rmsnorm_axial_rotary_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, positions: Tensor) -> tuple[Tensor, ...]:\n"
           "    h = RMSNorm(x, weight=weight, eps=1e-5)\n"
           "    return (AxialRotary(h, positions, sections=(32, 32, 32, 32), theta=2000.0, dtype='bf16'),)\n"
           "\n"
           "\n"
           "physical_inputs = ('x', 'weight', 'positions', 'x', 'weight')\n"
           "\n"
           "\n"
           "def joint(x: Tensor, weight: Tensor, positions: Tensor, text: Tensor, tw: Tensor) -> tuple[Tensor, ...]:\n"
           "    a = RMSNorm(text, weight=tw, eps=1e-5)\n"
           "    b = RMSNorm(x, weight=weight, eps=1e-5)\n"
           "    length = Add(Add(Constant(0), Dim(a, 0)), Dim(b, 0))\n"
           "    h = FullLike(a, shape=(length, Dim(a, 1), Dim(a, 2)))\n"
           "    offset = Constant(0)\n"
           "    for v in (a, b):\n"
           "        idx = Reshape(Add(Iota(Dim(v, 0)), offset), (-1, 1))\n"
           "        h = Scatter(h, indices=idx, values=v)\n"
           "        offset = Add(offset, Dim(v, 0))\n"
           "    return (AxialRotary(h, positions, sections=(32, 32, 32, 32), theta=2000.0, dtype='bf16'),)\n"
           "\n"
           "\n"
           "pattern_variants = {joint: ('x', 'weight', 'positions', 'text', 'tw')}\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, w, pos = (c.inputs[n] for n in ('x', 'weight', 'positions'))\n"
           "    if len(x.shape) != 3 or not x.shape[1].value or x.shape[1].value > 256 or x.shape[2].value != 128:\n"
           "        raise ValueError('requires 128-channel heads')\n"
           "    if (\n"
           "        w.shape != x.shape[2:]\n"
           "        or w.dtype != 'bf16'\n"
           "        or x.dtype != 'bf16'\n"
           "        or pos.dtype != 'int32'\n"
           "        or len(pos.shape) != 2\n"
           "        or pos.shape[1].value != 4\n"
           "    ):\n"
           "        raise ValueError('expected BF16 normalization and four rotary coordinates')\n"
           "    if pos.maximum_shape[0] > 65536 or c.outputs[0].maximum_shape[0] > 65536:\n"
           "        raise ValueError('sequence exceeds index range')\n"
           "    prefix = 0\n"
           "    if 'text' in c.inputs:\n"
           "        text, tw = c.inputs['text'], c.inputs['tw']\n"
           "        if (\n"
           "            text.shape[1:] != x.shape[1:]\n"
           "            or tw.shape != w.shape\n"
           "            or text.dtype != 'bf16'\n"
           "            or tw.dtype != 'bf16'\n"
           "            or not text.shape[0].value\n"
           "        ):\n"
           "            raise ValueError('expected a nonempty prefix with matching heads')\n"
           "        prefix = text.shape[0]\n"
           "    for z in c.inputs.values():\n"
           "        if z.strides and z.strides != _contiguous_strides(z.shape):\n"
           "            raise ValueError('expected contiguous tensors')\n"
           "    return dict(rows=c.outputs[0].shape[0], heads=x.shape[1], prefix=prefix, positions=pos.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_rmsnorm_axial_rotary_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
        {"positions", "size_t", offsetof(Parameters, positions), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  5,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_rmsnorm_axial_rotary_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
    return &caps;
}
