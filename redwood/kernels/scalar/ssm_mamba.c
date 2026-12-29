#include "common.h"
#include <math.h>
#include <string.h>

typedef struct {
    size_t tokens, channels, width, b_stride, b_column, c_stride, c_column;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *x, *a, *b, *c, *delta, *skip, *initial;
    float *state, *result;
} Scan;

enum { TILE = 32 };

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->channels || !p->width || p->width > 32 ||
        p->channels > UINT32_MAX / p->width || p->tokens > UINT32_MAX / p->channels) return REDWOOD_ERROR;
    const size_t shape[] = {p->tokens, p->width};
    const size_t strides[][2] = {{p->b_stride, p->b_column}, {p->c_stride, p->c_column}};
    for (size_t i = 0; i < 2; ++i) {
        size_t span;
        if (!redwood_span(2, shape, strides[i], &span) || span > UINT32_MAX) return REDWOOD_ERROR;
        inputs[i + 2] = span * sizeof(float);
    }
    inputs[0] = inputs[4] = outputs[2] = p->tokens * p->channels * sizeof(float);
    inputs[1] = inputs[6] = outputs[1] = p->channels * p->width * sizeof(float);
    inputs[5] = p->channels * sizeof(float);
    outputs[0] = sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 6;
}

/* Columns evolve independently. Keep a tile of recurrent state hot across the sequence. */
static RedwoodStatus scan(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Scan *s = opaque;
    const Parameters *p = s->p;
    const size_t first = tile * TILE;
    const size_t end = p->channels - first < TILE ? p->channels : first + TILE;
    const size_t width = p->width;
    if (s->context->is_cancelled(s->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (s->state != s->initial) {
        memcpy(s->state + first * width, s->initial + first * width, (end - first) * width * sizeof(float));
    }
    for (size_t t = 0; t < p->tokens; ++t) {
        if (t && s->context->is_cancelled(s->context->cancellation_context)) return REDWOOD_CANCELLED;
        const float *b = s->b + t * p->b_stride;
        const float *c = s->c + t * p->c_stride;
        for (size_t d = first; d < end; ++d) {
            size_t index = t * p->channels + d;
            float x = s->x[index], dt = s->delta[index];
            const float *a = s->a + d * width;
            float *state = s->state + d * width;
            float sum = 0;
            for (size_t i = 0; i < width; ++i) {
                state[i] = state[i] * expf(dt * a[i]) + (dt * x) * b[i * p->b_column];
                sum += state[i] * c[i * p->c_column];
            }
            s->result[index] = sum + x * s->skip[d];
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_ssm_mamba(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    *(int64_t *)outputs[0] = (int64_t)p->tokens;
    Scan task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
                 inputs[6], outputs[1], outputs[2]};
    size_t tiles = (p->channels + TILE - 1) / TILE;
    return context->thread_pool->run(context->thread_pool->context, tiles, scan, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_ssm_mamba_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'a', 'b', 'c', 'delta', 'skip', 'initial.1')\n"
           "def pattern(initial: tuple, x: Tensor, a: Tensor, b: Tensor, c: Tensor, delta: Tensor, skip: Tensor):\n"
           "    def step(values):\n"
           "        i, memory, result = values\n"
           "        xt = Take(x, i, rank=2, index_rank=0)\n"
           "        dt = Reshape(Take(delta, i, rank=2, index_rank=0), (-1, 1))\n"
           "        bt = Take(b, i, rank=2, index_rank=0)\n"
           "        ct = Take(c, i, rank=2, index_rank=0)\n"
           "        update = Mul(Mul(dt, Reshape(xt, (-1, 1))), bt)\n"
           "        memory = Add(Mul(memory, Exp(Mul(dt, a))), update)\n"
           "        token = Add(Sum(Mul(memory, ct), axes=(-1,)), Mul(xt, skip))\n"
           "        result = Scatter(result, indices=Reshape(i, (1,)), values=token)\n"
           "        return Add(i, 1), memory, result\n"
           "    return While((Constant(0), initial[1], initial[2]),\n"
           "                 condition=lambda s: Compare(s[0], Dim(x, 0), predicate='lt'), body=step)\n"
           "def bind(context):\n"
           "    x, a, b, c, delta, skip, memory = (context.inputs[k] for k in physical_inputs)\n"
           "    counter, state, result = context.outputs\n"
           "    tokens, channels = x.shape\n"
           "    _, width = a.shape\n"
           "    if width.value is None or not 1 <= width.value <= 32 or a.shape != (channels, width):\n"
           "        raise ValueError('requires one to 32 states per channel')\n"
           "    if memory.shape != a.shape or state.shape != a.shape or skip.shape != (channels,):\n"
           "        raise ValueError('incompatible state dimensions')\n"
           "    if (counter.shape or counter.dtype != 'int64' or delta.shape != x.shape or result.shape != x.shape or\n"
           "            context.inputs['initial.2'].shape != x.shape or b.shape != (tokens, width) or c.shape != b.shape):\n"
           "        raise ValueError('incompatible selective scan dimensions')\n"
           "    for v in (x, a, delta, skip, memory, state, result):\n"
           "        if v.dtype != 'fp32' or v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous FP32 inputs and outputs')\n"
           "    def stride(v):\n"
           "        strides = v.strides or _contiguous_strides(v.shape)\n"
           "        if v.dtype != 'fp32':\n"
           "            raise ValueError('requires FP32 state coefficients')\n"
           "        return strides\n"
           "    bs, bc = stride(b)\n"
           "    cs, cc = stride(c)\n"
           "    return dict(tokens=tokens, channels=channels, width=width, b_stride=bs, b_column=bc, c_stride=cs, c_column=cc)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_ssm_mamba_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"b_stride", "size_t", offsetof(Parameters, b_stride), NULL},
        {"b_column", "size_t", offsetof(Parameters, b_column), NULL},
        {"c_stride", "size_t", offsetof(Parameters, c_stride), NULL},
        {"c_column", "size_t", offsetof(Parameters, c_column), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 4}, outputs[] = {8, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        7, 3, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_ssm_mamba_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
