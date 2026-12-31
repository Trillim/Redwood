#include "common.h"
#include <arm_neon.h>

enum { CHANNELS_PER_TILE = 32 };

typedef struct {
    uint32_t channels, rank, width;
} Parameters;

typedef struct {
    const Parameters *p;
    const void *const *inputs;
    float *output, *next_state;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->channels || !p->rank || p->rank > 1024 || !p->width || p->width > 256) return REDWOOD_ERROR;
    if (p->channels > SIZE_MAX / sizeof(float) / p->rank ||
        p->channels > SIZE_MAX / sizeof(float) / p->width) return REDWOOD_ERROR;
    inputs[0] = inputs[1] = inputs[4] = inputs[6] = outputs[0] = p->channels * sizeof(float);
    inputs[2] = (p->rank + 2 * p->width) * sizeof(float);
    inputs[3] = p->rank * inputs[0];
    inputs[5] = inputs[7] = outputs[1] = p->width * inputs[0];
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 7;
}

static float dot(const float *a, const float *b, size_t length) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= length; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < length; ++i) sum += a[i] * b[i];
    return sum;
}

static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    const float *x = task->inputs[0], *gate = task->inputs[1], *proj = task->inputs[2];
    const float *weight = task->inputs[3], *bias = task->inputs[4], *a = task->inputs[5];
    const float *skip = task->inputs[6], *state = task->inputs[7];
    const float *b = proj + p->rank, *c = b + p->width;
    size_t start = tile * CHANNELS_PER_TILE;
    size_t end = start + CHANNELS_PER_TILE;
    if (end > p->channels) end = p->channels;
    for (size_t d = start; d < end; ++d) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        float raw = dot(proj, weight + d * p->rank, p->rank) + bias[d];
        float dt = fmaxf(raw, 0.0f) + logf(1.0f + expf(-fabsf(raw)));
        float input = dt * x[d];
        size_t base = d * p->width;
        for (size_t j = 0; j < p->width; ++j) {
            size_t k = base + j;
            task->next_state[k] = state[k] * expf(dt * a[k]) + input * b[j];
        }
        float value = dot(task->next_state + base, c, p->width);
        task->output[d] = (value + x[d] * skip[d]) * gate[d];
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_selective_update(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    Task task = {p, inputs, outputs[0], outputs[1], context};
    if (p->channels <= CHANNELS_PER_TILE) return compute(&task, 0, 0);
    size_t tiles = 1 + (p->channels - 1) / CHANNELS_PER_TILE;
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, tiles, compute, &task);
}

REDWOOD_KERNEL const char *redwood_neon_selective_update_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'gate', 'proj', 'weight', 'bias', 'a', 'skip', 'state')\n"
           "def pattern(x: Tensor, gate: Tensor, proj: Tensor, weight: Tensor, bias: Tensor,\n"
           "                     a: Tensor, skip: Tensor, state: Tensor, *,\n"
           "                     channels: int, rank: int, width: int) -> tuple[Tensor, Tensor]:\n"
           "    low = Slice(proj, axis=1, stop=rank, rank=2)\n"
           "    b = Slice(proj, axis=1, start=rank, stop=rank + width, rank=2)\n"
           "    c = Slice(proj, axis=1, start=rank + width, rank=2)\n"
           "    dt = Softplus(Linear(low, weight, bias=bias))\n"
           "    dt = Reshape(dt, (-1, 1))\n"
           "    update = Mul(Mul(dt, Reshape(x, (-1, 1))), b)\n"
           "    state = Add(Mul(state, Exp(Mul(dt, a))), update)\n"
           "    value = Add(Sum(Mul(state, c), axes=(-1,)), Mul(Reshape(x, (-1,)), skip))\n"
           "    return Mul(gate, Reshape(value, (1, -1))), state\n"
           "def bind(context):\n"
           "    x, gate, proj, w, bias, a, skip, state = (context.inputs[name] for name in physical_inputs)\n"
           "    value, next_state = context.outputs\n"
           "    d, r, n = (context.attrs[k] for k in ('channels', 'rank', 'width'))\n"
           "    if not 1 <= d <= 0xffffffff or not 1 <= r <= 1024 or not 1 <= n <= 256:\n"
           "        raise ValueError('requires positive channel count, rank <= 1024 and width <= 256')\n"
           "    shapes = ((1, d), (1, d), (1, r+2*n), (d, r), (d,), (d, n), (d,), (d, n), (1, d), (d, n))\n"
           "    for t, shape in zip((x, gate, proj, w, bias, a, skip, state, value, next_state), shapes, strict=True):\n"
           "        if tuple(i.value for i in t.shape) != shape:\n"
           "            raise ValueError('incompatible packed selective update dimensions')\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 operands')\n"
           "    return dict(channels=d, rank=r, width=n)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_selective_update_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"rank", "uint32_t", offsetof(Parameters, rank), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        8, 2, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_selective_update_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
