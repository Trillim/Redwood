#include "common.h"
#include <arm_neon.h>

enum { CHANNELS_PER_TILE = 16 };

typedef struct {
    uint32_t channels, width, taps;
    float eps;
} Parameters;

typedef struct {
    const Parameters *p;
    const float *normalized, *matrix, *weight, *bias, *history;
    float *out, *gate, *tail;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->channels || !p->width || p->taps < 2 || p->taps > 32 ||
        p->width > 4096 || !isfinite(p->eps) || p->eps < 0 ||
        p->channels > SIZE_MAX / sizeof(float) / 2 / p->width ||
        p->channels > SIZE_MAX / sizeof(float) / p->taps) return REDWOOD_ERROR;
    inputs[0] = inputs[5] = p->width * sizeof(float);
    inputs[1] = p->channels * inputs[0] * 2;
    inputs[2] = p->channels * sizeof(float) * p->taps;
    inputs[3] = outputs[0] = outputs[1] = p->channels * sizeof(float);
    inputs[4] = outputs[2] = inputs[3] * (p->taps - 1);
    *scratch = inputs[0];
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 2 && input == 4;
}

static float dot(const float *a, const float *b, size_t width) {
    float32x4_t acc[4] = {0};
    size_t i = 0;
    for (; i + 16 <= width; i += 16) {
        for (size_t j = 0; j < 4; ++j) {
            acc[j] = vfmaq_f32(acc[j], vld1q_f32(a + i + 4 * j), vld1q_f32(b + i + 4 * j));
        }
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
    for (; i < width; ++i) sum += a[i] * b[i];
    return sum;
}

static float silu(float x) {
    float e = expf(-fabsf(x));
    return x * ((x >= 0.0f ? 1.0f : e) / (1.0f + e));
}

static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    size_t start = tile * CHANNELS_PER_TILE;
    size_t end = start + CHANNELS_PER_TILE;
    if (end > p->channels) end = p->channels;
    size_t history = p->taps - 1;
    for (size_t d = start; d < end; ++d) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        const float *row = task->matrix + d * p->width;
        float current = dot(task->normalized, row, p->width);
        task->gate[d] = silu(dot(task->normalized, row + (size_t)p->channels * p->width, p->width));
        const float *filter = task->weight + d * p->taps;
        const float *previous = task->history + d * history;
        float *tail = task->tail + d * history;
        float sum = 0.0f;
        for (size_t k = 0; k < history; ++k) {
            float value = previous[k];
            sum += value * filter[k];
            if (k) tail[k - 1] = value;
        }
        tail[history - 1] = current;
        task->out[d] = silu(sum + current * filter[history] + task->bias[d]);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_rms_projected_causal(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    const float *x = inputs[0], *norm = inputs[5];
    float *normalized = scratch;
    float scale = sqrtf(dot(x, x, p->width) / (float)p->width + p->eps);
    for (size_t i = 0; i < p->width; ++i) normalized[i] = (x[i] / scale) * norm[i];
    Task task = {p, normalized, inputs[1], inputs[2], inputs[3], inputs[4],
                 outputs[0], outputs[1], outputs[2], context};
    if (p->channels <= CHANNELS_PER_TILE) return compute(&task, 0, 0);
    size_t tiles = 1 + (p->channels - 1) / CHANNELS_PER_TILE;
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, tiles, compute, &task);
}

REDWOOD_KERNEL const char *redwood_neon_rms_projected_causal_rdl(void) {
    return "import math\n"
           "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'matrix', 'weight', 'bias', 'previous', 'norm')\n"
           "def pattern(x: Tensor, norm: Tensor, matrix: Tensor, weight: Tensor, bias: Tensor, previous: Tensor, *,\n"
           "                     groups: int, kernel: tuple, eps: float) -> tuple[Tensor, Tensor, Tensor]:\n"
           "    z = Linear(RMSNorm(x, weight=norm, eps=eps), matrix)\n"
           "    mixed = Slice(z, axis=1, stop=groups, rank=2)\n"
           "    gate = Silu(Slice(z, axis=1, start=groups, rank=2))\n"
           "    sequence = Concat((previous, Permute(mixed, (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    tail = Slice(sequence, axis=1, start=1-kernel[0], rank=2)\n"
           "    return Silu(Add(Permute(result, (1, 0)), bias)), gate, tail\n"
           "def bind(context):\n"
           "    x, matrix, weight, bias, history, norm = (context.inputs[name] for name in physical_inputs)\n"
           "    channels, kernel = context.attrs['groups'], context.attrs['kernel']\n"
           "    if not 1 <= channels <= 0xffffffff or len(kernel) != 1 or not 2 <= kernel[0] <= 32:\n"
           "        raise ValueError('requires a short depthwise filter')\n"
           "    width = x.shape[-1].value if len(x.shape) == 2 else None\n"
           "    if not width or width > 4096:\n"
           "        raise ValueError('requires positive projection width up to 4096')\n"
           "    taps = kernel[0]\n"
           "    tail = (channels, taps-1)\n"
           "    shapes = ((1, width), (width,), (2*channels, width), (channels, 1, taps), (channels,), tail)\n"
           "    for t, shape in zip((x, norm, matrix, weight, bias, history), shapes, strict=True):\n"
           "        if tuple(i.value for i in t.shape) != shape:\n"
           "            raise ValueError('incompatible projected causal convolution dimensions')\n"
           "        if t.dtype != 'fp32' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous FP32 operands')\n"
           "    for t, shape in zip(context.outputs, ((1, channels), (1, channels), tail), strict=True):\n"
           "        if tuple(i.value for i in t.shape) != shape or t.dtype != 'fp32':\n"
           "            raise ValueError('incompatible projected outputs')\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous outputs')\n"
           "    if not math.isfinite(context.attrs['eps']) or context.attrs['eps'] < 0:\n"
           "        raise ValueError('invalid RMS epsilon')\n"
           "    return dict(channels=channels, width=width, taps=taps, eps=context.attrs[\"eps\"])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_rms_projected_causal_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"taps", "uint32_t", offsetof(Parameters, taps), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4}, outputs[] = {4, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields,
        6, 3, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_rms_projected_causal_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
