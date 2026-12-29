#include "common.h"
#include <arm_neon.h>

typedef struct {
    uint32_t tokens, channels;
} Parameters;

typedef struct {
    const Parameters *p;
    const uint16_t *mixed, *weight, *previous;
    uint16_t *result, *next;
    const RedwoodKernelContext *context;
} Task;

static inline float32x4_t unpack(uint16x4_t bits) {
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline uint16x4_t pack(float32x4_t x) {
    const uint32x4_t bits = vreinterpretq_u32_f32(x);
    const uint32x4_t odd = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    const uint32x4_t bias = vaddq_u32(odd, vdupq_n_u32(0x7fff));
    const uint32x4_t quiet = vorrq_u32(bits, vdupq_n_u32(0x400000));
    return vshrn_n_u32(vbslq_u32(vceqq_f32(x, x), vaddq_u32(bits, bias), quiet), 16);
}

static inline uint16x4_t sample(const uint16_t *x, size_t channels) {
    return pack(vmulq_f32(unpack(vld1_u16(x)), unpack(vld1_u16(x + 2 * channels))));
}

enum { TILE_CHANNELS = 64, TILE_ROWS = 64 };

static RedwoodStatus convolve(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    size_t channels = task->p->channels, tokens = task->p->tokens;
    size_t blocks = (channels + TILE_CHANNELS - 1) / TILE_CHANNELS;
    size_t first = tile / blocks * TILE_ROWS, start = tile % blocks * TILE_CHANNELS;
    for (size_t c = start; c < start + TILE_CHANNELS && c < channels; c += 4) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        uint16x4x3_t weight = vld3_u16(task->weight + 3 * c);
        uint16x4x2_t history;
        const uint16_t *x = task->mixed + first * 3 * channels + c;
        if (first) {
            history.val[0] = sample(x - 6 * channels, channels);
            history.val[1] = sample(x - 3 * channels, channels);
        } else {
            history = vld2_u16(task->previous + 2 * c);
        }
        for (size_t t = first; t < first + TILE_ROWS && t < tokens; ++t) {
            uint16x4_t current = sample(x, channels);
            float32x4_t sum = vmulq_f32(unpack(history.val[0]), unpack(weight.val[0]));
            sum = vfmaq_f32(sum, unpack(history.val[1]), unpack(weight.val[1]));
            sum = vfmaq_f32(sum, unpack(current), unpack(weight.val[2]));
            float32x4_t gate = unpack(vld1_u16(x + channels));
            vst1_u16(task->result + t * channels + c, pack(vmulq_f32(gate, unpack(pack(sum)))));
            history.val[0] = history.val[1];
            history.val[1] = current;
            if (t + 1 < tokens) x += 3 * channels;
        }
        if (first + TILE_ROWS >= tokens) vst2_u16(task->next + 2 * c, history);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_gated_causal_conv(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    Task task = {p, inputs[0], inputs[1], inputs[2], outputs[0], outputs[1], context};
    size_t blocks = (p->channels + TILE_CHANNELS - 1) / TILE_CHANNELS;
    size_t tiles = blocks * ((p->tokens + TILE_ROWS - 1) / TILE_ROWS);
    if ((size_t)p->tokens * p->channels <= 4096) {
        for (size_t i = 0; i < tiles; ++i) {
            RedwoodStatus status = convolve(&task, i, 0);
            if (status != REDWOOD_OK) return status;
        }
        return REDWOOD_OK;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, tiles, convolve, &task);
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->tokens || !p->channels || p->channels % 4 || p->tokens > UINT32_MAX / 3 / p->channels) {
        return REDWOOD_ERROR;
    }
    outputs[0] = (size_t)p->tokens * p->channels * sizeof(uint16_t);
    inputs[0] = 3 * outputs[0];
    inputs[1] = 3ull * p->channels * sizeof(uint16_t);
    inputs[2] = outputs[1] = 2ull * p->channels * sizeof(uint16_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_neon_gated_causal_conv_rdl(void) {
    return "from redwood.rdl import Cast, Concat, Conv, Mul, Permute, Slice, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(mixed: Tensor, weight: Tensor, previous: Tensor, *, groups: int) -> tuple[Tensor, ...]:\n"
           "    b = Slice(mixed, axis=1, stop=groups, rank=2)\n"
           "    c = Slice(mixed, axis=1, start=groups, stop=2 * groups, rank=2)\n"
           "    x = Slice(mixed, axis=1, start=2 * groups, rank=2)\n"
           "    sequence = Concat((previous, Permute(Mul(b, x), (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=(3,), groups=groups)\n"
           "    tail = Slice(sequence, axis=1, start=-2, rank=2)\n"
           "    return Mul(c, Cast(Permute(result, (1, 0)), \"bf16\")), tail\n"
           "def bind(c):\n"
           "    x, w, prev = (c.inputs[k] for k in ('mixed', 'weight', 'previous'))\n"
           "    groups = c.attrs['groups']\n"
           "    if (len(x.shape) != 2 or x.shape[1].value != 3 * groups or\n"
           "        tuple(d.value for d in w.shape) != (groups, 1, 3) or\n"
           "        tuple(d.value for d in prev.shape) != (groups, 2)):\n"
           "        raise ValueError('expected two gates and a depthwise three-tap filter')\n"
           "    if any(t.dtype != 'bf16' or (t.strides and t.strides != _contiguous_strides(t.shape))\n"
           "           for t in (x, w, prev, *c.outputs)):\n"
           "        raise ValueError('expected contiguous BF16 tensors')\n"
           "    if groups % 4:\n"
           "        raise ValueError('expected four-channel groups')\n"
           "    return dict(tokens=x.shape[0], channels=groups)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_gated_causal_conv_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "uint32_t", offsetof(Parameters, tokens), NULL},
        {"channels", "uint32_t", offsetof(Parameters, channels), NULL}
    };
    static const size_t inputs[] = {2, 2, 2}, outputs[] = {2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 3, 2,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_gated_causal_conv_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
