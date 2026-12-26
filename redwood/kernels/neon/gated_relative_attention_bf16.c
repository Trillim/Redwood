#include "common.h"
#include <arm_neon.h>

typedef struct {
    unsigned int queries, length, values, heads, kv, window, full;
} Parameters;

enum { CHANNELS = 128, TILES = 64 };

static size_t score_stride(const Parameters *p) {
    return !p->full && p->window < p->length ? p->window : p->length;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->kv || !p->heads || p->heads % p->kv || !p->window || p->full > 1 ||
        p->length < p->queries || p->values != p->length ||
        p->length > SIZE_MAX / p->kv / CHANNELS / 2 ||
        p->queries > SIZE_MAX / p->heads / CHANNELS / 2 ||
        p->queries > SIZE_MAX / p->heads / p->window / 2) {
        return REDWOOD_ERROR;
    }
    size_t rows = (size_t)p->queries * p->heads;
    inputs[0] = inputs[5] = outputs[0] = rows * CHANNELS * sizeof(uint16_t);
    inputs[1] = inputs[2] = (size_t)p->length * p->kv * CHANNELS * sizeof(uint16_t);
    inputs[3] = rows * p->window * sizeof(uint16_t);
    inputs[4] = rows * sizeof(uint16_t);
    *scratch = (rows < TILES ? rows : TILES) * score_stride(p) * sizeof(float);
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *q, *k, *v, *rel, *sinks, *gate;
    uint16_t *out;
    float *scratch;
} Task;

static inline float32x4_t load4(const uint16_t *values) {
    return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(values), 16));
}

static inline float score(const float *q, const uint16_t *k) {
    float32x4_t sum[4] = {0};
    for (size_t d = 0; d < CHANNELS; d += 16) {
        for (size_t i = 0; i < 4; i++) {
            sum[i] = vfmaq_f32(sum[i], vld1q_f32(q + d + i * 4), load4(k + d + i * 4));
        }
    }
    float32x4_t sums = vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3]));
    return vaddvq_f32(sums) * 0.08838834764831845f;
}

static RedwoodStatus attention(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    size_t stride = (size_t)p->kv * CHANNELS;
    size_t rows = (size_t)p->queries * p->heads;
    float *scores = task->scratch + tile * score_stride(p);
    for (size_t row = tile; row < rows; row += TILES) {
        size_t end = p->length - p->queries + row / p->heads + 1;
        size_t count = !p->full && end > p->window ? p->window : end;
        size_t kv = row % p->heads / (p->heads / p->kv);
        size_t offset = (end - count) * stride + kv * CHANNELS;
        const uint16_t *rel = task->rel + row * p->window;
        float q[CHANNELS];
        for (size_t d = 0; d < CHANNELS; d += 4) {
            vst1q_f32(q + d, load4(task->q + row * CHANNELS + d));
        }
        float sink = redwood_bf16(task->sinks[row]);
        float high = sink;
        for (size_t j = 0; j < count; j++) {
            if (!(j % 256) && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t distance = count - 1 - j;
            float bias = distance < p->window ? redwood_bf16(rel[distance]) : 0;
            scores[j] = score(q, task->k + offset + j * stride) + bias;
            if (scores[j] > high) high = scores[j];
        }
        if (high == -INFINITY) high = 0;
        float total = expf(sink - high);
        for (size_t j = 0; j < count; j++) {
            if (!(j % 1024) && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            scores[j] = expf(scores[j] - high);
            total += scores[j];
        }
        float32x4_t acc[CHANNELS / 4] = {0};
        for (size_t j = 0; j < count; j++) {
            if (!(j % 256) && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            const uint16_t *v = task->v + offset + j * stride;
            float probability = scores[j] / (total > 0 ? total : 1);
            for (size_t i = 0; i < CHANNELS / 4; i++) {
                acc[i] = vfmaq_n_f32(acc[i], load4(v + i * 4), probability);
            }
        }
        for (size_t d = 0; d < CHANNELS; d++) {
            size_t i = row * CHANNELS + d;
            float gate = redwood_bf16(task->gate[i]);
            float e = expf(-fabsf(gate));
            float multiplier = (gate >= 0 ? 1.0f : e) / (1.0f + e);
            task->out[i] = redwood_to_bf16(acc[d / 4][d % 4] * multiplier);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_gated_relative_attention_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->queries) return REDWOOD_OK;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], outputs[0], scratch};
    size_t rows = (size_t)p->queries * p->heads;
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, rows < TILES ? rows : TILES, attention, &task);
}

REDWOOD_KERNEL const char *redwood_neon_gated_relative_attention_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('q', 'k', 'v', 'rel', 'sinks', 'gate')\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, rel: Tensor, sinks: Tensor, gate: Tensor,\n"
           "            *, heads: int, kv: int, dim: int, window: int, full: bool) -> tuple[Tensor, ...]:\n"
           "    length, count = Dim(k, 0), Dim(q, 0)\n"
           "    position = Add(Iota(count), Sub(length, count))\n"
           "    distance = Sub(Reshape(position, (-1, 1)), Iota(length))\n"
           "    near = Compare(distance, window, predicate=\"lt\")\n"
           "    causal = Compare(distance, 0, predicate=\"ge\")\n"
           "    local = Select(near, causal, False)\n"
           "    offsets = Add(distance, Reshape(Mul(Iota(count), window), (-1, 1)))\n"
           "    profiles = Reshape(Permute(rel, (0, 2, 1)), (-1, heads))\n"
           "    bias = Gather(profiles, indices=Reshape(offsets, (count, length, 1)), mask=local)\n"
           "    bias = Permute(bias, (2, 0, 1))\n"
           "    grouped = Permute(Reshape(q, (count, kv, heads // kv, dim)), (1, 2, 0, 3))\n"
           "    kt = Reshape(Permute(k, (1, 2, 0)), (kv, 1, dim, length))\n"
           "    scores = Reshape(Matmul(Cast(grouped, \"fp32\"), kt), (heads, count, length))\n"
           "    scores = Add(Mul(scores, dim ** -0.5), bias)\n"
           "    scores = Select(causal if full else local, scores, float(\"-inf\"))\n"
           "    sinks = Permute(sinks, (1, 0))\n"
           "    probs = Softmax(scores, sinks=Reshape(sinks, (heads, count, 1)))\n"
           "    probs = Reshape(probs, (kv, heads // kv, count, length))\n"
           "    vt = Reshape(Permute(v, (1, 0, 2)), (kv, 1, length, dim))\n"
           "    context = Permute(Matmul(probs, vt), (2, 0, 1, 3))\n"
           "    gated = Mul(Reshape(context, (count, heads * dim)), Sigmoid(Cast(gate, \"fp32\")))\n"
           "    return (Cast(gated, 'bf16'),)\n"
           "\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    q, k, v, rel, sinks, gate = inputs\n"
           "    heads, kv, dim, window = (c.attrs[name] for name in ('heads', 'kv', 'dim', 'window'))\n"
           "    if dim != 128 or not kv or not heads or heads % kv or not window:\n"
           "        raise ValueError('expected grouped attention with 128 channels')\n"
           "    if any(t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape)\n"
           "           for t in (*inputs, c.outputs[0])):\n"
           "        raise ValueError('expected contiguous BF16 inputs and output')\n"
           "    if tuple(len(t.shape) for t in inputs) != (3, 3, 3, 3, 2, 2):\n"
           "        raise ValueError('expected token-major attention inputs')\n"
           "    if any(tuple(d.value for d in t.shape[1:]) != shape for t, shape in zip(\n"
           "            inputs, ((heads, dim), (kv, dim), (kv, dim), (heads, window), (heads,), (heads * dim,)))):\n"
           "        raise ValueError('inconsistent head shapes')\n"
           "    if any(t.shape[0] != q.shape[0] for t in (rel, sinks, gate)) or c.outputs[0].shape != gate.shape:\n"
           "        raise ValueError('inconsistent query lengths')\n"
           "    return dict(queries=q.shape[0], length=k.shape[0], values=v.shape[0],\n"
           "                heads=heads, kv=kv, window=window, full=int(c.attrs['full']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_gated_relative_attention_bf16_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(queries), FIELD(length), FIELD(values), FIELD(heads), FIELD(kv), FIELD(window), FIELD(full)
    };
#undef FIELD
    static const size_t inputs[] = {2, 2, 2, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_gated_relative_attention_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
    return &caps;
}
