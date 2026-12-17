#include "common.h"
#include <arm_neon.h>
#include <stdatomic.h>

enum {
    ROWS_PER_TASK = 4,
    MAX_TASKS = 64,
    BLOCK_ROWS = 512,
    BLOCK_KEYS = 512,
    BLOCK_SLOTS = 16
};

typedef struct {
    size_t heads, kv_heads, queries, length, key_dim, value_dim, rank;
    const size_t *q_strides, *k_strides, *v_strides;
    size_t q_rows, q_columns, k_rows, k_columns, v_rows, v_columns;
    size_t window;
    uint32_t output_dtype, q_dtype, k_dtype, v_dtype, causal, windowed, default_scale;
    float scale;
    uint32_t sink_dtype;
} Parameters;

typedef struct {
    uint16_t *output;
    const uint16_t *q, *k, *v;
    const void *sinks;
    float *scratch;
    atomic_bool fallback;
    atomic_size_t next;
    size_t blocks;
    size_t tiles, tasks;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static size_t query_tiles(const Parameters *p) {
    return p->queries / ROWS_PER_TASK + (p->queries % ROWS_PER_TASK != 0);
}

static size_t block_rows(const Parameters *p) {
    /* Limit work outside each row's window for small query groups. */
    return p->windowed || p->heads / p->kv_heads < 4 ? 128 : BLOCK_ROWS;
}

static size_t block_count(const Parameters *p) {
    size_t rows = p->heads / p->kv_heads * p->queries;
    size_t block = block_rows(p);
    return p->kv_heads * (rows / block + (rows % block != 0));
}

static size_t block_stride(const Parameters *p) {
    size_t rows = p->heads / p->kv_heads * p->queries;
    size_t width = p->key_dim > p->value_dim ? p->key_dim : p->value_dim;
    size_t block = block_rows(p);
    return (rows < block ? rows : block) * (BLOCK_KEYS + p->key_dim + p->value_dim) +
           BLOCK_KEYS * width;
}

static bool input_span(const size_t *shape, const size_t *strides,
                       size_t rows, size_t columns, size_t *bytes) {
    size_t span;
    if ((columns && rows > SIZE_MAX / sizeof(uint16_t) / columns) ||
        !redwood_span(3, shape, strides, &span) || span > rows * columns ||
        strides[2] != 1) {
        return false;
    }
    *bytes = rows * columns * sizeof(uint16_t);
    return true;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = inputs[3] = outputs[0] = *scratch = 0;
    if (p->rank != 3 || p->q_dtype != REDWOOD_BF16 || p->k_dtype != REDWOOD_BF16 ||
        p->v_dtype != REDWOOD_BF16 || p->output_dtype != REDWOOD_BF16 ||
        !redwood_float(p->sink_dtype) || p->causal > 1 || p->windowed > 1 ||
        p->default_scale > 1 || (p->key_dim != 64 && p->key_dim != 128) ||
        (p->value_dim != 64 && p->value_dim != 128) || !p->kv_heads ||
        p->heads % p->kv_heads || p->queries > INT64_MAX || p->length > INT64_MAX) {
        return REDWOOD_ERROR;
    }
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    size_t q_shape[] = {p->heads, p->queries, p->key_dim};
    size_t k_shape[] = {p->kv_heads, p->length, p->key_dim};
    size_t v_shape[] = {p->kv_heads, p->length, p->value_dim};
    if (p->heads > SIZE_MAX / sizeof(uint16_t) / p->value_dim / p->queries ||
        p->heads > SIZE_MAX / redwood_itemsize(p->sink_dtype) ||
        !input_span(q_shape, p->q_strides, p->q_rows, p->q_columns, &inputs[0]) ||
        !input_span(k_shape, p->k_strides, p->k_rows, p->k_columns, &inputs[1]) ||
        !input_span(v_shape, p->v_strides, p->v_rows, p->v_columns, &inputs[2])) {
        return REDWOOD_ERROR;
    }
    size_t work = p->heads * query_tiles(p);
    size_t tasks = work < MAX_TASKS ? work : MAX_TASKS;
    if (p->length > SIZE_MAX / sizeof(float) / tasks) {
        return REDWOOD_ERROR;
    }
    inputs[3] = p->heads * redwood_itemsize(p->sink_dtype);
    outputs[0] = p->heads * p->queries * p->value_dim * sizeof(uint16_t);
    *scratch = tasks * p->length * sizeof(float);
    if (p->length >= 32) {
        size_t blocks = block_count(p);
        size_t slots = blocks < BLOCK_SLOTS ? blocks : BLOCK_SLOTS;
        size_t bytes = slots * block_stride(p) * sizeof(float);
        if (bytes > *scratch) {
            *scratch = bytes;
        }
        if (p->kv_heads > SIZE_MAX / p->length) {
            return REDWOOD_ERROR;
        }
    }
    return REDWOOD_OK;
}

static inline float32x4_t widen(uint16x4_t bits) {
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline uint32x4_t round_bf16(uint32x4_t bits) {
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
    return vaddq_u32(bits, bias);
}

static inline uint16x4_t narrow(float32x4_t value) {
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t rounded = vshrq_n_u32(round_bf16(bits), 16);
    uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    return vmovn_u32(vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded));
}

static inline __attribute__((always_inline)) float32x4_t score_channel4(
    float32x4_t sums, float32x4_t q, const uint16_t *k, size_t stride
) {
    uint16x4_t a = vld1_u16(k), b = vld1_u16(k + stride);
    uint16x4_t c = vld1_u16(k + 2 * stride), d = vld1_u16(k + 3 * stride);
    uint32x2_t ab_even = vreinterpret_u32_u16(vtrn1_u16(a, b));
    uint32x2_t ab_odd = vreinterpret_u32_u16(vtrn2_u16(a, b));
    uint32x2_t cd_even = vreinterpret_u32_u16(vtrn1_u16(c, d));
    uint32x2_t cd_odd = vreinterpret_u32_u16(vtrn2_u16(c, d));
    sums = vfmaq_laneq_f32(sums, widen(vreinterpret_u16_u32(vtrn1_u32(ab_even, cd_even))), q, 0);
    sums = vfmaq_laneq_f32(sums, widen(vreinterpret_u16_u32(vtrn1_u32(ab_odd, cd_odd))), q, 1);
    sums = vfmaq_laneq_f32(sums, widen(vreinterpret_u16_u32(vtrn2_u32(ab_even, cd_even))), q, 2);
    return vfmaq_laneq_f32(sums, widen(vreinterpret_u16_u32(vtrn2_u32(ab_odd, cd_odd))), q, 3);
}

static inline float32x4_t scores4(const uint16_t *q, const uint16_t *k, size_t stride, size_t width) {
    float32x4_t sums = vdupq_n_f32(0);
    for (size_t channel = 0; channel < width; channel += 4) {
        sums = score_channel4(sums, widen(vld1_u16(q + channel)), k + channel, stride);
    }
    return sums;
}

static inline void scores16(const uint16_t *q, const uint16_t *k, size_t stride,
                            size_t width, float scale, float *output) {
    const uint16_t *k1 = k + 4 * stride, *k2 = k + 8 * stride, *k3 = k + 12 * stride;
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (size_t channel = 0; channel < width; channel += 4) {
        float32x4_t query = widen(vld1_u16(q + channel));
        a = score_channel4(a, query, k + channel, stride);
        b = score_channel4(b, query, k1 + channel, stride);
        c = score_channel4(c, query, k2 + channel, stride);
        d = score_channel4(d, query, k3 + channel, stride);
    }
    vst1q_f32(output, vmulq_n_f32(widen(narrow(a)), scale));
    vst1q_f32(output + 4, vmulq_n_f32(widen(narrow(b)), scale));
    vst1q_f32(output + 8, vmulq_n_f32(widen(narrow(c)), scale));
    vst1q_f32(output + 12, vmulq_n_f32(widen(narrow(d)), scale));
}

static RedwoodStatus compute_scores(const Task *task, const uint16_t *q, const uint16_t *k,
                                     size_t begin, size_t end, float scale, float *scores) {
    const Parameters *p = task->p;
    size_t key = begin & ~(size_t)3;
    for (; key < begin; ++key) {
        scores[key] = -INFINITY;
    }
    for (; end > key && end - key >= 16; key += 16) {
        if (((key - begin) & 31) == 0 &&
            task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        scores16(q, k + key * p->k_strides[1], p->k_strides[1], p->key_dim, scale, scores + key);
    }
    for (; end > key && end - key >= 4; key += 4) {
        if (((key - begin) & 31) == 0 &&
            task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t sums = scores4(q, k + key * p->k_strides[1], p->k_strides[1], p->key_dim);
        vst1q_f32(scores + key, vmulq_n_f32(widen(narrow(sums)), scale));
    }
    for (; key < end; ++key) {
        const uint16_t *row = k + key * p->k_strides[1];
        float sum = 0.0f;
        for (size_t channel = 0; channel < p->key_dim; ++channel) {
            sum = fmaf(redwood_bf16(q[channel]), redwood_bf16(row[channel]), sum);
        }
        scores[key] = redwood_bf16(redwood_to_bf16(sum)) * scale;
    }
    size_t boundary = (end + 3) & ~(size_t)3;
    boundary = boundary < p->length ? boundary : p->length;
    for (; key < boundary; ++key) {
        scores[key] = -INFINITY;
    }
    size_t tail = p->length & ~(size_t)3;
    for (key = key > tail ? key : tail; key < p->length; ++key) {
        scores[key] = -INFINITY;
    }
    return REDWOOD_OK;
}

static inline float32x4_t exp_normal(float32x4_t x) {
    /* Match the FP32 softmax kernel's range reduction and polynomial. */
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
        if (vminvq_u32(vceqq_f32(x, vdupq_n_f32(-INFINITY))) == UINT32_MAX) {
            return vdupq_n_f32(0.0f);
        }
        float lanes[4];
        vst1q_f32(lanes, x);
        for (size_t lane = 0; lane < 4; ++lane) {
            lanes[lane] = lanes[lane] == -INFINITY ? 0.0f : expf(lanes[lane]);
        }
        return vld1q_f32(lanes);
    }
    return exp_normal(x);
}

static RedwoodStatus fill_mask(const Task *task, float *scores, size_t begin, size_t end) {
    for (size_t key = 0; key < begin; ++key) {
        if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        scores[key] = -INFINITY;
    }
    for (size_t key = end; key < task->p->length; ++key) {
        if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        scores[key] = -INFINITY;
    }
    return REDWOOD_OK;
}

static RedwoodStatus clear_scores(const Task *task, float *scores, size_t count) {
    for (size_t first = 0; first < count; first += 256) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t width = count - first < 256 ? count - first : 256;
        memset(scores + first, 0, width * sizeof(float));
    }
    return REDWOOD_OK;
}

static RedwoodStatus normalize(const Task *task, float *scores, float sink, size_t begin, size_t end) {
    size_t length = task->p->length;
    bool full_scan = isnan(sink);
    if (full_scan) {
        RedwoodStatus status = fill_mask(task, scores, begin, end);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    /* Keep the original four-lane sum order across the mask boundaries. */
    size_t full_vectors = length & ~(size_t)3;
    size_t first_vector = full_scan ? 0 : begin & ~(size_t)3;
    size_t last_vector = full_scan ? full_vectors : (end + 3) & ~(size_t)3;
    last_vector = last_vector < full_vectors ? last_vector : full_vectors;
    float maximum = -INFINITY;
    float32x4_t maximum4 = vdupq_n_f32(-INFINITY);
    bool precise = false;
    size_t key = first_vector;
    for (; key < last_vector; key += 4) {
        if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t value = vld1q_f32(scores + key);
        if (vminvq_u32(vceqq_f32(value, value)) != UINT32_MAX) {
            precise = true;
            break;
        }
        maximum4 = vmaxnmq_f32(maximum4, value);
    }
    if (!precise) {
        maximum = vmaxnmvq_f32(maximum4);
        for (key = full_vectors; key < length; ++key) {
            precise |= isnan(scores[key]);
            maximum = maximum >= scores[key] ? maximum : scores[key];
        }
    }
    if (precise) {
        if (!full_scan) {
            RedwoodStatus status = fill_mask(task, scores, begin, end);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        maximum = -INFINITY;
        for (key = 0; key < length; ++key) {
            if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            maximum = maximum >= scores[key] ? maximum : scores[key];
        }
    }
    maximum = maximum >= sink ? maximum : sink;
    if (maximum == -INFINITY) {
        maximum = 0.0f;
    }
    float32x4_t sum4 = vdupq_n_f32(0.0f);
    key = first_vector;
    for (; !precise && key < last_vector; key += 4) {
        if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t numerator = exp4(vsubq_f32(vld1q_f32(scores + key), vdupq_n_f32(maximum)));
        vst1q_f32(scores + key, numerator);
        sum4 = vaddq_f32(sum4, numerator);
    }
    float sink_numerator = expf(sink - maximum);
    float sum = precise ? 0.0f : vaddvq_f32(sum4) + sink_numerator;
    key = precise ? 0 : full_vectors;
    for (; key < length; ++key) {
        if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        scores[key] = expf(scores[key] - maximum);
        sum += scores[key];
    }
    if (precise) {
        sum += sink_numerator;
    }
    float denominator = sum > 0.0f ? sum : 1.0f;
    if (precise) {
        first_vector = 0;
        last_vector = full_vectors;
    }
    size_t first = first_vector < last_vector ? first_vector : last_vector;
    RedwoodStatus status = clear_scores(task, scores, first);
    if (status != REDWOOD_OK) {
        return status;
    }
    status = clear_scores(task, scores + last_vector, full_vectors - last_vector);
    if (status != REDWOOD_OK) {
        return status;
    }
    key = first_vector;
    for (; key < last_vector; key += 4) {
        if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        vst1q_f32(scores + key, vdivq_f32(vld1q_f32(scores + key), vdupq_n_f32(denominator)));
    }
    for (key = full_vectors; key < length; ++key) {
        scores[key] /= denominator;
    }
    return REDWOOD_OK;
}

static RedwoodStatus apply_values(const Task *task, const uint16_t *v, const float *probabilities,
                                   uint16_t *output) {
    const Parameters *p = task->p;
    for (size_t channel = 0; channel < p->value_dim; channel += 16) {
        float32x4_t a = vdupq_n_f32(0.0f), b = a, c = a, d = a;
        for (size_t key = 0; key < p->length; ++key) {
            if ((key & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const uint16_t *value = v + key * p->v_strides[1] + channel;
            float weight = probabilities[key];
            a = vfmaq_n_f32(a, widen(vld1_u16(value)), weight);
            b = vfmaq_n_f32(b, widen(vld1_u16(value + 4)), weight);
            c = vfmaq_n_f32(c, widen(vld1_u16(value + 8)), weight);
            d = vfmaq_n_f32(d, widen(vld1_u16(value + 12)), weight);
        }
        vst1_u16(output + channel, narrow(a));
        vst1_u16(output + channel + 4, narrow(b));
        vst1_u16(output + channel + 8, narrow(c));
        vst1_u16(output + channel + 12, narrow(d));
    }
    return REDWOOD_OK;
}

static RedwoodStatus attention_rows(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    float *scores = p->length ? task->scratch + index * p->length : NULL;
    size_t group = p->heads / p->kv_heads;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    for (size_t tile = index; tile < p->heads * task->tiles; tile += task->tasks) {
        size_t head = tile / task->tiles;
        size_t kv_head = head / group;
        size_t first = tile % task->tiles * ROWS_PER_TASK;
        size_t last = p->queries - first < ROWS_PER_TASK ? p->queries : first + ROWS_PER_TASK;
        float sink = redwood_load(task->sinks, head, p->sink_dtype).f;
        for (size_t row = first; row < last; ++row) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            uint16_t *output = task->output + (row * p->heads + head) * p->value_dim;
            if (p->length == 0) {
                memset(output, 0, p->value_dim * sizeof(*output));
                continue;
            }
            int64_t position = (int64_t)p->length - (int64_t)(p->queries - row);
            size_t end = p->causal ? (position < 0 ? 0 : (size_t)position + 1) : p->length;
            size_t begin = 0;
            if (p->windowed && position >= 0 && (size_t)position + 1 > p->window) {
                begin = (size_t)position + 1 - p->window;
            }
            const uint16_t *q = task->q + head * p->q_strides[0] + row * p->q_strides[1];
            const uint16_t *k = task->k + kv_head * p->k_strides[0];
            const uint16_t *v = task->v + kv_head * p->v_strides[0];
            RedwoodStatus status = compute_scores(task, q, k, begin, end, scale, scores);
            if (status != REDWOOD_OK) {
                return status;
            }
            status = normalize(task, scores, sink, begin, end);
            if (status != REDWOOD_OK) {
                return status;
            }
            status = apply_values(task, v, scores, output);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
    }
    return REDWOOD_OK;
}

static inline bool cancelled(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}

/* A masked probability still multiplies a non-finite value in the reference. */
static RedwoodStatus check_values(void *opaque, size_t index, size_t worker) {
    (void)worker;
    Task *task = opaque;
    const Parameters *p = task->p;
    if (cancelled(task)) {
        return REDWOOD_CANCELLED;
    }
    size_t rows = p->kv_heads * p->length;
    size_t first = index * 128;
    size_t last = rows - first < 128 ? rows : first + 128;
    uint16x8_t largest = vdupq_n_u16(0);
    for (size_t row = first; row < last; ++row) {
        const uint16_t *v = task->v + (row % p->kv_heads) * p->v_strides[0] +
                            (row / p->kv_heads) * p->v_strides[1];
        for (size_t i = 0; i < p->value_dim; i += 8) {
            largest = vmaxq_u16(largest, vandq_u16(vld1q_u16(v + i), vdupq_n_u16(0x7fff)));
        }
    }
    /* Leave room for the unnormalized value sum. */
    if (vmaxvq_u16(largest) >= 0x5f00) {
        atomic_store_explicit(&task->fallback, true, memory_order_relaxed);
    }
    return REDWOOD_OK;
}

/* Keep extreme dot products on the channel-ordered path. */
static bool pack(float *dst, const uint16_t *src, size_t rows, size_t width, size_t stride) {
    uint16x8_t largest = vdupq_n_u16(0);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t i = 0; i < width; i += 8) {
            uint16x8_t v = vld1q_u16(src + row * stride + i);
            largest = vmaxq_u16(largest, vandq_u16(v, vdupq_n_u16(0x7fff)));
            vst1q_f32(dst + row * width + i, widen(vget_low_u16(v)));
            vst1q_f32(dst + row * width + i + 4, widen(vget_high_u16(v)));
        }
    }
    return vmaxvq_u16(largest) < 0x4380;  /* BF16 256 */
}

static bool update_row(float *scores, size_t count, size_t begin, size_t end, float scale,
                       float *maximum, float *sum, float *values, size_t width) {
    if (begin >= end) {
        memset(scores, 0, count * sizeof(float));
        return true;
    }
    memset(scores, 0, begin * sizeof(float));
    memset(scores + end, 0, (count - end) * sizeof(float));
    /* Attention rounds the dot product to BF16 before applying scale. */
    float32x4_t peaks = vdupq_n_f32(*maximum);
    size_t key = begin;
    for (; end - key >= 4; key += 4) {
        float32x4_t dot = vld1q_f32(scores + key);
        uint32x4_t rounded = round_bf16(vreinterpretq_u32_f32(dot));
        float32x4_t scaled = vmulq_n_f32(vreinterpretq_f32_u32(vandq_u32(rounded, vdupq_n_u32(0xffff0000))), scale);
        vst1q_f32(scores + key, scaled);
        peaks = vmaxq_f32(peaks, scaled);
    }
    float peak = vmaxvq_f32(peaks);
    if (!isfinite(peak)) {
        return false;
    }
    for (; key < end; ++key) {
        scores[key] = redwood_bf16(redwood_to_bf16(scores[key])) * scale;
        if (!isfinite(scores[key])) {
            return false;
        }
        peak = fmaxf(peak, scores[key]);
    }
    if (peak > *maximum) {
        float factor = expf(*maximum - peak);
        *maximum = peak;
        *sum *= factor;
        for (size_t i = 0; i < width; i += 4) {
            vst1q_f32(values + i, vmulq_n_f32(vld1q_f32(values + i), factor));
        }
    }
    float32x4_t totals = vdupq_n_f32(0);
    key = begin;
    for (; end - key >= 16; key += 16) {
        float32x4x4_t block = vld1q_f32_x4(scores + key);
        float32x4_t low = vminq_f32(vminq_f32(block.val[0], block.val[1]), vminq_f32(block.val[2], block.val[3]));
        bool normal = vminvq_f32(low) - peak >= -87.0f;
        for (size_t i = 0; i < 4; ++i) {
            float32x4_t x = vsubq_f32(block.val[i], vdupq_n_f32(peak));
            block.val[i] = normal ? exp_normal(x) : exp4(x);
            totals = vaddq_f32(totals, block.val[i]);
        }
        vst1q_f32_x4(scores + key, block);
    }
    for (; end - key >= 4; key += 4) {
        float32x4_t weights = exp4(vsubq_f32(vld1q_f32(scores + key), vdupq_n_f32(peak)));
        totals = vaddq_f32(totals, weights);
        vst1q_f32(scores + key, weights);
    }
    *sum += vaddvq_f32(totals);
    for (; key < end; ++key) {
        scores[key] = expf(scores[key] - peak);
        *sum += scores[key];
    }
    return true;
}

static RedwoodStatus blocked_tile(Task *task, size_t tile, size_t slot) {
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    size_t group = p->heads / p->kv_heads;
    size_t kv_head = tile % p->kv_heads;
    size_t capacity = block_rows(p);
    size_t first = tile / p->kv_heads * capacity;
    size_t remaining = group * p->queries - first;
    size_t rows = remaining < capacity ? remaining : capacity;
    size_t d = p->key_dim, v = p->value_dim;
    float *scores = task->scratch + slot * block_stride(p);
    float *query = scores + rows * BLOCK_KEYS;
    float *output = query + rows * d;
    float *packed = output + rows * v;
    float maximum[BLOCK_ROWS], sum[BLOCK_ROWS];
    size_t begin[BLOCK_ROWS], end[BLOCK_ROWS];
    uint16_t *dst[BLOCK_ROWS];
    size_t start = p->length, stop = 0;
    float scale = p->default_scale ? 1.0f / sqrtf((float)d) : p->scale;
    memset(output, 0, rows * v * sizeof(float));
    for (size_t i = 0; i < rows; ++i) {
        size_t head = kv_head * group + (first + i) % group;
        size_t row = (first + i) / group;
        int64_t position = (int64_t)p->length - (int64_t)(p->queries - row);
        size_t limit = position < 0 ? 0 : (size_t)position + 1;
        begin[i] = p->windowed && limit > p->window ? limit - p->window : 0;
        end[i] = p->causal ? limit : p->length;
        if (begin[i] < start) {
            start = begin[i];
        }
        if (end[i] > stop) {
            stop = end[i];
        }
        /* The sink contributes one weight and an implicit zero value. */
        maximum[i] = redwood_load(task->sinks, head, p->sink_dtype).f;
        const uint16_t *q = task->q + head * p->q_strides[0] + row * p->q_strides[1];
        if (!isfinite(maximum[i]) || !pack(query + i * d, q, 1, d, 0)) {
            atomic_store_explicit(&task->fallback, true, memory_order_relaxed);
            return REDWOOD_OK;
        }
        sum[i] = 1;
        dst[i] = task->output + (row * p->heads + head) * v;
    }
    for (size_t block = start; block < stop; block += BLOCK_KEYS) {
        if (cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = stop - block < BLOCK_KEYS ? stop - block : BLOCK_KEYS;
        const uint16_t *kdata = task->k + kv_head * p->k_strides[0] + block * p->k_strides[1];
        if (!pack(packed, kdata, count, d, p->k_strides[1])) {
            atomic_store_explicit(&task->fallback, true, memory_order_relaxed);
            return REDWOOD_OK;
        }
        blas->sgemm(101, 111, 112, rows, count, d, 1, query, d, packed, d, 0, scores, BLOCK_KEYS);
        for (size_t i = 0; i < rows; ++i) {
            if ((i & 15) == 0 && cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            size_t lo = begin[i] > block ? begin[i] - block : 0;
            size_t hi = end[i] > block ? end[i] - block : 0;
            if (!update_row(scores + i * BLOCK_KEYS, count, lo, hi < count ? hi : count, scale,
                            &maximum[i], &sum[i], output + i * v, v)) {
                atomic_store_explicit(&task->fallback, true, memory_order_relaxed);
                return REDWOOD_OK;
            }
        }
        const uint16_t *vdata = task->v + kv_head * p->v_strides[0] + block * p->v_strides[1];
        if (!pack(packed, vdata, count, v, p->v_strides[1])) {
            atomic_store_explicit(&task->fallback, true, memory_order_relaxed);
            return REDWOOD_OK;
        }
        blas->sgemm(101, 111, 111, rows, v, count, 1, scores, BLOCK_KEYS, packed, v, 1, output, v);
    }
    for (size_t i = 0; i < rows; ++i) {
        for (size_t c = 0; c < v; c += 4) {
            float32x4_t value = vdivq_f32(vld1q_f32(output + i * v + c), vdupq_n_f32(sum[i]));
            vst1_u16(dst[i] + c, narrow(value));
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus blocked(void *opaque, size_t slot, size_t worker) {
    (void)worker;
    Task *task = opaque;
    const RedwoodBlas *blas = redwood_blas(task->context);
    unsigned previous = blas->get_threading();
    if (previous != 1 && blas->set_threading(1) != 0) {
        atomic_store_explicit(&task->fallback, true, memory_order_relaxed);
        return REDWOOD_OK;
    }
    RedwoodStatus status = REDWOOD_OK;
    while (!atomic_load_explicit(&task->fallback, memory_order_relaxed)) {
        size_t tile = atomic_fetch_add_explicit(&task->next, 1, memory_order_relaxed);
        if (tile >= task->blocks) {
            break;
        }
        if (cancelled(task)) {
            status = REDWOOD_CANCELLED;
            break;
        }
        status = blocked_tile(task, tile, slot);
        if (status != REDWOOD_OK) {
            break;
        }
    }
    if (previous != 1) {
        (void)blas->set_threading(previous);
    }
    return status;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_attention_sinks_bf16_blas(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    size_t tiles = query_tiles(p);
    size_t work = p->heads * tiles;
    size_t tasks = work < MAX_TASKS ? work : MAX_TASKS;
    Task task = {
        .output = outputs[0], .q = inputs[0], .k = inputs[1], .v = inputs[2], .sinks = inputs[3],
        .scratch = scratch, .tiles = tiles, .tasks = tasks, .p = p, .context = context,
        .blocks = block_count(p)
    };
    const RedwoodThreadPool *pool = context->thread_pool;
    const RedwoodBlas *blas = redwood_blas(context);
    if (p->length >= 32 && blas->get_threading && blas->set_threading) {
        if (p->windowed || (p->causal && p->queries > 1)) {
            size_t rows = p->kv_heads * p->length;
            size_t checks = rows / 128 + (rows % 128 != 0);
            RedwoodStatus status = pool->run(pool->context, checks, check_values, &task);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        size_t slots = task.blocks < BLOCK_SLOTS ? task.blocks : BLOCK_SLOTS;
        if (slots > pool->worker_count) {
            slots = pool->worker_count;
        }
        RedwoodStatus status = pool->run(pool->context, slots, blocked, &task);
        if (status != REDWOOD_OK || !atomic_load_explicit(&task.fallback, memory_order_relaxed)) {
            return status;
        }
    }
    return pool->run(pool->context, tasks, attention_rows, &task);
}

REDWOOD_KERNEL const char *redwood_neon_attention_sinks_bf16_blas_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _bf16_attention, _contiguous_strides, _product, _DTYPE_IDS\n"
           "physical_inputs = ('q', 'k', 'v', 'sinks')\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, sinks: Tensor, *, causal: bool = True, scale = None, window = None, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype, sinks=sinks),)\n"
           "def bind(context):\n"
           "    if context.outputs[0].dtype != 'bf16' or context.attrs.get('softcap') is not None:\n"
           "        raise ValueError('this attention kernel requires BF16 output and uncapped scores')\n"
           "    if context.inputs['v'].shape[1] != context.inputs['k'].shape[1]:\n"
           "        raise ValueError('fused attention requires matching key and value geometry')\n"
           "    result = _bf16_attention(context)\n"
           "    sinks = context.inputs['sinks']\n"
           "    if sinks.dtype not in {'fp16', 'bf16', 'fp32'} or _product(sinks.shape) != context.inputs['q'].shape[1]:\n"
           "        raise ValueError('attention sinks require one floating scalar per query head')\n"
           "    if sinks.strides is not None and sinks.strides != _contiguous_strides(sinks.shape):\n"
           "        raise ValueError('attention sinks require contiguous storage')\n"
           "    result['sink_dtype'] = _DTYPE_IDS[sinks.dtype]\n"
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_attention_sinks_bf16_blas_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"kv_heads", "size_t", offsetof(Parameters, kv_heads), NULL},
        {"queries", "size_t", offsetof(Parameters, queries), NULL},
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"key_dim", "size_t", offsetof(Parameters, key_dim), NULL},
        {"value_dim", "size_t", offsetof(Parameters, value_dim), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"q_strides", "size_t", offsetof(Parameters, q_strides), "rank"},
        {"k_strides", "size_t", offsetof(Parameters, k_strides), "rank"},
        {"v_strides", "size_t", offsetof(Parameters, v_strides), "rank"},
        {"q_rows", "size_t", offsetof(Parameters, q_rows), NULL},
        {"q_columns", "size_t", offsetof(Parameters, q_columns), NULL},
        {"k_rows", "size_t", offsetof(Parameters, k_rows), NULL},
        {"k_columns", "size_t", offsetof(Parameters, k_columns), NULL},
        {"v_rows", "size_t", offsetof(Parameters, v_rows), NULL},
        {"v_columns", "size_t", offsetof(Parameters, v_columns), NULL},
        {"window", "size_t", offsetof(Parameters, window), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"q_dtype", "uint32_t", offsetof(Parameters, q_dtype), NULL},
        {"k_dtype", "uint32_t", offsetof(Parameters, k_dtype), NULL},
        {"v_dtype", "uint32_t", offsetof(Parameters, v_dtype), NULL},
        {"causal", "uint32_t", offsetof(Parameters, causal), NULL},
        {"windowed", "uint32_t", offsetof(Parameters, windowed), NULL},
        {"default_scale", "uint32_t", offsetof(Parameters, default_scale), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL},
        {"sink_dtype", "uint32_t", offsetof(Parameters, sink_dtype), NULL},
    };
    static const size_t inputs[] = {2, 2, 2, 1}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters),
        sizeof(fields) / sizeof(fields[0]), fields, 4, 1,
        requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_attention_sinks_bf16_blas_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM | REDWOOD_CAP_PLATFORM_BLAS
    };
    return &capabilities;
}
