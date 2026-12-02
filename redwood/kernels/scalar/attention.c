#include "common.h"
#include <math.h>
#include <string.h>



typedef struct {
    size_t heads;
    size_t kv_heads;
    size_t queries;
    size_t length;
    size_t key_dim;
    size_t value_dim;
    size_t rank;
    const size_t *q_strides;
    const size_t *k_strides;
    const size_t *v_strides;
    size_t q_rows;
    size_t q_columns;
    size_t k_rows;
    size_t k_columns;
    size_t v_rows;
    size_t v_columns;
    size_t window;
    uint32_t output_dtype;
    uint32_t q_dtype;
    uint32_t k_dtype;
    uint32_t v_dtype;
    uint32_t causal;
    uint32_t windowed;
    uint32_t default_scale;
    float scale;
} RedwoodAttentionParameters;

typedef struct {
    void *output;
    const void *query;
    const void *keys;
    const void *values;
    float *scratch;
    const RedwoodAttentionParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodAttentionTask;

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows, size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) &&
        redwood_span(3, shape, strides, &span) && span <= rows * columns;
}

static bool short_bf16_attention(const RedwoodAttentionParameters *p) {
    return p->q_dtype == REDWOOD_BF16 && p->k_dtype == REDWOOD_BF16 &&
        p->v_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 &&
        p->length <= 64 && p->key_dim <= 1024 && p->value_dim <= 1024;
}

static inline RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodAttentionParameters *p = (const RedwoodAttentionParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    inputs[2] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if (p->heads == 0 || p->queries == 0) {
        return REDWOOD_OK;
    }
    if (p->rank != 3 || p->kv_heads == 0 || p->heads % p->kv_heads != 0 ||
        p->key_dim == 0 || p->value_dim == 0 || !redwood_float(p->output_dtype) || p->causal > 1 || p->windowed > 1 || p->default_scale > 1 ||
        p->queries > INT64_MAX || p->length > INT64_MAX ||
        p->heads > SIZE_MAX / p->queries || p->heads * p->queries > SIZE_MAX / redwood_itemsize(p->output_dtype) / p->value_dim) {
        return REDWOOD_ERROR;
    }
    size_t query_shape[] = {p->heads, p->queries, p->key_dim};
    size_t key_shape[] = {p->kv_heads, p->length, p->key_dim};
    size_t value_shape[] = {p->kv_heads, p->length, p->value_dim};
    if (!redwood_attention_span(query_shape, p->q_strides, p->q_rows, p->q_columns) ||
        !redwood_packed_payload_size(p->q_rows, p->q_columns, p->q_dtype, &inputs[0])) {
        return REDWOOD_ERROR;
    }
    if (p->length != 0 && (!redwood_attention_span(key_shape, p->k_strides, p->k_rows, p->k_columns) ||
        !redwood_attention_span(value_shape, p->v_strides, p->v_rows, p->v_columns) ||
        !redwood_packed_payload_size(p->k_rows, p->k_columns, p->k_dtype, &inputs[1]) ||
        !redwood_packed_payload_size(p->v_rows, p->v_columns, p->v_dtype, &inputs[2]))) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->heads * p->queries * p->value_dim * redwood_itemsize(p->output_dtype);
    if (short_bf16_attention(p)) {
        return REDWOOD_OK;
    }
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    if (p->value_dim > SIZE_MAX - 64 || p->heads > SIZE_MAX / tiles ||
        p->heads * tiles > SIZE_MAX / sizeof(float) / (p->value_dim + 64)) {
        return REDWOOD_ERROR;
    }
    *scratch = p->heads * tiles * (p->value_dim + 64) * sizeof(float);
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_attention_score(
    const RedwoodAttentionTask *task, size_t query, size_t key, float *score
) {
    const RedwoodAttentionParameters *p = task->parameters;
    float sum = 0.0f;
    size_t channel = 0;
    for (; channel < p->key_dim; ++channel) {
        if (p->key_dim > 1024 && (channel & 1023) == 0 &&
            task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float q = redwood_packed_read_float(task->query, query + channel * p->q_strides[2], p->q_dtype, p->q_rows, p->q_columns);
        float k = redwood_packed_read_float(task->keys, key + channel * p->k_strides[2], p->k_dtype, p->k_rows, p->k_columns);
        sum += q * k;
    }
    *score = sum;
    return REDWOOD_OK;
}

static float bf16_score64(const float *query, const uint16_t *key) {
    float sum = 0.0f;
    for (size_t channel = 0; channel < 64; ++channel) {
        sum += query[channel] * redwood_bf16(key[channel]);
    }
    return sum;
}

static void bf16_values64(float *restrict accumulator, const uint16_t *values,
                          size_t stride, const float *scores, size_t count) {
    for (size_t j = 0; j < count; ++j) {
        const uint16_t *row = values + j * stride;
        float score = scores[j];
        for (size_t channel = 0; channel < 64; ++channel) {
            accumulator[channel] += score * redwood_bf16(row[channel]);
        }
    }
}

static inline RedwoodStatus redwood_attention_task(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = (const RedwoodAttentionTask *)opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    size_t head = index / tiles;
    size_t kv_head = head / (p->heads / p->kv_heads);
    size_t first = (index % tiles) * 16;
    size_t last = p->queries - first < 16 ? p->queries : first + 16;
    float *scores = task->scratch + index * (p->value_dim + 64);
    float *accumulator = scores + 64;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    bool bf16_decode = p->queries <= 4 && p->key_dim == 64 && p->value_dim == 64 &&
        p->q_dtype == REDWOOD_BF16 && p->k_dtype == REDWOOD_BF16 && p->v_dtype == REDWOOD_BF16 &&
        p->q_strides[2] == 1 && p->k_strides[2] == 1 && p->v_strides[2] == 1 &&
        (((uintptr_t)task->query | (uintptr_t)task->keys | (uintptr_t)task->values) & 1) == 0;
    for (size_t qi = first; qi < last; ++qi) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            accumulator[channel] = 0.0f;
        }
        int64_t position = (int64_t)p->length - (int64_t)p->queries + (int64_t)qi;
        size_t end = p->causal ? (position < 0 ? 0 : (size_t)position + 1) : p->length;
        size_t begin = 0;
        if (p->windowed && position >= 0 && (uint64_t)position + 1 > p->window) {
            begin = (size_t)position + 1 - p->window;
        }
        size_t query = head * p->q_strides[0] + qi * p->q_strides[1];
        float query64[64];
        if (bf16_decode) {
            const uint16_t *row = (const uint16_t *)task->query + query;
            for (size_t channel = 0; channel < 64; ++channel) {
                query64[channel] = redwood_bf16(row[channel]);
            }
        }
        float maximum = -INFINITY;
        float denominator = 0.0f;
        for (size_t block = begin; block < end; block += 64) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = end - block < 64 ? end - block : 64;
            float block_maximum = -INFINITY;
            for (size_t j = 0; j < count; ++j) {
                size_t key = kv_head * p->k_strides[0] + (block + j) * p->k_strides[1];
                if (bf16_decode) {
                    scores[j] = bf16_score64(query64, (const uint16_t *)task->keys + key);
                } else {
                    RedwoodStatus status = redwood_attention_score(task, query, key, &scores[j]);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                }
                scores[j] *= scale;
                block_maximum = fmaxf(block_maximum, scores[j]);
            }
            float next_maximum = fmaxf(maximum, block_maximum);
            float previous = maximum == -INFINITY ? 0.0f : expf(maximum - next_maximum);
            float block_sum = 0.0f;
            for (size_t j = 0; j < count; ++j) {
                scores[j] = expf(scores[j] - (next_maximum == -INFINITY ? 0.0f : next_maximum));
                block_sum += scores[j];
            }
            for (size_t channel = 0; channel < p->value_dim; ++channel) {
                if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                accumulator[channel] *= previous;
            }
            denominator = denominator * previous + block_sum;
            maximum = next_maximum;
            if (bf16_decode) {
                size_t value = kv_head * p->v_strides[0] + block * p->v_strides[1];
                bf16_values64(accumulator, (const uint16_t *)task->values + value, p->v_strides[1], scores, count);
                continue;
            }
            for (size_t j = 0; j < count; ++j) {
                size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1];
                size_t channel = 0;
                for (; channel < p->value_dim; ++channel) {
                    if (p->value_dim > 1024 && (channel & 1023) == 0 &&
                        task->context->is_cancelled(task->context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    float v = redwood_packed_read_float(task->values, value + channel * p->v_strides[2], p->v_dtype, p->v_rows, p->v_columns);
                    accumulator[channel] += scores[j] * v;
                }
            }
        }
        denominator = denominator > 0.0f ? denominator : 1.0f;
        size_t output = (qi * p->heads + head) * p->value_dim;
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            RedwoodValue value;
            value.f = accumulator[channel] / denominator;
            redwood_store(task->output, output + channel, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus short_bf16_tile(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    const uint16_t *query = task->query, *keys = task->keys, *values = task->values;
    uint16_t *output = task->output;
    size_t group = p->heads / p->kv_heads;
    size_t group_rows = group * p->queries;
    size_t tiles = group_rows / 4 + (group_rows % 4 != 0);
    size_t kv_head = index / tiles, first = index % tiles * 4;
    size_t rows = group_rows - first < 4 ? group_rows - first : 4;
    size_t begin[4], end[4];
    const uint16_t *queries[4];
    uint16_t *outputs[4];
    size_t first_key = p->length, last_key = 0;
    for (size_t lane = 0; lane < rows; ++lane) {
        size_t head = kv_head * group + (first + lane) / p->queries;
        size_t position = (first + lane) % p->queries;
        size_t distance = p->queries - position;
        size_t position_end = distance > p->length ? 0 : p->length - distance + 1;
        queries[lane] = query + head * p->q_strides[0] + position * p->q_strides[1];
        outputs[lane] = output + (position * p->heads + head) * p->value_dim;
        begin[lane] = p->windowed && position_end > p->window ? position_end - p->window : 0;
        end[lane] = p->causal ? position_end : p->length;
        if (begin[lane] < first_key) first_key = begin[lane];
        if (end[lane] > last_key) last_key = end[lane];
    }
    float scores[4][64];
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    float peak[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (size_t key = first_key; key < last_key; ++key) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        const uint16_t *k = keys + kv_head * p->k_strides[0] + key * p->k_strides[1];
        float sums[4] = {0};
        for (size_t channel = 0; channel < p->key_dim; ++channel) {
            float value = redwood_bf16(k[channel * p->k_strides[2]]);
            for (size_t lane = 0; lane < rows; ++lane) {
                sums[lane] += redwood_bf16(queries[lane][channel * p->q_strides[2]]) * value;
            }
        }
        for (size_t lane = 0; lane < rows; ++lane) {
            if (key >= begin[lane] && key < end[lane]) {
                scores[lane][key] = sums[lane] * scale;
                peak[lane] = fmaxf(peak[lane], scores[lane][key]);
            }
        }
    }
    float denominators[4];
    for (size_t lane = 0; lane < rows; ++lane) {
        float sum = 0.0f;
        float maximum = peak[lane] == -INFINITY ? 0.0f : peak[lane];
        for (size_t key = begin[lane]; key < end[lane]; ++key) {
            scores[lane][key] = expf(scores[lane][key] - maximum);
            sum += scores[lane][key];
        }
        denominators[lane] = sum > 0.0f ? sum : 1.0f;
    }
    for (size_t first_channel = 0; first_channel < p->value_dim; first_channel += 32) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t channels = p->value_dim - first_channel < 32 ? p->value_dim - first_channel : 32;
        float sums[4][32] = {{0}};
        for (size_t key = first_key; key < last_key; ++key) {
            const uint16_t *value = values + kv_head * p->v_strides[0] + key * p->v_strides[1];
            for (size_t channel = 0; channel < channels; ++channel) {
                float decoded = redwood_bf16(value[(first_channel + channel) * p->v_strides[2]]);
                for (size_t lane = 0; lane < rows; ++lane) {
                    if (key >= begin[lane] && key < end[lane]) {
                        sums[lane][channel] += scores[lane][key] * decoded;
                    }
                }
            }
        }
        for (size_t lane = 0; lane < rows; ++lane) {
            for (size_t channel = 0; channel < channels; ++channel) {
                outputs[lane][first_channel + channel] = redwood_to_bf16(sums[lane][channel] / denominators[lane]);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_attention(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodAttentionParameters *p = (const RedwoodAttentionParameters *)parameters;
    RedwoodAttentionTask task = {(float *)outputs[0], inputs[0], inputs[1], inputs[2], (float *)scratch, p, context};
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    if (short_bf16_attention(p)) {
        size_t group_rows = (p->heads / p->kv_heads) * p->queries;
        size_t tiles = group_rows / 4 + (group_rows % 4 != 0);
        return context->thread_pool->run(context->thread_pool->context, p->kv_heads * tiles, short_bf16_tile, &task);
    }
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    return context->thread_pool->run(context->thread_pool->context, p->heads * tiles, redwood_attention_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_attention_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention as bind\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale = None, window = None, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_attention_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(RedwoodAttentionParameters, heads), NULL},
        {"kv_heads", "size_t", offsetof(RedwoodAttentionParameters, kv_heads), NULL},
        {"queries", "size_t", offsetof(RedwoodAttentionParameters, queries), NULL},
        {"length", "size_t", offsetof(RedwoodAttentionParameters, length), NULL},
        {"key_dim", "size_t", offsetof(RedwoodAttentionParameters, key_dim), NULL},
        {"value_dim", "size_t", offsetof(RedwoodAttentionParameters, value_dim), NULL},
        {"rank", "size_t", offsetof(RedwoodAttentionParameters, rank), NULL},
        {"q_strides", "size_t", offsetof(RedwoodAttentionParameters, q_strides), "rank"},
        {"k_strides", "size_t", offsetof(RedwoodAttentionParameters, k_strides), "rank"},
        {"v_strides", "size_t", offsetof(RedwoodAttentionParameters, v_strides), "rank"},
        {"q_rows", "size_t", offsetof(RedwoodAttentionParameters, q_rows), NULL},
        {"q_columns", "size_t", offsetof(RedwoodAttentionParameters, q_columns), NULL},
        {"k_rows", "size_t", offsetof(RedwoodAttentionParameters, k_rows), NULL},
        {"k_columns", "size_t", offsetof(RedwoodAttentionParameters, k_columns), NULL},
        {"v_rows", "size_t", offsetof(RedwoodAttentionParameters, v_rows), NULL},
        {"v_columns", "size_t", offsetof(RedwoodAttentionParameters, v_columns), NULL},
        {"window", "size_t", offsetof(RedwoodAttentionParameters, window), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, output_dtype), NULL},
        {"q_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, q_dtype), NULL},
        {"k_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, k_dtype), NULL},
        {"v_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, v_dtype), NULL},
        {"causal", "uint32_t", offsetof(RedwoodAttentionParameters, causal), NULL},
        {"windowed", "uint32_t", offsetof(RedwoodAttentionParameters, windowed), NULL},
        {"default_scale", "uint32_t", offsetof(RedwoodAttentionParameters, default_scale), NULL},
        {"scale", "float", offsetof(RedwoodAttentionParameters, scale), NULL},
    };
    static const size_t inputs[] = {1, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodAttentionParameters), REDWOOD_ALIGNOF(RedwoodAttentionParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 3, 1,
        redwood_attention_requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_attention_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
