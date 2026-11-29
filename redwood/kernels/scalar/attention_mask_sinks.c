#include "common.h"
#include <math.h>
#include <string.h>

static inline bool redwood_payload_size(size_t rows, size_t columns, uint32_t dtype, size_t *bytes) {
    size_t width = redwood_itemsize(dtype);
    if (!redwood_float(dtype) || (columns && rows > SIZE_MAX / width / columns)) {
        return false;
    }
    *bytes = rows * columns * width;
    return true;
}

static inline float redwood_read_float(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    (void)rows;
    (void)columns;
    return redwood_load(data, index, dtype).f;
}

#define HAS_MASK 1
#define HAS_SINKS 1
#define INPUT_COUNT 5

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
    uint32_t softcapped;
    float softcap;
    const size_t *mask_strides;
    size_t mask_rows;
    size_t mask_columns;
    uint32_t mask_dtype;
    uint32_t sink_dtype;
} RedwoodAttentionParameters;

typedef struct {
    void *output;
    const void *query;
    const void *keys;
    const void *values;
    const void *mask;
    const void *sinks;
    float *scratch;
    const RedwoodAttentionParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodAttentionTask;

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows, size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) &&
        redwood_span(3, shape, strides, &span) && span <= rows * columns;
}

static inline RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodAttentionParameters *p = (const RedwoodAttentionParameters *)parameters;
    for (size_t index = 0; index < INPUT_COUNT; ++index) {
        inputs[index] = 0;
    }
    outputs[0] = 0;
    *scratch = 0;
    if (p->output_dtype != REDWOOD_FP32) {
        return REDWOOD_ERROR;
    }
    if (p->heads == 0 || p->queries == 0) {
        return REDWOOD_OK;
    }
    if (p->rank != 3 || p->kv_heads == 0 || p->heads % p->kv_heads != 0 ||
        p->key_dim == 0 || p->value_dim == 0 || p->softcapped > 1 ||
        (p->softcapped && (!isfinite(p->softcap) || p->softcap <= 0)) ||
        !redwood_float(p->q_dtype) || !redwood_float(p->k_dtype) || !redwood_float(p->v_dtype) ||
        p->causal > 1 || p->windowed > 1 || p->default_scale > 1 ||
        p->queries > INT64_MAX || p->length > INT64_MAX ||
        p->heads > SIZE_MAX / p->queries || p->heads * p->queries > SIZE_MAX / redwood_itemsize(p->output_dtype) / p->value_dim) {
        return REDWOOD_ERROR;
    }
    size_t query_shape[] = {p->heads, p->queries, p->key_dim};
    size_t key_shape[] = {p->kv_heads, p->length, p->key_dim};
    size_t value_shape[] = {p->kv_heads, p->length, p->value_dim};
    if (!redwood_attention_span(query_shape, p->q_strides, p->q_rows, p->q_columns) ||
        !redwood_payload_size(p->q_rows, p->q_columns, p->q_dtype, &inputs[0])) {
        return REDWOOD_ERROR;
    }
    if (p->length != 0 && (!redwood_attention_span(key_shape, p->k_strides, p->k_rows, p->k_columns) ||
        !redwood_attention_span(value_shape, p->v_strides, p->v_rows, p->v_columns) ||
        !redwood_payload_size(p->k_rows, p->k_columns, p->k_dtype, &inputs[1]) ||
        !redwood_payload_size(p->v_rows, p->v_columns, p->v_dtype, &inputs[2]))) {
        return REDWOOD_ERROR;
    }
    if (HAS_MASK && p->length != 0) {
        size_t mask_shape[] = {p->heads, p->queries, p->length};
        if (!redwood_attention_span(mask_shape, p->mask_strides, p->mask_rows, p->mask_columns) ||
            !redwood_payload_size(p->mask_rows, p->mask_columns, p->mask_dtype, &inputs[3])) {
            return REDWOOD_ERROR;
        }
    }
    if (HAS_SINKS && !redwood_payload_size(1, p->heads, p->sink_dtype, &inputs[3 + HAS_MASK])) {
        return REDWOOD_ERROR;
    }
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    if (p->value_dim > SIZE_MAX - 64 || p->heads > SIZE_MAX / tiles ||
        p->heads * tiles > SIZE_MAX / sizeof(float) / (p->value_dim + 64)) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->heads * p->queries * p->value_dim * redwood_itemsize(p->output_dtype);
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
        float q = redwood_read_float(task->query, query + channel * p->q_strides[2], p->q_dtype, p->q_rows, p->q_columns);
        float k = redwood_read_float(task->keys, key + channel * p->k_strides[2], p->k_dtype, p->k_rows, p->k_columns);
        sum += q * k;
    }
    *score = sum;
    return REDWOOD_OK;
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
        float maximum = -INFINITY;
        float denominator = 0.0f;
        for (size_t block = 0; block < p->length; block += 64) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = p->length - block < 64 ? p->length - block : 64;
            float block_maximum = -INFINITY;
            for (size_t j = 0; j < count; ++j) {
                size_t key = kv_head * p->k_strides[0] + (block + j) * p->k_strides[1];
                float score = -INFINITY;
                if (block + j >= begin && block + j < end) {
                    RedwoodStatus status = redwood_attention_score(task, query, key, &score);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                    if (p->q_dtype == p->k_dtype) {
                        if (p->q_dtype == REDWOOD_FP16) {
                            score = redwood_fp16(redwood_to_fp16(score));
                        } else if (p->q_dtype == REDWOOD_BF16) {
                            score = redwood_bf16(redwood_to_bf16(score));
                        }
                    }
                    score *= scale;
                    if (p->softcapped) {
                        score = tanhf(score / p->softcap) * p->softcap;
                    }
                }
                if (HAS_MASK) {
                    size_t offset = head * p->mask_strides[0] + qi * p->mask_strides[1] + (block + j) * p->mask_strides[2];
                    score += redwood_load(task->mask, offset, p->mask_dtype).f;
                }
                scores[j] = score;
                block_maximum = fmaxf(block_maximum, score);
            }
            float next_maximum = fmaxf(maximum, block_maximum);
            float normalization_peak = next_maximum == -INFINITY ? 0.0f : next_maximum;
            float previous = maximum == -INFINITY ? 0.0f : expf(maximum - normalization_peak);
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
            for (size_t j = 0; j < count; ++j) {
                size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1];
                size_t channel = 0;
                for (; channel < p->value_dim; ++channel) {
                    if (p->value_dim > 1024 && (channel & 1023) == 0 &&
                        task->context->is_cancelled(task->context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    float v = redwood_read_float(task->values, value + channel * p->v_strides[2], p->v_dtype, p->v_rows, p->v_columns);
                    accumulator[channel] += scores[j] * v;
                }
            }
        }
        denominator = denominator > 0.0f ? denominator : 1.0f;
        if (HAS_SINKS) {
            float sink = redwood_load(task->sinks, head, p->sink_dtype).f;
            float peak = isnan(sink) ? sink : fmaxf(maximum, sink);
            if (peak == -INFINITY) {
                peak = 0;
            }
            float previous = p->length == 0 || (maximum == -INFINITY && !isnan(sink)) ?
                0 : expf(maximum - peak);
            denominator = denominator * previous + expf(sink - peak);
            for (size_t channel = 0; channel < p->value_dim; ++channel) {
                if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                accumulator[channel] *= previous;
            }
        }
        size_t output = (qi * p->heads + head) * p->value_dim;
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            RedwoodValue value;
            value.f = accumulator[channel] / (denominator > 0.0f ? denominator : 1.0f);
            redwood_store(task->output, output + channel, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_attention_mask_sinks(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodAttentionParameters *p = (const RedwoodAttentionParameters *)parameters;
    RedwoodAttentionTask task = {
        outputs[0], inputs[0], inputs[1], inputs[2], HAS_MASK ? inputs[3] : NULL,
        HAS_SINKS ? inputs[3 + HAS_MASK] : NULL, scratch, p, context
    };
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    return context->thread_pool->run(context->thread_pool->context, p->heads * tiles, redwood_attention_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_attention_mask_sinks_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _broadcast_strides, _contiguous_strides, _storage_shape, _product, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "import math\n"
           "physical_inputs = ('q', 'k', 'v', 'mask', 'sinks')\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, sinks: Tensor, *, causal: bool = True, scale = None, window = None, softcap = None, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, softcap=softcap, dtype=dtype, mask=mask, sinks=sinks),)\n"
           "def bind(context):\n"
           "    if context.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('extended attention requires FP32 output to preserve final-cast semantics')\n"
           "    result = _attention(context)\n"
           "    softcap = context.attrs.get('softcap')\n"
           "    if softcap is not None and (not isinstance(softcap, (int, float)) or not math.isfinite(softcap) or softcap <= 0):\n"
           "        raise ValueError('attention softcap must be finite and positive')\n"
           "    result.update(softcapped=int(softcap is not None), softcap=float(softcap) if softcap is not None else 1.0,\n"
           "                  mask_strides=(_constant_expression(0),) * 3, mask_rows=0, mask_columns=0, mask_dtype=_DTYPE_IDS['fp32'], sink_dtype=_DTYPE_IDS['fp32'])\n"
           "    for name in ('q', 'k', 'v'):\n"
           "        if context.inputs[name].dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "            raise ValueError('extended attention requires native floating tensors')\n"
           "    mask = context.inputs['mask']\n"
           "    q, k = context.inputs['q'], context.inputs['k']\n"
           "    if mask.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('attention mask must use native floating storage')\n"
           "    result['mask_strides'] = _broadcast_strides(mask.shape, (q.shape[1], q.shape[0], k.shape[0]), mask.strides)\n"
           "    result['mask_rows'], result['mask_columns'] = _storage_shape(mask)\n"
           "    result['mask_dtype'] = _DTYPE_IDS[mask.dtype]\n"
           "    sinks = context.inputs['sinks']\n"
           "    if sinks.dtype not in {'fp16', 'bf16', 'fp32'} or _product(sinks.shape) != context.inputs['q'].shape[1]:\n"
           "        raise ValueError('attention sinks require one floating scalar per query head')\n"
           "    if sinks.strides is not None and sinks.strides != _contiguous_strides(sinks.shape):\n"
           "        raise ValueError('attention sinks require contiguous storage')\n"
           "    result['sink_dtype'] = _DTYPE_IDS[sinks.dtype]\n"
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_attention_mask_sinks_parameters(void) {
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
        {"softcapped", "uint32_t", offsetof(RedwoodAttentionParameters, softcapped), NULL},
        {"softcap", "float", offsetof(RedwoodAttentionParameters, softcap), NULL},
        {"mask_strides", "size_t", offsetof(RedwoodAttentionParameters, mask_strides), "rank"},
        {"mask_rows", "size_t", offsetof(RedwoodAttentionParameters, mask_rows), NULL},
        {"mask_columns", "size_t", offsetof(RedwoodAttentionParameters, mask_columns), NULL},
        {"mask_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, mask_dtype), NULL},
        {"sink_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, sink_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodAttentionParameters), REDWOOD_ALIGNOF(RedwoodAttentionParameters),
        sizeof(fields) / sizeof(fields[0]), fields, INPUT_COUNT, 1,
        redwood_attention_requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_attention_mask_sinks_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
