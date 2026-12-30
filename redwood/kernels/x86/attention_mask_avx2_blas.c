#include "common.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))

REDWOOD_AVX2 static inline float sum8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum,sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum,sum));
}
REDWOOD_AVX2 static inline __m256 exp_negative(__m256 original) {
    __m256 x = _mm256_max_ps(_mm256_set1_ps(-104.0f), _mm256_min_ps(original, _mm256_set1_ps(0.0f)));
    __m256 exponent = _mm256_floor_ps(_mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f))));
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(exponent, _mm256_set1_ps(0.693359375f)));
    r = _mm256_add_ps(r, _mm256_mul_ps(exponent, _mm256_set1_ps(0.00021219444005469058f)));
    /* Range reduction keeps |r| <= ln(2)/2 for the degree-seven polynomial. */
    __m256 value = _mm256_set1_ps(1.0f / 5040.0f);
    value = _mm256_add_ps(_mm256_set1_ps(1.0f / 720.0f), _mm256_mul_ps(value, r));
    value = _mm256_add_ps(_mm256_set1_ps(1.0f / 120.0f), _mm256_mul_ps(value, r));
    value = _mm256_add_ps(_mm256_set1_ps(1.0f / 24.0f), _mm256_mul_ps(value, r));
    value = _mm256_add_ps(_mm256_set1_ps(1.0f / 6.0f), _mm256_mul_ps(value, r));
    value = _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_mul_ps(value, r));
    value = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(value, r));
    value = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(value, r));
    __m256i n = _mm256_cvttps_epi32(exponent);
    __m256i low = _mm256_min_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(126)), _mm256_set1_epi32(0));
    __m256i high = _mm256_sub_epi32(n, low);
    __m256 main_scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(high, _mm256_set1_epi32(127)), 23));
    __m256 tail_scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(low, _mm256_set1_epi32(127)), 23));
    value = _mm256_mul_ps(_mm256_mul_ps(value, main_scale), tail_scale);
    return _mm256_blendv_ps(original, value, _mm256_cmp_ps(original, original, _CMP_EQ_OQ));
}
REDWOOD_AVX2 static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)data + index);
    if (dtype == REDWOOD_BF16) {
        __m128i bits = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits),16));
    }
    if (dtype == REDWOOD_FP16) {
        __m128i packed = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
        __m256i bits = _mm256_cvtepu16_epi32(packed);
        __m256i sign = _mm256_slli_epi32(_mm256_and_si256(bits,_mm256_set1_epi32(0x8000)),16);
        __m256i exponent = _mm256_and_si256(bits,_mm256_set1_epi32(0x7c00));
        __m256i mantissa = _mm256_and_si256(bits,_mm256_set1_epi32(0x03ff));
        __m256i normal = _mm256_add_epi32(_mm256_slli_epi32(_mm256_and_si256(bits,_mm256_set1_epi32(0x7fff)),13),_mm256_set1_epi32(0x38000000));
        __m256 subnormal = _mm256_mul_ps(_mm256_cvtepi32_ps(mantissa),_mm256_set1_ps(0x1p-24f));
        __m256i special = _mm256_or_si256(_mm256_set1_epi32(0x7f800000),_mm256_slli_epi32(mantissa,13));
        __m256 result = _mm256_blendv_ps(_mm256_castsi256_ps(normal),subnormal,_mm256_castsi256_ps(_mm256_cmpeq_epi32(exponent,_mm256_setzero_si256())));
        result = _mm256_blendv_ps(result,_mm256_castsi256_ps(special),_mm256_castsi256_ps(_mm256_cmpeq_epi32(exponent,_mm256_set1_epi32(0x7c00))));
        return _mm256_castsi256_ps(_mm256_or_si256(_mm256_castps_si256(result),sign));
    }
    float values[8];
    for (size_t lane = 0; lane < 8; ++lane) values[lane] = redwood_load(data,index + lane,dtype).f;
    return _mm256_loadu_ps(values);
}
static inline bool redwood_payload_size(size_t rows, size_t columns, uint32_t dtype, size_t *bytes) {
    size_t width = redwood_itemsize(dtype);
    if (!redwood_float(dtype) || (columns && rows > SIZE_MAX / width / columns)) {
        return false;
    }
    *bytes = rows * columns * width;
    return true;
}

REDWOOD_AVX2 static inline float redwood_read_float(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    (void)rows;
    (void)columns;
    return redwood_load(data, index, dtype).f;
}

#define HAS_MASK 1
#define HAS_SINKS 0
#define INPUT_COUNT 4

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

enum { BLAS_QUERY_TILE = 32, BLAS_SLOTS = 32, BLAS_ROW_WORK_LIMIT = 1024 * 1024 };
#define BLAS_MAX_FLOATS (64 * 1024 * 1024 / sizeof(float))

REDWOOD_AVX2 static bool blas_shape(const RedwoodAttentionParameters *p) {
    /* Bound work between cancellation checks around each matrix product. */
    return p->output_dtype == REDWOOD_BF16 && p->q_dtype == REDWOOD_FP32 &&
        p->k_dtype == REDWOOD_FP32 && p->v_dtype == REDWOOD_BF16 &&
        p->queries >= BLAS_QUERY_TILE && p->length >= BLAS_QUERY_TILE &&
        p->key_dim && p->length <= BLAS_ROW_WORK_LIMIT / p->key_dim &&
        p->value_dim && p->length <= BLAS_ROW_WORK_LIMIT / p->value_dim &&
        !p->causal && !p->windowed && !p->softcapped;
}

static size_t blas_tiles(const RedwoodAttentionParameters *p) {
    return p->queries / BLAS_QUERY_TILE + (p->queries % BLAS_QUERY_TILE != 0);
}

static size_t blas_slots(const RedwoodAttentionParameters *p) {
    size_t jobs = p->heads * blas_tiles(p);
    return jobs < BLAS_SLOTS ? jobs : BLAS_SLOTS;
}
static bool direct_rows(const size_t *strides, size_t width) {
    return strides[2] == 1 && strides[1] >= width && strides[1] <= INT32_MAX;
}

REDWOOD_AVX2 static size_t packed_rows(size_t heads, size_t rows, size_t width, const size_t *strides) {
    return direct_rows(strides, width) ? 0 : heads * rows * width;
}

static bool append_workspace(size_t heads, size_t rows, size_t width, size_t *total) {
    if (width && heads > (BLAS_MAX_FLOATS - *total) / rows / width) {
        *total = BLAS_MAX_FLOATS;
        return false;
    }
    *total += heads * rows * width;
    return true;
}

static bool blas_workspace(const RedwoodAttentionParameters *p, bool reserve, size_t *total) {
    *total = 0;
    bool direct_q = !reserve && direct_rows(p->q_strides, p->key_dim);
    bool direct_k = !reserve && direct_rows(p->k_strides, p->key_dim);
    size_t slots = blas_slots(p);
    return append_workspace(p->kv_heads, p->length, p->value_dim, total) &&
        append_workspace(p->kv_heads, p->length, direct_k ? 0 : p->key_dim, total) &&
        append_workspace(slots, BLAS_QUERY_TILE, direct_q ? 0 : p->key_dim, total) &&
        append_workspace(slots, BLAS_QUERY_TILE, p->length, total) &&
        append_workspace(slots, BLAS_QUERY_TILE, p->value_dim, total);
}

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows, size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) &&
        redwood_span(3, shape, strides, &span) && span <= rows * columns;
}

static bool direct_projection(const RedwoodAttentionParameters *p) {
    return p->output_dtype == REDWOOD_FP32 && p->q_dtype == REDWOOD_FP32 &&
        p->k_dtype == REDWOOD_FP32 && p->v_dtype == REDWOOD_FP32 &&
        !p->causal && !p->windowed && !p->softcapped && p->length && p->length <= 8192 &&
        p->key_dim <= BLAS_ROW_WORK_LIMIT / p->length &&
        p->value_dim <= BLAS_ROW_WORK_LIMIT / p->length &&
        p->heads <= INT32_MAX / p->value_dim &&
        direct_rows(p->q_strides, p->key_dim) && direct_rows(p->k_strides, p->key_dim) &&
        direct_rows(p->v_strides, p->value_dim);
}

static inline RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodAttentionParameters *p = (const RedwoodAttentionParameters *)parameters;
    for (size_t index = 0; index < INPUT_COUNT; ++index) {
        inputs[index] = 0;
    }
    outputs[0] = 0;
    *scratch = 0;
    if (p->output_dtype != REDWOOD_FP32 &&
        (p->output_dtype != REDWOOD_BF16 || p->causal || p->windowed || p->softcapped ||
         p->q_dtype != REDWOOD_FP32 || p->k_dtype != REDWOOD_FP32 ||
         p->v_dtype != REDWOOD_BF16)) {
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
    if (p->output_dtype == REDWOOD_FP32 && p->length) {
        size_t length = p->length < 8192 ? p->length : 8192;
        if (length > BLAS_ROW_WORK_LIMIT / p->key_dim) length = BLAS_ROW_WORK_LIMIT / p->key_dim;
        if (length > BLAS_ROW_WORK_LIMIT / p->value_dim) length = BLAS_ROW_WORK_LIMIT / p->value_dim;
        size_t bytes = blas_slots(p) * BLAS_QUERY_TILE * length * sizeof(float);
        if (bytes > *scratch) *scratch = bytes;
    }
    /* Keep the arena bound valid if runtime lengths qualify for BLAS. */
    if (p->output_dtype == REDWOOD_BF16 && p->queries >= BLAS_QUERY_TILE && p->length >= BLAS_QUERY_TILE) {
        size_t workspace;
        (void)blas_workspace(p, true, &workspace);
        size_t bytes = workspace * sizeof(float);
        if (bytes > *scratch) {
            *scratch = bytes;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static inline RedwoodStatus redwood_attention_score(
    const RedwoodAttentionTask *task, size_t query, size_t key, float *score
) {
    const RedwoodAttentionParameters *p = task->parameters;
    float sum = 0.0f;
    size_t channel = 0;
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    if (p->q_strides[2] == 1 && p->k_strides[2] == 1) {
        for (; p->key_dim - channel >= 32; channel += 32) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            a = _mm256_add_ps(a,_mm256_mul_ps(load8(task->query,query+channel,p->q_dtype),load8(task->keys,key+channel,p->k_dtype)));
            b = _mm256_add_ps(b,_mm256_mul_ps(load8(task->query,query+channel+8,p->q_dtype),load8(task->keys,key+channel+8,p->k_dtype)));
            c = _mm256_add_ps(c,_mm256_mul_ps(load8(task->query,query+channel+16,p->q_dtype),load8(task->keys,key+channel+16,p->k_dtype)));
            d = _mm256_add_ps(d,_mm256_mul_ps(load8(task->query,query+channel+24,p->q_dtype),load8(task->keys,key+channel+24,p->k_dtype)));
        }
        for (; p->key_dim - channel >= 8; channel += 8) a = _mm256_add_ps(a,_mm256_mul_ps(load8(task->query,query+channel,p->q_dtype),load8(task->keys,key+channel,p->k_dtype)));
    }
    sum = sum8(_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)));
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

REDWOOD_AVX2 static inline RedwoodStatus redwood_attention_task(void *opaque, size_t index, size_t worker) {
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
            size_t j = 0;
            __m256 total = _mm256_setzero_ps();
            for (; count - j >= 8; j += 8) {
                __m256 weights = exp_negative(_mm256_sub_ps(_mm256_loadu_ps(scores+j),_mm256_set1_ps(normalization_peak)));
                _mm256_storeu_ps(scores+j,weights);
                total = _mm256_add_ps(total,weights);
            }
            block_sum = sum8(total);
            for (; j < count; ++j) {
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
                for (; p->v_strides[2] == 1 && p->value_dim - channel >= 8; channel += 8) {
                    if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
                    __m256 v = load8(task->values,value+channel,p->v_dtype);
                    __m256 a = _mm256_loadu_ps(accumulator+channel);
                    _mm256_storeu_ps(accumulator+channel,_mm256_add_ps(a,_mm256_mul_ps(v,_mm256_set1_ps(scores[j]))));
                }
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
            float peak = fmaxf(maximum, sink);
            if (peak == -INFINITY) {
                peak = 0;
            }
            float previous = maximum == -INFINITY ? 0 : expf(maximum - peak);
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

typedef struct {
    const void *source;
    float *destination;
    const size_t *strides;
    size_t rows, width;
    uint32_t dtype;
    const RedwoodKernelContext *context;
} PackTask;

REDWOOD_AVX2 static RedwoodStatus pack_rows(const PackTask *task, size_t head, size_t first, size_t count, float *packed) {
    for (size_t row = 0; row < count; ++row) {
        size_t offset = head * task->strides[0] + (first + row) * task->strides[1];
        float *dest = packed + row * task->width;
        size_t channel = 0;
        for (; task->strides[2] == 1 && task->width - channel >= 8; channel += 8) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            _mm256_storeu_ps(dest + channel, load8(task->source, offset + channel, task->dtype));
        }
        for (; channel < task->width; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            dest[channel] = redwood_load(task->source, offset + channel * task->strides[2], task->dtype).f;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus pack_head_rows(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const PackTask *task = opaque;
    size_t tiles = task->rows / BLAS_QUERY_TILE + (task->rows % BLAS_QUERY_TILE != 0);
    size_t head = index / tiles, first = index % tiles * BLAS_QUERY_TILE;
    size_t tail = task->rows - first, count = tail < BLAS_QUERY_TILE ? tail : BLAS_QUERY_TILE;
    return pack_rows(task, head, first, count, task->destination + (head * task->rows + first) * task->width);
}

REDWOOD_AVX2 static RedwoodStatus normalize_scores(float *scores, size_t mask_offset,
                                      const RedwoodAttentionTask *task, float scale) {
    const RedwoodAttentionParameters *p = task->parameters;
    float maximum = -INFINITY;
    for (size_t key = 0; key < p->length; ++key) {
        if ((key & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float bias = redwood_load(task->mask, mask_offset + key * p->mask_strides[2], p->mask_dtype).f;
        scores[key] = scores[key] * scale + bias;
        maximum = fmaxf(maximum, scores[key]);
    }
    if (maximum == -INFINITY) {
        maximum = 0;
    }
    __m256 sum = _mm256_setzero_ps();
    size_t key = 0;
    for (; p->length - key >= 8; key += 8) {
        if ((key & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 weight = exp_negative(_mm256_sub_ps(_mm256_loadu_ps(scores + key), _mm256_set1_ps(maximum)));
        _mm256_storeu_ps(scores + key, weight);
        sum = _mm256_add_ps(sum, weight);
    }
    float total = sum8(sum);
    for (; key < p->length; ++key) {
        scores[key] = expf(scores[key] - maximum);
        total += scores[key];
    }
    if (total > 0) {
        float inverse = 1.0f / total;
        key = 0;
        for (; p->length - key >= 8; key += 8) {
            if ((key & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            _mm256_storeu_ps(scores + key, _mm256_mul_ps(_mm256_loadu_ps(scores + key), _mm256_set1_ps(inverse)));
        }
        for (; key < p->length; ++key) {
            scores[key] *= inverse;
        }
    }
    return REDWOOD_OK;
}

// Dense FP32 channels can go straight to BLAS without packing Q, K or V.
REDWOOD_AVX2 static RedwoodStatus direct_tile(void *opaque, size_t slot, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *ctx = task->context;
    const RedwoodBlas *blas = redwood_blas(ctx);
    size_t n = p->length, d = p->key_dim, width = p->value_dim;
    float *scores = task->scratch + slot * BLAS_QUERY_TILE * n;
    float scale = p->default_scale ? 1.0f / sqrtf((float)d) : p->scale;
    for (size_t tile = slot; tile < p->heads * blas_tiles(p); tile += BLAS_SLOTS) {
        if (ctx->is_cancelled(ctx->cancellation_context)) return REDWOOD_CANCELLED;
        size_t head = tile % p->heads, kv = head / (p->heads / p->kv_heads);
        size_t first = tile / p->heads * BLAS_QUERY_TILE;
        size_t rows = p->queries - first < BLAS_QUERY_TILE ? p->queries - first : BLAS_QUERY_TILE;
        const float *q = (const float *)task->query + head * p->q_strides[0] + first * p->q_strides[1];
        const float *k = (const float *)task->keys + kv * p->k_strides[0];
        const float *v = (const float *)task->values + kv * p->v_strides[0];
        blas->sgemm(101, 111, 112, (int)rows, (int)n, (int)d, 1, q, (int)p->q_strides[1],
                    k, (int)p->k_strides[1], 0, scores, (int)n);
        for (size_t row = 0; row < rows; ++row) {
            size_t offset = head * p->mask_strides[0] + (first + row) * p->mask_strides[1];
            RedwoodStatus status = normalize_scores(scores + row * n, offset, task, scale);
            if (status != REDWOOD_OK) return status;
        }
        if (ctx->is_cancelled(ctx->cancellation_context)) return REDWOOD_CANCELLED;
        float *out = (float *)task->output + (first * p->heads + head) * width;
        blas->sgemm(101, 111, 111, (int)rows, (int)width, (int)n, 1, scores, (int)n,
                    v, (int)p->v_strides[1], 0, out, (int)(p->heads * width));
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus blas_tile(const RedwoodAttentionTask *task, size_t index, float *packed_q,
                              float *scores, float *result) {
    const RedwoodBlas *blas = redwood_blas(task->context);
    const RedwoodAttentionParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t tiles = blas_tiles(p);
    size_t head = index / tiles, kv_head = head / (p->heads / p->kv_heads);
    size_t first = index % tiles * BLAS_QUERY_TILE;
    size_t tail = p->queries - first, count = tail < BLAS_QUERY_TILE ? tail : BLAS_QUERY_TILE;
    const float *q;
    size_t query_stride;
    if (packed_q) {
        PackTask packing = {task->query, packed_q, p->q_strides, p->queries, p->key_dim, p->q_dtype, task->context};
        RedwoodStatus status = pack_rows(&packing, head, first, count, packed_q);
        if (status != REDWOOD_OK) {
            return status;
        }
        q = packed_q;
        query_stride = p->key_dim;
    } else {
        q = (const float *)task->query + head * p->q_strides[0] + first * p->q_strides[1];
        query_stride = p->q_strides[1];
    }
    bool direct_k = direct_rows(p->k_strides, p->key_dim);
    size_t key_stride = direct_k ? p->k_strides[1] : p->key_dim;
    const float *k = direct_k ? (const float *)task->keys + kv_head * p->k_strides[0] :
        task->scratch + p->kv_heads * p->length * p->value_dim + kv_head * p->length * p->key_dim;
    const float *v = task->scratch + kv_head * p->length * p->value_dim;
    blas->sgemm(101, 111, 112, (int)count, (int)p->length, (int)p->key_dim, 1.0f,
                q, (int)query_stride, k, (int)key_stride, 0.0f, scores, (int)p->length);
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    for (size_t row = 0; row < count; ++row) {
        size_t offset = head * p->mask_strides[0] + (first + row) * p->mask_strides[1];
        RedwoodStatus status = normalize_scores(scores + row * p->length, offset, task, scale);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    blas->sgemm(101, 111, 111, (int)count, (int)p->value_dim, (int)p->length, 1.0f,
                scores, (int)p->length, v, (int)p->value_dim, 0.0f, result, (int)p->value_dim);
    for (size_t row = 0; row < count; ++row) {
        uint16_t *dest = (uint16_t *)task->output + ((first + row) * p->heads + head) * p->value_dim;
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            dest[channel] = redwood_to_bf16(result[row * p->value_dim + channel]);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus blas_task(void *opaque, size_t slot, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t slots = blas_slots(p), jobs = p->heads * blas_tiles(p);
    size_t key_count = packed_rows(p->kv_heads, p->length, p->key_dim, p->k_strides);
    size_t query_width = direct_rows(p->q_strides, p->key_dim) ? 0 : p->key_dim;
    float *buffer = task->scratch + p->kv_heads * p->length * p->value_dim + key_count +
        slot * BLAS_QUERY_TILE * (query_width + p->length + p->value_dim);
    float *scores = buffer + BLAS_QUERY_TILE * query_width;
    float *result = scores + BLAS_QUERY_TILE * p->length;
    RedwoodStatus status = REDWOOD_OK;
    for (size_t index = slot; index < jobs; index += slots) {
        status = blas_tile(task, index, query_width ? buffer : NULL, scores, result);
        if (status != REDWOOD_OK) {
            break;
        }
    }
    return status;
}

REDWOOD_AVX2 REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_mask_blas(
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
    if (p->queries && p->heads && direct_projection(p)) {
        return redwood_run_blas(context, blas_slots(p), direct_tile, &task);
    }
    size_t workspace;
    if (p->heads && blas_shape(p) && blas_workspace(p, false, &workspace)) {
        const RedwoodThreadPool *pool = context->thread_pool;
        float *packed = scratch;
        PackTask values = {inputs[2], packed, p->v_strides, p->length, p->value_dim, p->v_dtype, context};
        size_t tiles = p->length / BLAS_QUERY_TILE + (p->length % BLAS_QUERY_TILE != 0);
        RedwoodStatus status = pool->run(pool->context, p->kv_heads * tiles, pack_head_rows, &values);
        if (status != REDWOOD_OK) {
            return status;
        }
        if (!direct_rows(p->k_strides, p->key_dim)) {
            packed += p->kv_heads * p->length * p->value_dim;
            PackTask keys = {inputs[1], packed, p->k_strides, p->length, p->key_dim, p->k_dtype, context};
            status = pool->run(pool->context, p->kv_heads * tiles, pack_head_rows, &keys);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return redwood_run_blas(context, blas_slots(p), blas_task, &task);
    }
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    return context->thread_pool->run(context->thread_pool->context, p->heads * tiles, redwood_attention_task, &task);
}

REDWOOD_KERNEL const char *redwood_x86_attention_mask_blas_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _broadcast_strides, _contiguous_strides, _storage_shape, _product, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "import math\n"
           "physical_inputs = ('q', 'k', 'v', 'mask')\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, *, causal: bool = True, scale = None, window = None, softcap = None, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, softcap=softcap, dtype=dtype, mask=mask),)\n"
           "def bind(context):\n"
           "    result = _attention(context)\n"
           "    softcap = context.attrs.get('softcap')\n"
           "    if (\n"
           "        context.outputs[0].dtype not in {'fp32', 'bf16'} or result['causal'] or result['windowed'] or softcap is not None or\n"
           "        tuple(context.inputs[name].dtype for name in ('q', 'k', 'v')) != ('fp32', 'fp32', context.outputs[0].dtype)\n"
           "    ):\n"
           "        raise ValueError('unsupported masked attention precision or window')\n"
           "    if context.outputs[0].dtype == 'fp32':\n"
           "        if not all(result[key].value and result[key].value <= 256 for key in ('key_dim', 'value_dim')):\n"
           "            raise ValueError('expected bounded head dimensions')\n"
           "        if not result['length'].maximum or result['length'].maximum > 8192:\n"
           "            raise ValueError('expected bounded masked attention length')\n"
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
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_mask_blas_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_mask_blas_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM | REDWOOD_CAP_PLATFORM_BLAS};
    return &capabilities;
}
