#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma")))

enum { QUERY_TILE = 4, MAX_TASKS = 32, PREFILL_ROWS = 192, PREFILL_KEYS = 128 };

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
    return (columns == 0 || rows <= SIZE_MAX / columns) && redwood_span(3, shape, strides, &span) &&
           span <= rows * columns;
}

SIMD static inline __attribute__((always_inline)) __m256 load8(const void *data, size_t index) {
    __m128i bits = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

SIMD static void store8(void *data, size_t index, uint32_t dtype, __m256 value) {
    if (dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)data + index, value);
        return;
    }
    __m256i bits = _mm256_castps_si256(value), high = _mm256_srli_epi32(bits, 16);
    __m256i rounded =
        _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff),
                                                                  _mm256_and_si256(high, _mm256_set1_epi32(1)))),
                          16);
    __m256i nan =
        _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff)), _mm256_set1_epi32(0x7f800000));
    rounded = _mm256_blendv_epi8(rounded, _mm256_or_si256(high, _mm256_set1_epi32(0x40)), nan);
    _mm_storeu_si128((__m128i *)((uint16_t *)data + index),
                     _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1)));
}

static bool payload(size_t rows, size_t columns, size_t *bytes) {
    if (columns && rows > SIZE_MAX / 2 / columns) return false;
    *bytes = rows * columns * 2;
    return true;
}

static size_t query_tiles(const RedwoodAttentionParameters *p) {
    size_t queries = (p->heads / p->kv_heads) * p->queries;
    return queries / QUERY_TILE + (queries % QUERY_TILE != 0);
}

static bool use_prefill(const RedwoodAttentionParameters *p) {
    return p->queries >= 64 && p->length >= 256 && !p->windowed;
}

static size_t prefill_floats(const RedwoodAttentionParameters *p) {
    return PREFILL_ROWS * (2 * p->key_dim + PREFILL_KEYS) + 16 * PREFILL_KEYS;
}

static RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                    size_t *scratch) {
    const RedwoodAttentionParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->heads || !p->queries) return REDWOOD_OK;
    if (p->rank != 3 || !p->kv_heads || p->heads % p->kv_heads || (p->key_dim != 64 && p->key_dim != 128) ||
        p->value_dim != p->key_dim || p->q_dtype != REDWOOD_BF16 || p->k_dtype != REDWOOD_BF16 ||
        p->v_dtype != REDWOOD_BF16 || (p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP32) ||
        p->q_strides[2] != 1 || p->k_strides[2] != 1 || p->v_strides[2] != 1 || p->causal > 1 || p->windowed > 1 ||
        p->default_scale > 1 || p->queries > INT64_MAX || p->length > INT64_MAX || p->heads > SIZE_MAX / p->queries ||
        p->heads * p->queries > SIZE_MAX / p->key_dim / redwood_itemsize(p->output_dtype))
        return REDWOOD_ERROR;
    size_t qshape[] = {p->heads, p->queries, p->key_dim}, kvshape[] = {p->kv_heads, p->length, p->key_dim};
    if (!redwood_attention_span(qshape, p->q_strides, p->q_rows, p->q_columns) ||
        !redwood_attention_span(kvshape, p->k_strides, p->k_rows, p->k_columns) ||
        !redwood_attention_span(kvshape, p->v_strides, p->v_rows, p->v_columns) ||
        !payload(p->q_rows, p->q_columns, &inputs[0]) || !payload(p->k_rows, p->k_columns, &inputs[1]) ||
        !payload(p->v_rows, p->v_columns, &inputs[2]))
        return REDWOOD_ERROR;
    // Bound rounding before grouping. Smaller runtime KV head counts can require more tiles.
    size_t tasks = (p->heads * p->queries + (QUERY_TILE - 1) * p->kv_heads) / QUERY_TILE;
    tasks = tasks < MAX_TASKS ? tasks : MAX_TASKS;
    if (p->length > SIZE_MAX / sizeof(float) / QUERY_TILE / tasks) {
        return REDWOOD_ERROR;
    }
    *scratch = tasks * QUERY_TILE * p->length * sizeof(float);
    size_t prefill = MAX_TASKS * prefill_floats(p) * sizeof(float);
    if (use_prefill(p) && *scratch < prefill) *scratch = prefill;
    outputs[0] = p->heads * p->queries * p->key_dim * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
}

SIMD static __m256 exp_negative(__m256 x) {
    __m256 original = x;
    x = _mm256_max_ps(_mm256_set1_ps(-104.0f), _mm256_min_ps(x, _mm256_setzero_ps()));
    __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.4426950408889634f), _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(0.00021219444005469058f), r);
    // Range reduction bounds |r| by ln(2)/2 for this Taylor polynomial.
    __m256 value = _mm256_set1_ps(1.0f / 5040.0f);
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 720.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 120.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 24.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f / 6.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(0.5f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f));
    value = _mm256_fmadd_ps(value, r, _mm256_set1_ps(1.0f));
    __m256i exponent = _mm256_cvttps_epi32(n);
    __m256i low = _mm256_min_epi32(_mm256_add_epi32(exponent, _mm256_set1_epi32(126)), _mm256_setzero_si256());
    __m256i high = _mm256_sub_epi32(exponent, low);
    __m256 main_scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(high, _mm256_set1_epi32(127)), 23));
    __m256 tail_scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(low, _mm256_set1_epi32(127)), 23));
    value = _mm256_mul_ps(_mm256_mul_ps(value, main_scale), tail_scale);
    return _mm256_blendv_ps(value, original, _mm256_cmp_ps(original, original, _CMP_UNORD_Q));
}

SIMD static RedwoodStatus normalize_scores(float *scores, size_t begin, size_t end, const RedwoodKernelContext *context,
                                           float *inverse) {
    __m256 maximum = _mm256_set1_ps(-INFINITY);
    size_t key = begin;
    for (; end - key >= 8; key += 8) {
        if (((key - begin) & 255) == 0 && context->is_cancelled(context->cancellation_context))
            return REDWOOD_CANCELLED;
        maximum = _mm256_max_ps(maximum, _mm256_loadu_ps(scores + key));
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, maximum);
    float peak = -INFINITY;
    for (size_t i = 0; i < 8; ++i)
        peak = fmaxf(peak, lanes[i]);
    for (; key < end; ++key)
        peak = fmaxf(peak, scores[key]);
    maximum = _mm256_set1_ps(peak == -INFINITY ? 0.0f : peak);
    if (peak == -INFINITY) peak = 0.0f;
    __m256 total = _mm256_setzero_ps();
    key = begin;
    for (; end - key >= 8; key += 8) {
        if (((key - begin) & 255) == 0 && context->is_cancelled(context->cancellation_context))
            return REDWOOD_CANCELLED;
        __m256 value = exp_negative(_mm256_sub_ps(_mm256_loadu_ps(scores + key), maximum));
        _mm256_storeu_ps(scores + key, value);
        total = _mm256_add_ps(total, value);
    }
    _mm256_storeu_ps(lanes, total);
    float denominator = 0;
    for (size_t i = 0; i < 8; ++i)
        denominator += lanes[i];
    for (; key < end; ++key) {
        scores[key] = expf(scores[key] - peak);
        denominator += scores[key];
    }
    *inverse = denominator > 0.0f ? 1.0f / denominator : 1.0f;
    return REDWOOD_OK;
}

typedef struct {
    float query[QUERY_TILE][128];
    float *scores[QUERY_TILE];
    size_t begin[QUERY_TILE], end[QUERY_TILE], output[QUERY_TILE];
    size_t rows, first_key, last_key;
} QueryTile;

// Accumulate eight keys in parallel without contracting the channel-ordered arithmetic.
__attribute__((target("avx2")))
static RedwoodStatus compute_scores(const RedwoodAttentionTask *task, QueryTile *tile,
                                     const uint16_t *keys, float scale) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t stride = p->k_strides[1];
    const float *queries[QUERY_TILE];
    for (size_t row = 0; row < QUERY_TILE; ++row)
        queries[row] = tile->query[row < tile->rows ? row : 0];
    size_t first = tile->first_key;
    size_t key = first;
    for (; tile->last_key - key >= 8; key += 8) {
        if (((key - first) & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context))
            return REDWOOD_CANCELLED;
        const uint16_t *base = keys + key * stride;
        __m256 sums[QUERY_TILE] = {0};
        for (size_t channel = 0; channel < p->key_dim; channel += 4) {
            __m128i pairs[4];
            for (size_t i = 0; i < 4; ++i) {
                const uint16_t *k = base + 2 * i * stride + channel;
                pairs[i] = _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i *)k),
                                               _mm_loadl_epi64((const __m128i *)(k + stride)));
            }
            __m128i lo0 = _mm_unpacklo_epi32(pairs[0], pairs[1]);
            __m128i lo1 = _mm_unpacklo_epi32(pairs[2], pairs[3]);
            __m128i hi0 = _mm_unpackhi_epi32(pairs[0], pairs[1]);
            __m128i hi1 = _mm_unpackhi_epi32(pairs[2], pairs[3]);
            __m128i packed[] = {_mm_unpacklo_epi64(lo0, lo1), _mm_unpackhi_epi64(lo0, lo1),
                                _mm_unpacklo_epi64(hi0, hi1), _mm_unpackhi_epi64(hi0, hi1)};
            for (size_t i = 0; i < 4; ++i) {
                __m256 k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed[i]), 16));
                sums[0] = _mm256_add_ps(sums[0], _mm256_mul_ps(k, _mm256_set1_ps(queries[0][channel + i])));
                sums[1] = _mm256_add_ps(sums[1], _mm256_mul_ps(k, _mm256_set1_ps(queries[1][channel + i])));
                if (tile->rows > 2) {
                    sums[2] = _mm256_add_ps(sums[2], _mm256_mul_ps(k, _mm256_set1_ps(queries[2][channel + i])));
                    sums[3] = _mm256_add_ps(sums[3], _mm256_mul_ps(k, _mm256_set1_ps(queries[3][channel + i])));
                }
            }
        }
        for (size_t row = 0; row < tile->rows; ++row)
            _mm256_storeu_ps(tile->scores[row] + key, _mm256_mul_ps(sums[row], _mm256_set1_ps(scale)));
    }
    for (; key < tile->last_key; ++key) {
        if (((key - first) & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context))
            return REDWOOD_CANCELLED;
        const uint16_t *k = keys + key * stride;
        for (size_t row = 0; row < tile->rows; ++row) {
            if (key >= tile->begin[row] && key < tile->end[row]) {
                float sum = 0;
                for (size_t channel = 0; channel < p->key_dim; ++channel)
                    sum += tile->query[row][channel] * redwood_bf16(k[channel]);
                tile->scores[row][key] = sum * scale;
            }
        }
    }
    return REDWOOD_OK;
}

SIMD static inline __attribute__((always_inline)) float dot(const float *query, const void *keys, size_t key,
                                                            size_t width) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (size_t i = 0; i < width; i += 32) {
        a = _mm256_fmadd_ps(_mm256_loadu_ps(query + i), load8(keys, key + i), a);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(query + i + 8), load8(keys, key + i + 8), b);
        c = _mm256_fmadd_ps(_mm256_loadu_ps(query + i + 16), load8(keys, key + i + 16), c);
        d = _mm256_fmadd_ps(_mm256_loadu_ps(query + i + 24), load8(keys, key + i + 24), d);
    }
    __m256 total = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

SIMD static inline __m128 fold(__m256 a, __m256 b) {
    __m256 sum = _mm256_add_ps(a, b);
    return _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
}

SIMD static inline __attribute__((always_inline)) RedwoodStatus score_rows(
    const RedwoodAttentionTask *task, const QueryTile *tile, const uint16_t *keys, float scale, size_t width
) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t stride = p->k_strides[1];
    if (tile->rows == 1) {
        for (size_t key = tile->first_key; key < tile->last_key; ++key) {
            if (((key - tile->first_key) & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            if (tile->last_key - key > 8) {
                _mm_prefetch((const char *)(keys + (key + 8) * stride), _MM_HINT_T0);
                _mm_prefetch((const char *)(keys + (key + 8) * stride + 32), _MM_HINT_T0);
            }
            tile->scores[0][key] = dot(tile->query[0], keys, key * stride, width) * scale;
        }
        return REDWOOD_OK;
    }
    const float *queries[QUERY_TILE];
    for (size_t row = 0; row < QUERY_TILE; ++row) {
        queries[row] = tile->query[row < tile->rows ? row : 0];
    }
    for (size_t key = tile->first_key; key < tile->last_key; ++key) {
        if (((key - tile->first_key) & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 a0 = _mm256_setzero_ps(), b0 = a0;
        __m256 a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
        size_t base = key * stride;
        for (size_t channel = 0; channel < width; channel += 16) {
            __m256 k0 = load8(keys, base + channel), k1 = load8(keys, base + channel + 8);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[0] + channel), k0, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[0] + channel + 8), k1, b0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[1] + channel), k0, a1);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[1] + channel + 8), k1, b1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[2] + channel), k0, a2);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[2] + channel + 8), k1, b2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[3] + channel), k0, a3);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(queries[3] + channel + 8), k1, b3);
        }
        __m128 low = _mm_hadd_ps(fold(a0, b0), fold(a1, b1));
        __m128 high = _mm_hadd_ps(fold(a2, b2), fold(a3, b3));
        __m128 result = _mm_mul_ps(_mm_hadd_ps(low, high), _mm_set1_ps(scale));
        tile->scores[0][key] = _mm_cvtss_f32(result);
        tile->scores[1][key] = _mm_cvtss_f32(_mm_shuffle_ps(result, result, 0x55));
        tile->scores[2][key] = _mm_cvtss_f32(_mm_shuffle_ps(result, result, 0xaa));
        tile->scores[3][key] = _mm_cvtss_f32(_mm_shuffle_ps(result, result, 0xff));
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus fast_scores(const RedwoodAttentionTask *task, const QueryTile *tile,
                                    const uint16_t *keys, float scale) {
    if (task->parameters->key_dim == 64) return score_rows(task, tile, keys, scale, 64);
    return score_rows(task, tile, keys, scale, 128);
}

SIMD static void bind_tile(const RedwoodAttentionTask *task, size_t index, size_t tiles, float *scores,
                           QueryTile *tile, bool load_query) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t group = p->heads / p->kv_heads;
    size_t kv_head = index / tiles;
    size_t first = index % tiles * QUERY_TILE;
    size_t rows = group * p->queries - first;
    tile->rows = rows < QUERY_TILE ? rows : QUERY_TILE;
    tile->first_key = p->length;
    tile->last_key = 0;
    if (scores) {
        for (size_t row = 0; row < QUERY_TILE; ++row) {
            tile->scores[row] = scores + row * p->length;
        }
    }
    for (size_t row = 0; row < tile->rows; ++row) {
        size_t head = kv_head * group + (first + row) / p->queries;
        size_t qi = (first + row) % p->queries;
        size_t distance = p->queries - qi;
        size_t position_end = distance > p->length ? 0 : p->length - distance + 1;
        tile->begin[row] = p->windowed && position_end > p->window ? position_end - p->window : 0;
        tile->end[row] = p->causal ? position_end : p->length;
        tile->output[row] = (qi * p->heads + head) * p->value_dim;
        if (!p->length) {
            continue;
        }
        if (tile->begin[row] < tile->first_key) tile->first_key = tile->begin[row];
        if (tile->end[row] > tile->last_key) tile->last_key = tile->end[row];
        if (!load_query) continue;
        size_t base = head * p->q_strides[0] + qi * p->q_strides[1];
        for (size_t channel = 0; channel < p->key_dim; channel += 8) {
            _mm256_storeu_ps(tile->query[row] + channel, load8(task->query, base + channel));
        }
    }
}

SIMD static RedwoodStatus apply_values(const RedwoodAttentionTask *task, const QueryTile *tile, size_t kv_head,
                                       const float *inverse, size_t first_channel, size_t last_channel) {
    const RedwoodAttentionParameters *p = task->parameters;
    const uint16_t *values = (const uint16_t *)task->values + kv_head * p->v_strides[0];
    size_t stride = p->v_strides[1];
    // Finish each block of strided values while its cache lines are still hot.
    __m256 result[QUERY_TILE][16] = {0};
    for (size_t first = tile->first_key; first < tile->last_key; first += 32) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t end = tile->last_key - first < 32 ? tile->last_key : first + 32;
        size_t begin = first, limit = end;
        for (size_t row = 0; row < tile->rows; ++row) {
            if (tile->begin[row] > begin) begin = tile->begin[row];
            if (tile->end[row] < limit) limit = tile->end[row];
        }
        if (tile->rows == 1 && last_channel - first_channel == 64) {
            __m256 acc[8];
            memcpy(acc, result[0] + first_channel / 8, sizeof(acc));
            for (size_t key = first; key < end; ++key) {
                if (tile->last_key - key > 8) {
                    _mm_prefetch((const char *)(values + (key + 8) * stride), _MM_HINT_T0);
                    _mm_prefetch((const char *)(values + (key + 8) * stride + 32), _MM_HINT_T0);
                }
                size_t base = key * stride + first_channel;
                __m256 w = _mm256_set1_ps(tile->scores[0][key]);
                for (size_t i = 0; i < 8; ++i)
                    acc[i] = _mm256_fmadd_ps(w, load8(values, base + i * 8), acc[i]);
            }
            memcpy(result[0] + first_channel / 8, acc, sizeof(acc));
        } else if (tile->rows == 4 && first == begin && end == limit) {
            for (size_t channel = first_channel; channel < last_channel; channel += 16) {
                size_t i = channel / 8;
                __m256 a0 = result[0][i], b0 = result[0][i + 1];
                __m256 a1 = result[1][i], b1 = result[1][i + 1];
                __m256 a2 = result[2][i], b2 = result[2][i + 1];
                __m256 a3 = result[3][i], b3 = result[3][i + 1];
                for (size_t key = first; key < end; ++key) {
                    size_t base = key * stride + channel;
                    __m256 v0 = load8(values, base), v1 = load8(values, base + 8);
                    __m256 w0 = _mm256_set1_ps(tile->scores[0][key]);
                    a0 = _mm256_fmadd_ps(w0, v0, a0);
                    b0 = _mm256_fmadd_ps(w0, v1, b0);
                    __m256 w1 = _mm256_set1_ps(tile->scores[1][key]);
                    a1 = _mm256_fmadd_ps(w1, v0, a1);
                    b1 = _mm256_fmadd_ps(w1, v1, b1);
                    __m256 w2 = _mm256_set1_ps(tile->scores[2][key]);
                    a2 = _mm256_fmadd_ps(w2, v0, a2);
                    b2 = _mm256_fmadd_ps(w2, v1, b2);
                    __m256 w3 = _mm256_set1_ps(tile->scores[3][key]);
                    a3 = _mm256_fmadd_ps(w3, v0, a3);
                    b3 = _mm256_fmadd_ps(w3, v1, b3);
                }
                result[0][i] = a0;
                result[0][i + 1] = b0;
                result[1][i] = a1;
                result[1][i + 1] = b1;
                result[2][i] = a2;
                result[2][i + 1] = b2;
                result[3][i] = a3;
                result[3][i + 1] = b3;
            }
        } else {
            for (size_t row = 0; row < tile->rows; ++row) {
                size_t start = first > tile->begin[row] ? first : tile->begin[row];
                size_t stop = end < tile->end[row] ? end : tile->end[row];
                for (size_t channel = first_channel; channel < last_channel; channel += 32) {
                    size_t i = channel / 8;
                    __m256 a = result[row][i], b = result[row][i + 1];
                    __m256 c = result[row][i + 2], d = result[row][i + 3];
                    for (size_t key = start; key < stop; ++key) {
                        size_t base = key * stride + channel;
                        __m256 w = _mm256_set1_ps(tile->scores[row][key]);
                        a = _mm256_fmadd_ps(w, load8(values, base), a);
                        b = _mm256_fmadd_ps(w, load8(values, base + 8), b);
                        c = _mm256_fmadd_ps(w, load8(values, base + 16), c);
                        d = _mm256_fmadd_ps(w, load8(values, base + 24), d);
                    }
                    result[row][i] = a;
                    result[row][i + 1] = b;
                    result[row][i + 2] = c;
                    result[row][i + 3] = d;
                }
            }
        }
    }
    for (size_t row = 0; row < tile->rows; ++row) {
        __m256 reciprocal = _mm256_set1_ps(inverse[row]);
        for (size_t channel = first_channel; channel < last_channel; channel += 8)
            store8(task->output, tile->output[row] + channel, p->output_dtype,
                   _mm256_mul_ps(result[row][channel / 8], reciprocal));
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus attend_tile(const RedwoodAttentionTask *task, size_t index, size_t tiles, float *scores) {
    const RedwoodAttentionParameters *p = task->parameters;
    QueryTile tile;
    bind_tile(task, index, tiles, scores, &tile, true);
    if (!p->length) {
        size_t item = redwood_itemsize(p->output_dtype);
        for (size_t row = 0; row < tile.rows; ++row) {
            memset((uint8_t *)task->output + tile.output[row] * item, 0, p->value_dim * item);
        }
        return REDWOOD_OK;
    }
    size_t kv_head = index / tiles;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    const uint16_t *keys = (const uint16_t *)task->keys + kv_head * p->k_strides[0];
    RedwoodStatus status;
    if (tile.rows == 1 || (!p->causal && !p->windowed && p->queries >= 4) ||
        (p->queries == 1 && tile.last_key - tile.first_key <= 128)) {
        status = fast_scores(task, &tile, keys, scale);
    } else {
        status = compute_scores(task, &tile, keys, scale);
    }
    if (status != REDWOOD_OK) return status;
    float inverse[QUERY_TILE];
    for (size_t row = 0; row < tile.rows; ++row) {
        status = normalize_scores(tile.scores[row], tile.begin[row], tile.end[row], task->context, inverse + row);
        if (status != REDWOOD_OK) return status;
    }
    return apply_values(task, &tile, kv_head, inverse, 0, p->value_dim);
}

typedef struct {
    const RedwoodAttentionTask *task;
    size_t tiles, work, parts;
    float inverse[MAX_TASKS][QUERY_TILE];
} Decode;

enum { DECODE_KEY_TILE = 128, DECODE_CHANNEL_TILE = 32 };

SIMD static RedwoodStatus decode_scores(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Decode *decode = opaque;
    const RedwoodAttentionTask *task = decode->task;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t group = index % decode->work, part = index / decode->work;
    float *scores = task->scratch + group * QUERY_TILE * p->length;
    QueryTile tile;
    bind_tile(task, group, decode->tiles, scores, &tile, true);
    size_t blocks = (tile.last_key - tile.first_key) / DECODE_KEY_TILE;
    size_t tail = (tile.last_key - tile.first_key) % DECODE_KEY_TILE;
    blocks += tail != 0;
    size_t per_part = blocks / decode->parts, remainder = blocks % decode->parts;
    size_t first = part * per_part + (part < remainder ? part : remainder);
    size_t past = first + per_part + (part < remainder);
    tile.last_key = past == blocks ? tile.last_key : tile.first_key + past * DECODE_KEY_TILE;
    tile.first_key += first * DECODE_KEY_TILE;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    size_t kv_head = group / decode->tiles;
    const uint16_t *keys = (const uint16_t *)task->keys + kv_head * p->k_strides[0];
    return tile.rows == 1 ? fast_scores(task, &tile, keys, scale) : compute_scores(task, &tile, keys, scale);
}

SIMD static RedwoodStatus decode_normalize(void *opaque, size_t group, size_t worker) {
    (void)worker;
    Decode *decode = opaque;
    const RedwoodAttentionTask *task = decode->task;
    const RedwoodAttentionParameters *p = task->parameters;
    QueryTile tile;
    bind_tile(task, group, decode->tiles, task->scratch + group * QUERY_TILE * p->length, &tile, false);
    for (size_t row = 0; row < tile.rows; ++row) {
        RedwoodStatus status = normalize_scores(tile.scores[row], tile.begin[row], tile.end[row], task->context,
                                                &decode->inverse[group][row]);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus decode_values(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Decode *decode = opaque;
    const RedwoodAttentionTask *task = decode->task;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t group = index % decode->work, first = index / decode->work * DECODE_CHANNEL_TILE;
    QueryTile tile;
    bind_tile(task, group, decode->tiles, task->scratch + group * QUERY_TILE * p->length, &tile, false);
    return apply_values(task, &tile, group / decode->tiles, decode->inverse[group], first, first + DECODE_CHANNEL_TILE);
}

// Both products use the same six-row microkernel. Each 16-column panel
// of the right operand is contiguous along the reduction dimension.
SIMD static inline __attribute__((always_inline)) void product(
    const float *left, const float *panel, float *out, size_t depth, size_t stride, bool add
) {
    __m256 lo[6], hi[6];
    for (size_t i = 0; i < 6; ++i) {
        lo[i] = add ? _mm256_loadu_ps(out + i * stride) : _mm256_setzero_ps();
        hi[i] = add ? _mm256_loadu_ps(out + i * stride + 8) : _mm256_setzero_ps();
    }
    for (size_t k = 0; k < depth; ++k) {
        __m256 a = _mm256_loadu_ps(panel + k * 16), b = _mm256_loadu_ps(panel + k * 16 + 8);
        for (size_t i = 0; i < 6; ++i) {
            __m256 x = _mm256_set1_ps(left[i * depth + k]);
            lo[i] = _mm256_fmadd_ps(x, a, lo[i]);
            hi[i] = _mm256_fmadd_ps(x, b, hi[i]);
        }
    }
    for (size_t i = 0; i < 6; ++i) {
        _mm256_storeu_ps(out + i * stride, lo[i]);
        _mm256_storeu_ps(out + i * stride + 8, hi[i]);
    }
}

SIMD static void pack_keys(float *panel, const uint16_t *keys, size_t stride, size_t count, size_t width) {
    if (count < 16) memset(panel, 0, 16 * width * sizeof(float));
    for (size_t j = 0; j < count; j += 8) {
        float *dst = panel + j;
        if (count - j < 8) {
            for (size_t c = 0; c < width; ++c) {
                for (size_t i = 0; i < 8; ++i)
                    dst[16 * c + i] = i + j < count ? redwood_bf16(keys[(i + j) * stride + c]) : 0.0f;
            }
            break;
        }
        for (size_t c = 0; c < width; c += 8) {
            __m128i pairs[8], quads[8];
            for (size_t i = 0; i < 4; ++i) {
                const uint16_t *k = keys + (j + i * 2) * stride + c;
                __m128i a = _mm_loadu_si128((const __m128i *)k);
                __m128i b = _mm_loadu_si128((const __m128i *)(k + stride));
                pairs[i] = _mm_unpacklo_epi16(a, b);
                pairs[i + 4] = _mm_unpackhi_epi16(a, b);
            }
            for (size_t i = 0; i < 8; i += 2) {
                quads[i] = _mm_unpacklo_epi32(pairs[i], pairs[i + 1]);
                quads[i + 1] = _mm_unpackhi_epi32(pairs[i], pairs[i + 1]);
            }
            for (size_t i = 0; i < 4; ++i) {
                size_t k = i / 2 * 4 + i % 2;
                __m128i a = _mm_unpacklo_epi64(quads[k], quads[k + 2]);
                __m128i b = _mm_unpackhi_epi64(quads[k], quads[k + 2]);
                _mm256_storeu_ps(dst + (c + i * 2) * 16, load8(&a, 0));
                _mm256_storeu_ps(dst + (c + i * 2 + 1) * 16, load8(&b, 0));
            }
        }
    }
}

SIMD static void update_weights(float *scores, size_t count, float scale, float *peak, float *sum,
                                float *result, size_t width) {
    __m256 maximum = _mm256_set1_ps(*peak);
    size_t j = 0;
    for (; j + 8 <= count; j += 8) {
        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(scores + j), _mm256_set1_ps(scale));
        _mm256_storeu_ps(scores + j, x);
        maximum = _mm256_max_ps(maximum, x);
    }
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    float next = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
    for (; j < count; ++j) {
        scores[j] *= scale;
        next = fmaxf(next, scores[j]);
    }
    if (next > *peak) {
        if (*peak != -INFINITY) {
            float factor = expf(*peak - next);
            *sum *= factor;
            for (size_t c = 0; c < width; c += 8)
                _mm256_storeu_ps(result + c, _mm256_mul_ps(_mm256_loadu_ps(result + c), _mm256_set1_ps(factor)));
        }
        *peak = next;
    }
    if (next == -INFINITY) next = 0.0f;
    __m256 total = _mm256_setzero_ps();
    for (j = 0; j + 8 <= count; j += 8) {
        __m256 weight = exp_negative(_mm256_sub_ps(_mm256_loadu_ps(scores + j), _mm256_set1_ps(next)));
        _mm256_storeu_ps(scores + j, weight);
        total = _mm256_add_ps(total, weight);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    s = _mm_hadd_ps(s, s);
    float partial = _mm_cvtss_f32(_mm_hadd_ps(s, s));
    for (; j < count; ++j) {
        scores[j] = expf(scores[j] - next);
        partial += scores[j];
    }
    *sum += partial;
}

SIMD static RedwoodStatus prefill_tile(const RedwoodAttentionTask *task, size_t head, size_t first, float *query) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t width = p->key_dim, rows = p->queries - first;
    if (rows > PREFILL_ROWS) rows = PREFILL_ROWS;
    size_t kv = head / (p->heads / p->kv_heads);
    const uint16_t *keys = (const uint16_t *)task->keys + kv * p->k_strides[0];
    const uint16_t *values = (const uint16_t *)task->values + kv * p->v_strides[0];
    float *result = query + PREFILL_ROWS * width;
    float *scores = result + PREFILL_ROWS * width;
    float *panel = scores + PREFILL_ROWS * PREFILL_KEYS;
    float peak[PREFILL_ROWS], sum[PREFILL_ROWS] = {0};
    size_t end[PREFILL_ROWS] = {0};
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    size_t padded = (rows + 5) / 6 * 6;
    memset(result, 0, padded * width * sizeof(float));
    memset(query + rows * width, 0, (padded - rows) * width * sizeof(float));
    for (size_t r = 0; r < rows; ++r) {
        size_t offset = head * p->q_strides[0] + (first + r) * p->q_strides[1];
        for (size_t c = 0; c < width; c += 8)
            _mm256_storeu_ps(query + r * width + c, load8(task->query, offset + c));
        size_t distance = p->queries - (first + r);
        end[r] = !p->causal ? p->length : distance > p->length ? 0 : p->length - distance + 1;
        peak[r] = -INFINITY;
    }
    for (size_t block = 0; block < end[rows - 1]; block += PREFILL_KEYS) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t count = end[rows - 1] - block;
        if (count > PREFILL_KEYS) count = PREFILL_KEYS;
        for (size_t j = 0; j < count; j += 16) {
            size_t n = count - j < 16 ? count - j : 16;
            pack_keys(panel, keys + (block + j) * p->k_strides[1], p->k_strides[1], n, width);
            for (size_t r = 0; r < rows; r += 6)
                product(query + r * width, panel, scores + r * PREFILL_KEYS + j, width, PREFILL_KEYS, false);
        }
        // Only complete six-row groups may consume the full value panel.
        size_t first_full = 0;
        while (first_full < rows && end[first_full] < block + PREFILL_KEYS) first_full += 6;
        for (size_t r = 0; r < rows; ++r) {
            size_t valid = end[r] > block ? end[r] - block : 0;
            if (valid > count) valid = count;
            float *weights = scores + r * PREFILL_KEYS;
            float *out = result + r * width;
            update_weights(weights, valid, scale, peak + r, sum + r, out, width);
            if (r >= first_full) continue;
            for (size_t j = 0; j < valid; ++j) {
                __m256 w = _mm256_set1_ps(weights[j]);
                size_t pos = (block + j) * p->v_strides[1];
                for (size_t c = 0; c < width; c += 8)
                    _mm256_storeu_ps(out + c, _mm256_fmadd_ps(w, load8(values, pos + c), _mm256_loadu_ps(out + c)));
            }
        }
        if (first_full >= rows) continue;
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        for (size_t c = 0; c < width; c += 16) {
            for (size_t j = 0; j < PREFILL_KEYS; ++j) {
                size_t pos = (block + j) * p->v_strides[1] + c;
                _mm256_storeu_ps(panel + j * 16, load8(values, pos));
                _mm256_storeu_ps(panel + j * 16 + 8, load8(values, pos + 8));
            }
            for (size_t r = first_full; r < rows; r += 6)
                product(scores + r * PREFILL_KEYS, panel, result + r * width + c, PREFILL_KEYS, width, true);
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        size_t offset = ((first + r) * p->heads + head) * width;
        __m256 inverse = _mm256_set1_ps(sum[r] > 0.0f ? 1.0f / sum[r] : 1.0f);
        for (size_t c = 0; c < width; c += 8)
            store8(task->output, offset + c, p->output_dtype,
                   _mm256_mul_ps(_mm256_loadu_ps(result + r * width + c), inverse));
    }
    return REDWOOD_OK;
}

static RedwoodStatus prefill(void *opaque, size_t index, size_t worker) {
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t tiles = (p->queries + PREFILL_ROWS - 1) / PREFILL_ROWS;
    size_t work = tiles * p->heads;
    bool fixed_lanes = task->context->thread_pool->worker_count > MAX_TASKS;
    float *query = task->scratch + (fixed_lanes ? index : worker) * prefill_floats(p);
    // Give long causal rows to the pool first, spreading each block across heads.
    for (size_t tile = index; tile < work; tile += fixed_lanes ? MAX_TASKS : work) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t first = (tiles - 1 - tile / p->heads) * PREFILL_ROWS;
        RedwoodStatus status = prefill_tile(task, tile % p->heads, first, query);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

static size_t task_count(size_t work, const RedwoodThreadPool *pool) {
    if (pool->worker_count == 1) return 1;
    return work < MAX_TASKS ? work : MAX_TASKS;
}

static RedwoodStatus attend(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t tiles = query_tiles(p), work = p->kv_heads * tiles;
    size_t tasks = task_count(work, task->context->thread_pool);
    float *scores = p->length ? task->scratch + index * QUERY_TILE * p->length : NULL;
    for (size_t tile = index; tile < work; tile += tasks) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        RedwoodStatus status = attend_tile(task, tile, tiles, scores);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

enum { DECODE_BLOCK = 64, MIN_DECODE_CHUNK = 256 };

typedef struct {
    float query[128], result[128], scores[DECODE_BLOCK];
    float peak, sum;
} DecodeRow;

_Static_assert(2 * sizeof(DecodeRow) <= QUERY_TILE * MIN_DECODE_CHUNK * sizeof(float), "decode scratch bound");

typedef struct {
    RedwoodAttentionTask task;
    size_t lanes, visible;
    bool retry[MAX_TASKS];
} GroupedDecode;

// Partition by token so each worker streams contiguous KV heads and owns a partial softmax.
SIMD static inline __attribute__((always_inline)) RedwoodStatus decode_tile(
    GroupedDecode *job, size_t lane, size_t group
) {
    const RedwoodAttentionTask *task = &job->task;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t width = p->key_dim;
    size_t start = p->length - job->visible;
    size_t chunk = job->visible / job->lanes;
    size_t first = start + chunk * lane;
    size_t end = lane + 1 == job->lanes ? p->length : first + chunk;
    DecodeRow *rows = (DecodeRow *)task->scratch + lane * p->heads;
    __m256i largest = _mm256_setzero_si256();
    __m256i magnitude = _mm256_set1_epi16(0x7fff);
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    for (size_t h = 0; h < p->heads; ++h) {
        for (size_t i = 0; i < width; i += 8) {
            __m256 q = load8(task->query, h * p->q_strides[0] + i);
            largest = _mm256_max_epi16(largest, _mm256_and_si256(_mm256_castps_si256(q), magnitude));
            _mm256_storeu_ps(rows[h].query + i, q);
            _mm256_storeu_ps(rows[h].result + i, _mm256_setzero_ps());
        }
        rows[h].peak = -INFINITY;
        rows[h].sum = 0;
    }
    for (size_t block = first; block < end; block += DECODE_BLOCK) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t count = end - block < DECODE_BLOCK ? end - block : DECODE_BLOCK;
        for (size_t j = 0; j < count; ++j) {
            size_t pos = (block + j) * p->k_strides[1];
            for (size_t kv = 0; kv < p->kv_heads; ++kv) {
                DecodeRow *r = rows + group * kv;
                size_t key = pos + kv * p->k_strides[0];
                if (end - (block + j) > 2) {
                    const uint16_t *next = (const uint16_t *)task->keys + key + 2 * p->k_strides[1];
                    for (size_t c = 0; c < width; c += 32)
                        _mm_prefetch((const char *)(next + c), _MM_HINT_T0);
                }
                __m256 lo[8] = {0}, hi[8] = {0};
                for (size_t i = 0; i < width; i += 16) {
                    const uint16_t *k = (const uint16_t *)task->keys + key + i;
                    __m256i bits = _mm256_loadu_si256((const __m256i *)k);
                    largest = _mm256_max_epi16(largest, _mm256_and_si256(bits, magnitude));
                    __m256 x = load8(k, 0), y = load8(k, 8);
                    for (size_t h = 0; h < group; ++h) {
                        lo[h] = _mm256_fmadd_ps(x, _mm256_loadu_ps(r[h].query + i), lo[h]);
                        hi[h] = _mm256_fmadd_ps(y, _mm256_loadu_ps(r[h].query + i + 8), hi[h]);
                    }
                }
                for (size_t h = 0; h < group; ++h) {
                    __m128 sum = fold(lo[h], hi[h]);
                    sum = _mm_hadd_ps(sum, sum);
                    r[h].scores[j] = _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
                }
            }
        }
        for (size_t h = 0; h < p->heads; ++h) {
            DecodeRow *r = rows + h;
            update_weights(r->scores, count, scale, &r->peak, &r->sum, r->result, width);
        }
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        for (size_t j = 0; j < count; ++j) {
            size_t pos = (block + j) * p->v_strides[1];
            for (size_t kv = 0; kv < p->kv_heads; ++kv) {
                DecodeRow *r = rows + group * kv;
                size_t value = pos + kv * p->v_strides[0];
                if (end - (block + j) > 2) {
                    const uint16_t *next = (const uint16_t *)task->values + value + 2 * p->v_strides[1];
                    for (size_t c = 0; c < width; c += 32)
                        _mm_prefetch((const char *)(next + c), _MM_HINT_T0);
                }
                __m256 weights[8];
                for (size_t h = 0; h < group; ++h) weights[h] = _mm256_set1_ps(r[h].scores[j]);
                for (size_t i = 0; i < width; i += 8) {
                    __m256 v = load8(task->values, value + i);
                    largest = _mm256_max_epi16(largest, _mm256_and_si256(_mm256_castps_si256(v), magnitude));
                    for (size_t h = 0; h < group; ++h) {
                        float *dst = r[h].result + i;
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(v, weights[h], _mm256_loadu_ps(dst)));
                    }
                }
            }
        }
    }
    // Extreme or nonfinite inputs need the original channel-ordered reduction.
    if (group > 2) {
        __m256i limit = _mm256_set1_epi16(redwood_to_bf16(0x1p32f));
        job->retry[lane] = _mm256_movemask_epi8(_mm256_cmpgt_epi16(limit, largest)) != -1;
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus decode_groups(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    GroupedDecode *job = opaque;
    const RedwoodAttentionParameters *p = job->task.parameters;
    // Keep the head count constant in the inner loops so accumulators stay in registers.
    switch (p->heads / p->kv_heads) {
        case 2: return decode_tile(job, lane, 2);
        case 3: return decode_tile(job, lane, 3);
        case 4: return decode_tile(job, lane, 4);
        case 5: return decode_tile(job, lane, 5);
        case 6: return decode_tile(job, lane, 6);
        case 7: return decode_tile(job, lane, 7);
        default: return decode_tile(job, lane, 8);
    }
}

SIMD static RedwoodStatus finish_groups(const GroupedDecode *job) {
    const RedwoodAttentionTask *task = &job->task;
    const RedwoodAttentionParameters *p = task->parameters;
    const DecodeRow *rows = (const DecodeRow *)task->scratch;
    for (size_t h = 0; h < p->heads; ++h) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        float peak = -INFINITY, sum = 0.0f, output[128] = {0};
        for (size_t lane = 0; lane < job->lanes; ++lane)
            peak = fmaxf(peak, rows[lane * p->heads + h].peak);
        if (peak == -INFINITY) peak = 0.0f;
        for (size_t lane = 0; lane < job->lanes; ++lane) {
            const DecodeRow *r = rows + lane * p->heads + h;
            float factor = expf(r->peak - peak);
            sum += factor * r->sum;
            for (size_t c = 0; c < p->key_dim; ++c) output[c] += factor * r->result[c];
        }
        __m256 inverse = _mm256_set1_ps(sum > 0 ? 1.0f / sum : 1.0f);
        for (size_t c = 0; c < p->key_dim; c += 8)
            store8(task->output, h * p->key_dim + c, p->output_dtype, _mm256_mul_ps(_mm256_loadu_ps(output + c), inverse));
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_bf16_fma(void *const *outputs, const void *const *inputs,
                                                            void *scratch, const void *parameters,
                                                            const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const RedwoodAttentionParameters *p = parameters;
    if (!p->heads || !p->queries) return REDWOOD_OK;
    size_t work = p->kv_heads * query_tiles(p);
    size_t tasks = task_count(work, context->thread_pool);
    RedwoodAttentionTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    if (use_prefill(p) && pool->worker_count) {
        size_t tiles = (p->queries + PREFILL_ROWS - 1) / PREFILL_ROWS;
        size_t lanes = pool->worker_count > MAX_TASKS ? MAX_TASKS : p->heads * tiles;
        return pool->run(pool->context, lanes, prefill, &task);
    }
    size_t visible = p->windowed && p->window < p->length ? p->window : p->length;
    size_t group = p->heads / p->kv_heads;
    if (p->queries == 1 && group >= 2 && group <= 8 && p->heads <= MAX_TASKS && visible >= 1024 &&
        (group == 2 || p->default_scale || fabsf(p->scale) <= 1.0f) &&
        p->k_strides[0] == p->key_dim && p->v_strides[0] == p->value_dim && pool->worker_count) {
        size_t lanes = pool->worker_count < MAX_TASKS ? pool->worker_count : MAX_TASKS;
        // Each head has at least one float per key in the score workspace.
        size_t chunk = group == 2 ? MIN_DECODE_CHUNK : sizeof(DecodeRow) / sizeof(float);
        if (lanes > visible / chunk) lanes = visible / chunk;
        GroupedDecode job = {task, lanes, visible, {false}};
        RedwoodStatus status = pool->run(pool->context, lanes, decode_groups, &job);
        if (status != REDWOOD_OK) return status;
        bool retry = false;
        for (size_t lane = 0; lane < lanes; ++lane) retry |= job.retry[lane];
        if (!retry) return finish_groups(&job);
    }
    if (p->queries == 1 && visible >= 2 * DECODE_KEY_TILE && work == tasks && work <= pool->worker_count / 2) {
        size_t parts = pool->worker_count / work;
        size_t blocks = visible / DECODE_KEY_TILE + (visible % DECODE_KEY_TILE != 0);
        if (parts > blocks) parts = blocks;
        Decode decode = {.task = &task, .tiles = query_tiles(p), .work = work, .parts = parts};
        RedwoodStatus status = pool->run(pool->context, work * parts, decode_scores, &decode);
        if (status == REDWOOD_OK) {
            status = pool->run(pool->context, work, decode_normalize, &decode);
        }
        if (status == REDWOOD_OK) {
            status = pool->run(pool->context, work * (p->value_dim / DECODE_CHANNEL_TILE), decode_values, &decode);
        }
        return status;
    }
    return pool->run(pool->context, tasks, attend, &task);
}

REDWOOD_KERNEL const char *redwood_x86_attention_bf16_fma_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _bf16_attention as bind\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale = None, window = None, dtype: "
           "DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_bf16_fma_parameters(void) {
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
    static const RedwoodParameterSchema schema = {sizeof(RedwoodAttentionParameters),
                                                  REDWOOD_ALIGNOF(RedwoodAttentionParameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  redwood_attention_requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_bf16_fma_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM};
    return &capabilities;
}
