#include "common.h"
#include <immintrin.h>
#include <math.h>

enum { MAX_QUERY_TILE = 128, LONG_TILE_MIN_LENGTH = 512, MAX_TASKS = 32, MAX_CHANNELS = 256 };
#define SIMD __attribute__((target("avx2,f16c")))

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
    size_t queries, keys;
} AttentionTile;

static const AttentionTile short_tile = {64, 128};
static const AttentionTile long_tile = {MAX_QUERY_TILE, 256};

typedef struct {
    void *output;
    const void *query;
    const void *keys;
    const void *values;
    float *scratch;
    const RedwoodAttentionParameters *parameters;
    const RedwoodKernelContext *context;
    bool decode_bf16;
    AttentionTile tile;
} RedwoodAttentionTask;

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows, size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) && redwood_span(3, shape, strides, &span) &&
           span <= rows * columns;
}

static bool payload(size_t rows, size_t columns, size_t *bytes) {
    if (columns && rows > SIZE_MAX / 2 / columns) return false;
    *bytes = rows * columns * 2;
    return true;
}

static bool use_long_tile(const RedwoodAttentionParameters *p) {
    size_t visible = p->windowed && p->window < p->length ? p->window : p->length;
    return p->queries >= LONG_TILE_MIN_LENGTH && visible >= LONG_TILE_MIN_LENGTH;
}

static size_t query_tiles(const RedwoodAttentionParameters *p, AttentionTile tile) {
    return p->queries / tile.queries + (p->queries % tile.queries != 0);
}

static size_t workspace_stride(const RedwoodAttentionParameters *p, AttentionTile tile) {
    size_t channels = p->key_dim > p->value_dim ? p->key_dim : p->value_dim;
    return tile.queries * (p->key_dim + p->value_dim + tile.keys) + tile.keys * channels;
}

static size_t workspace_size(const RedwoodAttentionParameters *p, AttentionTile tile) {
    size_t tasks = p->heads * query_tiles(p, tile);
    size_t slots = tasks < MAX_TASKS ? tasks : MAX_TASKS;
    return slots * workspace_stride(p, tile) * sizeof(float);
}

static RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                    size_t *scratch) {
    const RedwoodAttentionParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    if (p->rank != 3 || !p->kv_heads || p->heads % p->kv_heads ||
        !p->key_dim || p->key_dim > MAX_CHANNELS || !p->value_dim || p->value_dim > MAX_CHANNELS ||
        (p->q_dtype != REDWOOD_FP16 && p->q_dtype != REDWOOD_BF16) ||
        p->k_dtype != p->q_dtype || p->v_dtype != p->q_dtype || p->output_dtype != p->q_dtype ||
        p->q_strides[2] != 1 || p->k_strides[2] != 1 || p->v_strides[2] != 1 || p->causal > 1 ||
        p->windowed > 1 || p->default_scale > 1 || p->heads > SIZE_MAX / p->queries ||
        p->heads * p->queries > SIZE_MAX / sizeof(uint16_t) / p->value_dim) {
        return REDWOOD_ERROR;
    }
    size_t qshape[] = {p->heads, p->queries, p->key_dim};
    size_t kshape[] = {p->kv_heads, p->length, p->key_dim};
    size_t vshape[] = {p->kv_heads, p->length, p->value_dim};
    if (!redwood_attention_span(qshape, p->q_strides, p->q_rows, p->q_columns) ||
        !redwood_attention_span(kshape, p->k_strides, p->k_rows, p->k_columns) ||
        !redwood_attention_span(vshape, p->v_strides, p->v_rows, p->v_columns) ||
        !payload(p->q_rows, p->q_columns, &inputs[0]) || !payload(p->k_rows, p->k_columns, &inputs[1]) ||
        !payload(p->v_rows, p->v_columns, &inputs[2])) {
        return REDWOOD_ERROR;
    }
    *scratch = workspace_size(p, short_tile);
    if (use_long_tile(p)) {
        /* A shorter runtime shape may still use the small tile. */
        size_t bytes = workspace_size(p, long_tile);
        if (bytes > *scratch) {
            *scratch = bytes;
        }
    }
    outputs[0] = p->heads * p->queries * p->value_dim * sizeof(uint16_t);
    return REDWOOD_OK;
}

SIMD static inline __attribute__((always_inline)) __m256 load8(const uint16_t *data, uint32_t dtype) {
    __m128i raw = _mm_loadu_si128((const __m128i *)data);
    if (dtype == REDWOOD_BF16) {
        __m256i h = _mm256_cvtepu16_epi32(raw);
        return _mm256_castsi256_ps(_mm256_slli_epi32(h, 16));
    }
    return _mm256_cvtph_ps(raw);
}

SIMD static bool pack_rows(float *dst, const uint16_t *src, size_t rows, size_t width,
                            size_t stride, uint32_t dtype) {
    __m256 limit = _mm256_set1_ps(0x1p32f);
    __m256 sign = _mm256_set1_ps(-0.0f);
    bool ordinary = true;
    for (size_t row = 0; row < rows; ++row) {
        const uint16_t *source = src + row * stride;
        size_t channel = 0;
        for (; width - channel >= 8; channel += 8) {
            __m256 value = load8(source + channel, dtype);
            __m256 magnitude = _mm256_andnot_ps(sign, value);
            ordinary &= _mm256_movemask_ps(_mm256_cmp_ps(magnitude, limit, _CMP_LT_OQ)) == 0xff;
            _mm256_storeu_ps(dst + channel, value);
        }
        for (; channel < width; ++channel) {
            float value = redwood_load(source, channel, dtype).f;
            ordinary &= fabsf(value) < 0x1p32f;
            dst[channel] = value;
        }
        dst += width;
    }
    return ordinary;
}

SIMD static inline float sum8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum,sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum,sum));
}
SIMD static inline __m256 exp_negative(__m256 original) {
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

SIMD static float block_maximum(const float *scores, size_t from, size_t to, float peak) {
    __m256 maximum = _mm256_set1_ps(peak);
    for (; to - from >= 8; from += 8) {
        // Keep the running maximum as the second operand to ignore NaN scores like fmaxf.
        maximum = _mm256_max_ps(_mm256_loadu_ps(scores + from), maximum);
    }
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    peak = _mm_cvtss_f32(m);
    for (; from < to; ++from) {
        peak = fmaxf(peak, scores[from]);
    }
    return peak;
}

SIMD static float normalize_block(float *scores, size_t count, size_t from, size_t to, float peak) {
    size_t key = 0;
    for (; key < from; ++key) {
        scores[key] = 0.0f;
    }
    __m256 weights = _mm256_setzero_ps();
    for (; to - key >= 8; key += 8) {
        __m256 shifted = _mm256_sub_ps(_mm256_loadu_ps(scores + key), _mm256_set1_ps(peak));
        __m256 value = exp_negative(shifted);
        _mm256_storeu_ps(scores + key, value);
        weights = _mm256_add_ps(weights, value);
    }
    float total = sum8(weights);
    for (; key < to; ++key) {
        scores[key] = expf(scores[key] - peak);
        total += scores[key];
    }
    for (; key < count; ++key) {
        scores[key] = 0.0f;
    }
    return total;
}

SIMD static bool decode_scores(float *scores, const float *query, const uint16_t *keys,
                               size_t count, size_t width, size_t stride, float scale) {
    __m256i largest = _mm256_setzero_si256();
    for (size_t key = 0; key < count; ++key) {
        const uint16_t *row = keys + key * stride;
        __m256 low = _mm256_setzero_ps(), high = _mm256_setzero_ps();
        for (size_t c = 0; c < width; c += 16) {
            __m256i bits = _mm256_loadu_si256((const __m256i *)(row + c));
            largest = _mm256_max_epi16(largest, _mm256_and_si256(bits, _mm256_set1_epi16(0x7fff)));
            __m256 lo = load8(row + c, REDWOOD_BF16), hi = load8(row + c + 8, REDWOOD_BF16);
            low = _mm256_add_ps(low, _mm256_mul_ps(_mm256_loadu_ps(query + c), lo));
            high = _mm256_add_ps(high, _mm256_mul_ps(_mm256_loadu_ps(query + c + 8), hi));
        }
        scores[key] = sum8(_mm256_add_ps(low, high)) * scale;
    }
    __m256i limit = _mm256_set1_epi16(redwood_to_bf16(0x1p32f));
    return _mm256_movemask_epi8(_mm256_cmpgt_epi16(limit, largest)) == -1;
}

SIMD static void decode_values(float *accum, const float *scores, const uint16_t *values,
                               size_t count, size_t width, size_t stride) {
    for (size_t key = 0; key < count; ++key) {
        const uint16_t *row = values + key * stride;
        __m256 weight = _mm256_set1_ps(scores[key]);
        for (size_t c = 0; c < width; c += 8) {
            __m256 weighted = _mm256_mul_ps(weight, load8(row + c, REDWOOD_BF16));
            _mm256_storeu_ps(accum + c, _mm256_add_ps(_mm256_loadu_ps(accum + c), weighted));
        }
    }
}

static RedwoodStatus prefill_tile(const RedwoodAttentionTask *task, size_t index, size_t slot) {
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    const RedwoodBlas *blas = redwood_blas(context);
    AttentionTile tile = task->tile;
    size_t tiles = query_tiles(p, tile);
    size_t head = index / tiles, kv_head = head / (p->heads / p->kv_heads);
    size_t first = index % tiles * tile.queries;
    size_t rows = p->queries - first < tile.queries ? p->queries - first : tile.queries;
    float *query = task->scratch + slot * workspace_stride(p, tile);
    float *kv = query + tile.queries * p->key_dim;
    float *scores = kv + tile.keys * (p->key_dim > p->value_dim ? p->key_dim : p->value_dim);
    float *accum = scores + tile.queries * tile.keys;
    float peak[MAX_QUERY_TILE], sum[MAX_QUERY_TILE];
    size_t begin[MAX_QUERY_TILE], end[MAX_QUERY_TILE], first_key = p->length, last_key = 0;
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t distance = p->queries - first - row;
        size_t position_end = distance > p->length ? 0 : p->length - distance + 1;
        begin[row] = p->windowed && position_end > p->window ? position_end - p->window : 0;
        end[row] = p->causal ? position_end : p->length;
        if (begin[row] < first_key) first_key = begin[row];
        if (end[row] > last_key) last_key = end[row];
        peak[row] = -INFINITY;
        sum[row] = 0.0f;
        memset(accum + row * p->value_dim, 0, p->value_dim * sizeof(float));
    }
    if (first_key < last_key) {
        const uint16_t *q = (const uint16_t *)task->query + head * p->q_strides[0] + first * p->q_strides[1];
        const uint16_t *k = (const uint16_t *)task->keys + kv_head * p->k_strides[0];
        const uint16_t *v = (const uint16_t *)task->values + kv_head * p->v_strides[0];
        float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
        bool ordinary_query = pack_rows(query, q, rows, p->key_dim, p->q_strides[1], p->q_dtype) &&
            isfinite(scale) && fabsf(scale) <= 1.0f;
        for (size_t block = first_key; block < last_key;) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = last_key - block < tile.keys ? last_key - block : tile.keys;
            const uint16_t *keys = k + block * p->k_strides[1];
            bool direct = task->decode_bf16 && ordinary_query &&
                decode_scores(scores, query, keys, count, p->key_dim, p->k_strides[1], scale);
            bool ordinary_key = !direct && pack_rows(kv, keys, count, p->key_dim, p->k_strides[1], p->k_dtype);
            if (!task->decode_bf16 && ordinary_query && ordinary_key) {
                blas->sgemm(101, 111, 112, (int)rows, (int)count, (int)p->key_dim, scale,
                            query, (int)p->key_dim, kv, (int)p->key_dim, 0.0f, scores, (int)tile.keys);
            } else if (!direct) {
                for (size_t row = 0; row < rows; ++row) {
                    if (context->is_cancelled(context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    for (size_t key = 0; key < count; ++key) {
                        float dot = 0.0f;
                        for (size_t c = 0; c < p->key_dim; ++c) {
                            dot += query[row * p->key_dim + c] * kv[key * p->key_dim + c];
                        }
                        scores[row * tile.keys + key] = dot * scale;
                    }
                }
            }
            for (size_t row = 0; row < rows; ++row) {
                if (context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float *probabilities = scores + row * tile.keys;
                size_t from = begin[row] > block ? begin[row] - block : 0;
                size_t to = end[row] > block ? end[row] - block : 0;
                if (to > count) to = count;
                if (from > to) from = to;
                float maximum = block_maximum(probabilities, from, to, peak[row]);
                float normalization_peak = maximum == -INFINITY ? 0.0f : maximum;
                if (maximum != peak[row] || !isfinite(maximum)) {
                    float previous = peak[row] == -INFINITY ? 0.0f : expf(peak[row] - normalization_peak);
                    sum[row] *= previous;
                    for (size_t c = 0; c < p->value_dim; ++c) {
                        accum[row * p->value_dim + c] *= previous;
                    }
                    peak[row] = maximum;
                }
                sum[row] += normalize_block(probabilities, count, from, to, normalization_peak);
            }
            const uint16_t *values = v + block * p->v_strides[1];
            bool ordinary_value = !direct && pack_rows(kv, values, count, p->value_dim, p->v_strides[1], p->v_dtype);
            if (direct) {
                if (context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                decode_values(accum, scores, values, count, p->value_dim, p->v_strides[1]);
            } else if (!task->decode_bf16 && ordinary_query && ordinary_key && ordinary_value) {
                if (context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                blas->sgemm(101, 111, 111, (int)rows, (int)p->value_dim, (int)count, 1.0f,
                            scores, (int)tile.keys, kv, (int)p->value_dim, 1.0f, accum, (int)p->value_dim);
            } else {
                for (size_t row = 0; row < rows; ++row) {
                    if (context->is_cancelled(context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    for (size_t key = 0; key < count; ++key) {
                        if (block + key >= begin[row] && block + key < end[row]) {
                            float weight = scores[row * tile.keys + key];
                            for (size_t c = 0; c < p->value_dim; ++c) {
                                accum[row * p->value_dim + c] += weight * kv[key * p->value_dim + c];
                            }
                        }
                    }
                }
            }
            block += count;
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float denominator = sum[row] > 0.0f ? sum[row] : 1.0f;
        size_t output = ((first + row) * p->heads + head) * p->value_dim;
        for (size_t c = 0; c < p->value_dim; ++c) {
            RedwoodValue value = {.f = accum[row * p->value_dim + c] / denominator};
            redwood_store(task->output, output + c, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus prefill(void *opaque, size_t lane, size_t worker) {
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t tiles = query_tiles(p, task->tile);
    size_t jobs = p->heads * tiles;
    bool dynamic = jobs > MAX_TASKS && task->context->thread_pool->worker_count <= MAX_TASKS;
    size_t slot = dynamic ? worker : lane;
    RedwoodStatus status = REDWOOD_OK;
    for (size_t job = lane; job < jobs; job += dynamic ? jobs : MAX_TASKS) {
        size_t index = (job % p->heads) * tiles + tiles - 1 - job / p->heads;
        status = prefill_tile(task, index, slot);
        if (status != REDWOOD_OK) break;
    }
    return status;
}

enum { GROUP = 6, BLOCK = 128 };

typedef struct {
    _Alignas(64) float output[GROUP][MAX_CHANNELS];
    float peak[GROUP], sum[GROUP];
    bool retry;
} DecodePart;

typedef struct {
    const RedwoodAttentionTask *task;
    size_t heads, parts, visible;
    DecodePart *results;
} GroupedDecode;

/* Stream each KV row once for the queries that share it. */
SIMD static inline __attribute__((always_inline)) bool group_block(
    const RedwoodAttentionParameters *p, const uint16_t *keys, const uint16_t *values,
    float query[][MAX_CHANNELS], DecodePart *part, size_t count, size_t heads, float scale
) {
    uint32_t dtype = p->q_dtype;
    float scores[GROUP][BLOCK];
    __m256i largest = _mm256_setzero_si256();
    for (size_t key = 0; key < count; ++key) {
        const uint16_t *k = keys + key * p->k_strides[1];
        if (count - key > 4 && p->k_strides[1] > p->key_dim) {
            const uint16_t *next = keys + (key + 4) * p->k_strides[1];
            for (size_t c = 0; c < p->key_dim; c += 32) {
                _mm_prefetch((const char *)(next + c), _MM_HINT_T0);
            }
        }
        __m256 lo[GROUP], hi[GROUP];
        for (size_t h = 0; h < heads; ++h) lo[h] = hi[h] = _mm256_setzero_ps();
        for (size_t c = 0; c < p->key_dim; c += 16) {
            __m256i bits = _mm256_loadu_si256((const __m256i *)(k + c));
            largest = _mm256_max_epi16(largest, _mm256_and_si256(bits, _mm256_set1_epi16(0x7fff)));
            __m256 a = load8(k + c, dtype), b = load8(k + c + 8, dtype);
            for (size_t h = 0; h < heads; ++h) {
                lo[h] = _mm256_add_ps(lo[h], _mm256_mul_ps(a, _mm256_loadu_ps(query[h] + c)));
                hi[h] = _mm256_add_ps(hi[h], _mm256_mul_ps(b, _mm256_loadu_ps(query[h] + c + 8)));
            }
        }
        for (size_t h = 0; h < heads; ++h) scores[h][key] = sum8(_mm256_add_ps(lo[h], hi[h])) * scale;
    }
    __m256i limit = _mm256_set1_epi16(dtype == REDWOOD_BF16 ? redwood_to_bf16(0x1p32f) : 0x7c00);
    if (_mm256_movemask_epi8(_mm256_cmpgt_epi16(limit, largest)) != -1) return false;
    for (size_t h = 0; h < heads; ++h) {
        float peak = block_maximum(scores[h], 0, count, part->peak[h]);
        float factor = peak == part->peak[h] ? 1.0f : expf(part->peak[h] - peak);
        part->sum[h] = part->sum[h] * factor + normalize_block(scores[h], count, 0, count, peak);
        part->peak[h] = peak;
        if (factor != 1.0f) {
            for (size_t c = 0; c < p->value_dim; ++c) part->output[h][c] *= factor;
        }
    }
    for (size_t key = 0; key < count; ++key) {
        const uint16_t *v = values + key * p->v_strides[1];
        if (count - key > 4 && p->v_strides[1] > p->value_dim) {
            const uint16_t *next = values + (key + 4) * p->v_strides[1];
            for (size_t c = 0; c < p->value_dim; c += 32) {
                _mm_prefetch((const char *)(next + c), _MM_HINT_T0);
            }
        }
        __m256 weight[GROUP];
        for (size_t h = 0; h < heads; ++h) weight[h] = _mm256_set1_ps(scores[h][key]);
        for (size_t c = 0; c < p->value_dim; c += 8) {
            __m128i bits = _mm_loadu_si128((const __m128i *)(v + c));
            __m256i magnitudes = _mm256_cvtepu16_epi32(_mm_and_si128(bits, _mm_set1_epi16(0x7fff)));
            largest = _mm256_max_epi16(largest, magnitudes);
            __m256 value = load8(v + c, dtype);
            for (size_t h = 0; h < heads; ++h) {
                float *out = part->output[h] + c;
                _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), _mm256_mul_ps(value, weight[h])));
            }
        }
    }
    return _mm256_movemask_epi8(_mm256_cmpgt_epi16(limit, largest)) == -1;
}

SIMD static RedwoodStatus decode_group(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const GroupedDecode *decode = opaque;
    const RedwoodAttentionTask *task = decode->task;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t head = index / decode->parts * decode->heads, split = index % decode->parts;
    size_t kv = head / (p->heads / p->kv_heads);
    size_t begin = p->length - decode->visible, chunk = decode->visible / decode->parts;
    size_t key = begin + chunk * split;
    size_t end = split + 1 == decode->parts ? p->length : key + chunk;
    DecodePart *part = decode->results + index;
    float query[GROUP][MAX_CHANNELS];
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    memset(part, 0, sizeof(*part));
    for (size_t h = 0; h < decode->heads; ++h) {
        const uint16_t *q = (const uint16_t *)task->query + (head + h) * p->q_strides[0];
        if (!pack_rows(query[h], q, 1, p->key_dim, 0, p->q_dtype)) {
            part->retry = true;
            return REDWOOD_OK;
        }
        part->peak[h] = -INFINITY;
    }
    while (key < end) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t count = end - key < BLOCK ? end - key : BLOCK;
        const uint16_t *k = (const uint16_t *)task->keys + kv * p->k_strides[0] + key * p->k_strides[1];
        const uint16_t *v = (const uint16_t *)task->values + kv * p->v_strides[0] + key * p->v_strides[1];
        /* Constant loop bounds keep head accumulators in registers. */
        bool ok;
        switch (decode->heads) {
            case 6: ok = group_block(p, k, v, query, part, count, 6, scale); break;
            case 4: ok = group_block(p, k, v, query, part, count, 4, scale); break;
            case 3: ok = group_block(p, k, v, query, part, count, 3, scale); break;
            case 1: ok = group_block(p, k, v, query, part, count, 1, scale); break;
            default: ok = group_block(p, k, v, query, part, count, 2, scale); break;
        }
        if (!ok) {
            part->retry = true;
            break;
        }
        key += count;
    }
    return REDWOOD_OK;
}

static RedwoodStatus combine_parts(const GroupedDecode *decode) {
    const RedwoodAttentionParameters *p = decode->task->parameters;
    const RedwoodKernelContext *ctx = decode->task->context;
    for (size_t h = 0; h < p->heads; ++h) {
        if (ctx->is_cancelled(ctx->cancellation_context)) return REDWOOD_CANCELLED;
        const DecodePart *parts = decode->results + h / decode->heads * decode->parts;
        size_t row = h % decode->heads;
        float peak = parts[0].peak[row], total = 0.0f;
        float output[MAX_CHANNELS] = {0};
        for (size_t i = 1; i < decode->parts; ++i) peak = fmaxf(peak, parts[i].peak[row]);
        for (size_t i = 0; i < decode->parts; ++i) {
            float factor = expf(parts[i].peak[row] - peak);
            total += parts[i].sum[row] * factor;
            for (size_t c = 0; c < p->value_dim; ++c) output[c] += parts[i].output[row][c] * factor;
        }
        uint16_t *dst = (uint16_t *)decode->task->output + h * p->value_dim;
        for (size_t c = 0; c < p->value_dim; ++c) {
            float value = output[c] / total;
            dst[c] = p->output_dtype == REDWOOD_FP16 ? redwood_to_fp16(value) : redwood_to_bf16(value);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_16bit_blas_avx2(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const RedwoodAttentionParameters *p = parameters;
    if (!p->heads || !p->queries) return REDWOOD_OK;
    if (!context->thread_pool->worker_count) return REDWOOD_ERROR;
    bool single_query = p->queries == 1 && p->key_dim % 16 == 0 && p->value_dim % 8 == 0;
    bool decode_bf16 = single_query && p->q_dtype == REDWOOD_BF16;
    AttentionTile tile = use_long_tile(p) ? long_tile : short_tile;
    RedwoodAttentionTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context,
                                 decode_bf16, tile};
    size_t visible = p->windowed && p->window < p->length ? p->window : p->length;
    if (single_query && visible >= 1024 && (p->default_scale || fabsf(p->scale) <= 1.0f)) {
        size_t ratio = p->heads / p->kv_heads;
        size_t width = 0;
        if (ratio % 6 == 0) width = 6;
        else if (ratio % 4 == 0) width = 4;
        else if (ratio % 3 == 0) width = 3;
        else if (ratio % 2 == 0) width = 2;
        else if (ratio == 1 && p->q_dtype == REDWOOD_FP16) width = 1;
        if (width && p->heads / width <= MAX_TASKS) {
            size_t groups = p->heads / width;
            size_t workers = context->thread_pool->worker_count;
            /* Split long KV ranges when there are too few independent head groups. */
            size_t parts = 1;
            while (parts < MAX_TASKS / groups && groups * parts < 2 * workers &&
                   visible / (parts + 1) >= 512 && (groups * parts) % workers) ++parts;
            size_t offset = -(uintptr_t)scratch % REDWOOD_ALIGNOF(DecodePart);
            size_t jobs = groups * parts;
            /* Decode can reuse the prefill workspace without increasing the scratch bound. */
            if (offset + jobs * sizeof(DecodePart) <= workspace_size(p, short_tile)) {
                DecodePart *results = (DecodePart *)((char *)scratch + offset);
                GroupedDecode decode = {&task, width, parts, visible, results};
                RedwoodStatus status = context->thread_pool->run(
                    context->thread_pool->context, jobs, decode_group, &decode);
                if (status != REDWOOD_OK) return status;
                bool retry = false;
                for (size_t i = 0; i < jobs; ++i) retry |= decode.results[i].retry;
                if (!retry) return combine_parts(&decode);
            }
        }
    }
    size_t jobs = p->heads * query_tiles(p, tile);
    size_t slots = context->thread_pool->worker_count > MAX_TASKS && jobs > MAX_TASKS ? MAX_TASKS : jobs;
    if (decode_bf16) {
        return context->thread_pool->run(context->thread_pool->context, slots, prefill, &task);
    }
    return redwood_run_blas(context, slots, prefill, &task);
}

REDWOOD_KERNEL const char *redwood_x86_attention_16bit_blas_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _contiguous_strides\n"
           "def bind(context):\n"
           "    q, k, v = (context.inputs[name] for name in ('q', 'k', 'v'))\n"
           "    y, = context.outputs\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous attention output')\n"
           "    dtype = y.dtype\n"
           "    if dtype not in {'bf16', 'fp16'} or any(t.dtype != dtype for t in (q, k, v)):\n"
           "        raise ValueError('16-bit attention requires one floating dtype for all tensors')\n"
           "    if dtype == 'bf16' and all(t.shape[-1].value in (64, 128) for t in (q, k, v)):\n"
           "        raise ValueError('Use the dedicated BF16 attention kernels for these channel widths')\n"
           "    for t in (q, k, v):\n"
           "        if t.shape[-1].value not in range(64, 257) or (t.strides or _contiguous_strides(t.shape))[-1].value != 1:\n"
           "            raise ValueError('16-bit attention requires contiguous channels of width 64 to 256')\n"
           "    return _attention(context)\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale = None, window = None, dtype: "
           "DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_16bit_blas_avx2_parameters(void) {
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
    static const size_t inputs[] = {2, 2, 2};
    static const size_t outputs[] = {2};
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_16bit_blas_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_F16C |
                                                     REDWOOD_CAP_LIBM | REDWOOD_CAP_PLATFORM_BLAS};
    return &capabilities;
}
