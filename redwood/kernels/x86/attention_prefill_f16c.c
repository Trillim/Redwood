#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma,f16c")))

enum { MAX_TASKS = 32, PREFILL_ROWS = 192, PREFILL_KEYS = 128 };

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
    size_t splits;
} RedwoodAttentionTask;

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows,
                                          size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) && redwood_span(3, shape, strides, &span) &&
           span <= rows * columns;
}

// Short sequences need more independent tiles. Long ones amortize packing across more queries.
static size_t tile_rows(const RedwoodAttentionParameters *p) {
    return p->queries <= 1024 ? PREFILL_ROWS / 2 : PREFILL_ROWS;
}

static size_t prefill_floats(const RedwoodAttentionParameters *p) {
    size_t panel = p->key_dim > PREFILL_KEYS ? p->key_dim : PREFILL_KEYS;
    return tile_rows(p) * (2 * p->key_dim + PREFILL_KEYS) + 16 * panel;
}

static bool payload(size_t rows, size_t columns, uint32_t dtype, size_t *bytes) {
    if (columns && rows > SIZE_MAX / columns / redwood_itemsize(dtype)) {
        return false;
    }
    *bytes = rows * columns * redwood_itemsize(dtype);
    return true;
}

static RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                    size_t *scratch) {
    const RedwoodAttentionParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    if (p->rank != 3 || !p->kv_heads || p->heads % p->kv_heads ||
        (!p->key_dim || p->key_dim % 16 || p->key_dim > 256) || p->value_dim != p->key_dim ||
        !redwood_float(p->q_dtype) || p->k_dtype != p->q_dtype || p->v_dtype != p->q_dtype ||
        !redwood_float(p->output_dtype) || p->q_strides[2] != 1 || p->k_strides[2] != 1 || p->v_strides[2] != 1 ||
        p->causal > 1 || p->windowed || p->default_scale > 1 || p->queries > INT64_MAX || p->length > INT64_MAX ||
        p->heads > SIZE_MAX / p->queries ||
        p->heads * p->queries > SIZE_MAX / p->key_dim / redwood_itemsize(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t qshape[] = {p->heads, p->queries, p->key_dim}, kvshape[] = {p->kv_heads, p->length, p->key_dim};
    if (!redwood_attention_span(qshape, p->q_strides, p->q_rows, p->q_columns) ||
        !redwood_attention_span(kvshape, p->k_strides, p->k_rows, p->k_columns) ||
        !redwood_attention_span(kvshape, p->v_strides, p->v_rows, p->v_columns) ||
        !payload(p->q_rows, p->q_columns, p->q_dtype, &inputs[0]) ||
        !payload(p->k_rows, p->k_columns, p->k_dtype, &inputs[1]) ||
        !payload(p->v_rows, p->v_columns, p->v_dtype, &inputs[2])) {
        return REDWOOD_ERROR;
    }
    *scratch = MAX_TASKS * prefill_floats(p) * sizeof(float);
    outputs[0] = p->heads * p->queries * p->key_dim * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
}

SIMD static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    __m128i v = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtph_ps(v);
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

SIMD static __m256i rounded(__m256 v) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i high = _mm256_srli_epi32(bits, 16);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(32767), _mm256_and_si256(high, _mm256_set1_epi32(1)));
    __m256i result = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    return _mm256_blendv_epi8(result, _mm256_or_si256(high, _mm256_set1_epi32(64)),
                              _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
}

SIMD static __m128i narrow(__m256 v, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    __m256i bits = rounded(v);
    return _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
}

SIMD static void store8(void *data, size_t index, uint32_t dtype, __m256 v) {
    if (dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)data + index, v);
    } else {
        _mm_storeu_si128((__m128i *)((uint16_t *)data + index), narrow(v, dtype));
    }
}

SIMD static __m256 exponential(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-104), x);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)), _MM_FROUND_TO_NEAREST_INT);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(2.1219444e-4f), r);
    __m256 p = _mm256_set1_ps(1.f / 5040);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 720));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1));
    // Split the exponent to retain subnormals until BF16 rounding.
    __m256i biased = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(151));
    __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_fmadd_ps(p, r, _mm256_set1_ps(1)), factor),
                         _mm256_set1_ps(0x1p-24f));
}

SIMD static float maximum8(__m256 x) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
}
SIMD static float sum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55)));
}

// Keep a 6 x 16 output tile in registers across the reduction.
SIMD static inline __attribute__((always_inline)) void product(const float *a, const float *b, float *out,
                                                               size_t depth, size_t stride, bool add) {
    __m256 lo[6] = {0}, hi[6] = {0};
    if (add) {
#pragma GCC unroll 6
        for (int i = 0; i < 6; ++i) {
            lo[i] = _mm256_loadu_ps(out + i * stride);
            hi[i] = _mm256_loadu_ps(out + i * stride + 8);
        }
    }
    for (size_t c = 0; c < depth; ++c) {
        __m256 left = _mm256_loadu_ps(b + c * 16), right = _mm256_loadu_ps(b + c * 16 + 8);
#pragma GCC unroll 6
        for (int i = 0; i < 6; ++i) {
            __m256 x = _mm256_set1_ps(a[i * depth + c]);
            lo[i] = _mm256_fmadd_ps(x, left, lo[i]);
            hi[i] = _mm256_fmadd_ps(x, right, hi[i]);
        }
    }
#pragma GCC unroll 6
    for (int i = 0; i < 6; ++i) {
        _mm256_storeu_ps(out + i * stride, lo[i]);
        _mm256_storeu_ps(out + i * stride + 8, hi[i]);
    }
}

// Transpose 8 x 8 blocks while converting the right operand to FP32.
SIMD static void transpose(float *panel, const void *data, size_t base, size_t stride, size_t count, size_t depth,
                           uint32_t dtype) {
    for (size_t j = 0; j < 16; j += 8) {
        for (size_t c = 0; c < depth; c += 8) {
            __m256 row[8], pair[8], quad[8];
#pragma GCC unroll 8
            for (int i = 0; i < 8; i++) {
                row[i] = j + i < count ? load8(data, base + (j + i) * stride + c, dtype) : _mm256_setzero_ps();
            }
#pragma GCC unroll 4
            for (int i = 0; i < 8; i += 2) {
                pair[i] = _mm256_unpacklo_ps(row[i], row[i + 1]);
                pair[i + 1] = _mm256_unpackhi_ps(row[i], row[i + 1]);
            }
#pragma GCC unroll 2
            for (int i = 0; i < 8; i += 4) {
                quad[i] = _mm256_shuffle_ps(pair[i], pair[i + 2], 0x44);
                quad[i + 1] = _mm256_shuffle_ps(pair[i], pair[i + 2], 0xee);
                quad[i + 2] = _mm256_shuffle_ps(pair[i + 1], pair[i + 3], 0x44);
                quad[i + 3] = _mm256_shuffle_ps(pair[i + 1], pair[i + 3], 0xee);
            }
#pragma GCC unroll 4
            for (int i = 0; i < 4; i++) {
                _mm256_storeu_ps(panel + (c + i) * 16 + j, _mm256_permute2f128_ps(quad[i], quad[i + 4], 0x20));
                _mm256_storeu_ps(panel + (c + i + 4) * 16 + j, _mm256_permute2f128_ps(quad[i], quad[i + 4], 0x31));
            }
        }
    }
}

// Rebase the running softmax whenever the next block raises the maximum.
SIMD static void update_weights(float *scores, size_t count, float scale, float *peak, float *sum, float *result,
                                size_t width) {
    __m256 maximum = _mm256_set1_ps(*peak);

    size_t padded = (count + 7) / 8 * 8;
    for (size_t j = count; j < padded; ++j) {
        scores[j] = 0;
    }
    for (size_t j = 0; j < padded; j += 8) {
        __m256 x = _mm256_mul_ps(_mm256_loadu_ps(scores + j), _mm256_set1_ps(scale));
        if (j + 8 > count) {
            __m256i mask =
                _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(count - j)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            x = _mm256_blendv_ps(_mm256_set1_ps(-INFINITY), x, _mm256_castsi256_ps(mask));
        }
        _mm256_storeu_ps(scores + j, x);
        maximum = _mm256_max_ps(maximum, x);
    }
    float next = maximum8(maximum);
    if (next == -INFINITY) {
        memset(scores, 0, PREFILL_KEYS * sizeof(float));
        return;
    }
    if (next > *peak) {
        if (*peak != -INFINITY) {
            float factor = expf(*peak - next);
            *sum *= factor;
            for (size_t c = 0; c < width; c += 8) {
                _mm256_storeu_ps(result + c, _mm256_mul_ps(_mm256_loadu_ps(result + c), _mm256_set1_ps(factor)));
            }
        }
        *peak = next;
    }
    __m256 total = _mm256_setzero_ps();
    size_t j = 0;
    for (; j < count; j += 8) {
        __m256 weight = exponential(_mm256_sub_ps(_mm256_loadu_ps(scores + j), _mm256_set1_ps(next)));
        _mm256_storeu_ps(scores + j, weight);
        total = _mm256_add_ps(total, weight);
    }
    memset(scores + j, 0, (PREFILL_KEYS - j) * sizeof(float));
    *sum += sum8(total);
}

SIMD static inline void prefetch_row(const void *base, size_t position, size_t stride, uint32_t dtype, size_t width) {
    size_t offset = (position + 12 * stride) * redwood_itemsize(dtype);
    for (size_t i = 0; i < width * redwood_itemsize(dtype); i += 64) {
        _mm_prefetch((const char *)base + offset + i, _MM_HINT_T0);
    }
}

enum { MAX_BATCH = 6 };

static size_t batch_size(size_t group) {
    if (group % 6 == 0) return 6;
    if (group % 4 == 0) return 4;
    if (group % 3 == 0) return 3;
    return 2;
}

typedef struct {
    float peak, sum;
    float vector[256];
} Partial;

// Each group reads a KV row once. Idle workers process independent ranges of the cache.
SIMD static inline __attribute__((always_inline)) RedwoodStatus decode(
    const RedwoodAttentionTask *task, size_t tile, size_t batch
) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t width = p->key_dim, head = tile / task->splits * batch;
    size_t kv = head / (p->heads / p->kv_heads);
    size_t span = p->length / task->splits;
    size_t first = tile % task->splits * span;
    size_t end = tile % task->splits + 1 == task->splits ? p->length : first + span;
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    float q[MAX_BATCH][256], out[MAX_BATCH][256] = {0}, scores[MAX_BATCH][PREFILL_KEYS] = {0};
    float peak[MAX_BATCH], sum[MAX_BATCH] = {0};
    for (size_t h = 0; h < batch; ++h) {
        peak[h] = -INFINITY;
        size_t offset = (head + h) * p->q_strides[0];
        for (size_t c = 0; c < width; c += 8) {
            _mm256_storeu_ps(q[h] + c, load8(task->query, offset + c, p->q_dtype));
        }
    }
    for (size_t block = first; block < end; block += PREFILL_KEYS) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = end - block < PREFILL_KEYS ? end - block : PREFILL_KEYS;
        for (size_t j = 0; j < count; ++j) {
            size_t pos = kv * p->k_strides[0] + (block + j) * p->k_strides[1];
            if (end - block - j > 12) {
                prefetch_row(task->keys, pos, p->k_strides[1], p->k_dtype, width);
            }
            __m256 dot[MAX_BATCH] = {0};
            for (size_t c = 0; c < width; c += 8) {
                __m256 key = load8(task->keys, pos + c, p->k_dtype);
                for (size_t h = 0; h < batch; ++h) {
                    dot[h] = _mm256_fmadd_ps(_mm256_loadu_ps(q[h] + c), key, dot[h]);
                }
            }
            for (size_t h = 0; h < batch; ++h) {
                scores[h][j] = sum8(dot[h]);
            }
        }
        for (size_t h = 0; h < batch; ++h) {
            update_weights(scores[h], count, scale, peak + h, sum + h, out[h], width);
        }
        for (size_t j = 0; j < count; ++j) {
            size_t pos = kv * p->v_strides[0] + (block + j) * p->v_strides[1];
            if (end - block - j > 12) {
                prefetch_row(task->values, pos, p->v_strides[1], p->v_dtype, width);
            }
            for (size_t c = 0; c < width; c += 8) {
                __m256 v = load8(task->values, pos + c, p->v_dtype);
                for (size_t h = 0; h < batch; ++h) {
                    __m256 acc = _mm256_loadu_ps(out[h] + c);
                    _mm256_storeu_ps(out[h] + c, _mm256_fmadd_ps(_mm256_set1_ps(scores[h][j]), v, acc));
                }
            }
        }
    }
    for (size_t h = 0; h < batch; ++h) {
        if (task->splits > 1) {
            Partial *part = (Partial *)task->scratch + (head + h) * task->splits + tile % task->splits;
            part->peak = peak[h];
            part->sum = sum[h];
            memcpy(part->vector, out[h], width * sizeof(float));
            continue;
        }
        __m256 inv = _mm256_set1_ps(sum[h] > 0 ? 1.0f / sum[h] : 1.0f);
        for (size_t c = 0; c < width; c += 8) {
            store8(task->output, (head + h) * width + c, p->output_dtype,
                   _mm256_mul_ps(_mm256_loadu_ps(out[h] + c), inv));
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus decode_group(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    switch (batch_size(p->heads / p->kv_heads)) {
        case 6: return decode(task, tile, 6);
        case 4: return decode(task, tile, 4);
        case 3: return decode(task, tile, 3);
        default: return decode(task, tile, 2);
    }
}

SIMD static RedwoodStatus merge_splits(const RedwoodAttentionTask *task) {
    const RedwoodAttentionParameters *p = task->parameters;
    for (size_t h = 0; h < p->heads; ++h) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        Partial *parts = (Partial *)task->scratch + h * task->splits;
        float peak = parts[0].peak;
        for (size_t i = 1; i < task->splits; ++i) {
            peak = fmaxf(peak, parts[i].peak);
        }
        float sum = 0, out[256] = {0};
        for (size_t i = 0; i < task->splits; ++i) {
            if (parts[i].sum == 0) continue;
            float factor = expf(parts[i].peak - peak);
            sum += factor * parts[i].sum;
            for (size_t c = 0; c < p->key_dim; c += 8) {
                __m256 v = _mm256_loadu_ps(parts[i].vector + c);
                _mm256_storeu_ps(out + c, _mm256_fmadd_ps(_mm256_set1_ps(factor), v, _mm256_loadu_ps(out + c)));
            }
        }
        __m256 inv = _mm256_set1_ps(sum > 0 ? 1.0f / sum : 1.0f);
        for (size_t c = 0; c < p->key_dim; c += 8) {
            store8(task->output, h * p->key_dim + c, p->output_dtype, _mm256_mul_ps(_mm256_loadu_ps(out + c), inv));
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus prefill_tile(const RedwoodAttentionTask *task, size_t head, size_t first, float *query) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t width = p->key_dim, rows = p->queries - first;
    size_t capacity = tile_rows(p);
    if (rows > capacity) {
        rows = capacity;
    }
    size_t kv = head / (p->heads / p->kv_heads);
    size_t keys = kv * p->k_strides[0];
    size_t values = kv * p->v_strides[0];
    float *result = query + capacity * width;
    float *scores = result + capacity * width;
    float *panel = scores + capacity * PREFILL_KEYS;
    float peak[PREFILL_ROWS], sum[PREFILL_ROWS] = {0};
    size_t end[PREFILL_ROWS] = {0};
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    size_t padded = (rows + 5) / 6 * 6;
    memset(result, 0, padded * width * sizeof(float));
    memset(query + rows * width, 0, (padded - rows) * width * sizeof(float));
    for (size_t r = 0; r < rows; ++r) {
        size_t offset = head * p->q_strides[0] + (first + r) * p->q_strides[1];
        for (size_t c = 0; c < width; c += 8) {
            _mm256_storeu_ps(query + r * width + c, load8(task->query, offset + c, p->q_dtype));
        }
        size_t distance = p->queries - (first + r);
        end[r] = !p->causal ? p->length : distance > p->length ? 0 : p->length - distance + 1;
        peak[r] = -INFINITY;
    }
    for (size_t block = 0; block < end[rows - 1]; block += PREFILL_KEYS) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = end[rows - 1] - block;
        if (count > PREFILL_KEYS) {
            count = PREFILL_KEYS;
        }
        for (size_t j = 0; j < count; j += 16) {
            size_t n = count - j < 16 ? count - j : 16;
            transpose(panel, task->keys, keys + (block + j) * p->k_strides[1], p->k_strides[1], n, width,
                      p->k_dtype);
            for (size_t r = 0; r < rows; r += 6) {
                product(query + r * width, panel, scores + r * PREFILL_KEYS + j, width, PREFILL_KEYS, false);
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            size_t valid = end[r] > block ? end[r] - block : 0;
            if (valid > count) {
                valid = count;
            }
            update_weights(scores + r * PREFILL_KEYS, valid, scale, peak + r, sum + r, result + r * width, width);
        }
        memset(scores + rows * PREFILL_KEYS, 0, (padded - rows) * PREFILL_KEYS * sizeof(float));
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t c = 0; c < width; c += 16) {
            for (size_t j = 0; j < count; ++j) {
                size_t pos = values + (block + j) * p->v_strides[1] + c;
                _mm256_storeu_ps(panel + 16 * j, load8(task->values, pos, p->v_dtype));
                _mm256_storeu_ps(panel + 16 * j + 8, load8(task->values, pos + 8, p->v_dtype));
            }
            memset(panel + count * 16, 0, (PREFILL_KEYS - count) * 16 * sizeof(float));
            for (size_t r = 0; r < rows; r += 6) {
                product(scores + r * PREFILL_KEYS, panel, result + r * width + c, PREFILL_KEYS, width, true);
            }
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        size_t offset = ((first + r) * p->heads + head) * width;
        __m256 inv = _mm256_set1_ps(sum[r] > 0 ? 1.0f / sum[r] : 1.0f);
        for (size_t c = 0; c < width; c += 8) {
            store8(task->output, offset + c, p->output_dtype,
                   _mm256_mul_ps(_mm256_loadu_ps(result + r * width + c), inv));
        }
    }
    return REDWOOD_OK;
}

// Reuse packed K and V for the entire head when they fit in the existing per-worker workspace.
static size_t head_floats(const RedwoodAttentionParameters *p) {
    size_t length = (p->length + 15) & ~(size_t)15;
    return 2 * length * p->key_dim + 6 * (length + 2 * p->key_dim);
}

SIMD static RedwoodStatus full_head(void *opaque, size_t tile, size_t worker) {
    const RedwoodAttentionTask *t = opaque;
    const RedwoodAttentionParameters *p = t->parameters;
    size_t width = p->key_dim, length = (p->length + 15) & ~(size_t)15;
    size_t head = tile / t->splits;
    size_t part = tile % t->splits;
    size_t batch = p->queries / t->splits;
    size_t first = part * batch;
    size_t end = part + 1 < t->splits ? first + batch : p->queries;
    size_t kv = head / (p->heads / p->kv_heads);
    float *keys = t->scratch + worker * head_floats(p);
    float *values = keys + length * width;
    float *q = values + length * width;
    float *out = q + 6 * width;
    float *scores = out + 6 * width;
    for (size_t start = 0; start < length; start += 16) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = p->length - start < 16 ? p->length - start : 16;
        transpose(keys + start * width, t->keys, kv * p->k_strides[0] + start * p->k_strides[1],
                  p->k_strides[1], count, width, p->k_dtype);
    }
    for (size_t c = 0; c < width; c += 16) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        float *v = values + c * length;
        for (size_t j = 0; j < p->length; ++j) {
            size_t pos = kv * p->v_strides[0] + j * p->v_strides[1] + c;
            const float *x = (const float *)t->values + pos;
            _mm256_storeu_ps(v + 16 * j, _mm256_loadu_ps(x));
            _mm256_storeu_ps(v + 16 * j + 8, _mm256_loadu_ps(x + 8));
        }
        memset(v + p->length * 16, 0, (length - p->length) * 16 * sizeof(float));
    }
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    for (size_t start = first; start < end; start += 6) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t rows = end - start < 6 ? end - start : 6;
        for (size_t i = 0; i < rows; ++i) {
            const float *x = (const float *)t->query + head * p->q_strides[0] + (start + i) * p->q_strides[1];
            for (size_t c = 0; c < width; c += 8) {
                _mm256_storeu_ps(q + i * width + c, _mm256_mul_ps(_mm256_loadu_ps(x + c), _mm256_set1_ps(scale)));
            }
        }
        memset(q + rows * width, 0, (6 - rows) * width * sizeof(float));
        for (size_t j = 0; j < length; j += 16) {
            product(q, keys + j * width, scores + j, width, length, false);
        }
        float inv[6];
        for (size_t i = 0; i < rows; ++i) {
            float *s = scores + i * length;
            for (size_t j = p->length; j < length; ++j) {
                s[j] = -INFINITY;
            }
            __m256 maximum = _mm256_set1_ps(-INFINITY);
            for (size_t j = 0; j < length; j += 8) {
                maximum = _mm256_max_ps(maximum, _mm256_loadu_ps(s + j));
            }
            float peak = maximum8(maximum);
            if (peak == -INFINITY) {
                memset(s, 0, length * sizeof(float));
                inv[i] = 1;
                continue;
            }
            __m256 m = _mm256_set1_ps(peak);
            __m256 sum = _mm256_setzero_ps();
#pragma GCC unroll 4
            for (size_t j = 0; j < length; j += 8) {
                __m256 v = exponential(_mm256_sub_ps(_mm256_loadu_ps(s + j), m));
                _mm256_storeu_ps(s + j, v);
                sum = _mm256_add_ps(sum, v);
            }
            float total = sum8(sum);
            inv[i] = total > 0 ? 1 / total : 1;
        }
        for (size_t c = 0; c < width; c += 16) {
            product(scores, values + c * length, out + c, length, width, false);
        }
        for (size_t i = 0; i < rows; ++i) {
            size_t pos = ((start + i) * p->heads + head) * width;
            for (size_t c = 0; c < width; c += 8) {
                __m256 v = _mm256_loadu_ps(out + i * width + c);
                store8(t->output, pos + c, p->output_dtype, _mm256_mul_ps(v, _mm256_set1_ps(inv[i])));
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus prefill(void *opaque, size_t index, size_t worker) {
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t tiles = (p->queries + tile_rows(p) - 1) / tile_rows(p);
    size_t work = tiles * p->heads;
    bool fixed_lanes = task->context->thread_pool->worker_count > MAX_TASKS;
    float *query = task->scratch + (fixed_lanes ? index : worker) * prefill_floats(p);
    // Give long causal rows to the pool first, spreading each block across heads.
    for (size_t tile = index; tile < work; tile += fixed_lanes ? MAX_TASKS : work) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t first = (tiles - 1 - tile / p->heads) * tile_rows(p);
        RedwoodStatus status = prefill_tile(task, tile % p->heads, first, query);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_prefill_f16c(void *const *outputs, const void *const *inputs,
                                                                void *scratch, const void *parameters,
                                                                const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodAttentionParameters *p = parameters;
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    RedwoodAttentionTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context, 1};
    const RedwoodThreadPool *pool = context->thread_pool;
    if (!pool->worker_count) return REDWOOD_ERROR;
    if (!p->causal && p->q_dtype == REDWOOD_FP32 && p->queries >= 64 && p->length >= 128 && p->length <= 4096 &&
        head_floats(p) <= MAX_TASKS * prefill_floats(p) / pool->worker_count) {
        // Split independent query ranges when whole heads leave workers idle.
        while ((p->heads * task.splits) % pool->worker_count && task.splits < 4 &&
               p->queries / task.splits >= 192) {
            task.splits *= 2;
        }
        if (p->heads * task.splits >= pool->worker_count) {
            return pool->run(pool->context, p->heads * task.splits, full_head, &task);
        }
    }
    size_t group = p->heads / p->kv_heads;
    if (p->queries == 1 && (group % 2 == 0 || group % 3 == 0)) {
        size_t count = p->heads / batch_size(group);
        size_t workers = pool->worker_count < MAX_TASKS ? pool->worker_count : MAX_TASKS;
        if (count < workers && p->length >= 512) {
            task.splits = workers / count;
        }
        RedwoodStatus status = pool->run(pool->context, count * task.splits, decode_group, &task);
        if (status == REDWOOD_OK && task.splits > 1) {
            return merge_splits(&task);
        }
        return status;
    }
    size_t tiles = (p->queries + tile_rows(p) - 1) / tile_rows(p);
    size_t lanes = pool->worker_count > MAX_TASKS ? MAX_TASKS : p->heads * tiles;
    return pool->run(pool->context, lanes, prefill, &task);
}

REDWOOD_KERNEL const char *redwood_x86_attention_prefill_f16c_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _contiguous_strides\n"
           "def bind(c):\n"
           "    params = _attention(c)\n"
           "    y, = c.outputs\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous attention output')\n"
           "    q = c.inputs['q']\n"
           "    width = q.shape[-1].value\n"
           "    if not width or width % 16 or width > 256:\n"
           "        raise ValueError('requires aligned attention heads')\n"
           "    if params['windowed'] or q.maximum_shape[0] < 64 or c.inputs['k'].maximum_shape[0] < 128:\n"
           "        raise ValueError('requires full attention prefill')\n"
           "    for t in c.inputs.values():\n"
           "        strides = t.strides or _contiguous_strides(t.shape)\n"
           "        if t.dtype != q.dtype or t.shape[-1].value != width or strides[-1].value != 1:\n"
           "            raise ValueError('requires matching heads with contiguous channels')\n"
           "    return params\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale = None, window = None, dtype: "
           "DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_prefill_f16c_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_prefill_f16c_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA |
                                                         REDWOOD_CAP_X86_F16C | REDWOOD_CAP_LIBM};
    return &capabilities;
}
