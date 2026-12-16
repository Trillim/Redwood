#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma")))

enum { QUERY_TILE = 4, MAX_TASKS = 32 };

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
    bool ordered_scores;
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

enum { ROWS = 512, BLOCK = 256, TILE = 32, WIDTH = 256 };

typedef struct {
    uint16_t keys[BLOCK * WIDTH], values[BLOCK * WIDTH];
    uint16_t query[ROWS * WIDTH], weights[TILE * BLOCK], residual[TILE * BLOCK];
    float result[ROWS * WIDTH], scores[TILE * BLOCK];
    float peak[ROWS], sum[ROWS];
    size_t begin[ROWS], end[ROWS], output[ROWS];
} Panel;

typedef struct {
    const RedwoodAttentionTask *task;
    size_t rows, tiles, lanes;
    bool retry[MAX_TASKS];
} Prefill;

// AMX flushes subnormals and reorders products. Keep each Q*K term below
// 2^24 to limit loss of small terms during cancellation.
SIMD static bool ordinary(const uint16_t *data, size_t count, int exponent_limit) {
    const int bias = 0x8000 - ((127 + exponent_limit) << 7);
    __m256i rejected = _mm256_setzero_si256();
    for (size_t i = 0; i < count; i += 16) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(data + i));
        __m256i mag = _mm256_and_si256(x, _mm256_set1_epi16(0x7fff));
        // The signed comparison catches both wraparound and nonzero subnormals.
        __m256i shifted = _mm256_add_epi16(mag, _mm256_set1_epi16(bias));
        __m256i bad = _mm256_cmpgt_epi16(_mm256_set1_epi16(bias + 128), shifted);
        rejected = _mm256_or_si256(rejected, _mm256_and_si256(bad, mag));
    }
    return _mm256_testz_si256(rejected, rejected);
}

SIMD static inline void transpose_pairs(const uint16_t *keys, size_t stride, uint16_t *packed) {
    __m256i a[8], b[8];
    for (size_t i = 0; i < 8; ++i)
        a[i] = _mm256_loadu_si256((const __m256i *)(keys + i * stride));
    for (size_t i = 0; i < 8; i += 2) {
        b[i] = _mm256_unpacklo_epi32(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_epi32(a[i], a[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        a[i] = _mm256_unpacklo_epi64(b[i], b[i + 2]);
        a[i + 1] = _mm256_unpackhi_epi64(b[i], b[i + 2]);
        a[i + 2] = _mm256_unpacklo_epi64(b[i + 1], b[i + 3]);
        a[i + 3] = _mm256_unpackhi_epi64(b[i + 1], b[i + 3]);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_si256((__m256i *)(packed + i * 32), _mm256_permute2x128_si256(a[i], a[i + 4], 0x20));
        _mm256_storeu_si256((__m256i *)(packed + (i + 4) * 32), _mm256_permute2x128_si256(a[i], a[i + 4], 0x31));
    }
}

// AMX reads each right operand in 16-column strips with adjacent BF16 pairs along the reduction axis.
SIMD static void pack(Panel *panel, const uint16_t *k, const uint16_t *v, const RedwoodAttentionParameters *p,
                      size_t count, size_t padded) {
    size_t width = p->key_dim;
    size_t ks = p->k_strides[1], vs = p->v_strides[1];
    for (size_t i = 0; i < padded; i += 16) {
        uint16_t *dst = panel->keys + i * width;
        if (i + 16 <= count) {
            for (size_t d = 0; d < width; d += 16) {
                transpose_pairs(k + i * ks + d, ks, dst + d * 16);
                transpose_pairs(k + (i + 8) * ks + d, ks, dst + d * 16 + 16);
            }
        } else {
            memset(dst, 0, 16 * width * sizeof(uint16_t));
            for (size_t j = i; j < count; ++j)
                for (size_t d = 0; d < width; d += 2)
                    memcpy(dst + d * 16 + (j - i) * 2, k + j * ks + d, 4);
        }
    }
    for (size_t i = 0; i < padded; i += 2) {
        for (size_t d = 0; d < width; d += 16) {
            __m256i a = i < count ? _mm256_loadu_si256((const __m256i *)(v + i * vs + d)) : _mm256_setzero_si256();
            __m256i b = i + 1 < count ? _mm256_loadu_si256((const __m256i *)(v + (i + 1) * vs + d)) : _mm256_setzero_si256();
            __m256i lo = _mm256_unpacklo_epi16(a, b), hi = _mm256_unpackhi_epi16(a, b);
            uint16_t *dst = panel->values + d * padded + i * 16;
            _mm256_storeu_si256((__m256i *)dst, _mm256_permute2x128_si256(lo, hi, 0x20));
            _mm256_storeu_si256((__m256i *)(dst + 16), _mm256_permute2x128_si256(lo, hi, 0x31));
        }
    }
}

#define AMX __attribute__((target("amx-tile,amx-bf16,avx2,fma")))

AMX static inline __attribute__((always_inline)) void multiply(
    const uint16_t *a, const uint16_t *packed, float *out, size_t n, size_t depth, bool accumulate
) {
    for (size_t j = 0; j < n; j += TILE) {
        const uint16_t *b = packed + j * depth;
        float *c = out + j;
        if (accumulate) {
            _tile_loadd(0, c, n * 4);
            _tile_loadd(1, c + 16, n * 4);
            _tile_loadd(2, c + 16 * n, n * 4);
            _tile_loadd(3, c + 16 * n + 16, n * 4);
        } else {
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
        }
        for (size_t d = 0; d < depth; d += 32) {
            _tile_loadd(4, a + d, depth * 2);
            _tile_loadd(6, b + d * 16, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(5, a + 16 * depth + d, depth * 2);
            _tile_dpbf16ps(2, 5, 6);
            _tile_loadd(7, b + d * 16 + depth * 16, 64);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(3, 5, 7);
        }
        _tile_stored(0, c, n * 4);
        _tile_stored(1, c + 16, n * 4);
        _tile_stored(2, c + 16 * n, n * 4);
        _tile_stored(3, c + 16 * n + 16, n * 4);
    }
}

SIMD static inline __m256 probability(__m256 x) {
    // AMX flushes subnormals. Reduce to [-ln(2)/2, ln(2)/2] before rounding the weights to BF16.
    x = _mm256_max_ps(_mm256_set1_ps(-88.0f), x);
    // The unit spacing at 1.5 * 2^23 rounds to an integer and leaves its low bits in the mantissa.
    __m256 bias = _mm256_set1_ps(12582912.f);
    __m256 rounded = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504f), bias);
    __m256 n = _mm256_sub_ps(rounded, bias);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.69314718f), x);
    __m256 y = _mm256_fmadd_ps(_mm256_set1_ps(1.f / 120), r, _mm256_set1_ps(1.f / 24));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.f / 6));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(0.5f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.f));
    __m256i power = _mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(rounded), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(power));
}

SIMD static void softmax(Panel *panel, size_t row, size_t first, size_t n, size_t width, float scale) {
    float *scores = panel->scores + (row % TILE) * n;
    uint16_t *weights = panel->weights + (row % TILE) * n;
    uint16_t *residual = panel->residual + (row % TILE) * n;
    size_t start = panel->begin[row] > first ? panel->begin[row] - first : 0;
    size_t stop = panel->end[row] > first ? panel->end[row] - first : 0;
    if (stop > n) stop = n;
    if (start >= stop) {
        memset(weights, 0, n * sizeof(uint16_t));
        memset(residual, 0, n * sizeof(uint16_t));
        return;
    }
    __m256 maximum = _mm256_set1_ps(panel->peak[row]);
    // Store the rounded scaled scores so subtracting the peak uses the same rounding.
    for (size_t j = 0; j < n; j += 8) {
        __m256 score = _mm256_mul_ps(_mm256_loadu_ps(scores + j), _mm256_set1_ps(scale));
        _mm256_storeu_ps(scores + j, score);
    }
    for (size_t j = 0; j < start; ++j) scores[j] = -INFINITY;
    for (size_t j = stop; j < n; ++j) scores[j] = -INFINITY;
    for (size_t j = 0; j < n; j += 32) {
        __m256 a = _mm256_max_ps(_mm256_loadu_ps(scores + j), _mm256_loadu_ps(scores + j + 8));
        __m256 b = _mm256_max_ps(_mm256_loadu_ps(scores + j + 16), _mm256_loadu_ps(scores + j + 24));
        maximum = _mm256_max_ps(maximum, _mm256_max_ps(a, b));
    }
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(maximum), _mm256_extractf128_ps(maximum, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    float peak = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
    if (peak > panel->peak[row] && panel->sum[row] != 0) {
        float factor = expf(panel->peak[row] - peak);
        panel->sum[row] *= factor;
        float *result = panel->result + row * width;
        for (size_t d = 0; d < width; d += 8)
            _mm256_storeu_ps(result + d, _mm256_mul_ps(_mm256_loadu_ps(result + d), _mm256_set1_ps(factor)));
    }
    panel->peak[row] = peak;
    __m256 total = _mm256_setzero_ps();
    for (size_t j = 0; j < n; j += 8) {
        __m256 p = probability(_mm256_sub_ps(_mm256_loadu_ps(scores + j), _mm256_set1_ps(peak)));
        total = _mm256_add_ps(total, p);
        __m256i bits = _mm256_add_epi32(_mm256_castps_si256(p), _mm256_set1_epi32(0x8000));
        // Keep the rounding residual so cancellation between values retains FP32-like precision.
        __m256 high = _mm256_castsi256_ps(_mm256_and_si256(bits, _mm256_set1_epi32(-65536)));
        __m256i low = _mm256_castps_si256(_mm256_sub_ps(p, high));
        low = _mm256_srli_epi32(_mm256_add_epi32(low, _mm256_set1_epi32(0x8000)), 16);
        _mm_storeu_si128((__m128i *)(residual + j),
                         _mm_packus_epi32(_mm256_castsi256_si128(low), _mm256_extracti128_si256(low, 1)));
        bits = _mm256_srli_epi32(bits, 16);
        _mm_storeu_si128((__m128i *)(weights + j),
                         _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1)));
    }
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
    sum = _mm_hadd_ps(sum, sum);
    panel->sum[row] += _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

AMX static RedwoodStatus prefill(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    Prefill *job = opaque;
    const RedwoodAttentionTask *task = job->task;
    const RedwoodAttentionParameters *p = task->parameters;
    Panel *panel = (Panel *)task->scratch + lane;
    size_t width = p->key_dim, group = p->heads / p->kv_heads;
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    static const struct {
        uint8_t palette, reserved[15];
        uint16_t columns[16];
        uint8_t rows[16];
    } config = {1, {0}, {64, 64, 64, 64, 64, 64, 64, 64}, {16, 16, 16, 16, 16, 16, 16, 16}};
    for (size_t index = lane; index < job->tiles * p->kv_heads; index += job->lanes) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t kv = index / job->tiles, base = index % job->tiles * job->rows;
        size_t rows = group * p->queries - base;
        if (rows > job->rows) rows = job->rows;
        size_t low = p->length, high = 0;
        // Token-major grouping keeps a sliding window contiguous even across grouped heads.
        for (size_t row = 0; row < rows; ++row) {
            size_t qi = (base + row) / group, head = kv * group + (base + row) % group;
            size_t distance = p->queries - qi;
            size_t end = distance > p->length ? 0 : p->length - distance + 1;
            panel->begin[row] = p->windowed && end > p->window ? end - p->window : 0;
            panel->end[row] = p->causal ? end : p->length;
            if (panel->begin[row] < low) low = panel->begin[row];
            if (panel->end[row] > high) high = panel->end[row];
            panel->output[row] = (qi * p->heads + head) * width;
            panel->peak[row] = -INFINITY;
            panel->sum[row] = 0;
            const uint16_t *q = (const uint16_t *)task->query + head * p->q_strides[0] + qi * p->q_strides[1];
            memcpy(panel->query + row * width, q, width * sizeof(uint16_t));
        }
        if (!ordinary(panel->query, rows * width, 12)) {
            job->retry[lane] = true;
            return REDWOOD_OK;
        }
        size_t padded_rows = (rows + TILE - 1) / TILE * TILE;
        memset(panel->query + rows * width, 0, (padded_rows - rows) * width * sizeof(uint16_t));
        memset(panel->result, 0, padded_rows * width * sizeof(float));
        // Fold each KV block into the running maximum, denominator and unnormalized output.
        for (size_t first = low; first < high; first += BLOCK) {
            size_t count = high - first < BLOCK ? high - first : BLOCK;
            size_t n = (count + TILE - 1) / TILE * TILE;
            const uint16_t *k = (const uint16_t *)task->keys + kv * p->k_strides[0] + first * p->k_strides[1];
            const uint16_t *v = (const uint16_t *)task->values + kv * p->v_strides[0] + first * p->v_strides[1];
            pack(panel, k, v, p, count, n);
            if (!ordinary(panel->values, n * width, 39) || !ordinary(panel->keys, n * width, 12)) {
                job->retry[lane] = true;
                return REDWOOD_OK;
            }
            for (size_t i = 0; i < rows; i += TILE) {
                if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
                size_t active = rows - i < TILE ? rows - i : TILE;
                if (first >= panel->end[i + active - 1] || first + count <= panel->begin[i]) continue;
                _tile_loadconfig(&config);
                multiply(panel->query + i * width, panel->keys, panel->scores, n, width, false);
                for (size_t j = 0; j < active; ++j) softmax(panel, i + j, first, n, width, scale);
                memset(panel->weights + active * n, 0, (TILE - active) * n * sizeof(uint16_t));
                memset(panel->residual + active * n, 0, (TILE - active) * n * sizeof(uint16_t));
                multiply(panel->weights, panel->values, panel->result + i * width, width, n, true);
                multiply(panel->residual, panel->values, panel->result + i * width, width, n, true);
                _tile_release();
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            __m256 inv = _mm256_set1_ps(panel->sum[row] > 0 ? 1.0f / panel->sum[row] : 1.0f);
            for (size_t d = 0; d < width; d += 8)
                store8(task->output, panel->output[row] + d, p->output_dtype,
                       _mm256_mul_ps(_mm256_loadu_ps(panel->result + row * width + d), inv));
        }
    }
    return REDWOOD_OK;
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

static RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                    size_t *scratch) {
    const RedwoodAttentionParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->heads || !p->queries) return REDWOOD_OK;
    if (p->rank != 3 || !p->kv_heads || p->heads % p->kv_heads || (p->key_dim != 64 && p->key_dim != 128 && p->key_dim != 256) ||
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
    // Dynamic shapes may also take the decode path, so reserve the larger of both layouts.
    if (p->queries >= TILE / 2 && p->heads * p->queries >= TILE) {
        size_t lanes = p->heads * p->queries / TILE + p->kv_heads;
        if (lanes > MAX_TASKS) lanes = MAX_TASKS;
        if (*scratch < lanes * sizeof(Panel)) *scratch = lanes * sizeof(Panel);
    }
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
    float query[QUERY_TILE][WIDTH];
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
    if (tile->rows == 2 && p->queries == 1) {
        for (size_t key = tile->first_key; key < tile->last_key; ++key) {
            if (((key - tile->first_key) & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context))
                return REDWOOD_CANCELLED;
            if (tile->last_key - key > 16) {
                for (size_t c = 0; c < width; c += 32)
                    _mm_prefetch((const char *)(keys + (key + 16) * stride + c), _MM_HINT_T0);
            }
            __m256 x[4] = {0}, y[4] = {0};
            for (size_t c = 0; c < width; c += 32) {
                for (size_t i = 0; i < 4; ++i) {
                    __m256 k = load8(keys, key * stride + c + i * 8);
                    x[i] = _mm256_fmadd_ps(_mm256_loadu_ps(tile->query[0] + c + i * 8), k, x[i]);
                    y[i] = _mm256_fmadd_ps(_mm256_loadu_ps(tile->query[1] + c + i * 8), k, y[i]);
                }
            }
            __m128 a = fold(_mm256_add_ps(x[0], x[1]), _mm256_add_ps(x[2], x[3]));
            __m128 b = fold(_mm256_add_ps(y[0], y[1]), _mm256_add_ps(y[2], y[3]));
            __m128 sums = _mm_hadd_ps(a, b);
            sums = _mm_mul_ps(_mm_hadd_ps(sums, sums), _mm_set1_ps(scale));
            tile->scores[0][key] = _mm_cvtss_f32(sums);
            tile->scores[1][key] = _mm_cvtss_f32(_mm_shuffle_ps(sums, sums, 0x55));
        }
        return REDWOOD_OK;
    }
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
    if (task->parameters->key_dim == 128) return score_rows(task, tile, keys, scale, 128);
    return score_rows(task, tile, keys, scale, 256);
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
    __m256 result[QUERY_TILE][WIDTH / 8];
    for (size_t row = 0; row < tile->rows; ++row)
        memset(result[row] + first_channel / 8, 0, (last_channel - first_channel) * sizeof(float));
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
        } else if (tile->rows == 2 && p->queries == 1) {
            for (size_t channel = first_channel; channel < last_channel; channel += 32) {
                __m256 x[4], y[4];
                memcpy(x, result[0] + channel / 8, sizeof(x));
                memcpy(y, result[1] + channel / 8, sizeof(y));
                for (size_t key = first; key < end; ++key) {
                    if (tile->last_key - key > 16)
                        _mm_prefetch((const char *)(values + (key + 16) * stride + channel), _MM_HINT_T0);
                    __m256 a = _mm256_set1_ps(tile->scores[0][key]);
                    __m256 b = _mm256_set1_ps(tile->scores[1][key]);
                    for (size_t i = 0; i < 4; ++i) {
                        __m256 v = load8(values, key * stride + channel + i * 8);
                        x[i] = _mm256_fmadd_ps(a, v, x[i]);
                        y[i] = _mm256_fmadd_ps(b, v, y[i]);
                    }
                }
                memcpy(result[0] + channel / 8, x, sizeof(x));
                memcpy(result[1] + channel / 8, y, sizeof(y));
            }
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
    bool fast = tile.rows == 1 || (!p->causal && !p->windowed && p->queries >= 4) ||
                (p->queries == 1 && (tile.rows == 2 || tile.last_key - tile.first_key <= 128));
    if (fast && !task->ordered_scores) {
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
    return tile.rows <= 2 ? fast_scores(task, &tile, keys, scale) : compute_scores(task, &tile, keys, scale);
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

REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_bf16_amx(void *const *outputs, const void *const *inputs,
                                                            void *scratch, const void *parameters,
                                                            const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const RedwoodAttentionParameters *p = parameters;
    if (!p->heads || !p->queries) return REDWOOD_OK;
    size_t work = p->kv_heads * query_tiles(p);
    size_t tasks = task_count(work, context->thread_pool);
    RedwoodAttentionTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context, false};
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t per_head = (p->heads / p->kv_heads) * p->queries;
    if (p->queries >= TILE / 2 && per_head >= TILE && (p->default_scale || fabsf(p->scale) < 0x1p39f) &&
        (p->queries >= TILE || p->heads * p->queries / TILE >= pool->worker_count)) {
        size_t workers = pool->worker_count < MAX_TASKS ? pool->worker_count : MAX_TASKS;
        if (!workers) return REDWOOD_ERROR;
        size_t parts = (workers + p->kv_heads - 1) / p->kv_heads;
        size_t rows = ((per_head + parts - 1) / parts + TILE - 1) / TILE * TILE;
        if (rows > ROWS) rows = ROWS;
        size_t tiles = (per_head + rows - 1) / rows;
        size_t lanes = tiles * p->kv_heads;
        if (lanes > workers) lanes = workers;
        Prefill job = {&task, rows, tiles, lanes, {false}};
        RedwoodStatus status = pool->run(pool->context, lanes, prefill, &job);
        if (status != REDWOOD_OK) return status;
        for (size_t lane = 0; lane < lanes; ++lane) {
            if (job.retry[lane]) {
                task.ordered_scores = true;
                return pool->run(pool->context, tasks, attend, &task);
            }
        }
        return REDWOOD_OK;
    }
    size_t visible = p->windowed && p->window < p->length ? p->window : p->length;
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

REDWOOD_KERNEL const char *redwood_x86_attention_bf16_amx_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _contiguous_strides\n"
           "def bind(context):\n"
           "    width = context.inputs['q'].shape[-1].value\n"
           "    if width not in (64, 128, 256) or context.outputs[0].dtype != 'bf16':\n"
           "        raise ValueError('AMX attention requires BF16 output and width 64, 128 or 256')\n"
           "    for name in ('q', 'k', 'v'):\n"
           "        t = context.inputs[name]\n"
           "        if t.dtype != 'bf16' or t.shape[-1].value != width or (t.strides or _contiguous_strides(t.shape))[-1].value != 1:\n"
           "            raise ValueError('AMX attention requires contiguous BF16 channels of equal width')\n"
           "    return _attention(context)\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale = None, window = None, dtype: "
           "DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_bf16_amx_parameters(void) {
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
                                                  REDWOOD_ALIGNOF(Panel)};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_bf16_amx_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AMX_BF16 | REDWOOD_CAP_LIBM
    };
    return &capabilities;
}
