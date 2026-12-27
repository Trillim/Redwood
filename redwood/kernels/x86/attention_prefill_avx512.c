#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma,avx512f")))

enum { MAX_TASKS = 32, PREFILL_ROWS = 96, PREFILL_KEYS = 128, MAX_WIDTH = 256 };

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

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows,
                                          size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) && redwood_span(3, shape, strides, &span) &&
           span <= rows * columns;
}

static size_t prefill_floats(const RedwoodAttentionParameters *p) {
    size_t panel = p->key_dim > PREFILL_KEYS ? p->key_dim : PREFILL_KEYS;
    return PREFILL_ROWS * (2 * p->key_dim + PREFILL_KEYS) + 32 * panel;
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
        (!p->key_dim || p->key_dim % 32 || p->key_dim > MAX_WIDTH) || p->value_dim != p->key_dim ||
        !redwood_float(p->q_dtype) || p->k_dtype != p->q_dtype || p->v_dtype != p->q_dtype ||
        (p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP32) || p->q_strides[2] != 1 ||
        p->k_strides[2] != 1 || p->v_strides[2] != 1 || p->causal > 1 || p->windowed ||
        p->k_strides[1] > INT32_MAX / 16 || p->default_scale > 1 || p->queries > INT64_MAX ||
        p->length > INT64_MAX || p->heads > SIZE_MAX / p->queries ||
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

SIMD static __m512 exp_negative(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-104.0f), _mm512_min_ps(_mm512_setzero_ps(), x));
    __m512 n = _mm512_floor_ps(_mm512_fmadd_ps(x, _mm512_set1_ps(1.4426950408889634f), _mm512_set1_ps(0.5f)));
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fmadd_ps(n, _mm512_set1_ps(0.00021219444005469058f), r);
    // Range reduction bounds |r| by ln(2)/2 for this Taylor polynomial.
    __m512 value = _mm512_set1_ps(1.0f / 5040.0f);
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 720.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 120.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 24.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 6.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(0.5f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(value, n);
}

SIMD static inline __m512 load16(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm512_loadu_ps((const float *)data + index);
    }
    __m256i v = _mm256_loadu_si256((const __m256i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm512_cvtph_ps(v);
    }
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

SIMD static void store16(void *data, size_t index, uint32_t dtype, __m512 v) {
    if (dtype == REDWOOD_FP32) {
        _mm512_storeu_ps((float *)data + index, v);
        return;
    }
    __m512i bits = _mm512_castps_si512(v);
    __m512i high = _mm512_srli_epi32(bits, 16);
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_si512(high, _mm512_set1_epi32(1)));
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
    rounded = _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q),
                                    _mm512_or_si512(high, _mm512_set1_epi32(64)));
    _mm256_storeu_si256((__m256i *)((uint16_t *)data + index), _mm512_cvtepi32_epi16(rounded));
}

// The same 12 x 32 product computes query/key scores and accumulates weighted values.
SIMD static inline __attribute__((always_inline)) void product(const float *a, const float *b, float *out,
                                                               size_t depth, size_t stride, bool add) {
    __m512 lo[12] = {0}, hi[12] = {0};
    if (add) {
#pragma GCC unroll 12
        for (int i = 0; i < 12; ++i) {
            lo[i] = _mm512_loadu_ps(out + i * stride);
            hi[i] = _mm512_loadu_ps(out + i * stride + 16);
        }
    }
    for (size_t c = 0; c < depth; ++c) {
        __m512 left = _mm512_loadu_ps(b + c * 32), right = _mm512_loadu_ps(b + c * 32 + 16);
#pragma GCC unroll 12
        for (int i = 0; i < 12; ++i) {
            __m512 x = _mm512_set1_ps(a[i * depth + c]);
            lo[i] = _mm512_fmadd_ps(x, left, lo[i]);
            hi[i] = _mm512_fmadd_ps(x, right, hi[i]);
        }
    }
#pragma GCC unroll 12
    for (int i = 0; i < 12; ++i) {
        _mm512_storeu_ps(out + i * stride, lo[i]);
        _mm512_storeu_ps(out + i * stride + 16, hi[i]);
    }
}

SIMD static void pack_keys(float *panel, const void *keys, size_t offset, size_t stride, size_t count,
                           size_t width, uint32_t dtype) {
    __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i indices = _mm512_mullo_epi32(lanes, _mm512_set1_epi32((int)stride));
    for (size_t j = 0; j < 32; j += 16) {
        size_t n = count < j ? 0 : count - j;
        if (n > 16) {
            n = 16;
        }
        __mmask16 mask = (1u << n) - 1;
        size_t start = offset + (n ? j * stride : 0);
        if (dtype == REDWOOD_FP32) {
            for (size_t c = 0; c < width; ++c) {
                __m512 v = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), mask, indices,
                                                    (const float *)keys + start + c, 4);
                _mm512_storeu_ps(panel + 32 * c + j, v);
            }
        } else {
            // A gather fetches two consecutive channels from each of 16 keys.
            for (size_t c = 0; c < width; c += 2) {
                __m512i pair = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), mask, indices,
                                                           (const uint16_t *)keys + start + c, 2);
                __m512 a, b;
                if (dtype == REDWOOD_FP16) {
                    a = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(pair));
                    b = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(pair, 16)));
                } else {
                    a = _mm512_castsi512_ps(_mm512_slli_epi32(pair, 16));
                    b = _mm512_castsi512_ps(_mm512_and_si512(pair, _mm512_set1_epi32(-65536)));
                }
                _mm512_storeu_ps(panel + c * 32 + j, a);
                _mm512_storeu_ps(panel + (c + 1) * 32 + j, b);
            }
        }
    }
}

// Rebase the running softmax whenever the next block raises the maximum.
SIMD static void update_weights(float *scores, size_t count, float scale, float *peak, float *sum, float *result,
                                size_t width) {
    __m512 maximum = _mm512_set1_ps(*peak);
    for (size_t j = 0; j < count; j += 16) {
        __mmask16 valid = count - j >= 16 ? 0xffff : (1u << (count - j)) - 1;
        __m512 x = _mm512_mul_ps(_mm512_loadu_ps(scores + j), _mm512_set1_ps(scale));
        _mm512_storeu_ps(scores + j, x);
        maximum = _mm512_mask_max_ps(maximum, valid, maximum, x);
    }
    float next = _mm512_reduce_max_ps(maximum);
    if (next == -INFINITY) {
        memset(scores, 0, PREFILL_KEYS * sizeof(float));
        return;
    }
    if (next > *peak) {
        if (*peak != -INFINITY) {
            float factor = expf(*peak - next);
            *sum *= factor;
            for (size_t c = 0; c < width; c += 16) {
                _mm512_storeu_ps(result + c, _mm512_mul_ps(_mm512_loadu_ps(result + c), _mm512_set1_ps(factor)));
            }
        }
        *peak = next;
    }
    __m512 total = _mm512_setzero_ps();
    size_t j = 0;
    for (; j < count; j += 16) {
        __mmask16 valid = count - j >= 16 ? 0xffff : (1u << (count - j)) - 1;
        __m512 weight = exp_negative(_mm512_sub_ps(_mm512_loadu_ps(scores + j), _mm512_set1_ps(next)));
        weight = _mm512_maskz_mov_ps(valid, weight);
        _mm512_storeu_ps(scores + j, weight);
        total = _mm512_add_ps(total, weight);
    }
    memset(scores + j, 0, (PREFILL_KEYS - j) * sizeof(float));
    *sum += _mm512_reduce_add_ps(total);
}

SIMD static inline void prefetch_row(const void *base, size_t position, size_t stride, uint32_t dtype) {
    size_t offset = (position + 16 * stride) * redwood_itemsize(dtype);
    _mm_prefetch((const char *)base + offset, _MM_HINT_T0);
    _mm_prefetch((const char *)base + offset + 64, _MM_HINT_T0);
}

// During decode, adjacent query heads can share each key and value load.
SIMD static RedwoodStatus decode_pair(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t width = p->key_dim, head = tile * 2;
    size_t kv = head / (p->heads / p->kv_heads);
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    float q[2][MAX_WIDTH], out[2][MAX_WIDTH] = {0}, scores[2][PREFILL_KEYS] = {0};
    float peak[2] = {-INFINITY, -INFINITY}, sum[2] = {0};
    for (size_t h = 0; h < 2; ++h) {
        size_t offset = (head + h) * p->q_strides[0];
        for (size_t c = 0; c < width; c += 16) {
            _mm512_storeu_ps(q[h] + c, load16(task->query, offset + c, p->q_dtype));
        }
    }
    for (size_t block = 0; block < p->length; block += PREFILL_KEYS) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = p->length - block < PREFILL_KEYS ? p->length - block : PREFILL_KEYS;
        for (size_t j = 0; j < count; ++j) {
            size_t pos = kv * p->k_strides[0] + (block + j) * p->k_strides[1];
            if (width >= 64 && p->length - block - j > 16) {
                prefetch_row(task->keys, pos, p->k_strides[1], p->k_dtype);
            }
            __m512 a = _mm512_setzero_ps(), b = _mm512_setzero_ps();
            for (size_t c = 0; c < width; c += 16) {
                __m512 key = load16(task->keys, pos + c, p->k_dtype);
                a = _mm512_fmadd_ps(_mm512_loadu_ps(q[0] + c), key, a);
                b = _mm512_fmadd_ps(_mm512_loadu_ps(q[1] + c), key, b);
            }
            scores[0][j] = _mm512_reduce_add_ps(a);
            scores[1][j] = _mm512_reduce_add_ps(b);
        }
        for (size_t h = 0; h < 2; ++h) {
            update_weights(scores[h], count, scale, peak + h, sum + h, out[h], width);
        }
        for (size_t j = 0; j < count; ++j) {
            size_t pos = kv * p->v_strides[0] + (block + j) * p->v_strides[1];
            if (width >= 64 && p->length - block - j > 16) {
                prefetch_row(task->values, pos, p->v_strides[1], p->v_dtype);
            }
            __m512 a = _mm512_set1_ps(scores[0][j]), b = _mm512_set1_ps(scores[1][j]);
            for (size_t c = 0; c < width; c += 16) {
                __m512 v = load16(task->values, pos + c, p->v_dtype);
                _mm512_storeu_ps(out[0] + c, _mm512_fmadd_ps(a, v, _mm512_loadu_ps(out[0] + c)));
                _mm512_storeu_ps(out[1] + c, _mm512_fmadd_ps(b, v, _mm512_loadu_ps(out[1] + c)));
            }
        }
    }
    for (size_t h = 0; h < 2; ++h) {
        __m512 inv = _mm512_set1_ps(sum[h] > 0 ? 1.0f / sum[h] : 1.0f);
        for (size_t c = 0; c < width; c += 16) {
            store16(task->output, (head + h) * width + c, p->output_dtype,
                    _mm512_mul_ps(_mm512_loadu_ps(out[h] + c), inv));
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus prefill_tile(const RedwoodAttentionTask *task, size_t head, size_t first, float *query) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t width = p->key_dim, rows = p->queries - first;
    if (rows > PREFILL_ROWS) {
        rows = PREFILL_ROWS;
    }
    size_t kv = head / (p->heads / p->kv_heads);
    size_t keys = kv * p->k_strides[0];
    size_t values = kv * p->v_strides[0];
    float *result = query + PREFILL_ROWS * width;
    float *scores = result + PREFILL_ROWS * width;
    float *panel = scores + PREFILL_ROWS * PREFILL_KEYS;
    float peak[PREFILL_ROWS], sum[PREFILL_ROWS] = {0};
    size_t end[PREFILL_ROWS] = {0};
    float scale = p->default_scale ? 1.0f / sqrtf((float)width) : p->scale;
    size_t padded = (rows + 11) / 12 * 12;
    memset(result, 0, padded * width * sizeof(float));
    memset(query + rows * width, 0, (padded - rows) * width * sizeof(float));
    for (size_t r = 0; r < rows; ++r) {
        size_t offset = head * p->q_strides[0] + (first + r) * p->q_strides[1];
        for (size_t c = 0; c < width; c += 16) {
            _mm512_storeu_ps(query + r * width + c, load16(task->query, offset + c, p->q_dtype));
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
        for (size_t j = 0; j < count; j += 32) {
            size_t n = count - j < 32 ? count - j : 32;
            pack_keys(panel, task->keys, keys + (block + j) * p->k_strides[1], p->k_strides[1], n, width,
                      p->k_dtype);
            for (size_t r = 0; r < rows; r += 12) {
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
        for (size_t c = 0; c < width; c += 32) {
            for (size_t j = 0; j < count; ++j) {
                size_t pos = values + (block + j) * p->v_strides[1] + c;
                _mm512_storeu_ps(panel + 32 * j, load16(task->values, pos, p->v_dtype));
                _mm512_storeu_ps(panel + 32 * j + 16, load16(task->values, pos + 16, p->v_dtype));
            }
            memset(panel + count * 32, 0, (PREFILL_KEYS - count) * 32 * sizeof(float));
            for (size_t r = 0; r < rows; r += 12) {
                product(scores + r * PREFILL_KEYS, panel, result + r * width + c, PREFILL_KEYS, width, true);
            }
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        size_t offset = ((first + r) * p->heads + head) * width;
        __m512 inv = _mm512_set1_ps(sum[r] > 0 ? 1.0f / sum[r] : 1.0f);
        for (size_t c = 0; c < width; c += 16) {
            store16(task->output, offset + c, p->output_dtype,
                    _mm512_mul_ps(_mm512_loadu_ps(result + r * width + c), inv));
        }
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
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t first = (tiles - 1 - tile / p->heads) * PREFILL_ROWS;
        RedwoodStatus status = prefill_tile(task, tile % p->heads, first, query);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_prefill_avx512(void *const *outputs, const void *const *inputs,
                                                                  void *scratch, const void *parameters,
                                                                  const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodAttentionParameters *p = parameters;
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    RedwoodAttentionTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    if (p->queries == 1 && (p->heads / p->kv_heads) % 2 == 0) {
        return pool->run(pool->context, p->heads / 2, decode_pair, &task);
    }
    size_t tiles = (p->queries + PREFILL_ROWS - 1) / PREFILL_ROWS;
    size_t lanes = pool->worker_count > MAX_TASKS ? MAX_TASKS : p->heads * tiles;
    return pool->run(pool->context, lanes, prefill, &task);
}

REDWOOD_KERNEL const char *redwood_x86_attention_prefill_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _contiguous_strides\n"
           "def bind(c):\n"
           "    params = _attention(c)\n"
           "    q = c.inputs['q']\n"
           "    width = q.shape[-1].value\n"
           "    if not width or width % 32 or width > 256 or c.outputs[0].dtype not in ('bf16','fp32'):\n"
           "        raise ValueError('requires aligned heads and BF16 or FP32 output')\n"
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

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_prefill_avx512_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_prefill_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA |
                                                         REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_LIBM};
    return &capabilities;
}
