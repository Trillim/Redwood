#include "common.h"
#include <math.h>
#include <immintrin.h>
#include <stdatomic.h>

#define SIMD __attribute__((target("avx2,fma")))

enum { ROWS = 24, DIRECT_ROWS = 8, MAX_WIDTH = 128, MAX_TASKS = 32, PANEL = 16, BLOCK = 128 };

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
    float *keys;
    uint16_t *values;
    size_t head, tasks, stride;
    atomic_bool finite;
    float scale;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static inline bool cancelled(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}

static inline bool input_span(const size_t *shape, const size_t *strides,
                              size_t rows, size_t columns, size_t *bytes) {
    size_t span;
    if ((columns && rows > SIZE_MAX / sizeof(uint16_t) / columns) ||
        !redwood_span(3, shape, strides, &span) || span > rows * columns) {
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
        p->default_scale > 1 || !p->key_dim || !p->value_dim ||
        !p->kv_heads || p->heads % p->kv_heads) {
        return REDWOOD_ERROR;
    }
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    if (p->heads > SIZE_MAX / sizeof(uint16_t) / p->value_dim / p->queries) {
        return REDWOOD_ERROR;
    }
    size_t rows = p->heads * p->queries;
    outputs[0] = rows * p->value_dim * sizeof(uint16_t);
    if (!p->length) {
        return REDWOOD_OK;
    }
    if (p->key_dim > MAX_WIDTH || p->value_dim > MAX_WIDTH || p->value_dim % PANEL ||
        p->q_strides[2] != 1 || p->k_strides[2] != 1 || p->v_strides[2] != 1 ||
        p->length > SIZE_MAX - BLOCK || (p->length + BLOCK - 1) / BLOCK > SIZE_MAX / p->kv_heads) {
        return REDWOOD_ERROR;
    }
    size_t stride = (p->length + PANEL - 1) / PANEL * PANEL;
    size_t per_key = MAX_TASKS * ROWS + p->key_dim + p->value_dim / 2;
    size_t q_shape[] = {p->heads, p->queries, p->key_dim};
    size_t k_shape[] = {p->kv_heads, p->length, p->key_dim};
    size_t v_shape[] = {p->kv_heads, p->length, p->value_dim};
    if (stride > SIZE_MAX / sizeof(float) / per_key - MAX_WIDTH * 2 ||
        p->heads > SIZE_MAX / redwood_itemsize(p->sink_dtype) ||
        !input_span(q_shape, p->q_strides, p->q_rows, p->q_columns, &inputs[0]) ||
        !input_span(k_shape, p->k_strides, p->k_rows, p->k_columns, &inputs[1]) ||
        !input_span(v_shape, p->v_strides, p->v_rows, p->v_columns, &inputs[2])) {
        return REDWOOD_ERROR;
    }
    inputs[3] = p->heads * redwood_itemsize(p->sink_dtype);
    *scratch = (stride * per_key + MAX_TASKS * ROWS * MAX_WIDTH * 2) * sizeof(float);
    return REDWOOD_OK;
}

SIMD static inline __m256 widen8(const uint16_t *source) {
    __m128i bits = _mm_loadu_si128((const __m128i *)source);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

SIMD static __m256 exp_negative(__m256 x) {
    // exp(-104) rounds to zero. Keep smaller inputs, including masked -inf, out of range reduction.
    __m256 underflow = _mm256_cmp_ps(x, _mm256_set1_ps(-104.0f), _CMP_LE_OQ);
    x = _mm256_andnot_ps(underflow, x);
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
    return _mm256_andnot_ps(underflow, value);
}

// Transpose one panel so a broadcast query channel updates sixteen keys.
SIMD static void transpose_keys(float *packed, const uint16_t *keys, size_t stride,
                                size_t count, size_t width) {
    for (size_t row = 0; row < PANEL; row += 4) {
        size_t col = 0;
        if (row + 4 <= count) {
            const uint16_t *src = keys + row * stride;
            for (; col + 4 <= width; col += 4) {
                __m128 data[4];
                for (size_t i = 0; i < 4; ++i) {
                    __m128i bits = _mm_loadl_epi64((const __m128i *)(src + i * stride + col));
                    data[i] = _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), bits));
                }
                _MM_TRANSPOSE4_PS(data[0], data[1], data[2], data[3]);
                for (size_t i = 0; i < 4; ++i)
                    _mm_storeu_ps(packed + (col + i) * PANEL + row, data[i]);
            }
        }
        for (; col < width; ++col)
            for (size_t i = row; i < row + 4; ++i)
                packed[col * PANEL + i] = i < count ? redwood_bf16(keys[i * stride + col]) : 0.0f;
    }
}

SIMD static RedwoodStatus prepare(void *opaque, size_t index, size_t worker) {
    (void)worker;
    Task *task = opaque;
    const Parameters *p = task->p;
    size_t blocks = (p->length + BLOCK - 1) / BLOCK;
    size_t head = task->keys ? task->head : index / blocks;
    size_t first = index % blocks * BLOCK;
    size_t last = p->length - first < BLOCK ? p->length : first + BLOCK;
    __m256i maximum = _mm256_setzero_si256();
    for (size_t i = first; i < last; ++i) {
        if (i % PANEL == 0) {
            if (cancelled(task)) return REDWOOD_CANCELLED;
            if (task->keys)
                transpose_keys(task->keys + i * p->key_dim, task->k + head * p->k_strides[0] + i * p->k_strides[1],
                               p->k_strides[1], last - i < PANEL ? last - i : PANEL, p->key_dim);
        }
        const uint16_t *v = task->v + head * p->v_strides[0] + i * p->v_strides[1];
        for (size_t c = 0; c < p->value_dim; c += PANEL) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(v + c));
            maximum = _mm256_max_epu16(maximum, _mm256_and_si256(x, _mm256_set1_epi16(0x7fff)));
            if (task->values)
                _mm256_storeu_si256((__m256i *)(task->values + i * p->value_dim + c), x);
        }
    }
    // A masked zero still propagates non-finite values through the value product.
    if (_mm256_movemask_epi8(_mm256_cmpgt_epi16(maximum, _mm256_set1_epi16(0x7f7f))))
        atomic_store_explicit(&task->finite, false, memory_order_relaxed);
    return REDWOOD_OK;
}

SIMD static __m256 round_score(__m256 value, float scale) {
    __m256i bits = _mm256_castps_si256(value);
    __m256i low = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    __m256i rounded = _mm256_add_epi32(bits, _mm256_add_epi32(low, _mm256_set1_epi32(0x7fff)));
    __m256 result = _mm256_castsi256_ps(_mm256_and_si256(rounded, _mm256_set1_epi32(-65536)));
    result = _mm256_blendv_ps(result, value, _mm256_cmp_ps(value, value, _CMP_UNORD_Q));
    return _mm256_mul_ps(result, _mm256_set1_ps(scale));
}

SIMD static RedwoodStatus normalize(const Task *task, float *scores, size_t begin, size_t end,
                                     size_t first, size_t last, float sink) {
    __m256 maximum = _mm256_set1_ps(-INFINITY);
    for (size_t key = first; key < last; key += 8) {
        if ((key & 1023) == 0 && cancelled(task)) return REDWOOD_CANCELLED;
        __m256 value = _mm256_set1_ps(-INFINITY);
        if (key < end && key + 8 > begin) {
            value = round_score(_mm256_loadu_ps(scores + key), task->scale);
            if (key < begin || key + 8 > end) {
                float lanes[8];
                _mm256_storeu_ps(lanes, value);
                for (size_t i = 0; i < 8; ++i)
                    if (key + i < begin || key + i >= end) lanes[i] = -INFINITY;
                value = _mm256_loadu_ps(lanes);
            }
        }
        _mm256_storeu_ps(scores + key, value);
        maximum = _mm256_max_ps(maximum, value);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, maximum);
    float peak = -INFINITY;
    for (size_t i = 0; i < 8; ++i) peak = fmaxf(peak, lanes[i]);
    peak = peak >= sink ? peak : sink;
    if (peak == -INFINITY) peak = 0.0f;
    __m256 total = _mm256_setzero_ps();
    for (size_t key = first; key < last; key += 8) {
        if ((key & 1023) == 0 && cancelled(task)) return REDWOOD_CANCELLED;
        __m256 value = exp_negative(_mm256_sub_ps(_mm256_loadu_ps(scores + key), _mm256_set1_ps(peak)));
        _mm256_storeu_ps(scores + key, value);
        total = _mm256_add_ps(total, value);
    }
    _mm256_storeu_ps(lanes, total);
    float denominator = expf(sink - peak);
    for (size_t i = 0; i < 8; ++i) denominator += lanes[i];
    __m256 inv = _mm256_set1_ps(denominator > 0.0f ? 1.0f / denominator : 1.0f);
    for (size_t key = first; key < last; key += 8) {
        if ((key & 1023) == 0 && cancelled(task)) return REDWOOD_CANCELLED;
        _mm256_storeu_ps(scores + key, _mm256_mul_ps(_mm256_loadu_ps(scores + key), inv));
    }
    return REDWOOD_OK;
}

// Keep each 6x16 prefill or 4x16 decode product in registers across the reduction.
SIMD static inline __attribute__((always_inline)) void product(
    size_t rows, const float *left, size_t ld, const float *keys, const uint16_t *values,
    size_t vd, size_t depth, float *output, size_t od
) {
    __m256 lo[6], hi[6];
    for (size_t i = 0; i < rows; ++i) {
        lo[i] = keys ? _mm256_setzero_ps() : _mm256_loadu_ps(output + i * od);
        hi[i] = keys ? _mm256_setzero_ps() : _mm256_loadu_ps(output + i * od + 8);
    }
    for (size_t k = 0; k < depth; ++k) {
        __m256 a = keys ? _mm256_loadu_ps(keys + k * PANEL) : widen8(values + k * vd);
        __m256 b = keys ? _mm256_loadu_ps(keys + k * PANEL + 8) : widen8(values + k * vd + 8);
        for (size_t i = 0; i < rows; ++i) {
            __m256 x = _mm256_set1_ps(left[i * ld + k]);
            lo[i] = _mm256_fmadd_ps(a, x, lo[i]);
            hi[i] = _mm256_fmadd_ps(b, x, hi[i]);
        }
    }
    for (size_t i = 0; i < rows; ++i) {
        _mm256_storeu_ps(output + i * od, lo[i]);
        _mm256_storeu_ps(output + i * od + 8, hi[i]);
    }
}

SIMD static RedwoodStatus attend(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t group = p->heads / p->kv_heads;
    size_t micro = task->keys ? 6 : 4;
    size_t tile = task->keys ? ROWS : DIRECT_ROWS;
    size_t rows = p->queries * group;
    size_t tiles = (rows + tile - 1) / tile;
    size_t work = task->keys ? tiles : tiles * p->kv_heads;
    size_t stride = task->stride;
    float *scores = task->scratch + index * ROWS * (stride + MAX_WIDTH * 2);
    float *queries = scores + ROWS * stride;
    float *sums = queries + ROWS * MAX_WIDTH;
    for (size_t job = index; job < work; job += task->tasks) {
        if (cancelled(task)) return REDWOOD_CANCELLED;
        size_t kv = task->keys ? task->head : job / tiles;
        size_t start = job % tiles * tile;
        size_t count = rows - start < tile ? rows - start : tile;
        size_t begin[ROWS], end[ROWS], offsets[ROWS];
        float sinks[ROWS];
        size_t first = p->length, last = 0;
        for (size_t row = 0; row < count; ++row) {
            size_t head = kv * group + (start + row) % group;
            size_t qi = (start + row) / group;
            offsets[row] = (qi * p->heads + head) * p->value_dim;
            const uint16_t *q = task->q + head * p->q_strides[0] + qi * p->q_strides[1];
            for (size_t c = 0; c < p->key_dim; ++c)
                queries[row * p->key_dim + c] = redwood_bf16(q[c]);
            sinks[row] = redwood_load(task->sinks, head, p->sink_dtype).f;
            size_t distance = p->queries - qi;
            size_t stop = distance > p->length ? 0 : p->length - distance + 1;
            begin[row] = p->windowed && stop > p->window ? stop - p->window : 0;
            end[row] = p->causal ? stop : p->length;
            if (begin[row] < first) first = begin[row];
            if (end[row] > last) last = end[row];
        }
        size_t padded = (count + micro - 1) / micro * micro;
        memset(queries + count * p->key_dim, 0, (padded - count) * p->key_dim * sizeof(float));
        first = first / PANEL * PANEL;
        last = (last + PANEL - 1) / PANEL * PANEL;
        for (size_t key = first; key < last; key += PANEL) {
            if (cancelled(task)) return REDWOOD_CANCELLED;
            if (task->keys) {
                const float *keys = task->keys + key * p->key_dim;
                for (size_t row = 0; row < count; row += 6)
                    product(6, queries + row * p->key_dim, p->key_dim, keys, NULL, 0, p->key_dim,
                            scores + row * stride + key, stride);
            } else {
                float panel[PANEL * MAX_WIDTH];
                transpose_keys(panel, task->k + kv * p->k_strides[0] + key * p->k_strides[1],
                               p->k_strides[1], p->length - key < PANEL ? p->length - key : PANEL, p->key_dim);
                for (size_t row = 0; row < count; row += 4)
                    product(4, queries + row * p->key_dim, p->key_dim, panel, NULL, 0, p->key_dim,
                            scores + row * stride + key, stride);
            }
        }
        // With no visible keys, a NaN sink still gives masked positions NaN probability.
        if (first == last) {
            first = 0;
            last = PANEL;
        }
        if (!atomic_load_explicit(&task->finite, memory_order_relaxed)) {
            first = 0;
            last = stride;
        }
        for (size_t row = 0; row < count; ++row) {
            RedwoodStatus status = normalize(task, scores + row * stride, begin[row], end[row], first, last, sinks[row]);
            if (status != REDWOOD_OK) return status;
        }
        for (size_t row = count; row < padded; ++row) {
            for (size_t key = first; key < last; key += PANEL) {
                if ((key & 1023) == 0 && cancelled(task)) return REDWOOD_CANCELLED;
                memset(scores + row * stride + key, 0, PANEL * sizeof(float));
            }
        }
        memset(sums, 0, padded * p->value_dim * sizeof(float));
        const uint16_t *v = task->values ? task->values : task->v + kv * p->v_strides[0];
        size_t vd = task->values ? p->value_dim : p->v_strides[1];
        if (last > p->length) last = p->length;
        for (size_t key = first; key < last; key += BLOCK) {
            size_t depth = last - key < BLOCK ? last - key : BLOCK;
            for (size_t col = 0; col < p->value_dim; col += PANEL) {
                if (cancelled(task)) return REDWOOD_CANCELLED;
                if (task->keys) {
                    for (size_t row = 0; row < count; row += 6)
                        product(6, scores + row * stride + key, stride, NULL, v + key * vd + col, vd, depth,
                                sums + row * p->value_dim + col, p->value_dim);
                } else {
                    for (size_t row = 0; row < count; row += 4)
                        product(4, scores + row * stride + key, stride, NULL, v + key * vd + col, vd, depth,
                                sums + row * p->value_dim + col, p->value_dim);
                }
            }
        }
        for (size_t row = 0; row < count; ++row)
            for (size_t c = 0; c < p->value_dim; ++c)
                task->output[offsets[row] + c] = redwood_to_bf16(sums[row * p->value_dim + c]);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_sinks_bf16_fma(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->heads || !p->queries) return REDWOOD_OK;
    if (!p->length) {
        size_t bytes = p->heads * p->queries * p->value_dim * sizeof(uint16_t);
        for (size_t offset = 0; offset < bytes;) {
            if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t count = bytes - offset < 65536 ? bytes - offset : 65536;
            memset((uint8_t *)outputs[0] + offset, 0, count);
            offset += count;
        }
        return REDWOOD_OK;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t stride = (p->length + PANEL - 1) / PANEL * PANEL;
    size_t blocks = (p->length + BLOCK - 1) / BLOCK;
    Task task = {
        .output = outputs[0], .q = inputs[0], .k = inputs[1], .v = inputs[2], .sinks = inputs[3],
        .scratch = scratch, .stride = stride, .finite = true, .p = p, .context = context,
        .scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale,
    };
    size_t rows = p->heads / p->kv_heads * p->queries;
    size_t tiles = (rows + ROWS - 1) / ROWS;
    if (tiles < pool->worker_count || rows < ROWS * 2) {
        if (p->windowed || (p->causal && p->queries > 1)) {
            RedwoodStatus status = pool->run(pool->context, p->kv_heads * blocks, prepare, &task);
            if (status != REDWOOD_OK) return status;
        }
        size_t work = (rows + DIRECT_ROWS - 1) / DIRECT_ROWS * p->kv_heads;
        task.tasks = work < MAX_TASKS ? work : MAX_TASKS;
        return pool->run(pool->context, task.tasks, attend, &task);
    }
    task.keys = task.scratch + MAX_TASKS * ROWS * (stride + MAX_WIDTH * 2);
    task.values = (uint16_t *)(task.keys + stride * p->key_dim);
    task.tasks = tiles < MAX_TASKS ? tiles : MAX_TASKS;
    for (task.head = 0; task.head < p->kv_heads; ++task.head) {
        RedwoodStatus status = pool->run(pool->context, blocks, prepare, &task);
        if (status != REDWOOD_OK) return status;
        status = pool->run(pool->context, task.tasks, attend, &task);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_attention_sinks_bf16_fma_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _contiguous_strides, _product, _DTYPE_IDS\n"
           "physical_inputs = ('q', 'k', 'v', 'sinks')\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, sinks: Tensor, *, causal: bool = True, scale = None, window = None, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype, sinks=sinks),)\n"
           "def bind(context):\n"
           "    if context.outputs[0].dtype != 'bf16' or context.attrs.get('softcap') is not None:\n"
           "        raise ValueError('this attention kernel requires BF16 output and uncapped scores')\n"
           "    if context.inputs['v'].shape[1] != context.inputs['k'].shape[1]:\n"
           "        raise ValueError('fused attention requires matching key and value geometry')\n"
           "    if any(context.inputs[name].dtype != 'bf16' for name in ('q', 'k', 'v')):\n"
           "        raise ValueError('this attention kernel requires BF16 query, key, and value storage')\n"
           "    result = _attention(context)\n"
           "    if context.inputs['q'].shape[-1].value not in range(1, 129) or context.inputs['v'].shape[-1].value not in range(16, 129, 16):\n"
           "        raise ValueError('requires channels up to 128 and complete 16-channel value panels')\n"
           "    if any(result[name + '_strides'][2].value != 1 for name in ('q', 'k', 'v')):\n"
           "        raise ValueError('requires contiguous channels')\n"
           "    sinks = context.inputs['sinks']\n"
           "    if sinks.dtype not in {'fp16', 'bf16', 'fp32'} or _product(sinks.shape) != context.inputs['q'].shape[1]:\n"
           "        raise ValueError('attention sinks require one floating scalar per query head')\n"
           "    if sinks.strides is not None and sinks.strides != _contiguous_strides(sinks.shape):\n"
           "        raise ValueError('attention sinks require contiguous storage')\n"
           "    result['sink_dtype'] = _DTYPE_IDS[sinks.dtype]\n"
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_sinks_bf16_fma_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_sinks_bf16_fma_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM | REDWOOD_CAP_X86_FMA};
    return &capabilities;
}
