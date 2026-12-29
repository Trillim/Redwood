#include "common.h"
#include <immintrin.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

typedef struct {
    size_t tokens;
    size_t routes;
    size_t experts;
    size_t n;
    size_t k;
    size_t a_token_stride;
    size_t a_route_stride;
    size_t index_token_stride;
    size_t index_route_stride;
    uint32_t a_dtype;
} RoutedParameters;

enum { Q8_GROUP = 32, Q8_LOCAL_PAIRS = 256, Q8_MAX_WIDTH = 8192, Q8_MAX_BYTES = 8 * 1024 * 1024 };

typedef struct {
    uint8_t even[Q8_GROUP], odd[Q8_GROUP];
    float scale[2];
} RoutedQ8Pair;

typedef struct {
    void *output;
    const void *activation;
    const uint8_t *weight;
    const uint8_t *scales;
    const void *indices;
    const RoutedParameters *parameters;
    const RedwoodKernelContext *context;
    size_t columns;
    size_t tiles;
    const RoutedQ8Pair *quantized;
} RoutedTask;

static inline size_t pairs_per_row(size_t k) {
    return (k / Q8_GROUP + 1) / 2;
}

static size_t quantized_pairs(const RoutedParameters *p) {
    if (p->n < 16 || p->k < Q8_GROUP || p->k > Q8_MAX_WIDTH || p->k % Q8_GROUP) {
        return 0;
    }
    size_t pairs = pairs_per_row(p->k);
    size_t token_rows = p->a_token_stride == 0 ? 1 : p->tokens;
    size_t route_rows = p->a_route_stride == 0 ? 1 : p->routes;
    size_t max_pairs = Q8_MAX_BYTES / sizeof(RoutedQ8Pair);
    if (route_rows == 0 || token_rows > max_pairs / route_rows / pairs) {
        return 0;
    }
    return token_rows * route_rows * pairs;
}

static inline float multiply_add(float a, float b, float sum) {
#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA) || defined(FP_FAST_FMAF) || defined(__FP_FAST_FMAF)
    return fmaf(a, b, sum);
#else
    return a * b + sum;
#endif
}

static inline bool mxfp4_palette(const uint8_t *codes, uint8_t exponent, float palette[16]) {
    static const float magnitudes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    /* The packed gather rejects NaN scales and codes that decode to infinity. */
    if (exponent >= 253) {
        if (exponent == 255) {
            return false;
        }
        uint8_t limit = exponent == 253 ? 6 : 4;
        for (size_t i = 0; i < 16; ++i) {
            if ((codes[i] & 7) >= limit || ((codes[i] >> 4) & 7) >= limit) {
                return false;
            }
        }
    }
    float scale = redwood_mxfp4_scale(exponent);
    for (size_t i = 0; i < 8; ++i) {
        palette[i] = magnitudes[i] * scale;
        palette[i + 8] = -palette[i];
    }
    return true;
}

static inline bool load_activation(const void *data, size_t offset, uint32_t dtype, float row[32]) {
    switch (dtype) {
    case REDWOOD_FP32:
        memcpy(row, (const uint8_t *)data + offset * sizeof(float), 32 * sizeof(float));
        return true;
    case REDWOOD_FP16:
        for (size_t i = 0; i < 32; ++i) {
            row[i] = redwood_load(data, offset + i, REDWOOD_FP16).f;
        }
        return true;
    case REDWOOD_BF16:
        for (size_t i = 0; i < 32; ++i) {
            row[i] = redwood_load(data, offset + i, REDWOOD_BF16).f;
        }
        return true;
    default:
        return false;
    }
}

__attribute__((target("avx2,avx512f,avx512bw,avx512vnni"))) static inline bool quantize_q8_group(
    const void *data, size_t offset, uint32_t dtype, RoutedQ8Pair *output, size_t half
) {
    float values[Q8_GROUP];
    if (!load_activation(data, offset, dtype, values)) {
        return false;
    }
    __m256 v[4];
    /* Compare magnitudes as integers so a nonfinite lane cannot be hidden by maxps. */
    __m256i peak8 = _mm256_setzero_si256();
    for (size_t i = 0; i < 4; ++i) {
        v[i] = _mm256_loadu_ps(values + i * 8);
        __m256i positive = _mm256_and_si256(_mm256_castps_si256(v[i]), _mm256_set1_epi32(0x7fffffff));
        peak8 = _mm256_max_epi32(positive, peak8);
    }
    __m128i peak4 = _mm_max_epi32(_mm256_castsi256_si128(peak8), _mm256_extracti128_si256(peak8, 1));
    peak4 = _mm_max_epi32(peak4, _mm_srli_si128(peak4, 8));
    peak4 = _mm_max_epi32(peak4, _mm_srli_si128(peak4, 4));
    float peak = _mm_cvtss_f32(_mm_castsi128_ps(peak4));
    if (!isfinite(peak)) {
        return false;
    }
    float scale = peak / 127.0f;
    float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
    if (!isfinite(inverse) || scale > 65504.0f) {
        return false;
    }
    uint16_t bits = redwood_to_fp16(scale);
    if (bits == 0 && peak != 0.0f) {
        return false;
    }
    output->scale[half] = redwood_fp16(bits);
    __m256i q[4];
    for (size_t i = 0; i < 4; ++i) {
        __m256 scaled = _mm256_mul_ps(v[i], _mm256_set1_ps(inverse));
        q[i] = _mm256_cvttps_epi32(_mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
    /* Deinterleave the even and odd activations to match the packed weight nibbles. */
    __m128i order = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    packed = _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    packed = _mm256_shuffle_epi8(packed, _mm256_broadcastsi128_si256(order));
    packed = _mm256_permute4x64_epi64(packed, 0xd8);
    /* DPBUSD consumes unsigned activations. Subtract this offset per weight vector. */
    packed = _mm256_xor_si256(packed, _mm256_set1_epi8(-128));
    _mm_storeu_si128((__m128i *)(output->even + 16 * half), _mm256_castsi256_si128(packed));
    _mm_storeu_si128((__m128i *)(output->odd + 16 * half), _mm256_extracti128_si256(packed, 1));
    return true;
}

static inline int64_t expert_id(const void *indices, size_t token, size_t route, const RoutedParameters *p) {
    size_t offset = token * p->index_token_stride + route * p->index_route_stride;
    return redwood_load(indices, offset, REDWOOD_INT64).i;
}

enum { ROUTED_ROWS = 8, ROUTED_MAX_ITEMS = 2048, ROUTED_MAX_EXPERTS = 128 };

__attribute__((target("avx2,avx512f,avx512bw,avx512vnni")))
static inline __attribute__((always_inline)) RedwoodStatus project_int8(
    const RoutedTask *task, const size_t *items, size_t rows, size_t expert, size_t first, size_t end
) {
    const RoutedParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t groups = p->k / Q8_GROUP;
    size_t rows_per_token = p->a_route_stride == 0 ? 1 : p->routes;
    const RoutedQ8Pair *activation[ROUTED_ROWS];
    for (size_t row = 0; row < rows; ++row) {
        size_t token = p->a_token_stride == 0 ? 0 : items[row] / p->routes;
        size_t route = p->a_route_stride == 0 ? 0 : items[row] % p->routes;
        activation[row] = task->quantized + (token * rows_per_token + route) * pairs_per_row(p->k);
    }
    for (size_t column = first; column < end; ++column) {
        size_t block = (expert * p->n + column) * groups;
        __m512 sums[ROUTED_ROWS] = {0};
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const __m128i table = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m512i lut = _mm512_broadcast_i32x4(table);
        const __m512i mask = _mm512_set1_epi8(15);
        const __m512i replicate = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1);
        /* Each scale covers 32 weights. Process two groups per packed load. */
        for (size_t g = 0; g < groups; g += 2) {
            const uint8_t *codes = task->weight + (block + g) * 16;
            bool tail = g + 1 == groups;
            __m256i packed = tail ? _mm256_zextsi128_si256(_mm_loadu_si128((const __m128i *)codes))
                                  : _mm256_loadu_si256((const __m256i *)codes);
            __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(packed), _mm256_srli_epi16(packed, 4), 1);
            w = _mm512_shuffle_epi8(lut, _mm512_and_si512(w, mask));
            __m512i offset = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(-128), w);
            __m512i bias = _mm512_sub_epi32(_mm512_setzero_si512(), offset);
            uint32_t lo = (uint32_t)(task->scales[block + g] - 1) << 23;
            uint32_t hi = (uint32_t)(task->scales[block + (tail ? g : g + 1)] - 1) << 23;
            __m128i exponents = _mm_set_epi32(0, 0, hi, lo);
            __m512 scale = _mm512_castsi512_ps(_mm512_permutexvar_epi32(replicate, _mm512_castsi128_si512(exponents)));
            for (size_t row = 0; row < rows; ++row) {
                const RoutedQ8Pair *x = activation[row] + g / 2;
                __m512i values = _mm512_loadu_si512((const void *)x);
                __m512i dot = _mm512_dpbusd_epi32(bias, values, w);
                __m128 sx = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)x->scale));
                __m512 xs = _mm512_permutexvar_ps(replicate, _mm512_castps128_ps512(sx));
                sums[row] = _mm512_fmadd_ps(_mm512_mul_ps(xs, scale), _mm512_cvtepi32_ps(dot), sums[row]);
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            float result = _mm512_reduce_add_ps(sums[row]);
            memcpy((uint8_t *)task->output + (items[row] * p->n + column) * sizeof(result), &result, sizeof(result));
        }
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,avx512f,avx512bw,avx512vnni"))) static RedwoodStatus check_int8_scales(
    const uint8_t *scales, size_t count, const RedwoodKernelContext *context, bool *bounded
) {
    *bounded = false;
    /* Bound exponents for the scaled FP32 dot and its accumulation. */
    size_t i = 0;
    for (; i + 32 <= count; i += 32) {
        if (!(i % 4096) && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256i v = _mm256_loadu_si256((const __m256i *)(scales + i));
        __m256i lo = _mm256_subs_epu8(_mm256_set1_epi8(32), v);
        __m256i hi = _mm256_subs_epu8(v, _mm256_set1_epi8((char)212));
        if (!_mm256_testz_si256(_mm256_or_si256(lo, hi), _mm256_set1_epi8(-1))) {
            return REDWOOD_OK;
        }
    }
    for (; i < count; ++i) {
        if (scales[i] < 32 || scales[i] > 212) {
            return REDWOOD_OK;
        }
    }
    *bounded = true;
    return REDWOOD_OK;
}

__attribute__((target("avx2,avx512f,avx512bw,avx512vnni"))) static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RoutedTask *task = opaque;
    const RoutedParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t item = tile / task->tiles;
    size_t token = item / p->routes;
    size_t route = item % p->routes;
    size_t expert = (size_t)expert_id(task->indices, token, route, p);
    size_t a_offset = token * p->a_token_stride + route * p->a_route_stride;
    size_t groups = p->k / 32;
    size_t first = tile % task->tiles * task->columns;
    size_t end = p->n - first < task->columns ? p->n : first + task->columns;
    if (task->quantized != NULL) {
        const uint8_t *scales = task->scales + (expert * p->n + first) * groups;
        bool bounded;
        RedwoodStatus status = check_int8_scales(scales, (end - first) * groups, context, &bounded);
        if (status != REDWOOD_OK) {
            return status;
        }
        if (bounded) {
            return project_int8(task, &item, 1, expert, first, end);
        }
    }
    for (size_t column = first; column < end; column += 4) {
        size_t count = end - column < 4 ? end - column : 4;
        size_t block = (expert * p->n + column) * groups;
        float sums[4] = {0};
        for (size_t group = 0; group < groups; ++group) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float palette[4][16];
            const uint8_t *codes[4];
            for (size_t j = 0; j < count; ++j) {
                size_t offset = block + j * groups + group;
                codes[j] = task->weight + offset * 16;
                if (!mxfp4_palette(codes[j], task->scales[offset], palette[j])) {
                    return REDWOOD_ERROR;
                }
            }
            float a[32];
            if (!load_activation(task->activation, a_offset + group * 32, p->a_dtype, a)) {
                return REDWOOD_ERROR;
            }
            for (size_t i = 0; i < 16; ++i) {
                for (size_t j = 0; j < count; ++j) {
                    uint8_t code = codes[j][i];
                    sums[j] = multiply_add(a[i * 2], palette[j][code & 15], sums[j]);
                    sums[j] = multiply_add(a[i * 2 + 1], palette[j][code >> 4], sums[j]);
                }
            }
        }
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        memcpy((uint8_t *)task->output + (item * p->n + column) * sizeof(float), sums, count * sizeof(float));
    }
    return REDWOOD_OK;
}

static RedwoodStatus run_tiles(RoutedTask *task, size_t tasks) {
    const RedwoodThreadPool *pool = task->context->thread_pool;
    return tasks == 1 ? project(task, 0, 0) : pool->run(pool->context, tasks, project, task);
}

typedef struct {
    size_t expert, first, count;
} ExpertTile;

typedef struct {
    RoutedTask *projection;
    const ExpertTile *batches;
    const size_t *items;
} GroupedTask;

__attribute__((target("avx2,avx512f,avx512bw,avx512vnni"))) static RedwoodStatus project_expert(void *opaque, size_t tile, size_t worker) {
    const GroupedTask *grouped = opaque;
    RoutedTask *task = grouped->projection;
    const RoutedParameters *p = task->parameters;
    const ExpertTile *batch = grouped->batches + tile / task->tiles;
    const size_t *items = grouped->items + batch->first;
    size_t column_tile = tile % task->tiles;
    size_t first = column_tile * task->columns;
    size_t end = p->n - first < task->columns ? p->n : first + task->columns;
    size_t groups = p->k / Q8_GROUP;
    const uint8_t *scales = task->scales + (batch->expert * p->n + first) * groups;
    bool bounded;
    RedwoodStatus status = check_int8_scales(scales, (end - first) * groups, task->context, &bounded);
    if (status != REDWOOD_OK) {
        return status;
    }
    if (bounded) {
        if (batch->count == ROUTED_ROWS) {
            return project_int8(task, items, ROUTED_ROWS, batch->expert, first, end);
        }
        return project_int8(task, items, batch->count, batch->expert, first, end);
    }
    for (size_t row = 0; row < batch->count; ++row) {
        RedwoodStatus status = project(task, items[row] * task->tiles + column_tile, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus run_quantized_tiles(RoutedTask *task, size_t tasks) {
    const RoutedParameters *p = task->parameters;
    size_t count = p->tokens * p->routes;
    if (count < 8 || count > ROUTED_MAX_ITEMS || p->experts > ROUTED_MAX_EXPERTS) {
        return run_tiles(task, tasks);
    }
    size_t totals[ROUTED_MAX_EXPERTS] = {0}, offsets[ROUTED_MAX_EXPERTS];
    size_t experts[ROUTED_MAX_ITEMS], items[ROUTED_MAX_ITEMS];
    for (size_t item = 0; item < count; ++item) {
        size_t expert = (size_t)expert_id(task->indices, item / p->routes, item % p->routes, p);
        experts[item] = expert;
        ++totals[expert];
    }
    ExpertTile batches[ROUTED_MAX_ITEMS];
    size_t first = 0, batch_count = 0;
    for (size_t expert = 0; expert < p->experts; ++expert) {
        offsets[expert] = first;
        for (size_t row = 0; row < totals[expert]; row += ROUTED_ROWS) {
            size_t rows = totals[expert] - row < ROUTED_ROWS ? totals[expert] - row : ROUTED_ROWS;
            batches[batch_count++] = (ExpertTile){expert, first + row, rows};
        }
        first += totals[expert];
    }
    if (batch_count == count) {
        return run_tiles(task, tasks);
    }
    for (size_t item = 0; item < count; ++item) {
        items[offsets[experts[item]]++] = item;
    }
    GroupedTask grouped = {task, batches, items};
    const RedwoodThreadPool *pool = task->context->thread_pool;
    return pool->run(pool->context, batch_count * task->tiles, project_expert, &grouped);
}

__attribute__((target("avx2,avx512f,avx512bw,avx512vnni"))) static RedwoodStatus try_routed_int8(RoutedTask *task, size_t tasks, RoutedQ8Pair *scratch, bool *handled) {
    const RoutedParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t total = quantized_pairs(p);
    if (total == 0) {
        return REDWOOD_OK;
    }
    size_t groups = p->k / Q8_GROUP;
    size_t token_rows = p->a_token_stride == 0 ? 1 : p->tokens;
    size_t route_rows = p->a_route_stride == 0 ? 1 : p->routes;
    RoutedQ8Pair local[Q8_LOCAL_PAIRS];
    RoutedQ8Pair *quantized = total <= Q8_LOCAL_PAIRS ? local : scratch;
    if (quantized == NULL) {
        return REDWOOD_ERROR;
    }
    RedwoodStatus status = REDWOOD_OK;
    bool valid = true;
    for (size_t t = 0; t < token_rows && valid; ++t) {
        for (size_t r = 0; r < route_rows && valid; ++r) {
            size_t start = t * p->a_token_stride + r * p->a_route_stride;
            RoutedQ8Pair *row = quantized + (t * route_rows + r) * pairs_per_row(p->k);
            if (groups & 1) {
                memset(&row[groups / 2], 0, sizeof(*row));
            }
            for (size_t g = 0; g < groups; ++g) {
                if ((g & 31) == 0 && context->is_cancelled(context->cancellation_context)) {
                    status = REDWOOD_CANCELLED;
                    valid = false;
                    break;
                }
                if (!quantize_q8_group(task->activation, start + g * Q8_GROUP, p->a_dtype, row + g / 2, g & 1)) {
                    valid = false;
                    break;
                }
            }
        }
    }
    if (valid) {
        task->quantized = quantized;
        *handled = true;
        status = run_quantized_tiles(task, tasks);
        task->quantized = NULL;
    }
    return status;
}

static inline RedwoodStatus routed_matmul(
    void *output, const void *activation, const uint8_t *weight, const void *indices,
    const RoutedParameters *p, RoutedQ8Pair *scratch, const RedwoodKernelContext *context
) {
    if (!p->tokens || !p->routes) {
        return REDWOOD_OK;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    if (!pool->worker_count) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    for (size_t item = 0; item < items; ++item) {
        if ((item & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int64_t expert = expert_id(indices, item / p->routes, item % p->routes, p);
        if (expert < 0 || (uint64_t)expert >= p->experts) {
            return REDWOOD_ERROR;
        }
    }
    size_t columns = p->n / pool->worker_count / 4 / 16 * 16;
    if (columns < 16) {
        columns = 16;
    }
    size_t tiles = p->n / columns + (p->n % columns != 0);
    const uint8_t *scales = weight + p->experts * p->n * (p->k / 32) * 16;
    RoutedTask task = {output, activation, weight, scales, indices, p, context, columns, tiles, NULL};
    size_t tasks = items * tiles;
    bool handled = false;
    RedwoodStatus status = try_routed_int8(&task, tasks, scratch, &handled);
    if (status != REDWOOD_OK || handled) {
        return status;
    }
    return run_tiles(&task, tasks);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RoutedParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !p->experts || !p->n || !p->k || p->k % 32) {
        return REDWOOD_ERROR;
    }
    if (!p->tokens || !p->routes) {
        return REDWOOD_OK;
    }
    size_t a_shape[] = {p->tokens, p->routes, p->k};
    size_t a_strides[] = {p->a_token_stride, p->a_route_stride, 1};
    size_t index_strides[] = {p->index_token_stride, p->index_route_stride};
    size_t a_span, index_span;
    size_t a_bytes = redwood_itemsize(p->a_dtype);
    if (!redwood_span(3, a_shape, a_strides, &a_span) || a_span > SIZE_MAX / a_bytes ||
        !redwood_span(2, a_shape, index_strides, &index_span) || index_span > SIZE_MAX / sizeof(int64_t) ||
        p->n > SIZE_MAX / p->k ||
        !redwood_packed_payload_size(p->experts, p->n * p->k, REDWOOD_MXFP4, &inputs[1]) ||
        p->tokens > SIZE_MAX / p->routes ||
        p->tokens * p->routes > SIZE_MAX / p->n / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = a_span * a_bytes;
    inputs[2] = index_span * sizeof(int64_t);
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    /* Runtime rows can be smaller than the arena's bound and still qualify for Q8. */
    if (p->n >= 16) {
        size_t per_row = pairs_per_row(p->k < Q8_MAX_WIDTH ? p->k : Q8_MAX_WIDTH);
        size_t max_pairs = Q8_MAX_BYTES / sizeof(RoutedQ8Pair);
        size_t rows = p->tokens * p->routes;
        size_t pairs = rows > max_pairs / per_row ? max_pairs : rows * per_row;
        if (pairs > Q8_LOCAL_PAIRS) {
            *scratch = pairs * sizeof(RoutedQ8Pair);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_routed_matmul_avx512_vnni(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RoutedParameters *p = parameters;
    if (p->tokens && p->a_token_stride && p->routes && p->routes <= ROUTED_MAX_ITEMS &&
        p->n >= 16 && p->k >= Q8_GROUP && p->k <= Q8_MAX_WIDTH && !(p->k % Q8_GROUP)) {
        /* Bound both the expert lists and Q8 scratch independently of the prompt length. */
        size_t route_rows = p->a_route_stride ? p->routes : 1;
        size_t rows = Q8_MAX_BYTES / sizeof(RoutedQ8Pair) / pairs_per_row(p->k) / route_rows;
        if (rows > ROUTED_MAX_ITEMS / p->routes) {
            rows = ROUTED_MAX_ITEMS / p->routes;
        }
        if (rows && p->tokens > rows) {
            RoutedParameters part = *p;
            for (size_t base = 0; base < p->tokens; base += part.tokens) {
                part.tokens = p->tokens - base < rows ? p->tokens - base : rows;
                const uint8_t *x = (const uint8_t *)inputs[0] + base * p->a_token_stride * redwood_itemsize(p->a_dtype);
                const uint8_t *idx = (const uint8_t *)inputs[2] + base * p->index_token_stride * sizeof(int64_t);
                uint8_t *out = (uint8_t *)outputs[0] + base * p->routes * p->n * sizeof(float);
                RedwoodStatus status = routed_matmul(out, x, inputs[1], idx, &part, scratch, context);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
            return REDWOOD_OK;
        }
    }
    return routed_matmul(outputs[0], inputs[0], inputs[1], inputs[2], p, scratch, context);
}

REDWOOD_KERNEL const char *redwood_x86_routed_matmul_avx512_vnni_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _native_dtype, _product, _storage_shape\n"
           "physical_inputs = ('a', 'weight', 'indices')\n"
           "def bind(c):\n"
           "    a, weight, indices = (c.inputs[name] for name in physical_inputs)\n"
           "    out = c.outputs[0]\n"
           "    floating = {'fp16', 'bf16', 'fp32'}\n"
           "    if a.dtype not in floating or out.dtype != 'fp32' or weight.dtype != 'mxfp4' or indices.dtype != 'int64':\n"
           "        raise ValueError('routed matmul requires floating activations, MXFP4 weights, int64 indices and an FP32 output')\n"
           "    if len(a.shape) != 4 or len(weight.shape) != 3 or len(indices.shape) != 3 or len(out.shape) != 4:\n"
           "        raise ValueError('routed matmul requires a rank-three expert bank and rank-four matvecs')\n"
           "    experts, n, k = weight.shape\n"
           "    if any(d.value is None or d.value <= 0 for d in weight.shape) or k.value % 32:\n"
           "        raise ValueError('routed matmul requires fixed expert shapes and group-aligned weight rows')\n"
           "    if a.shape[2].value != 1 or indices.shape[2].value != 1 or a.shape[3] != k or out.shape[2].value != 1 or out.shape[3] != n:\n"
           "        raise ValueError('routed matmul requires one activation row and one expert index per route')\n"
           "    ws = _contiguous_strides(weight.shape)\n"
           "    if (weight.strides or ws) != ws or _storage_shape(weight) != (experts, _product(weight.shape[1:])):\n"
           "        raise ValueError('routed matmul requires contiguous expert-major weights')\n"
           "    ast = a.strides or _contiguous_strides(a.shape)\n"
           "    ist = _contiguous_strides(indices.shape)\n"
           "    if ast[3].value != 1 or (indices.strides or ist) != ist or (out.strides and out.strides != _contiguous_strides(out.shape)):\n"
           "        raise ValueError('routed matmul requires contiguous activation rows, indices and output')\n"
           "    at, ar = _broadcast_strides(a.shape[:2], out.shape[:2], ast[:2])\n"
           "    it, ir = _broadcast_strides(indices.shape[:2], out.shape[:2], ist[:2])\n"
           "    return dict(tokens=out.shape[0], routes=out.shape[1], experts=experts, n=n, k=k,\n"
           "                a_token_stride=at, a_route_stride=ar, index_token_stride=it, index_route_stride=ir,\n"
           "                a_dtype=_native_dtype(a.dtype))\n"
           "def pattern(a: Tensor, weight: Tensor, indices: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Matmul(a, Permute(Gather(weight, indices=indices), (0, 1, 3, 2))),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_routed_matmul_avx512_vnni_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(RoutedParameters, tokens), NULL},
        {"routes", "size_t", offsetof(RoutedParameters, routes), NULL},
        {"experts", "size_t", offsetof(RoutedParameters, experts), NULL},
        {"n", "size_t", offsetof(RoutedParameters, n), NULL},
        {"k", "size_t", offsetof(RoutedParameters, k), NULL},
        {"a_token_stride", "size_t", offsetof(RoutedParameters, a_token_stride), NULL},
        {"a_route_stride", "size_t", offsetof(RoutedParameters, a_route_stride), NULL},
        {"index_token_stride", "size_t", offsetof(RoutedParameters, index_token_stride), NULL},
        {"index_route_stride", "size_t", offsetof(RoutedParameters, index_route_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(RoutedParameters, a_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RoutedParameters), REDWOOD_ALIGNOF(RoutedParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(RoutedQ8Pair)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_routed_matmul_avx512_vnni_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_AVX512_VNNI | REDWOOD_CAP_LIBM};
    return &capabilities;
}
