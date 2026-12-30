#include "common.h"
#include <immintrin.h>
#include <stdatomic.h>

#define LOWBIT_WIDTH 128
#define LOWBIT_TYPE REDWOOD_GRP_TERNARY
#define LOWBIT_BYTES 32

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype, input_dtype;
} Parameters;

typedef struct {
    const void *input;
    const uint8_t *weight;
    void *output;
    int8_t *codes;
    float *scales;
    int32_t *sums;
    atomic_bool ordinary;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static inline __attribute__((always_inline)) float load_activation(const void *input, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        float value;
        memcpy(&value, (const uint8_t *)input + index * sizeof(value), sizeof(value));
        return value;
    }
    uint16_t bits;
    memcpy(&bits, (const uint8_t *)input + index * sizeof(bits), sizeof(bits));
    return dtype == REDWOOD_BF16 ? redwood_bf16(bits) : redwood_fp16(bits);
}

static inline __attribute__((always_inline)) void store_projection(void *output, size_t index, uint32_t dtype, float value) {
    if (dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)output + index * sizeof(value), &value, sizeof(value));
    } else {
        uint16_t bits = dtype == REDWOOD_BF16 ? redwood_to_bf16(value) : redwood_to_fp16(value);
        memcpy((uint8_t *)output + index * sizeof(bits), &bits, sizeof(bits));
    }
}


static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (p->weight_dtype != LOWBIT_TYPE || !redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype) || !p->width) {
        return REDWOOD_ERROR;
    }
    size_t in_bytes = redwood_itemsize(p->input_dtype), out_bytes = redwood_itemsize(p->output_dtype);
    if (p->tokens > SIZE_MAX / p->width ||
        (p->outputs && p->tokens > SIZE_MAX / out_bytes / p->outputs)) {
        return REDWOOD_ERROR;
    }
    size_t count = p->tokens * p->width;
    if (count > SIZE_MAX / in_bytes || count > SIZE_MAX - 3 ||
        p->tokens > (SIZE_MAX - ((count + 3) & ~(size_t)3)) / sizeof(float) ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = count * in_bytes;
    outputs[0] = p->tokens * p->outputs * out_bytes;
    *scratch = ((count + 3) & ~(size_t)3) + p->tokens * sizeof(float);
    size_t groups = p->width / LOWBIT_WIDTH;
    if (groups > (SIZE_MAX - *scratch) / sizeof(int32_t)) {
        return REDWOOD_ERROR;
    }
    *scratch += groups * sizeof(int32_t);
    return REDWOOD_OK;
}

#define AVX2 __attribute__((target("avx2,fma")))

AVX2 static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    if (dtype == REDWOOD_BF16) {
        __m128i bits = _mm_loadu_si128((const __m128i *)((const uint8_t *)data + index * 2));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }
    __m128i raw = _mm_loadu_si128((const __m128i *)((const uint8_t *)data + index * 2));
    __m256i halves = _mm256_cvtepu16_epi32(raw);
    __m256i abs = _mm256_and_si256(halves, _mm256_set1_epi32(0x7fff));
    __m256i normal = _mm256_add_epi32(_mm256_slli_epi32(abs, 13), _mm256_set1_epi32(112 << 23));
    __m256 small = _mm256_mul_ps(_mm256_cvtepi32_ps(abs), _mm256_set1_ps(0x1p-24f));
    __m256i bits = _mm256_blendv_epi8(normal, _mm256_castps_si256(small),
        _mm256_cmpgt_epi32(_mm256_set1_epi32(1024), abs));
    __m256i sign = _mm256_slli_epi32(_mm256_and_si256(halves, _mm256_set1_epi32(0x8000)), 16);
    return _mm256_castsi256_ps(_mm256_or_si256(bits, sign));
}

AVX2 static inline void quantize8(int8_t *out, __m256 input, __m256 scale) {
    __m256 values = _mm256_mul_ps(input, scale);
    __m256 rounded = _mm256_round_ps(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i integers = _mm256_cvttps_epi32(rounded);
    __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(integers), _mm256_extracti128_si256(integers, 1));
    __m128i bytes = _mm_packs_epi16(words, words);
    _mm_storel_epi64((__m128i *)out, bytes);
}

AVX2 static inline int32_t sum_products(__m256i products) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(products), _mm256_extracti128_si256(products, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 4)));
}

AVX2 static inline __m256i dot(const int8_t *x, __m256i a, __m256i b, __m256i c, __m256i d) {
    __m256i p0 = _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i *)x));
    __m256i p1 = _mm256_maddubs_epi16(b, _mm256_loadu_si256((const __m256i *)(x + 32)));
    __m256i p2 = _mm256_maddubs_epi16(c, _mm256_loadu_si256((const __m256i *)(x + 64)));
    __m256i p3 = _mm256_maddubs_epi16(d, _mm256_loadu_si256((const __m256i *)(x + 96)));
    __m256i sum = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
    return _mm256_madd_epi16(sum, _mm256_set1_epi16(1));
}

AVX2 static inline __m128i reduce_four(__m256i p0, __m256i p1, __m256i p2, __m256i p3) {
    __m256i pairs = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
    return _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
}

AVX2 static RedwoodStatus prepare_row(void *opaque, size_t row, size_t worker) {
    (void)worker;
    Task *task = opaque;
    const Parameters *p = task->p;
    float maximum = 1e-5f;
    size_t k = 0;
    if (p->input_dtype != REDWOOD_FP32) {
        // Signless half and bfloat16 bits sort in magnitude order, including NaNs above infinity.
        __m256i peaks = _mm256_setzero_si256();
        for (; p->width - k >= 16; k += 16) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const uint8_t *source = (const uint8_t *)task->input + (row * p->width + k) * 2;
            __m256i bits = _mm256_loadu_si256((const __m256i *)source);
            peaks = _mm256_max_epu16(peaks, _mm256_and_si256(bits, _mm256_set1_epi16(0x7fff)));
        }
        uint16_t lanes[16];
        _mm256_storeu_si256((__m256i *)lanes, peaks);
        uint16_t peak = 0;
        for (size_t i = 0; i < 16; ++i) {
            peak = lanes[i] > peak ? lanes[i] : peak;
        }
        float x = p->input_dtype == REDWOOD_BF16 ? redwood_bf16(peak) : redwood_fp16(peak);
        if (!isfinite(x)) {
            atomic_store_explicit(&task->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
        maximum = fmaxf(maximum, x);
    }
    for (; k < p->width; ++k) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float x = load_activation(task->input, row * p->width + k, p->input_dtype);
        if (!isfinite(x)) {
            atomic_store_explicit(&task->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
        maximum = fmaxf(maximum, fabsf(x));
    }
    float scale = 127.0f / maximum;
    task->scales[row] = scale;
    k = 0;
    for (; p->width - k >= 8; k += 8) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t position = row * p->width + k;
        quantize8(task->codes + position, load8(task->input, position, p->input_dtype), _mm256_set1_ps(scale));
    }
    for (; k < p->width; ++k) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float x = load_activation(task->input, row * p->width + k, p->input_dtype) * scale;
        float magnitude = fminf(fabsf(x), 127.0f);
        int32_t code = (int32_t)magnitude;
        float fraction = magnitude - (float)code;
        if (fraction > 0.5f || (fraction == 0.5f && (code & 1))) {
            ++code;
        }
        task->codes[row * p->width + k] = (int8_t)(x < 0.0f ? -code : code);
    }
    return REDWOOD_OK;
}

AVX2 static inline __attribute__((always_inline)) RedwoodStatus project_groups(
    const Task *task, size_t row, size_t rows, size_t column, size_t groups, float *totals,
    size_t start, size_t count, int16_t sums[][4]
) {
    const Parameters *p = task->p;
    const uint8_t *scales = task->weight + p->outputs * groups * LOWBIT_BYTES;
    const __m256i mask = _mm256_set1_epi8(3);
    for (size_t g = start; g < start + count; ++g) {
        if ((g & 15) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t block = column * groups + g;
        __m256i packed = _mm256_loadu_si256((const __m256i *)(task->weight + block * LOWBIT_BYTES));
        // A reserved 11 code has both bits set in the same pair.
        __m256i invalid = _mm256_and_si256(packed, _mm256_srli_epi16(packed, 1));
        if (!_mm256_testz_si256(invalid, _mm256_set1_epi8(0x55))) {
            for (size_t r = 0; r < rows; ++r) {
                totals[r] = NAN;
            }
            return REDWOOD_OK;
        }
        __m256i a = _mm256_and_si256(_mm256_srli_epi16(packed, 6), mask);
        __m256i b = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
        __m256i c = _mm256_and_si256(_mm256_srli_epi16(packed, 2), mask);
        __m256i d = _mm256_and_si256(packed, mask);
        uint16_t bits;
        memcpy(&bits, scales + block * 2, sizeof(bits));
        const int8_t *x = task->codes + row * p->width + g * LOWBIT_WIDTH;
        const int16_t *correction = sums[g - start];
        if (rows == 4) {
            __m256i p0 = dot(x, a, b, c, d);
            __m256i p1 = dot(x + p->width, a, b, c, d);
            __m256i p2 = dot(x + 2 * p->width, a, b, c, d);
            __m256i p3 = dot(x + 3 * p->width, a, b, c, d);
            __m128i sums = reduce_four(p0, p1, p2, p3);
            sums = _mm_sub_epi32(sums, _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)correction)));
            __m128 scale = _mm_set1_ps(redwood_bf16(bits));
            _mm_storeu_ps(totals, _mm_fmadd_ps(_mm_cvtepi32_ps(sums), scale, _mm_loadu_ps(totals)));
        } else {
            for (size_t r = 0; r < rows; ++r) {
                int32_t sum = sum_products(dot(x + r * p->width, a, b, c, d)) - correction[r];
                totals[r] = fmaf((float)sum, redwood_bf16(bits), totals[r]);
            }
        }
    }
    return REDWOOD_OK;
}

AVX2 static inline __m256i packed_dot(const int8_t *x, const uint8_t *weight, __m256i *invalid) {
    __m256i packed = _mm256_loadu_si256((const __m256i *)weight);
    *invalid = _mm256_or_si256(*invalid, _mm256_and_si256(packed, _mm256_srli_epi16(packed, 1)));
    __m256i mask = _mm256_set1_epi8(3);
    return dot(x, _mm256_and_si256(_mm256_srli_epi16(packed, 6), mask),
        _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask),
        _mm256_and_si256(_mm256_srli_epi16(packed, 2), mask), _mm256_and_si256(packed, mask));
}

AVX2 static RedwoodStatus prepare_sums(Task *task) {
    size_t full = task->p->width / LOWBIT_WIDTH;
    __m256i one = _mm256_set1_epi8(1);
    for (size_t g = 0; g < full; ++g) {
        if (!(g % 16) && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        task->sums[g] = sum_products(dot(task->codes + g * LOWBIT_WIDTH, one, one, one, one));
    }
    return REDWOOD_OK;
}

// Decode streams adjacent groups of one output at a time, sharing corrections across all columns.
AVX2 static RedwoodStatus project_one(const Task *task, size_t column, size_t groups, float *total) {
    size_t count = task->p->width / LOWBIT_WIDTH;
    size_t first = column * groups;
    enum { LOOKAHEAD = 16 };
    size_t remaining = (task->p->outputs - column) * groups;
    const uint8_t *weights = task->weight + first * LOWBIT_BYTES;
    const uint8_t *scales = task->weight + task->p->outputs * groups * LOWBIT_BYTES + first * 2;
    const int8_t *x = task->codes;
    const int32_t *sums = task->sums;
    __m128 acc = _mm_setzero_ps();
    __m256i invalid = _mm256_setzero_si256();
    size_t g = 0;
    while (count - g >= 4) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t stop = count - g > 256 ? g + 256 : count;
        for (; g + 4 <= stop; g += 4) {
            if (remaining - g > LOOKAHEAD + 2) {
                const char *next = (const char *)(weights + (g + LOOKAHEAD) * LOWBIT_BYTES);
                _mm_prefetch(next, _MM_HINT_NTA);
                _mm_prefetch(next + 64, _MM_HINT_NTA);
            }
            __m256i products[4];
            for (size_t j = 0; j < 4; ++j) {
                products[j] = packed_dot(x + (g + j) * LOWBIT_WIDTH, weights + (g + j) * LOWBIT_BYTES, &invalid);
            }
            __m128i dots = reduce_four(products[0], products[1], products[2], products[3]);
            dots = _mm_sub_epi32(dots, _mm_loadu_si128((const __m128i *)(sums + g)));
            __m128i bits = _mm_loadl_epi64((const __m128i *)(scales + 2 * g));
            __m128 scale = _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), bits));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(dots), scale, acc);
        }
    }
    __m128 halves = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
    float value = _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 1)));
    for (; g < count; ++g) {
        __m256i products = packed_dot(x + g * LOWBIT_WIDTH, weights + g * LOWBIT_BYTES, &invalid);
        uint16_t bits;
        memcpy(&bits, scales + 2 * g, sizeof(bits));
        value = fmaf((float)(sum_products(products) - sums[g]), redwood_bf16(bits), value);
    }
    *total = _mm256_testz_si256(invalid, _mm256_set1_epi8(0x55)) ? value : NAN;
    return REDWOOD_OK;
}

// Each worker streams complete columns into its own output range.
AVX2 static RedwoodStatus decode(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t panels = task->context->thread_pool->worker_count * 4;
    size_t columns = p->outputs / panels;
    size_t extra = p->outputs % panels;
    size_t first = index * columns + (index < extra ? index : extra);
    size_t end = first + columns + (index < extra);
    size_t groups = p->width / LOWBIT_WIDTH;
    for (size_t column = first; column < end; ++column) {
        float total;
        RedwoodStatus status = project_one(task, column, groups, &total);
        if (status != REDWOOD_OK) {
            return status;
        }
        store_projection(task->output, column, p->output_dtype, total / task->scales[0]);
    }
    return REDWOOD_OK;
}

AVX2 static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = p->outputs / 16 + (p->outputs % 16 != 0);
    size_t row = index / tiles * 4, first = index % tiles * 16;
    size_t rows = p->tokens - row < 4 ? p->tokens - row : 4;
    size_t end = p->outputs - first < 16 ? p->outputs : first + 16;
    size_t groups = p->width / 128 + (p->width % 128 != 0);
    bool ordinary = atomic_load_explicit(&task->ordinary, memory_order_relaxed);
    float tile[16][4] = {0};
    if (ordinary && p->tokens == 1) {
        for (size_t column = first; column < end; ++column) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            RedwoodStatus status = project_one(task, column, groups, tile[column - first]);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
    } else if (ordinary) {
        size_t full = p->width / LOWBIT_WIDTH;
        for (size_t start = 0; start < full; start += 256) {
            size_t count = full - start < 256 ? full - start : 256;
            // Unsigned ternary codes include a +1 bias. Share each activation sum across the tile.
            int16_t sums[256][4];
            __m256i one = _mm256_set1_epi8(1);
            for (size_t g = 0; g < count; ++g) {
                if ((g & 15) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                for (size_t r = 0; r < rows; ++r) {
                    const int8_t *x = task->codes + (row + r) * p->width + (start + g) * LOWBIT_WIDTH;
                    sums[g][r] = (int16_t)sum_products(dot(x, one, one, one, one));
                }
            }
            for (size_t column = first; column < end; ++column) {
                float *totals = tile[column - first];
                RedwoodStatus status;
                if (rows == 4) {
                    status = project_groups(task, row, 4, column, groups, totals, start, count, sums);
                } else {
                    status = project_groups(task, row, rows, column, groups, totals, start, count, sums);
                }
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
        }
    }
    for (size_t column = first; column < end; ++column) {
        float *totals = tile[column - first];
        if (ordinary) {
            size_t count = p->width % LOWBIT_WIDTH;
            if (count) {
                if (task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t g = groups - 1;
                size_t block = column * groups + g;
                const uint8_t *packed = task->weight + block * LOWBIT_BYTES;
                int32_t sums[4] = {0};
                bool invalid = false;
                for (size_t k = 0; k < count; ++k) {
                    int32_t code = (packed[k % 32] >> (6 - 2 * (k / 32))) & 3;
                    if (code == 3) {
                        invalid = true;
                        break;
                    }
                    for (size_t r = 0; r < rows; ++r) {
                        sums[r] += (code - 1) * task->codes[(row + r) * p->width + g * 128 + k];
                    }
                }
                uint16_t bits;
                memcpy(&bits, task->weight + p->outputs * groups * LOWBIT_BYTES + block * 2, sizeof(bits));
                for (size_t r = 0; r < rows; ++r) {
                    totals[r] = invalid ? NAN : fmaf((float)sums[r], redwood_bf16(bits), totals[r]);
                }
            }
            for (size_t r = 0; r < rows; ++r) {
                totals[r] /= task->scales[row + r];
            }
        } else {
            for (size_t k = 0; k < p->width; ++k) {
                if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float w = redwood_packed_read_float(task->weight, column * p->width + k,
                    p->weight_dtype, p->outputs, p->width);
                for (size_t r = 0; r < rows; ++r) {
                    float x = load_activation(task->input, (row + r) * p->width + k, p->input_dtype);
                    totals[r] = fmaf(x, w, totals[r]);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            store_projection(task->output, (row + r) * p->outputs + column, p->output_dtype, totals[r]);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_auto_ternary_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    size_t sizes[2], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK) {
        return status;
    }
    size_t count = p->tokens * p->width;
    float *scales = (float *)((uint8_t *)scratch + ((count + 3) & ~(size_t)3));
    Task task = {inputs[0], inputs[1], outputs[0], scratch, scales,
        (int32_t *)(scales + p->tokens), ATOMIC_VAR_INIT(true), p, context};
    status = p->tokens == 1 ? prepare_row(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, p->tokens, prepare_row, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    if (p->tokens == 1 && atomic_load_explicit(&task.ordinary, memory_order_relaxed)) {
        status = prepare_sums(&task);
        if (status != REDWOOD_OK) {
            return status;
        }
        const RedwoodThreadPool *pool = context->thread_pool;
        if (p->width >= 4 * LOWBIT_WIDTH && !(p->width % LOWBIT_WIDTH) && pool->worker_count && p->outputs / 4 >= pool->worker_count) {
            return pool->run(pool->context, pool->worker_count * 4, decode, &task);
        }
    }
    size_t tiles = p->outputs / 16 + (p->outputs % 16 != 0);
    size_t rows = p->tokens / 4 + (p->tokens % 4 != 0);
    return context->thread_pool->run(context->thread_pool->context, rows * tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_auto_ternary_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, output = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if weight.dtype != 'grp_ternary' or x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires grouped ternary weights and floating activations')\n"
           "    for tensor in (x, weight):\n"
           "        if (tensor.strides or _contiguous_strides(tensor.shape)) != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    p = _linear(context)\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'], weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'], input_dtype=p['a_dtype'])\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating linear projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_auto_ternary_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 2, 1,
        requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_auto_ternary_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM | REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
