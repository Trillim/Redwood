#include "common.h"
#include <immintrin.h>
#include <stdatomic.h>
#include <math.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))


#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

enum { PACKED_ACTIVATION_TILE = 4, PACKED_ACTIVATION_MAX_BYTES = 32 * 1024 * 1024 };

typedef struct {
    const void *input;
    const RedwoodKernelContext *context;
    float *scales;
    int8_t *codes;
    size_t width;
    size_t groups;
    uint32_t dtype;
} PackedActivation;

REDWOOD_AVX2 static inline bool packed_activation_quantize(
    const void *input, uint32_t dtype, size_t start, size_t group, float *scale, int8_t *codes
) {
    float values[32];
    float peak = 0.0f;
    if (dtype == REDWOOD_BF16 || dtype == REDWOOD_FP32) {
        const __m256i abs_mask = _mm256_set1_epi32(INT32_MAX);
        __m256 magnitude = _mm256_setzero_ps();
        const uint8_t *data = input;
        for (size_t i = 0; i < group; i += 8) {
            __m256 value;
            if (dtype == REDWOOD_BF16) {
                __m128i bits = _mm_loadu_si128((const __m128i *)(data + (start + i) * 2));
                value = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
            } else {
                value = _mm256_loadu_ps((const float *)(data + (start + i) * 4));
            }
            __m256i absolute = _mm256_and_si256(_mm256_castps_si256(value), abs_mask);
            __m256i nonfinite = _mm256_cmpgt_epi32(absolute, _mm256_set1_epi32(0x7f7fffff));
            if (_mm256_movemask_epi8(nonfinite)) {
                return false;
            }
            magnitude = _mm256_max_ps(magnitude, _mm256_castsi256_ps(absolute));
            _mm256_storeu_ps(values + i, value);
        }
        __m128 maximum = _mm_max_ps(_mm256_castps256_ps128(magnitude), _mm256_extractf128_ps(magnitude, 1));
        maximum = _mm_max_ps(maximum, _mm_movehl_ps(maximum, maximum));
        maximum = _mm_max_ss(maximum, _mm_shuffle_ps(maximum, maximum, _MM_SHUFFLE(1, 1, 1, 1)));
        peak = _mm_cvtss_f32(maximum);
    } else {
        for (size_t i = 0; i < group; ++i) {
            float value = redwood_load(input, start + i, dtype).f;
            if (!isfinite(value)) {
                return false;
            }
            if (fabsf(value) > fabsf(peak)) {
                peak = value;
            }
            values[i] = value;
        }
    }
    if (peak == 0.0f) {
        *scale = 0.0f;
        memset(codes, 0, group);
        return true;
    }
    float step = fabsf(peak) / 127.0f;
    if (step > 65504.0f || (*scale = redwood_fp16(redwood_to_fp16(step))) == 0.0f) {
        return false;
    }
    float inverse = 1.0f / step;
    const __m256 multiplier = _mm256_set1_ps(inverse);
    const __m256 bias = _mm256_set1_ps(12582912.0f);
    const __m256i bias_bits = _mm256_castps_si256(bias);
    for (size_t i = 0; i < group; i += 8) {
        __m256 values8 = _mm256_loadu_ps(values + i);
        __m256 rounded = _mm256_add_ps(_mm256_mul_ps(values8, multiplier), bias);
        __m256i integers = _mm256_sub_epi32(_mm256_castps_si256(rounded), bias_bits);
        __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(integers), _mm256_extracti128_si256(integers, 1));
        _mm_storel_epi64((__m128i *)(codes + i), _mm_packs_epi16(words, words));
    }
    return true;
}

REDWOOD_AVX2 static inline RedwoodStatus packed_activation_row(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const PackedActivation *a = opaque;
    size_t group = a->width / a->groups;
    float *scales = a->scales + row * a->groups;
    int8_t *codes = a->codes + row * a->width;
    for (size_t g = 0; g < a->groups; ++g) {
        if (g % 4 == 0 && a->context->is_cancelled(a->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t start = g * group;
        if (!packed_activation_quantize(a->input, a->dtype, row * a->width + start,
                group, scales + g, codes + start)) {
            scales[0] = NAN;
            return REDWOOD_OK;
        }
    }
    return REDWOOD_OK;
}

static size_t packed_activation_space(size_t rows, size_t width, size_t columns) {
    size_t group = 32;
    if (width < group || columns < 16) {
        return 0;
    }
    if (rows > 1 && rows < 4) {
        rows = 1;
    }
    /* The compiler reserves scratch at the maximum shape. */
    size_t bounded_width = width < 65536 ? width : 65536;
    size_t groups = bounded_width / group;
    size_t row_bytes = groups * (group + sizeof(float));
    return rows > PACKED_ACTIVATION_MAX_BYTES / row_bytes
        ? PACKED_ACTIVATION_MAX_BYTES : rows * row_bytes;
}

REDWOOD_AVX2 static inline RedwoodStatus packed_activation_prepare(
    PackedActivation *a, void *workspace, const void *input, uint32_t input_dtype,
    size_t rows, size_t width, size_t groups, const RedwoodKernelContext *context
) {
    float *scales = workspace;
    int8_t *codes = (int8_t *)(scales + rows * groups);
    *a = (PackedActivation){input, context, scales, codes, width, groups, input_dtype};
    const RedwoodThreadPool *pool = context->thread_pool;
    return rows == 1 ? packed_activation_row(a, 0, 0)
                     : pool->run(pool->context, rows, packed_activation_row, a);
}

REDWOOD_AVX2 static inline __m256i packed_pair_products(__m256i weight, __m256i input) {
    // The activation codes fit in [-127, 127], so neither negation nor pair sums saturate.
    return _mm256_maddubs_epi16(_mm256_abs_epi8(weight), _mm256_sign_epi8(input, weight));
}

REDWOOD_AVX2 static inline __m256i packed_q8_weights(const uint8_t *low, uint32_t dtype) {
    if (dtype == REDWOOD_GRP_INT8) {
        return _mm256_loadu_si256((const __m256i *)low);
    }
    __m128i packed = _mm_loadu_si128((const __m128i *)low);
    __m256i codes = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
    codes = _mm256_and_si256(codes, _mm256_set1_epi8(15));
    return _mm256_sub_epi8(codes, _mm256_set1_epi8(8));
}

REDWOOD_AVX2 static inline float packed_sum_f32(__m256 sums) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(sums), _mm256_extractf128_ps(sums, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

REDWOOD_AVX2 static inline bool packed_activation_ready(const PackedActivation *a, size_t row) {
    return a->scales != NULL && !isnan(a->scales[row * a->groups]);
}

REDWOOD_AVX2 static inline RedwoodStatus packed_activation_dot(
    const PackedActivation *a, size_t first_row, size_t rows, const uint8_t *weight,
    uint32_t dtype, size_t outputs, size_t column,
    float sums[PACKED_ACTIVATION_TILE], bool *used
) {
    *used = false;
    for (size_t row = 0; row < rows; ++row) {
        if (!packed_activation_ready(a, first_row + row)) {
            return REDWOOD_OK;
        }
    }
    size_t total = outputs * a->groups;
    size_t block = column * a->groups;
    size_t low_size = dtype == REDWOOD_GRP_INT8 ? 32 : 16;
    const uint8_t *low = weight + block * low_size;
    const uint8_t *scales = weight + total * low_size + block * 2;
    const int8_t *codes = a->codes + first_row * a->width;
    const float *activation_scales = a->scales + first_row * a->groups;
    const __m256i ones = _mm256_set1_epi16(1);
    if (rows == 1 && dtype == REDWOOD_GRP_INT4) {
        __m256 total4 = _mm256_setzero_ps();
        size_t g = 0;
        for (; g + 8 <= a->groups; g += 8) {
            if (a->context->is_cancelled(a->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m128i bits = _mm_loadu_si128((const __m128i *)(scales + 2 * g));
            __m256i extended = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16);
            __m256i magnitude = _mm256_and_si256(extended, _mm256_set1_epi32(INT32_MAX));
            __m256i limit = _mm256_castps_si256(_mm256_set1_ps(0x1p40f));
            if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(magnitude, limit))) {
                return REDWOOD_OK;
            }
            __m256i products[4];
            for (size_t k = 0; k < 4; ++k) {
                const int8_t *x = codes + (g + 2 * k) * 32;
                __m256i a0 = _mm256_loadu_si256((const __m256i *)x);
                __m256i a1 = _mm256_loadu_si256((const __m256i *)(x + 32));
                __m256i packed = _mm256_loadu_si256((const __m256i *)(low + (g + 2 * k) * 16));
                __m256i lo = _mm256_and_si256(packed, _mm256_set1_epi8(15));
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), _mm256_set1_epi8(15));
                __m256i left = packed_pair_products(_mm256_sub_epi8(lo, _mm256_set1_epi8(8)),
                                                     _mm256_permute2x128_si256(a0, a1, 0x20));
                __m256i right = packed_pair_products(_mm256_sub_epi8(hi, _mm256_set1_epi8(8)),
                                                      _mm256_permute2x128_si256(a0, a1, 0x31));
                products[k] = _mm256_add_epi16(left, right);
            }
            __m256i ab = _mm256_hadd_epi16(products[0], products[1]);
            __m256i cd = _mm256_hadd_epi16(products[2], products[3]);
            __m256i raw = _mm256_hadd_epi32(_mm256_madd_epi16(ab, ones), _mm256_madd_epi16(cd, ones));
            __m256i dot = _mm256_permutevar8x32_epi32(raw, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            __m256 factors = _mm256_mul_ps(_mm256_castsi256_ps(extended), _mm256_loadu_ps(activation_scales + g));
            total4 = _mm256_add_ps(total4, _mm256_mul_ps(_mm256_cvtepi32_ps(dot), factors));
        }
        if (g < a->groups && a->context->is_cancelled(a->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (; g < a->groups; ++g) {
            uint16_t bits;
            memcpy(&bits, scales + g * 2, sizeof(bits));
            float scale = redwood_bf16(bits);
            if (!isfinite(scale) || fabsf(scale) > 0x1p40f) {
                return REDWOOD_OK;
            }
            __m256i w = packed_q8_weights(low + g * 16, REDWOOD_GRP_INT4);
            __m256i x = _mm256_loadu_si256((const __m256i *)(codes + g * 32));
            __m256i dots = _mm256_madd_epi16(packed_pair_products(w, x), ones);
            __m256 combined = _mm256_set1_ps(scale * activation_scales[g]);
            total4 = _mm256_add_ps(total4, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), combined));
        }
        sums[0] = packed_sum_f32(total4);
        *used = true;
        return REDWOOD_OK;
    }
    __m256 output[PACKED_ACTIVATION_TILE];
    for (size_t row = 0; row < rows; ++row) {
        output[row] = _mm256_setzero_ps();
    }
    for (size_t g = 0; g < a->groups; ++g) {
        if (g % 8 == 0 && a->context->is_cancelled(a->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        uint16_t bits;
        memcpy(&bits, scales + g * 2, sizeof(bits));
        float scale = redwood_bf16(bits);
        if (!isfinite(scale) || fabsf(scale) > 0x1p40f) {
            return REDWOOD_OK;
        }
        const uint8_t *l = low + g * low_size;
        __m256i products[PACKED_ACTIVATION_TILE];
        __m256i w = packed_q8_weights(l, dtype);
        for (size_t row = 0; row < rows; ++row) {
            const int8_t *x = codes + row * a->width + g * 32;
            __m256i pairs = packed_pair_products(w, _mm256_loadu_si256((const __m256i *)x));
            products[row] = _mm256_madd_epi16(pairs, ones);
        }
        for (size_t row = 0; row < rows; ++row) {
            float combined_scale = scale * activation_scales[row * a->groups + g];
            __m256 partial = _mm256_mul_ps(_mm256_cvtepi32_ps(products[row]), _mm256_set1_ps(combined_scale));
            output[row] = _mm256_add_ps(output[row], partial);
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        sums[row] = packed_sum_f32(output[row]);
    }
    *used = true;
    return REDWOOD_OK;
}

typedef struct {
    size_t tokens, width, hidden;
    uint32_t weight_dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    memset(inputs, 0, 4 * sizeof(*inputs));
    outputs[0] = *scratch = 0;
    if (p->tokens == 0) {
        return REDWOOD_OK;
    }
    if (p->width == 0 || p->hidden == 0 ||
        (p->weight_dtype != REDWOOD_GRP_INT4 && p->weight_dtype != REDWOOD_GRP_INT8) ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs) ||
        !redwood_packed_payload_size(p->hidden, p->width, p->weight_dtype, inputs + 1) ||
        !redwood_packed_payload_size(p->width, p->hidden, p->weight_dtype, inputs + 3) ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, outputs) ||
        !redwood_packed_payload_size(p->tokens, p->hidden, REDWOOD_FP32, scratch)) {
        return REDWOOD_ERROR;
    }
    size_t expand_space = packed_activation_space(p->tokens, p->width, p->hidden);
    size_t down_space = packed_activation_space(p->tokens, p->hidden, p->width);
    size_t activation_space = expand_space > down_space ? expand_space : down_space;
    if (*scratch > SIZE_MAX - activation_space) {
        return REDWOOD_ERROR;
    }
    *scratch += activation_space;
    inputs[2] = inputs[1];
    return REDWOOD_OK;
}

REDWOOD_AVX2 static inline float read_bf16(const uint8_t *data) {
    uint16_t bits;
    memcpy(&bits, data, sizeof(bits));
    return redwood_bf16(bits);
}

REDWOOD_AVX2 static inline __m256 decode8(
    const uint8_t *values, size_t total, size_t block, size_t offset, uint32_t dtype
) {
    __m256i mask = _mm256_set1_epi32(15);
    __m256i codes;
    size_t width = dtype == REDWOOD_GRP_INT8 ? 32 : 16;
    size_t scale_start = total * width;
    float scale = read_bf16(values + scale_start + block * 2);
    if (dtype == REDWOOD_GRP_INT8) {
        codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 32 + offset)));
    } else {
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 16 + offset % 16)));
        codes = _mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32((int)(offset / 16 * 4))), mask);
        codes = _mm256_sub_epi32(codes, _mm256_set1_epi32(8));
    }
    return _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(scale));
}

REDWOOD_AVX2 static inline __m256 load8(const void *input, size_t index, bool bf16_input) {
    if (!bf16_input) {
        return _mm256_loadu_ps((const float *)input + index);
    }
    __m128i bits = _mm_loadu_si128((const __m128i *)((const uint8_t *)input + index * sizeof(uint16_t)));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

REDWOOD_AVX2 static inline float sum8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

REDWOOD_AVX2 static RedwoodStatus accumulate(
    const void *input, const uint8_t *weight, size_t width, size_t outputs,
    size_t row, size_t rows, size_t column, uint32_t dtype, bool bf16_input,
    const RedwoodKernelContext *context, const PackedActivation *activation, float sums[4]
) {
    if (activation->scales != NULL) {
        bool used;
        RedwoodStatus status = packed_activation_dot(activation, row, rows, weight, dtype,
            outputs, column, sums, &used);
        if (status != REDWOOD_OK || used) {
            return status;
        }
    }
    size_t group = 32;
    size_t groups = width / group + (width % group != 0);
    size_t total = outputs * groups;
    size_t k = 0;
    for (size_t block = column * groups; k < width; ++block) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const size_t start = k;
        const size_t count = width - k < group ? width - k : group;
        const size_t end = k + count - count % 8;
        __m256 acc[4] = {
            _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()
        };
        for (; k < end; k += 8) {
            __m256 w = decode8(weight, total, block, k - start, dtype);
            for (size_t r = 0; r < rows; ++r) {
                __m256 x = load8(input, (row + r) * width + k, bf16_input);
                acc[r] = _mm256_add_ps(acc[r], _mm256_mul_ps(x, w));
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            sums[r] += sum8(acc[r]);
        }
        for (size_t limit = end + count % 8; k < limit; ++k) {
            float w = redwood_packed_read_float(weight, column * width + k, dtype, outputs, width);
            for (size_t r = 0; r < rows; ++r) {
                float x = redwood_load(input, (row + r) * width + k,
                    bf16_input ? REDWOOD_BF16 : REDWOOD_FP32).f;
                sums[r] += x * w;
            }
        }
    }
    return context->is_cancelled(context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_AVX2 static float activate(float x) {
    float e = expf(-fabsf(x));
    float sigmoid = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    return x * sigmoid;
}

typedef struct {
    const void *input;
    const void *weight;
    const void *gate;
    void *output;
    size_t tokens, width, outputs, columns;
    uint32_t dtype;
    bool hidden;
    const RedwoodKernelContext *context;
    PackedActivation activation;
} Task;

enum { Q4_ROWS = 16, Q4_COLUMNS = 32 };

typedef struct {
    int8_t codes[8][Q4_ROWS][4];
    int32_t correction[Q4_ROWS];
    float scale[Q4_ROWS];
} Q4Group;

typedef struct {
    const Task *task;
    const void *input;
    uint32_t input_dtype;
    size_t first, groups, columns;
    Q4Group *groups_data;
    const RedwoodKernelContext *context;
    atomic_bool fallback;
} Q4Panel;

REDWOOD_AVX2 static RedwoodStatus q4_pack(void *opaque, size_t block, size_t worker) {
    (void)worker;
    Q4Panel *panel = opaque;
    const RedwoodKernelContext *context = panel->context;
    Q4Group *data = panel->groups_data + block * panel->groups;
    for (size_t lane = 0; lane < Q4_ROWS; ++lane) {
        size_t row = block * Q4_ROWS + lane;
        for (size_t g = 0; g < panel->groups; ++g) {
            if (g % 4 == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            int8_t codes[32];
            size_t start = ((panel->first + row) * panel->groups + g) * 32;
            if (!packed_activation_quantize(panel->input, panel->input_dtype, start, 32,
                    &data[g].scale[lane], codes)) {
                atomic_store_explicit(&panel->fallback, true, memory_order_relaxed);
                return REDWOOD_OK;
            }
            int32_t sum = 0;
            for (size_t i = 0; i < 32; ++i) {
                sum += codes[i];
            }
            data[g].correction[lane] = 8 * sum;
            for (size_t k = 0; k < 8; ++k) {
                memcpy(data[g].codes[k][lane], codes + k * 4, 4);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static inline RedwoodStatus q4_pair(
    Q4Panel *panel, const Q4Group *data, const uint8_t *weights, size_t first, size_t second,
    float out[2][Q4_ROWS]
) {
    const RedwoodKernelContext *context = panel->context;
    const uint8_t *scales = weights + panel->columns * panel->groups * 16;
    __m256 total[2][Q4_ROWS / 8] = {0};
    for (size_t g = 0; g < panel->groups; ++g) {
        if (g % 8 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const size_t index[2] = {first * panel->groups + g, second * panel->groups + g};
        float scale[2];
        for (size_t c = 0; c < 2; ++c) {
            uint16_t bits;
            memcpy(&bits, scales + index[c] * 2, sizeof(bits));
            scale[c] = redwood_bf16(bits);
            if (!isfinite(scale[c]) || fabsf(scale[c]) > 0x1p40f) {
                atomic_store_explicit(&panel->fallback, true, memory_order_relaxed);
                return REDWOOD_OK;
            }
        }
        // Sixteen products per lane fit signed int16 (16 * 15 * 127).
        __m256i sums[2][Q4_ROWS / 8] = {0};
        for (size_t k = 0; k < 4; ++k) {
            for (size_t c = 0; c < 2; ++c) {
                int32_t word;
                memcpy(&word, weights + index[c] * 16 + 4 * k, sizeof(word));
                __m256i w = _mm256_set1_epi32(word);
                __m256i lo = _mm256_and_si256(w, _mm256_set1_epi8(15));
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), _mm256_set1_epi8(15));
                for (size_t lane = 0; lane < Q4_ROWS / 8; ++lane) {
                    __m256i x = _mm256_loadu_si256((const __m256i *)data[g].codes[k][lane * 8]);
                    __m256i y = _mm256_loadu_si256((const __m256i *)data[g].codes[k + 4][lane * 8]);
                    __m256i pairs = _mm256_add_epi16(_mm256_maddubs_epi16(lo, x), _mm256_maddubs_epi16(hi, y));
                    sums[c][lane] = _mm256_add_epi16(sums[c][lane], pairs);
                }
            }
        }
        for (size_t lane = 0; lane < Q4_ROWS / 8; ++lane) {
            __m256i correction = _mm256_loadu_si256((const __m256i *)(data[g].correction + lane * 8));
            for (size_t c = 0; c < 2; ++c) {
                __m256i dot = _mm256_sub_epi32(_mm256_madd_epi16(sums[c][lane], _mm256_set1_epi16(1)), correction);
                __m256 factors = _mm256_mul_ps(_mm256_set1_ps(scale[c]), _mm256_loadu_ps(data[g].scale + lane * 8));
                total[c][lane] = _mm256_add_ps(total[c][lane], _mm256_mul_ps(_mm256_cvtepi32_ps(dot), factors));
            }
        }
    }
    for (size_t c = 0; c < 2; ++c) {
        for (size_t lane = 0; lane < Q4_ROWS / 8; ++lane) {
            _mm256_storeu_ps(out[c] + lane * 8, total[c][lane]);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus q4_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    Q4Panel *panel = opaque;
    const Task *task = panel->task;
    size_t tiles = panel->columns / Q4_COLUMNS + (panel->columns % Q4_COLUMNS != 0);
    size_t block = tile / tiles;
    Q4Group *data = panel->groups_data + block * panel->groups;
    size_t row = panel->first + block * Q4_ROWS;
    size_t first = (tile % tiles) * Q4_COLUMNS;
    size_t end = panel->columns - first < Q4_COLUMNS ? panel->columns : first + Q4_COLUMNS;
    for (size_t column = first; column < end; column += 2) {
        size_t second = column + 1 < end ? column + 1 : column;
        float values[2][Q4_ROWS] = {0};
        RedwoodStatus status = q4_pair(panel, data, task->weight, column, second, values);
        if (status != REDWOOD_OK) {
            return status;
        }
        if (task->hidden) {
            float gate[2][Q4_ROWS] = {0};
            status = q4_pair(panel, data, task->gate, column, second, gate);
            if (status != REDWOOD_OK) {
                return status;
            }
            for (size_t c = 0; c <= second - column; ++c) {
                for (size_t r = 0; r < Q4_ROWS; ++r) {
                    size_t index = (row + r) * panel->columns + column + c;
                    ((float *)task->output)[index] = values[c][r] * activate(gate[c][r]);
                }
            }
            continue;
        }
        for (size_t c = 0; c <= second - column; ++c) {
            for (size_t r = 0; r < Q4_ROWS; ++r) {
                size_t index = (row + r) * panel->columns + column + c;
                redwood_store(task->output, index, REDWOOD_BF16, (RedwoodValue){.f = values[c][r]});
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus q4_prefill(
    const Task *task, void *workspace, size_t bytes, size_t *processed
) {
    size_t groups = task->width / 32;
    size_t capacity = bytes / sizeof(Q4Group) / groups * Q4_ROWS;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    Q4Panel panel = {task, task->input, task->hidden ? REDWOOD_BF16 : REDWOOD_FP32, 0, groups, task->outputs, workspace, task->context, false};
    while (capacity && task->tokens - *processed >= Q4_ROWS) {
        size_t rows = (task->tokens - *processed) / Q4_ROWS * Q4_ROWS;
        if (rows > capacity) {
            rows = capacity;
        }
        panel.first = *processed;
        RedwoodStatus status = pool->run(pool->context, rows / Q4_ROWS, q4_pack, &panel);
        if (status != REDWOOD_OK || atomic_load_explicit(&panel.fallback, memory_order_relaxed)) {
            return status;
        }
        size_t tiles = panel.columns / Q4_COLUMNS + (panel.columns % Q4_COLUMNS != 0);
        status = pool->run(pool->context, rows / Q4_ROWS * tiles, q4_project, &panel);
        if (status != REDWOOD_OK || atomic_load_explicit(&panel.fallback, memory_order_relaxed)) {
            return status;
        }
        *processed += rows;
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    size_t tiles = task->outputs / task->columns + (task->outputs % task->columns != 0);
    size_t row = tile / tiles * PACKED_ACTIVATION_TILE;
    size_t rows = task->tokens - row < PACKED_ACTIVATION_TILE ? task->tokens - row : PACKED_ACTIVATION_TILE;
    size_t first = tile % tiles * task->columns;
    size_t end = task->outputs - first < task->columns ? task->outputs : first + task->columns;
    for (size_t column = first; column < end; ++column) {
        float sums[4] = {0};
        RedwoodStatus status = accumulate(task->input, task->weight, task->width,
            task->outputs, row, rows, column, task->dtype, task->hidden, task->context, &task->activation, sums);
        if (status != REDWOOD_OK) {
            return status;
        }
        if (task->hidden) {
            float gate[4] = {0};
            status = accumulate(task->input, task->gate, task->width,
                task->outputs, row, rows, column, task->dtype, true, task->context, &task->activation, gate);
            if (status != REDWOOD_OK) {
                return status;
            }
            for (size_t r = 0; r < rows; ++r) {
                size_t index = (row + r) * task->outputs + column;
                ((float *)task->output)[index] = sums[r] * activate(gate[r]);
            }
            continue;
        }
        for (size_t r = 0; r < rows; ++r) {
            size_t index = (row + r) * task->outputs + column;
            redwood_store(task->output, index, REDWOOD_BF16, (RedwoodValue){.f = sums[r]});
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus run(const Task *task, void *workspace) {
    const RedwoodThreadPool *pool = task->context->thread_pool;
    if (pool->worker_count == 0) {
        return REDWOOD_ERROR;
    }
    size_t panel_rows = task->tokens;
    size_t groups = 0;
    size_t group = 32;
    if (workspace != NULL && (task->tokens == 1 || task->tokens >= PACKED_ACTIVATION_TILE) &&
        task->width >= group && task->width <= 65536 && task->width % group == 0 &&
        task->outputs >= 16) {
        size_t row_groups = task->width / group;
        size_t row_bytes = task->width + row_groups * sizeof(float);
        size_t space = packed_activation_space(task->tokens, task->width, task->outputs);
        size_t capacity = space / row_bytes;
        if (capacity < task->tokens) {
            capacity = capacity / PACKED_ACTIVATION_TILE * PACKED_ACTIVATION_TILE;
        }
        if (capacity != 0) {
            panel_rows = capacity;
            groups = row_groups;
        }
    }

    Task panel = *task;
    size_t columns = task->outputs / pool->worker_count / 4;
    columns = columns / 16 * 16;
    panel.columns = columns < 16 ? 16 : columns;
    size_t tiles = task->outputs / panel.columns + (task->outputs % panel.columns != 0);
    uint32_t input_dtype = task->hidden ? REDWOOD_BF16 : REDWOOD_FP32;
    size_t input_stride = task->width * redwood_itemsize(input_dtype);
    size_t output_stride = task->outputs * redwood_itemsize(task->hidden ? REDWOOD_FP32 : REDWOOD_BF16);
    size_t processed = 0;
    if (groups && task->dtype == REDWOOD_GRP_INT4 && task->tokens >= Q4_ROWS) {
        size_t space = packed_activation_space(task->tokens, task->width, task->outputs);
        RedwoodStatus status = q4_prefill(task, workspace, space, &processed);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    for (size_t first = processed; first < task->tokens; first += panel.tokens) {
        size_t remaining = task->tokens - first;
        panel.tokens = remaining < panel_rows ? remaining : panel_rows;
        panel.input = (const uint8_t *)task->input + first * input_stride;
        panel.output = (uint8_t *)task->output + first * output_stride;
        if (groups != 0) {
            RedwoodStatus status = packed_activation_prepare(&panel.activation, workspace, panel.input,
                input_dtype, panel.tokens, panel.width, groups, panel.context);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        size_t rows = panel.tokens / PACKED_ACTIVATION_TILE + (panel.tokens % PACKED_ACTIVATION_TILE != 0);
        size_t jobs = rows * tiles;
        RedwoodStatus status = jobs == 1 ? project(&panel, 0, 0) : pool->run(pool->context, jobs, project, &panel);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 REDWOOD_KERNEL RedwoodStatus redwood_x86_packed_grouped_ffn_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_sizes[4], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, input_sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || output_size == 0) {
        return status;
    }
    const Parameters *p = parameters;
    size_t hidden_bytes = p->tokens * p->hidden * sizeof(float);
    void *activation_workspace = (uint8_t *)scratch + hidden_bytes;
    Task expand = {
        .input = inputs[0], .weight = inputs[1], .gate = inputs[2], .output = scratch,
        .tokens = p->tokens, .width = p->width, .outputs = p->hidden,
        .dtype = p->weight_dtype,
        .hidden = true, .context = context
    };
    status = run(&expand, activation_workspace);
    if (status != REDWOOD_OK) {
        return status;
    }
    Task down = {
        .input = scratch, .weight = inputs[3], .output = outputs[0],
        .tokens = p->tokens, .width = p->hidden, .outputs = p->width,
        .dtype = p->weight_dtype,
        .context = context
    };
    return run(&down, activation_workspace);
}

REDWOOD_KERNEL const char *redwood_x86_packed_grouped_ffn_bf16_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product, _storage_shape\n"
           "physical_inputs = ('x', 'up', 'gate', 'down')\n"
           "def bind(c):\n"
           "    x, up, gate, down = (c.inputs[name] for name in physical_inputs)\n"
           "    output = c.outputs[0]\n"
           "    if not x.shape or x.dtype != 'bf16' or output.dtype != 'bf16' or output.shape != x.shape:\n"
           "        raise ValueError('requires matching BF16 input and output')\n"
           "    for tensor in (x, up, gate, down, output):\n"
           "        stride = _contiguous_strides(tensor.shape)\n"
           "        if (tensor.strides or stride) != stride:\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if up.dtype not in {'grp_int4', 'grp_int8'} or gate.dtype != up.dtype or down.dtype != up.dtype:\n"
           "        raise ValueError('requires Q4 or Q8 weights of a shared format')\n"
           "    if any(len(v.shape) != 2 or _storage_shape(v) != v.shape for v in (up, gate, down)):\n"
           "        raise ValueError('requires complete packed matrices')\n"
           "    hidden, width = up.shape\n"
           "    if up.shape != gate.shape or down.shape != (width, hidden) or x.shape[-1] != width:\n"
           "        raise ValueError('incompatible FFN dimensions')\n"
           "    if width.value is None or hidden.value is None or not width.value or not hidden.value:\n"
           "        raise ValueError('requires fixed nonempty feature widths')\n"
           "    return dict(tokens=_product(x.shape[:-1]), width=width, hidden=hidden, weight_dtype=_DTYPE_IDS[up.dtype])\n"
           "def pattern(x: Tensor, up: Tensor, down: Tensor, gate: Tensor, *, activation, "
           "up_bias=None, gate_bias=None, down_bias=None, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    if activation is not Silu or dtype != 'bf16' or any(b is not None for b in (up_bias, gate_bias, down_bias)):\n"
           "        raise ValueError('requires an unbiased BF16 SwiGLU cast')\n"
           "    return (Cast(FFN(x, up=up, gate=gate, down=down), 'bf16'),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_packed_grouped_ffn_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"hidden", "size_t", offsetof(Parameters, hidden), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 4, 1,
        requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_packed_grouped_ffn_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &caps;
}
