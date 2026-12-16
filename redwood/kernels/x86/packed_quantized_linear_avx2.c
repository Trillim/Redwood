#include "common.h"
#include <immintrin.h>
#include <math.h>

#define PACKED_TARGET __attribute__((target("avx2")))

enum {
    PACKED_ROWS = 4,
    PACKED_PREFILL_ROWS = 8,
    INT6_ROWS = 16,
    INTERLEAVED_ROWS = 32,
    INTERLEAVED_BYTES = 32 + sizeof(int32_t),
    PACKED_COLUMNS = 16,
    PACKED_SUM_MAX_BYTES = 2 * 1024 * 1024,
};

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype;
} Parameters;

typedef struct {
    size_t width, values, scales, high, subscales;
} Layout;

typedef struct {
    const uint8_t *values, *high;
    const int8_t *subscales;
    uint32_t dtype;
} Block;

typedef struct {
    void *output;
    const int8_t *input;
    const uint8_t *values, *scales, *high;
    const int8_t *subscales;
    const float *activation_scales;
    int16_t *activation_sums;
    const Parameters *p;
    const Layout *layout;
    size_t groups, columns, column_tiles, rows_per_tile;
    const RedwoodKernelContext *context;
} Task;

static bool centered_codes(uint32_t dtype) {
    return dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5;
}

static size_t int6_group_bytes(size_t tokens) {
    return 16 * sizeof(int16_t) + (tokens >= INT6_ROWS ? 256 : 0);
}

static size_t activation_space(size_t tokens, size_t groups, uint32_t dtype) {
    if (!tokens || (!centered_codes(dtype) && dtype != REDWOOD_DUBGRP_INT6)) {
        return 0;
    }
    size_t bytes = dtype == REDWOOD_DUBGRP_INT6 ? int6_group_bytes(tokens) : INTERLEAVED_BYTES;
    if (groups > PACKED_SUM_MAX_BYTES / bytes) return PACKED_SUM_MAX_BYTES;
    size_t row_bytes = groups * bytes;
    return tokens > PACKED_SUM_MAX_BYTES / row_bytes ? PACKED_SUM_MAX_BYTES : tokens * row_bytes;
}

static const Layout *packed_layout(uint32_t dtype) {
    static const Layout layouts[] = {
        [REDWOOD_GRP_INT4 - REDWOOD_GRP_INT4] = {32, 16, 2, 0, 0},
        [REDWOOD_GRP_INT5 - REDWOOD_GRP_INT4] = {32, 16, 2, 4, 0},
        [REDWOOD_DUBGRP_INT6 - REDWOOD_GRP_INT4] = {256, 128, 2, 64, 16},
        [REDWOOD_GRP_BINARY - REDWOOD_GRP_INT4] = {128, 16, 2, 0, 0},
        [REDWOOD_GRP_TERNARY - REDWOOD_GRP_INT4] = {128, 32, 2, 0, 0},
        [REDWOOD_MXFP4 - REDWOOD_GRP_INT4] = {32, 16, 1, 0, 0},
    };
    return dtype >= REDWOOD_GRP_INT4 && dtype <= REDWOOD_MXFP4 ? &layouts[dtype - REDWOOD_GRP_INT4] : NULL;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    const Layout *layout = packed_layout(p->weight_dtype);
    if (!layout || !redwood_float(p->output_dtype) || !p->width) {
        return REDWOOD_ERROR;
    }
    size_t bytes = redwood_itemsize(p->output_dtype);
    size_t groups = p->width / layout->width + (p->width % layout->width != 0);
    size_t record = layout->values + layout->scales + layout->high + layout->subscales;
    if (groups > SIZE_MAX / record || p->outputs > SIZE_MAX / (groups * record) ||
        p->tokens > SIZE_MAX / p->width || p->tokens > SIZE_MAX / sizeof(float) ||
        (p->outputs && p->tokens > SIZE_MAX / bytes / p->outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->outputs * groups * record;
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * bytes;
    *scratch = activation_space(p->tokens, groups, p->weight_dtype);
    return REDWOOD_OK;
}

static float weight_scale(const Task *task, size_t block) {
    if (task->p->weight_dtype == REDWOOD_MXFP4) {
        uint8_t exponent = task->scales[block];
        if (exponent == 255) {
            return NAN;
        }
        // Integer E2M1 codes represent twice the value, so halve the E8M0 scale.
        uint32_t bits = exponent <= 1 ? UINT32_C(0x00200000) << exponent : (uint32_t)(exponent - 1) << 23;
        float value;
        memcpy(&value, &bits, sizeof(value));
        return value;
    }
    uint16_t bits;
    memcpy(&bits, task->scales + block * 2, sizeof(bits));
    return redwood_bf16(bits);
}

static PACKED_TARGET __m256i expand_bits(const uint8_t *data, __m128i mask) {
    int32_t word;
    memcpy(&word, data, sizeof(word));
    const __m256i shuffle = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
    );
    __m256i spread = _mm256_shuffle_epi8(_mm256_set1_epi32(word), shuffle);
    __m256i bits = _mm256_broadcastsi128_si256(mask);
    return _mm256_cmpeq_epi8(_mm256_and_si256(spread, bits), bits);
}

static PACKED_TARGET int32_t sum_lanes(__m256i value) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

static bool interleaved_decode(const Task *task) {
    return task->activation_sums && centered_codes(task->p->weight_dtype) && task->p->tokens == 1 && task->groups >= 8 &&
           task->groups <= PACKED_SUM_MAX_BYTES / INTERLEAVED_BYTES;
}

static PACKED_TARGET RedwoodStatus prepare_int6(const Task *task, const int8_t *input, size_t row) {
    // Negate each 16-element sum so adding the correction centers unsigned INT6 codes.
    int16_t *sums = task->activation_sums + row * task->groups * 16;
    if (task->p->width % 256 != 0) {
        memset(sums + (task->groups - 1) * 16, 0, 16 * sizeof(int16_t));
    }
    for (size_t k = 0; k < task->p->width; k += 32) {
        if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256i x = _mm256_loadu_si256((const __m256i *)(input + k));
        __m256i pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), x);
        __m256i sum = _mm256_madd_epi16(pairs, _mm256_set1_epi16(-1));
        sum = _mm256_hadd_epi32(sum, sum);
        sum = _mm256_hadd_epi32(sum, sum);
        sums[k / 16] = (int16_t)_mm256_extract_epi32(sum, 0);
        sums[k / 16 + 1] = (int16_t)_mm256_extract_epi32(sum, 4);
    }
    size_t first = row - row % INT6_ROWS;
    if (row % 2 == 0 && task->p->tokens - first >= INT6_ROWS) {
        size_t width = task->p->width;
        int8_t *packed = (int8_t *)(task->activation_sums + task->p->tokens * task->groups * 16);
        // Interleave row pairs in 8-byte chunks within each 16-element subgroup.
        packed += first * width + (row - first) * 32;
        for (size_t k = 0; k < width; k += 32) {
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256i a = _mm256_loadu_si256((const __m256i *)(input + k));
            __m256i b = _mm256_loadu_si256((const __m256i *)(input + k + width));
            _mm256_storeu_si256((__m256i *)(packed + k * INT6_ROWS), _mm256_unpacklo_epi64(a, b));
            _mm256_storeu_si256((__m256i *)(packed + k * INT6_ROWS + 32), _mm256_unpackhi_epi64(a, b));
        }
    }
    return REDWOOD_OK;
}

static PACKED_TARGET RedwoodStatus sum_activation(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const int8_t *input = task->input + row * task->p->width;
    if (task->p->weight_dtype == REDWOOD_DUBGRP_INT6) {
        return prepare_int6(task, input, row);
    }
    int16_t *sums = task->activation_sums + row * task->groups;
    size_t lane = row % INTERLEAVED_ROWS;
    const __m256i bytes = _mm256_set1_epi8(1);
    const __m256i words = _mm256_set1_epi16(1);
    size_t g = 0;
    if (interleaved_decode(task)) {
        // Pair adjacent groups by nibble position and sum each group for the zero-point correction.
        int8_t *reordered = (int8_t *)(sums + task->groups);
        for (; g + 8 <= task->groups; g += 8) {
            if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256i pairs[4];
            for (size_t j = 0; j < 4; ++j) {
                const int8_t *in = input + g * 32 + j * 64;
                int8_t *out = reordered + g * 32 + j * 64;
                __m256i a = _mm256_loadu_si256((const __m256i *)in);
                __m256i b = _mm256_loadu_si256((const __m256i *)(in + 32));
                __m256i lo = _mm256_permute2x128_si256(a, b, 0x20);
                __m256i hi = _mm256_permute2x128_si256(a, b, 0x31);
                _mm256_storeu_si256((__m256i *)out, lo);
                _mm256_storeu_si256((__m256i *)(out + 32), hi);
                pairs[j] = _mm256_add_epi16(_mm256_maddubs_epi16(bytes, lo), _mm256_maddubs_epi16(bytes, hi));
            }
            __m256i ab = _mm256_hadd_epi16(pairs[0], pairs[1]);
            __m256i cd = _mm256_hadd_epi16(pairs[2], pairs[3]);
            __m256i sum = _mm256_madd_epi16(_mm256_hadd_epi16(ab, cd), words);
            __m128i lo = _mm256_castsi256_si128(sum);
            __m128i hi = _mm256_extracti128_si256(sum, 1);
            __m128i packed = _mm_packs_epi32(_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi));
            _mm_storeu_si128((__m128i *)(sums + g), packed);
        }
    }
    for (; g < task->groups; ++g) {
        if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256i x = _mm256_loadu_si256((const __m256i *)(input + g * 32));
        __m256i pairs = _mm256_maddubs_epi16(bytes, x);
        int32_t sum = sum_lanes(_mm256_madd_epi16(pairs, words));
        if (task->rows_per_tile == INTERLEAVED_ROWS) {
            // Each vector holds four consecutive activations from each of eight rows.
            size_t base = (row - lane) * task->groups + g * INTERLEAVED_ROWS;
            int8_t *panel = (int8_t *)task->activation_sums + base * INTERLEAVED_BYTES;
            for (size_t k = 0; k < 8; ++k) {
                memcpy(panel + (k * INTERLEAVED_ROWS + lane) * 4, input + g * 32 + k * 4, 4);
            }
            int32_t offset = sum * (task->p->weight_dtype == REDWOOD_GRP_INT4 ? 8 : 16);
            memcpy(panel + INTERLEAVED_ROWS * 32 + lane * sizeof(offset), &offset, sizeof(offset));
        } else {
            sums[g] = (int16_t)sum;
        }
    }
    return REDWOOD_OK;
}

static PACKED_TARGET __m256i unpack_q4_q5(const Block *block) {
    const __m128i mask = _mm_set1_epi8(15);
    __m128i packed = _mm_loadu_si128((const __m128i *)block->values);
    __m256i codes = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), _mm_and_si128(packed, mask));
    if (block->dtype == REDWOOD_GRP_INT5) {
        __m128i bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
        __m256i high = _mm256_and_si256(expand_bits(block->high, bits), _mm256_set1_epi8(16));
        codes = _mm256_or_si256(codes, high);
    }
    return codes;
}

static PACKED_TARGET void packed_centered_dot(
    const Block *block, const int8_t *input, size_t stride, const int16_t *activation_sums,
    size_t groups, size_t rows, int32_t *sums
) {
    int center = block->dtype == REDWOOD_GRP_INT4 ? 8 : 16;
    __m256i weight = unpack_q4_q5(block);
    const __m256i ones = _mm256_set1_epi16(1);
    for (size_t row = 0; row < rows; ++row) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(input + row * stride));
        __m256i pairs = _mm256_maddubs_epi16(weight, x);
        sums[row] = sum_lanes(_mm256_madd_epi16(pairs, ones)) - center * activation_sums[row * groups];
    }
}

static PACKED_TARGET bool packed_dot(const Block *block, const int8_t *input, size_t stride, size_t rows,
                                     size_t count, const int8_t *tail, int32_t *sums) {
    const uint8_t *values = block->values;
    __m256i acc[PACKED_ROWS] = {0};
    const __m256i nibbles = _mm256_set1_epi8(15);
    const __m256i two_bits = _mm256_set1_epi8(3);
    const __m256i one = _mm256_set1_epi8(1);
    for (size_t k = 0; k < count; k += 32) {
        size_t valid = count - k;
        __m256i weight;
        __m256i subscale = _mm256_set1_epi16(1);
        switch (block->dtype) {
        case REDWOOD_GRP_BINARY: {
            __m128i mask = _mm_setr_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
            weight = _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_or_si256(expand_bits(values + k / 8, mask), one));
            break;
        }
        case REDWOOD_GRP_TERNARY: {
            __m256i packed = _mm256_loadu_si256((const __m256i *)values);
            __m256i codes = _mm256_and_si256(_mm256_srli_epi16(packed, 6 - (int)(k / 32) * 2), two_bits);
            uint32_t invalid = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(codes, two_bits));
            if (valid < 32) {
                invalid &= (UINT32_C(1) << valid) - 1;
            }
            if (invalid) {
                return false;
            }
            weight = _mm256_sub_epi8(codes, one);
            break;
        }
        case REDWOOD_GRP_INT4:
        case REDWOOD_GRP_INT5: {
            int center = block->dtype == REDWOOD_GRP_INT4 ? 8 : 16;
            weight = _mm256_sub_epi8(unpack_q4_q5(block), _mm256_set1_epi8((char)center));
            break;
        }
        case REDWOOD_MXFP4: {
            const __m128i mask = _mm_set1_epi8(15);
            __m128i packed = _mm_loadu_si128((const __m128i *)values);
            __m128i lo = _mm_and_si128(packed, mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
            __m128i palette = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
            __m256i codes = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            weight = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(palette), codes);
            break;
        }
        case REDWOOD_DUBGRP_INT6: {
            size_t half = k / 128;
            size_t lane = k % 128 / 32;
            __m256i packed = _mm256_loadu_si256((const __m256i *)(values + half * 64 + lane / 2 * 32));
            __m256i high = _mm256_loadu_si256((const __m256i *)(block->high + half * 32));
            __m256i low = _mm256_and_si256(_mm256_srli_epi16(packed, (int)(lane % 2) * 4), nibbles);
            high = _mm256_and_si256(_mm256_srli_epi16(high, (int)lane * 2), two_bits);
            weight = _mm256_sub_epi8(_mm256_or_si256(low, _mm256_slli_epi16(high, 4)), _mm256_set1_epi8(32));
            subscale = _mm256_set_m128i(_mm_set1_epi16(block->subscales[k / 16 + 1]),
                                      _mm_set1_epi16(block->subscales[k / 16]));
            break;
        }
        default:
            return false;
        }
        const int8_t *codes = valid < 32 ? tail : input + k;
        size_t step = valid < 32 ? 32 : stride;
        for (size_t row = 0; row < rows; ++row) {
            __m256i x = _mm256_loadu_si256((const __m256i *)(codes + row * step));
            // Magnitudes are unsigned, so -128 stays exact. Weight products fit in 16-bit pairs.
            __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(weight, x));
            acc[row] = _mm256_add_epi32(acc[row], _mm256_madd_epi16(pairs, subscale));
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        sums[row] = sum_lanes(acc[row]);
    }
    return true;
}

static inline __attribute__((always_inline)) PACKED_TARGET RedwoodStatus centered_prefill(
    const Task *task, size_t row, size_t first, size_t end, uint32_t dtype
) {
    const Parameters *p = task->p;
    enum { n = INTERLEAVED_ROWS / 8 };
    const int8_t *x = (int8_t *)task->activation_sums + row * task->groups * INTERLEAVED_BYTES;
    for (size_t column = first; column < end; ++column) {
        __m256 total[n] = {0};
        for (size_t g = 0; g < task->groups; ++g) {
            if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t i = column * task->groups + g;
            Block block = {task->values + i * 16, task->high + i * (dtype == REDWOOD_GRP_INT4 ? 0 : 4), NULL, dtype};
            __m256i w = unpack_q4_q5(&block);
            const __m256i *panel = (const __m256i *)(x + g * INTERLEAVED_ROWS * INTERLEAVED_BYTES);
            // Each int16 lane holds at most eight products, even for Q5 and -128.
            __m256i sums[n] = {0};
            for (size_t h = 0; h < 2; ++h) {
                __m256i pair[n] = {0};
                for (size_t k = h * 4; k < h * 4 + 4; ++k) {
                    __m256i weight = _mm256_permutevar8x32_epi32(w, _mm256_set1_epi32(k));
                    for (size_t r = 0; r < n; ++r) {
                        __m256i a = _mm256_loadu_si256(panel + k * n + r);
                        pair[r] = _mm256_add_epi16(pair[r], _mm256_maddubs_epi16(weight, a));
                    }
                }
                for (size_t r = 0; r < n; ++r) {
                    sums[r] = _mm256_add_epi32(sums[r], _mm256_madd_epi16(pair[r], _mm256_set1_epi16(1)));
                }
            }
            __m256 scale = _mm256_set1_ps(weight_scale(task, i));
            for (size_t r = 0; r < n; ++r) {
                __m256i offset = _mm256_loadu_si256(panel + 8 * n + r);
                __m256 dot = _mm256_cvtepi32_ps(_mm256_sub_epi32(sums[r], offset));
                total[r] = _mm256_add_ps(total[r], _mm256_mul_ps(scale, dot));
            }
        }
        for (size_t r = 0; r < n; ++r) {
            float result[8];
            _mm256_storeu_ps(result, _mm256_div_ps(total[r], _mm256_loadu_ps(task->activation_scales + row + 8 * r)));
            for (size_t j = 0; j < 8; ++j) {
                redwood_store(task->output, (row + r * 8 + j) * p->outputs + column, p->output_dtype, (RedwoodValue){.f = result[j]});
            }
        }
    }
    return REDWOOD_OK;
}

static PACKED_TARGET __m256i fifth_bits(__m256i high, __m256i indices) {
    __m128i bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    __m256i mask = _mm256_broadcastsi128_si256(bits);
    __m256i spread = _mm256_shuffle_epi8(high, indices);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(spread, mask), mask), _mm256_set1_epi8(16));
}

static inline __attribute__((always_inline)) PACKED_TARGET RedwoodStatus centered_decode(
    const Task *task, size_t first, size_t end, uint32_t dtype
) {
    const Parameters *p = task->p;
    const int16_t *sums = task->activation_sums;
    const int8_t *x = (const int8_t *)(sums + task->groups);
    for (size_t column = first; column < end; ++column) {
        float total = 0;
        size_t g = 0;
        while (g + 8 <= task->groups) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t limit = task->groups - g > 128 ? g + 128 : task->groups;
            for (; g + 8 <= limit; g += 8) {
                size_t i = column * task->groups + g;
                __m256i pairs[4];
                const __m256i mask = _mm256_set1_epi8(15);
                for (size_t r = 0; r < 4; ++r) {
                    __m256i packed = _mm256_loadu_si256((const __m256i *)(task->values + i * 16 + r * 32));
                    __m256i lo = _mm256_and_si256(packed, mask);
                    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
                    if (dtype == REDWOOD_GRP_INT5) {
                        __m256i high = _mm256_broadcastq_epi64(
                            _mm_loadl_epi64((const __m128i *)(task->high + i * 4 + r * 8)));
                        const __m256i indices = _mm256_setr_epi8(
                            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                            4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5);
                        lo = _mm256_or_si256(lo, fifth_bits(high, indices));
                        hi = _mm256_or_si256(hi, fifth_bits(high, _mm256_add_epi8(indices, _mm256_set1_epi8(2))));
                    }
                    const int8_t *a = x + g * 32 + r * 64;
                    __m256i a0 = _mm256_loadu_si256((const __m256i *)a);
                    __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + 32));
                    pairs[r] = _mm256_add_epi16(_mm256_maddubs_epi16(lo, a0), _mm256_maddubs_epi16(hi, a1));
                }
                // Widen after eight products to keep even 31 * -128 exact.
                __m256i ab = _mm256_hadd_epi16(pairs[0], pairs[1]);
                __m256i cd = _mm256_hadd_epi16(pairs[2], pairs[3]);
                __m256i ones = _mm256_set1_epi16(1);
                __m256i raw = _mm256_hadd_epi32(_mm256_madd_epi16(ab, ones), _mm256_madd_epi16(cd, ones));
                __m256i dot = _mm256_permutevar8x32_epi32(raw, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                __m256i sum = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(sums + g)));
                __m256i offset = _mm256_slli_epi32(sum, dtype == REDWOOD_GRP_INT4 ? 3 : 4);
                __m256i scale = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(task->scales + i * 2)));
                __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(scale, 16));
                // Preserve scalar accumulation order across independently scaled groups.
                float products[8];
                _mm256_storeu_ps(products, _mm256_mul_ps(f, _mm256_cvtepi32_ps(_mm256_sub_epi32(dot, offset))));
                for (size_t r = 0; r < 8; ++r) {
                    total += products[r];
                }
            }
        }
        for (; g < task->groups; ++g) {
            if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t i = column * task->groups + g;
            Block block = {task->values + i * 16, task->high + i * (dtype == REDWOOD_GRP_INT4 ? 0 : 4), NULL, dtype};
            int32_t dot;
            packed_centered_dot(&block, task->input + g * 32, p->width, sums + g, task->groups, 1, &dot);
            total += (float)dot * weight_scale(task, i);
        }
        RedwoodValue result = {.f = total / task->activation_scales[0]};
        redwood_store(task->output, column, p->output_dtype, result);
    }
    return REDWOOD_OK;
}

static PACKED_TARGET inline void int6_dot(
    const Block *block, const int8_t *input, size_t stride, size_t groups, size_t count,
    size_t rows, const int16_t *activation_sums, int32_t *sums
) {
    __m256i acc[INT6_ROWS] = {0};
    __m256i subscales = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)block->subscales));
    __m256i correction = _mm256_slli_epi16(subscales, 5);
    for (size_t r = 0; r < rows; ++r) {
        __m256i act = _mm256_loadu_si256((const __m256i *)(activation_sums + r * groups * 16));
        acc[r] = _mm256_madd_epi16(act, correction);
    }
    if (rows == INT6_ROWS) {
        for (size_t i = 0; i < INT6_ROWS / 2; ++i) {
            acc[i] = _mm256_hadd_epi32(acc[i * 2], acc[i * 2 + 1]);
        }
    }
    const __m256i nibble = _mm256_set1_epi8(15);
    const __m256i upper = _mm256_set1_epi8(48);
    for (size_t half = 0; half * 128 < count; ++half) {
        __m256i sub = half ? _mm256_permute2x128_si256(subscales, subscales, 0x11)
                           : _mm256_permute2x128_si256(subscales, subscales, 0x00);
        __m256i a = _mm256_loadu_si256((const __m256i *)(block->values + half * 64));
        __m256i b = _mm256_loadu_si256((const __m256i *)(block->values + half * 64 + 32));
        __m256i hi = _mm256_loadu_si256((const __m256i *)(block->high + half * 32));
        __m256i weights[4] = {
            _mm256_or_si256(_mm256_and_si256(a, nibble), _mm256_and_si256(_mm256_slli_epi16(hi, 4), upper)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), nibble), _mm256_and_si256(_mm256_slli_epi16(hi, 2), upper)),
            _mm256_or_si256(_mm256_and_si256(b, nibble), _mm256_and_si256(hi, upper)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), nibble), _mm256_and_si256(_mm256_srli_epi16(hi, 2), upper)),
        };
        for (size_t lane = 0; lane < 4 && half * 128 + lane * 32 < count; ++lane) {
            __m256i indices = _mm256_set_m128i(_mm_set1_epi16(0x0302), _mm_set1_epi16(0x0100));
            __m256i mask = _mm256_add_epi8(indices, _mm256_set1_epi8((char)(lane * 4)));
            __m256i scale = _mm256_shuffle_epi8(sub, mask);
            size_t k = half * 128 + lane * 32;
            if (rows == INT6_ROWS) {
                const int8_t *x = input + k * INT6_ROWS;
                __m256i lo = _mm256_unpacklo_epi64(weights[lane], weights[lane]);
                __m256i hi = _mm256_unpackhi_epi64(weights[lane], weights[lane]);
                for (size_t i = 0; i < INT6_ROWS / 2; ++i) {
                    __m256i a = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(x + i * 64)));
                    __m256i b = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(x + i * 64 + 32)));
                    // Four products still fit in int16, even at 4 * 63 * -128.
                    __m256i products = _mm256_add_epi16(a, b);
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(products, scale));
                }
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    __m256i codes = _mm256_loadu_si256((const __m256i *)(input + k + r * stride));
                    __m256i pairs = _mm256_maddubs_epi16(weights[lane], codes);
                    acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(pairs, scale));
                }
            }
        }
    }
    if (rows == INT6_ROWS) {
        for (size_t i = 0; i < INT6_ROWS / 2; i += 4) {
            __m256i a = _mm256_hadd_epi32(acc[i], acc[i + 1]);
            __m256i b = _mm256_hadd_epi32(acc[i + 2], acc[i + 3]);
            __m256i lo = _mm256_permute2x128_si256(a, b, 0x20);
            __m256i hi = _mm256_permute2x128_si256(a, b, 0x31);
            _mm256_storeu_si256((__m256i *)(sums + i * 2), _mm256_add_epi32(lo, hi));
        }
        return;
    }
    for (size_t r = 0; r < rows; ++r) {
        sums[r] = sum_lanes(acc[r]);
    }
}

static PACKED_TARGET RedwoodStatus int6_decode(const Task *task, size_t first, size_t end) {
    const Parameters *p = task->p;
    for (size_t column = first; column < end; ++column) {
        float total = 0;
        for (size_t start = 0; start < task->groups; start += 16) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t limit = task->groups - start < 16 ? task->groups : start + 16;
            for (size_t g = start; g < limit; ++g) {
                size_t i = column * task->groups + g;
                Block block = {task->values + i * 128, task->high + i * 64, task->subscales + i * 16, REDWOOD_DUBGRP_INT6};
                int32_t dot;
                int6_dot(&block, task->input + g * 256, 0, 0, 256, 1, task->activation_sums + g * 16, &dot);
                uint16_t scale;
                memcpy(&scale, task->scales + i * 2, sizeof(scale));
                total += (float)dot * redwood_bf16(scale);
            }
        }
        RedwoodValue result = {.f = total / task->activation_scales[0]};
        redwood_store(task->output, column, p->output_dtype, result);
    }
    return REDWOOD_OK;
}

static PACKED_TARGET RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const Layout *layout = task->layout;
    size_t row = tile / task->column_tiles * task->rows_per_tile;
    size_t rows = p->tokens - row < task->rows_per_tile ? p->tokens - row : task->rows_per_tile;
    size_t first = tile % task->column_tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    if (rows == INTERLEAVED_ROWS) {
        return p->weight_dtype == REDWOOD_GRP_INT4
            ? centered_prefill(task, row, first, end, REDWOOD_GRP_INT4)
            : centered_prefill(task, row, first, end, REDWOOD_GRP_INT5);
    }
    if (task->activation_sums && p->weight_dtype == REDWOOD_DUBGRP_INT6 && p->tokens == 1 && p->width % 256 == 0) {
        return int6_decode(task, first, end);
    }
    if (interleaved_decode(task)) {
        return p->weight_dtype == REDWOOD_GRP_INT4
            ? centered_decode(task, first, end, REDWOOD_GRP_INT4)
            : centered_decode(task, first, end, REDWOOD_GRP_INT5);
    }
    int8_t tail[PACKED_ROWS * 32];
    size_t remainder = p->width % 32;
    if (remainder != 0) {
        memset(tail, 0, sizeof(tail));
        for (size_t r = 0; r < rows; ++r) {
            memcpy(tail + r * 32, task->input + (row + r + 1) * p->width - remainder, remainder);
        }
    }
    for (size_t column = first; column < end; ++column) {
        float totals[INT6_ROWS] = {0};
        for (size_t g = 0; g < task->groups; ++g) {
            size_t k = g * layout->width;
            if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = p->width - k < layout->width ? p->width - k : layout->width;
            size_t index = column * task->groups + g;
            Block block = {
                task->values + index * layout->values,
                task->high + index * layout->high,
                task->subscales + index * layout->subscales,
                p->weight_dtype,
            };
            int32_t sums[INT6_ROWS];
            const int8_t *input = task->input + row * p->width + k;
            if (task->activation_sums && p->weight_dtype == REDWOOD_DUBGRP_INT6) {
                const int16_t *act = task->activation_sums + (row * task->groups + g) * 16;
                if (rows == INT6_ROWS) {
                    const int8_t *packed = (const int8_t *)(task->activation_sums + p->tokens * task->groups * 16);
                    int6_dot(&block, packed + row * p->width + k * INT6_ROWS, p->width, task->groups, count, INT6_ROWS, act, sums);
                } else if (rows == 1) {
                    if (count == 256) {
                        int6_dot(&block, input, p->width, task->groups, 256, 1, act, sums);
                    } else {
                        int6_dot(&block, input, p->width, task->groups, count, 1, act, sums);
                    }
                } else {
                    int6_dot(&block, input, p->width, task->groups, count, rows, act, sums);
                }
            } else if (task->activation_sums != NULL) {
                packed_centered_dot(&block, input, p->width, task->activation_sums + row * task->groups + g,
                    task->groups, rows, sums);
            } else if (!packed_dot(&block, input, p->width, rows, count, tail, sums)) {
                for (size_t r = 0; r < rows; ++r) {
                    totals[r] = NAN;
                }
                break;
            }
            float scale = weight_scale(task, index);
            for (size_t r = 0; r < rows; ++r) {
                totals[r] += (float)sums[r] * scale;
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            RedwoodValue result = {.f = totals[r] / task->activation_scales[row + r]};
            redwood_store(task->output, (row + r) * p->outputs + column, p->output_dtype, result);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_packed_quantized_linear_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Layout *layout = packed_layout(p->weight_dtype);
    if (!layout || !p->width) {
        return REDWOOD_ERROR;
    }
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    size_t workers = context->thread_pool->worker_count;
    if (!workers) {
        return REDWOOD_ERROR;
    }
    size_t groups = p->width / layout->width + (p->width % layout->width != 0);
    size_t blocks = p->outputs * groups;
    const uint8_t *values = inputs[1];
    const uint8_t *scales = values + blocks * layout->values;
    const uint8_t *high = scales + blocks * layout->scales;
    const int8_t *subscales = (const int8_t *)(high + blocks * layout->high);
    size_t columns = p->outputs / workers / (4 * PACKED_COLUMNS) * PACKED_COLUMNS;
    if (columns < PACKED_COLUMNS) {
        columns = PACKED_COLUMNS;
    }
    size_t tiles = p->outputs / columns + (p->outputs % columns != 0);
    size_t capacity = p->tokens;
    size_t rows_per_tile = PACKED_ROWS;
    size_t sum_space = activation_space(p->tokens, groups, p->weight_dtype);
    if (p->weight_dtype == REDWOOD_DUBGRP_INT6) {
        size_t bytes = int6_group_bytes(p->tokens);
        if (scratch && p->width % 32 == 0 && groups <= sum_space / bytes) {
            capacity = sum_space / bytes / groups;
            if (capacity >= INT6_ROWS) capacity -= capacity % INT6_ROWS;
            rows_per_tile = INT6_ROWS;
        } else {
            scratch = NULL;
        }
    } else if (scratch != NULL && p->width % 32 == 0 && groups <= sum_space / sizeof(int16_t) && p->outputs >= PACKED_COLUMNS) {
        capacity = sum_space / sizeof(int16_t) / groups;
        if (p->weight_dtype == REDWOOD_GRP_INT5 && p->tokens >= PACKED_PREFILL_ROWS && tiles >= workers) {
            rows_per_tile = PACKED_PREFILL_ROWS;
        }
    } else {
        scratch = NULL;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    const size_t itemsize = redwood_itemsize(p->output_dtype);
    for (size_t first = 0; first < p->tokens;) {
        Parameters panel = *p;
        panel.tokens = p->tokens - first < capacity ? p->tokens - first : capacity;
        size_t packed_rows = sum_space / groups / INTERLEAVED_BYTES;
        size_t rows = rows_per_tile;
        if (scratch && centered_codes(p->weight_dtype) && panel.tokens >= INTERLEAVED_ROWS &&
            packed_rows >= INTERLEAVED_ROWS && tiles >= workers) {
            if (panel.tokens > packed_rows) {
                panel.tokens = packed_rows;
            }
            panel.tokens -= panel.tokens % INTERLEAVED_ROWS;
            rows = INTERLEAVED_ROWS;
        }
        Task task = {
            (uint8_t *)outputs[0] + first * p->outputs * itemsize,
            (const int8_t *)inputs[0] + first * p->width,
            values, scales, high, subscales, (const float *)inputs[2] + first,
            scratch, &panel, layout, groups, columns, tiles, rows, context,
        };
        if (scratch != NULL) {
            RedwoodStatus status = panel.tokens == 1 ? sum_activation(&task, 0, 0)
                : pool->run(pool->context, panel.tokens, sum_activation, &task);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        size_t jobs = (panel.tokens / rows + (panel.tokens % rows != 0)) * tiles;
        RedwoodStatus status = jobs == 1 ? project(&task, 0, 0) : pool->run(pool->context, jobs, project, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        first += panel.tokens;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_packed_quantized_linear_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _DTYPE_IDS, _quantized_linear, _storage_shape\n"
           "def bind(context):\n"
           "    weight = context.inputs['weight']\n"
           "    if weight.dtype not in {'grp_binary', 'grp_ternary', 'grp_int4', 'grp_int5', 'dubgrp_int6', 'mxfp4'}:\n"
           "        raise ValueError('projection requires grouped low-bit or MXFP4 weights')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('projection requires a complete packed weight matrix')\n"
           "    return dict(_quantized_linear(context, weight_dtype=weight.dtype), weight_dtype=_DTYPE_IDS[weight.dtype])\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_packed_quantized_linear_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1, requirements, NULL, inputs, outputs, 2,
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_packed_quantized_linear_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &capabilities;
}
