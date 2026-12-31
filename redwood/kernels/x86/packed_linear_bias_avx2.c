
#include "common.h"
#include <math.h>
#include <immintrin.h>
#include <stdatomic.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))

static inline float redwood_packed_bf16(const uint8_t *data) {
    uint16_t bits;
    memcpy(&bits, data, sizeof(bits));
    return redwood_bf16(bits);
}

/* An eight-lane read within one logical row. */
REDWOOD_AVX2 static inline __m256 redwood_packed_decode8(const uint8_t *values, size_t rows, size_t columns, uint32_t dtype, size_t row, size_t k) {
    if ((k & 7) != 0) {
        float lane_values[8];
        for (size_t i = 0; i < 8; ++i) {
            lane_values[i] = redwood_packed_read_float(values, row * columns + k + i, dtype, rows, columns);
        }
        return _mm256_loadu_ps(lane_values);
    }
    __m256i ones = _mm256_set1_epi32(1), mask = _mm256_set1_epi32(15);
    __m256i codes;
    float scale;
    if (dtype == REDWOOD_ROW_INT8) {
        scale = redwood_packed_bf16(values + rows * columns + row * 2);
        codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(values + row * columns + k)));
        return _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(scale));
    }
    size_t group = (dtype == REDWOOD_DUBGRP_INT6 ? 256 :
        (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY || dtype == REDWOOD_GRP_BINARY ? 128 : 32)), groups = columns / group + (columns % group != 0);
    size_t total = rows * groups, block = row * groups + k / group, offset = k % group;
    if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        if (dtype == REDWOOD_MAT_TERNARY) {
            memcpy(&scale, values + total * 32, sizeof(scale));
        } else {
            scale = redwood_packed_bf16(values + total * 32 + block * 2);
        }
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 32 + offset % 32)));
        codes = _mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32((int)(6 - offset / 32 * 2))), _mm256_set1_epi32(3));
        __m256 decoded = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(codes, ones)), _mm256_set1_ps(scale));
        return _mm256_blendv_ps(decoded, _mm256_set1_ps(NAN), _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes, _mm256_set1_epi32(3))));
    }
    if (dtype == REDWOOD_MXFP4) {
        const __m128i doubled = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12);
        uint32_t bytes;
        memcpy(&bytes, values + block * 16 + offset / 2, sizeof(bytes));
        __m128i packed = _mm_cvtsi32_si128((int32_t)bytes);
        __m128i low = _mm_and_si128(packed, _mm_set1_epi8(15));
        __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(15));
        __m128i nibbles = _mm_unpacklo_epi8(low, high);
        codes = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(doubled, nibbles));
        scale = redwood_mxfp4_scale(values[total * 16 + block]);
        __m256 magnitudes = _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(0.5f));
        __m256 decoded = _mm256_mul_ps(magnitudes, _mm256_set1_ps(scale));
        __m256i signs = _mm256_slli_epi32(_mm256_cvtepu8_epi32(nibbles), 28);
        signs = _mm256_and_si256(signs, _mm256_set1_epi32(INT32_MIN));
        return _mm256_xor_ps(decoded, _mm256_castsi256_ps(signs));
    }
    size_t width = dtype == REDWOOD_GRP_INT8 ? 32 : dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16;
    size_t scale_start = total * width;
    scale = redwood_packed_bf16(values + scale_start + block * 2);
    if (dtype == REDWOOD_GRP_INT8) {
        codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 32 + offset)));
    } else if (dtype == REDWOOD_GRP_BINARY) {
        codes = _mm256_srlv_epi32(_mm256_set1_epi32(values[block * 16 + offset / 8]), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
        codes = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_and_si256(codes, ones), 1), ones);
    } else if (dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 16 + offset % 16)));
        codes = _mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32((int)(offset / 16 * 4))), mask);
        if (dtype == REDWOOD_GRP_INT5) {
            __m256i high = _mm256_srlv_epi32(_mm256_set1_epi32(values[scale_start + total * 2 + block * 4 + offset / 8]), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            codes = _mm256_or_si256(codes, _mm256_slli_epi32(_mm256_and_si256(high, ones), 4));
        }
        codes = _mm256_sub_epi32(codes, _mm256_set1_epi32(dtype == REDWOOD_GRP_INT4 ? 8 : 16));
    } else {
        size_t half = offset / 128, lane = offset % 128 / 32;
        size_t low = block * 128 + half * 64 + lane / 2 * 32 + offset % 32;
        size_t high = scale_start + total * 2 + block * 64 + half * 32 + offset % 32;
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + low)));
        codes = _mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32((int)(lane % 2 * 4))), mask);
        __m256i upper = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + high)));
        upper = _mm256_and_si256(_mm256_srlv_epi32(upper, _mm256_set1_epi32((int)(lane * 2))), _mm256_set1_epi32(3));
        codes = _mm256_sub_epi32(_mm256_or_si256(codes, _mm256_slli_epi32(upper, 4)), _mm256_set1_epi32(32));
        int8_t subscale;
        memcpy(&subscale, values + scale_start + total * 66 + block * 16 + offset / 16, 1);
        codes = _mm256_mullo_epi32(codes, _mm256_set1_epi32(subscale));
    }
    return _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(scale));
}

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

enum { PACKED_ACTIVATION_MAX_BYTES = 32 * 1024 * 1024 };

typedef struct {
    const void *input;
    const RedwoodKernelContext *context;
    float *scales;
    int8_t *codes;
    size_t width;
    size_t groups;
    uint32_t dtype;
} PackedActivation;

static inline size_t packed_activation_group(uint32_t dtype) {
    switch (dtype) {
    case REDWOOD_GRP_INT4:
    case REDWOOD_GRP_INT5:
    case REDWOOD_GRP_INT8:
        return 32;
    case REDWOOD_DUBGRP_INT6:
        return 256;
    default:
        return 0;
    }
}

REDWOOD_AVX2 static inline bool packed_activation_quantize(
    const void *input, uint32_t dtype, size_t start, size_t group, float *scale, int8_t *codes
) {
    float values[256];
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
        if (group == 256 && peak != 0.0f) {
            // Q6 uses the sign of the first maximum in input order.
            for (size_t i = 0; i < group; i += 8) {
                __m256 value = _mm256_loadu_ps(values + i);
                __m256 absolute = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(value), abs_mask));
                unsigned matches = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(absolute, _mm256_set1_ps(peak), _CMP_EQ_OQ));
                if (matches) {
                    peak = values[i + (size_t)__builtin_ctz(matches)];
                    break;
                }
            }
        }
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
    float inverse;
    if (group == 256) {
        inverse = -127.0f / peak;
        if (!isfinite(inverse) || inverse == 0.0f || fabsf(peak) > 0x1p40f) {
            return false;
        }
        *scale = 1.0f / inverse;
    } else {
        float step = fabsf(peak) / 127.0f;
        if (step > 65504.0f || (*scale = redwood_fp16(redwood_to_fp16(step))) == 0.0f) {
            return false;
        }
        inverse = 1.0f / step;
    }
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

static inline size_t packed_activation_space(uint32_t dtype, size_t rows, size_t width, size_t columns) {
    size_t group = packed_activation_group(dtype);
    if (!group || columns < 16) {
        return 0;
    }
    size_t bounded_width = width < 65536 ? width : 65536;
    size_t row_bytes = (bounded_width / group) * (group + sizeof(float));
    if (!row_bytes) {
        return 0;
    }
    return rows > PACKED_ACTIVATION_MAX_BYTES / row_bytes ? PACKED_ACTIVATION_MAX_BYTES : rows * row_bytes;
}

REDWOOD_AVX2 static inline RedwoodStatus packed_activation_prepare(
    PackedActivation *a, const void *input, uint32_t input_dtype, size_t rows,
    size_t width, size_t groups, const RedwoodKernelContext *context, void *scratch
) {
    float *scales = scratch;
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

REDWOOD_AVX2 static inline __m256i packed_q8_weights(const uint8_t *low, const uint8_t *high, uint32_t dtype) {
    if (dtype == REDWOOD_GRP_INT8) {
        return _mm256_loadu_si256((const __m256i *)low);
    }
    size_t center = dtype == REDWOOD_GRP_INT4 ? 8 : 16;
    __m128i packed = _mm_loadu_si128((const __m128i *)low);
    __m256i codes = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
    codes = _mm256_and_si256(codes, _mm256_set1_epi8(15));
    if (dtype == REDWOOD_GRP_INT5) {
        uint32_t bits;
        memcpy(&bits, high, sizeof(bits));
        __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)bits), _mm256_setr_epi64x(
            0, INT64_C(0x0101010101010101), INT64_C(0x0202020202020202), INT64_C(0x0303030303030303)));
        __m256i mask = _mm256_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
        __m256i fifth = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, mask), mask);
        codes = _mm256_or_si256(codes, _mm256_and_si256(fifth, _mm256_set1_epi8(16)));
    }
    return _mm256_sub_epi8(codes, _mm256_set1_epi8((char)center));
}

REDWOOD_AVX2 static inline float packed_sum_f32(__m256 sums) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(sums), _mm256_extractf128_ps(sums, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

REDWOOD_AVX2 static inline __m256i packed_q6_weights(const uint8_t *low, const uint8_t *high, size_t lane) {
    __m256i lower = _mm256_loadu_si256((const __m256i *)low);
    __m256i upper = _mm256_loadu_si256((const __m256i *)high);
    lower = _mm256_srl_epi16(lower, _mm_cvtsi32_si128((int)(lane % 2 * 4)));
    upper = _mm256_srl_epi16(upper, _mm_cvtsi32_si128((int)(lane * 2)));
    lower = _mm256_and_si256(lower, _mm256_set1_epi8(15));
    upper = _mm256_and_si256(upper, _mm256_set1_epi8(3));
    return _mm256_sub_epi8(_mm256_or_si256(lower, _mm256_slli_epi16(upper, 4)), _mm256_set1_epi8(32));
}

REDWOOD_AVX2 static inline bool packed_activation_ready(const PackedActivation *a, size_t row) {
    return a->scales != NULL && !isnan(a->scales[row * a->groups]);
}

REDWOOD_AVX2 static inline RedwoodStatus packed_activation_dot_one(
    const PackedActivation *a, size_t row, const void *weight,
    uint32_t dtype, size_t outputs, size_t column, float *result, bool *used
) {
    *used = false;
    if (!packed_activation_ready(a, row)) {
        return REDWOOD_OK;
    }
    size_t total = outputs * a->groups;
    size_t block = column * a->groups;
    const uint8_t *bytes = weight;
    bool q6 = dtype == REDWOOD_DUBGRP_INT6;
    size_t low_size = q6 ? 128 : (dtype == REDWOOD_GRP_INT8 ? 32 : 16);
    const uint8_t *low = bytes + block * low_size;
    const uint8_t *scales = bytes + total * low_size + block * 2;
    const uint8_t *high = bytes + total * (low_size + 2);
    const int8_t *subscales = (const int8_t *)(high + (q6 ? total * 64 + block * 16 : 0));
    size_t high_size = q6 ? 64 : (dtype == REDWOOD_GRP_INT5 ? 4 : 0);
    high += block * high_size;
    const int8_t *codes = a->codes + row * a->width;
    const float *activation_scales = a->scales + row * a->groups;
    const __m256i ones = _mm256_set1_epi16(1);
    if (dtype == REDWOOD_GRP_INT4) {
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
            __m256i w = packed_q8_weights(low + g * 16, NULL, REDWOOD_GRP_INT4);
            __m256i x = _mm256_loadu_si256((const __m256i *)(codes + g * 32));
            __m256i dots = _mm256_madd_epi16(packed_pair_products(w, x), ones);
            __m256 combined = _mm256_set1_ps(scale * activation_scales[g]);
            total4 = _mm256_add_ps(total4, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), combined));
        }
        *result = packed_sum_f32(total4);
        *used = true;
        return REDWOOD_OK;
    }
    __m256 output = _mm256_setzero_ps();
    for (size_t g = 0; g < a->groups; ++g) {
        if ((q6 || g % 8 == 0) && a->context->is_cancelled(a->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        uint16_t bits;
        memcpy(&bits, scales + g * 2, sizeof(bits));
        float scale = redwood_bf16(bits);
        if (!isfinite(scale) || fabsf(scale) > 0x1p40f) {
            return REDWOOD_OK;
        }
        const uint8_t *l = low + g * low_size;
        const uint8_t *h = high + g * high_size;
        __m256i products;
        if (q6) {
            products = _mm256_setzero_si256();
            for (size_t region = 0; region < 8; ++region) {
                size_t half = region / 4, lane = region % 4;
                __m256i w = packed_q6_weights(l + half * 64 + lane / 2 * 32, h + half * 32, lane);
                const int8_t *s = subscales + g * 16 + region * 2;
                __m256i scale_pair = _mm256_set_m128i(_mm_set1_epi16(s[1]), _mm_set1_epi16(s[0]));
                const int8_t *x = codes + g * 256 + region * 32;
                __m256i pairs = packed_pair_products(w, _mm256_loadu_si256((const __m256i *)x));
                products = _mm256_add_epi32(products, _mm256_madd_epi16(pairs, scale_pair));
            }
        } else {
            __m256i w = packed_q8_weights(l, h, dtype);
            const int8_t *x = codes + g * 32;
            __m256i pairs = packed_pair_products(w, _mm256_loadu_si256((const __m256i *)x));
            products = _mm256_madd_epi16(pairs, ones);
        }
        float combined_scale = scale * activation_scales[g];
        __m256 partial = _mm256_mul_ps(_mm256_cvtepi32_ps(products), _mm256_set1_ps(combined_scale));
        output = _mm256_add_ps(output, partial);
    }
    *result = packed_sum_f32(output);
    *used = true;
    return REDWOOD_OK;
}

enum { TILE_SIZE = 16 };

typedef struct {
    size_t tokens, width, outputs;
    uint32_t input_dtype, output_dtype;
    uint32_t weight_dtype, bias_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *const *inputs;
    const Parameters *p;
    const RedwoodKernelContext *context;
    PackedActivation activation;
} Task;

static bool packed(uint32_t dtype) {
    return dtype >= REDWOOD_ROW_INT8 && dtype <= REDWOOD_MXFP4;
}

static bool quantized_activation(const Parameters *p) {
    return p->output_dtype == REDWOOD_FP32 ||
        (p->width >= 256 && p->weight_dtype >= REDWOOD_GRP_INT8 && p->weight_dtype <= REDWOOD_DUBGRP_INT6);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    *scratch = outputs[0] = 0;
    memset(inputs, 0, 3 * sizeof(*inputs));
    if (!redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype) ||
        !packed(p->weight_dtype) ||
        !redwood_float(p->bias_dtype)) {
        return REDWOOD_ERROR;
    }
    if (p->tokens == 0 || p->outputs == 0) {
        return REDWOOD_OK;
    }
    if (!redwood_packed_payload_size(p->tokens, p->outputs, p->output_dtype, outputs) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->input_dtype, inputs)) {
        return REDWOOD_ERROR;
    }
    if (p->width != 0 && p->outputs != 0 &&
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, inputs + 1)) {
        return REDWOOD_ERROR;
    }
    if (!redwood_packed_payload_size(1, p->outputs, p->bias_dtype, inputs + 2)) {
        return REDWOOD_ERROR;
    }
    if (quantized_activation(p)) {
        size_t rows = p->output_dtype != REDWOOD_FP32 && p->weight_dtype == REDWOOD_GRP_INT5 ? 1 : p->tokens;
        *scratch = packed_activation_space(p->weight_dtype, rows, p->width, p->outputs);
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static __m256 load8(const void *data, size_t index, uint32_t dtype) {
    const uint8_t *bytes = data;
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)(bytes + index * sizeof(float)));
    }
    const uint8_t *narrow = bytes + index * sizeof(uint16_t);
    if (dtype == REDWOOD_BF16) {
        __m128i bits = _mm_loadu_si128((const __m128i *)narrow);
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }
    uint16_t bits[8];
    float values[8];
    memcpy(bits, narrow, sizeof(bits));
    for (size_t lane = 0; lane < 8; ++lane) {
        values[lane] = redwood_fp16(bits[lane]);
    }
    return _mm256_loadu_ps(values);
}

REDWOOD_AVX2 static RedwoodStatus dot(
    const PackedActivation *activation, const void *input, uint32_t input_dtype, size_t row,
    const void *weight, uint32_t weight_dtype, size_t column,
    size_t width, size_t outputs, const RedwoodKernelContext *context, float *result
) {
    if (activation->scales != NULL && width / activation->groups == packed_activation_group(weight_dtype)) {
        bool used;
        RedwoodStatus status = packed_activation_dot_one(activation, row, weight, weight_dtype,
            outputs, column, result, &used);
        if (status != REDWOOD_OK || used) {
            return status;
        }
    }
    size_t x_start = row * width;
    size_t w_start = column * width;
    size_t k = 0;
    float sum = 0.0f;
    __m256 sums = _mm256_setzero_ps();
    for (; width - k >= 8; k += 8) {
        if (k % 256 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 x = load8(input, x_start + k, input_dtype);
        __m256 w = redwood_packed_decode8(weight, outputs, width, weight_dtype, column, k);
        sums = _mm256_add_ps(sums, _mm256_mul_ps(x, w));
    }
    __m128 partial = _mm_add_ps(_mm256_castps256_ps128(sums), _mm256_extractf128_ps(sums, 1));
    partial = _mm_hadd_ps(partial, partial);
    sum = _mm_cvtss_f32(_mm_hadd_ps(partial, partial));
    for (; k < width; ++k) {
        if (k % 256 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float x = redwood_load(input, x_start + k, input_dtype).f;
        float w = redwood_packed_read_float(weight, w_start + k, weight_dtype, outputs, width);
        sum += x * w;
    }
    *result = sum;
    return REDWOOD_OK;
}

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
        RedwoodStatus status = q4_pair(panel, data, task->inputs[1], column, second, values);
        if (status != REDWOOD_OK) {
            return status;
        }

        for (size_t c = 0; c <= second - column; ++c) {
            for (size_t r = 0; r < Q4_ROWS; ++r) {
                size_t index = (row + r) * panel->columns + column + c;
                redwood_store(task->output, index, task->p->output_dtype, (RedwoodValue){.f = values[c][r] + redwood_load(task->inputs[2], column + c, task->p->bias_dtype).f});
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus q4_prefill(
    const Task *task, void *workspace, size_t bytes, size_t *processed
) {
    size_t groups = task->p->width / 32;
    size_t capacity = bytes / sizeof(Q4Group) / groups * Q4_ROWS;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    Q4Panel panel = {task, task->inputs[0], task->p->input_dtype, 0, groups, task->p->outputs, workspace, task->context, false};
    while (capacity && task->p->tokens - *processed >= Q4_ROWS) {
        size_t rows = (task->p->tokens - *processed) / Q4_ROWS * Q4_ROWS;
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
    const Parameters *p = task->p;
    size_t total = p->tokens * p->outputs;
    size_t first = tile * TILE_SIZE;
    size_t end = total - first < TILE_SIZE ? total : first + TILE_SIZE;
    for (size_t index = first; index < end; ++index) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t row = index / p->outputs, column = index % p->outputs;
        float value;
        RedwoodStatus status = dot(
            &task->activation, task->inputs[0], p->input_dtype, row, task->inputs[1], p->weight_dtype,
            column, p->width, p->outputs, task->context, &value
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        value += redwood_load(task->inputs[2], column, p->bias_dtype).f;
        redwood_store(task->output, index, p->output_dtype, (RedwoodValue){.f = value});
    }
    return task->context->is_cancelled(task->context->cancellation_context)
        ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus project_q5_prefill(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const size_t tiles = p->outputs / TILE_SIZE + (p->outputs % TILE_SIZE != 0);
    const size_t row = tile / tiles * 4;
    const size_t rows = p->tokens - row < 4 ? p->tokens - row : 4;
    const size_t first = tile % tiles * TILE_SIZE;
    const size_t end = p->outputs - first < TILE_SIZE ? p->outputs : first + TILE_SIZE;
    const size_t groups = p->width / 32;
    const size_t blocks = p->outputs * groups;
    const uint8_t *weight = task->inputs[1];
    const uint8_t *scales = weight + blocks * 16;
    const uint8_t *high = scales + blocks * 2;
    for (size_t column = first; column < end; ++column) {
        __m256 totals[4] = {0};
        for (size_t g = 0; g < groups; ++g) {
            if (g % 8 == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const size_t block = column * groups + g;
            __m256 scale = _mm256_set1_ps(redwood_packed_bf16(scales + block * 2));
            __m256i codes = packed_q8_weights(weight + block * 16, high + block * 4, REDWOOD_GRP_INT5);
            __m128i lo = _mm256_castsi256_si128(codes);
            __m128i hi = _mm256_extracti128_si256(codes, 1);
            __m128i slices[] = {lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)};
            for (size_t i = 0; i < 4; ++i) {
                __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(slices[i])), scale);
                for (size_t r = 0; r < rows; ++r) {
                    __m256 x = load8(task->inputs[0], (row + r) * p->width + g * 32 + i * 8, p->input_dtype);
                    totals[r] = _mm256_add_ps(totals[r], _mm256_mul_ps(x, w));
                }
            }
        }
        float bias = redwood_load(task->inputs[2], column, p->bias_dtype).f;
        for (size_t r = 0; r < rows; ++r) {
            RedwoodValue value = {.f = packed_sum_f32(totals[r]) + bias};
            redwood_store(task->output, (row + r) * p->outputs + column, p->output_dtype, value);
        }
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_AVX2 REDWOOD_KERNEL RedwoodStatus redwood_x86_packed_linear_bias(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_sizes[3], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, input_sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || output_size == 0) {
        return status;
    }
    const Parameters *p = parameters;
    if (p->weight_dtype == REDWOOD_GRP_INT5 && p->output_dtype != REDWOOD_FP32 &&
        p->tokens >= 4 && p->width >= 256 && p->width % 32 == 0) {
        Task task = {outputs[0], inputs, p, context, {0}};
        size_t rows = p->tokens / 4 + (p->tokens % 4 != 0);
        size_t columns = p->outputs / TILE_SIZE + (p->outputs % TILE_SIZE != 0);
        return rows * columns == 1 ? project_q5_prefill(&task, 0, 0)
            : context->thread_pool->run(context->thread_pool->context, rows * columns, project_q5_prefill, &task);
    }
    size_t group = packed_activation_group(p->weight_dtype);
    size_t groups = 0;
    size_t capacity = p->tokens;
    if (quantized_activation(p) && scratch != NULL && group != 0 &&
        (p->output_dtype == REDWOOD_FP32 || p->weight_dtype != REDWOOD_GRP_INT5 || p->tokens == 1) &&
        p->width >= group && p->width <= 65536 && p->width % group == 0 && p->outputs >= 16) {
        groups = p->width / group;
        capacity = scratch_size / (groups * sizeof(float) + p->width);
    }
    size_t processed = 0;
    if (groups && p->weight_dtype == REDWOOD_GRP_INT4 && p->tokens >= Q4_ROWS) {
        Task task = {outputs[0], inputs, p, context, {0}};
        status = q4_prefill(&task, scratch, scratch_size, &processed);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    for (size_t first = processed; first < p->tokens;) {
        Parameters panel = *p;
        panel.tokens = p->tokens - first < capacity ? p->tokens - first : capacity;
        const void *panel_inputs[] = {inputs[0], inputs[1], inputs[2]};
        void *output = outputs[0];
        if (first != 0) {
            panel_inputs[0] = (const uint8_t *)inputs[0] + first * p->width * redwood_itemsize(p->input_dtype);
            output = (uint8_t *)outputs[0] + first * p->outputs * redwood_itemsize(p->output_dtype);
        }
        Task task = {output, panel_inputs, &panel, context, {0}};
        if (groups != 0) {
            status = packed_activation_prepare(&task.activation, panel_inputs[0], p->input_dtype,
                panel.tokens, p->width, groups, context, scratch);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        size_t count = panel.tokens * p->outputs;
        size_t tiles = count / TILE_SIZE + (count % TILE_SIZE != 0);
        status = tiles == 1 ? project(&task, 0, 0)
            : context->thread_pool->run(context->thread_pool->context, tiles, project, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        first += panel.tokens;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_packed_linear_bias_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product, _storage_shape\n"
           "physical_inputs = ('x', 'weight', 'bias')\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, bias = (context.inputs[name] for name in physical_inputs)\n"
           "    output = context.outputs[0]\n"
           "    floating = {'fp16', 'bf16', 'fp32'}\n"
           "    packed = {'row_int8', 'mat_ternary', 'grp_int8', 'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_binary', 'grp_ternary', 'mxfp4'}\n"
           "    if not x.shape or x.dtype not in floating or output.dtype not in floating:\n"
           "        raise ValueError('packed fusion requires floating activations and output')\n"
           "    for tensor in (*context.inputs.values(), output):\n"
           "        strides = _contiguous_strides(tensor.shape)\n"
           "        if (tensor.strides or strides) != strides:\n"
           "            raise ValueError('packed fusion requires contiguous tensors')\n"
           "    matrices = weight, \n"
           "    for matrix in matrices:\n"
           "        if len(matrix.shape) != 2 or _storage_shape(matrix) != matrix.shape:\n"
           "            raise ValueError('packed fusion requires complete canonical matrices')\n"
           "    if weight.dtype not in packed or x.shape[-1] != weight.shape[1]:\n"
           "        raise ValueError('packed fusion requires compatible compressed base weights')\n"
           "    if bias.dtype not in floating or bias.shape != weight.shape[:1]:\n"
           "        raise ValueError('packed projection requires a floating channel bias')\n"
           "    if output.shape != (*x.shape[:-1], weight.shape[0]):\n"
           "        raise ValueError('incompatible packed fusion output dimensions')\n"
           "    return dict(\n"
           "        tokens=_product(x.shape[:-1]), width=x.shape[-1],\n"
           "        outputs=weight.shape[0],\n"
           "        input_dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[output.dtype],\n"
           "        weight_dtype=_DTYPE_IDS[weight.dtype],\n"
           "        bias_dtype=_DTYPE_IDS[bias.dtype],\n"
           "    )\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    result = Linear(x, weight, bias=bias)\n"
           "    return (result if dtype == 'fp32' else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_packed_linear_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        3, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_packed_linear_bias_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &caps;
}
