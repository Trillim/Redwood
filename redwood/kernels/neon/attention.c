#include "common.h"
#include <arm_neon.h>
#include <math.h>
#include <stdatomic.h>

typedef struct {
    const uint8_t *data;
    uint32_t dtype;
    unsigned group_shift;
    size_t first_element, first_block, blocks;
    float row_scale;
} RedwoodPackedNeonRow;

static inline RedwoodPackedNeonRow redwood_packed_neon_row(
    const void *weight, uint32_t dtype, size_t column, size_t width, size_t outputs
) {
    RedwoodPackedNeonRow row = {.data = weight, .dtype = dtype, .first_element = column * width};
    if (width == 0) {
        return row;
    }
    if (dtype == REDWOOD_ROW_INT8) {
        uint16_t bits;
        memcpy(&bits, row.data + outputs * width + column * sizeof(bits), sizeof(bits));
        row.row_scale = redwood_bf16(bits);
    } else if (dtype >= REDWOOD_MAT_TERNARY && dtype <= REDWOOD_MXFP4) {
        row.group_shift = 5;
        if (dtype == REDWOOD_DUBGRP_INT6) {
            row.group_shift = 8;
        } else if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY || dtype == REDWOOD_GRP_BINARY) {
            row.group_shift = 7;
        }
        size_t group = (size_t)1 << row.group_shift;
        size_t groups = (width >> row.group_shift) + (width % group != 0);
        row.first_block = column * groups;
        row.blocks = outputs * groups;
        if (dtype == REDWOOD_MAT_TERNARY) {
            memcpy(&row.row_scale, row.data + row.blocks * 32, sizeof(row.row_scale));
        }
    }
    return row;
}

static inline float32x4_t redwood_neon_load4(const void *data, size_t index, uint32_t dtype) {
    const uint8_t *bytes = data;
    if (dtype == REDWOOD_FP32) {
        float32x4_t values;
        memcpy(&values, bytes + index * sizeof(float), sizeof(values));
        return values;
    }
    uint16x4_t bits;
    memcpy(&bits, bytes + index * sizeof(uint16_t), sizeof(bits));
    if (dtype == REDWOOD_BF16) {
        return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
    }
    return vcvt_f32_f16(vreinterpret_f16_u16(bits));
}

static inline float32x4_t redwood_packed_neon_convert4(int16x4_t codes, float scale) {
    return vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(codes)), scale);
}

/* k is sixteen-aligned and the read stays within the logical row. */
static inline __attribute__((always_inline)) void redwood_packed_neon_decode16(
    const RedwoodPackedNeonRow *row, size_t k, float32x4_t result[4]
) {
    const uint8_t *values = row->data;
    uint32_t dtype = row->dtype;
    size_t total = row->blocks;
    size_t block = row->first_block + (k >> row->group_shift);
    size_t offset = k & (((size_t)1 << row->group_shift) - 1);
    int8x16_t codes;
    float scale;
    if (dtype == REDWOOD_ROW_INT8) {
        scale = row->row_scale;
        codes = vld1q_s8((const int8_t *)values + row->first_element + k);
    } else if (dtype == REDWOOD_MXFP4) {
        uint8x8_t packed = vld1_u8(values + block * 16 + offset / 2);
        uint8x8x2_t split = vzip_u8(vand_u8(packed, vdup_n_u8(15)), vshr_n_u8(packed, 4));
        uint8x16_t code = vcombine_u8(split.val[0], split.val[1]);
        /* Exact E2M1 values assembled from their two BF16 bytes. */
        static const uint8_t low_bits[16] = {0, 0, 128, 192, 0, 64, 128, 192, 0, 0, 128, 192, 0, 64, 128, 192};
        static const uint8_t high_bits[16] = {0, 63, 63, 63, 64, 64, 64, 64, 128, 191, 191, 191, 192, 192, 192, 192};
        uint8x16_t low = vqtbl1q_u8(vld1q_u8(low_bits), code);
        uint8x16_t high = vqtbl1q_u8(vld1q_u8(high_bits), code);
        uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(low, high));
        uint16x8_t b = vreinterpretq_u16_u8(vzip2q_u8(low, high));
        result[0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16));
        result[1] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(a), 16));
        result[2] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        result[3] = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        scale = redwood_mxfp4_scale(values[total * 16 + block]);
        for (size_t i = 0; i < 4; ++i) {
            result[i] = vmulq_n_f32(result[i], scale);
        }
        return;
    } else if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        uint8x16_t packed = vld1q_u8(values + block * 32 + offset % 32);
        uint8x16_t shifted = vshlq_u8(packed, vdupq_n_s8(-(int8_t)(6 - (offset / 32) * 2)));
        codes = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(shifted, vdupq_n_u8(3))), vdupq_n_s8(1));
        if (dtype == REDWOOD_MAT_TERNARY) {
            scale = row->row_scale;
        } else {
            uint16_t bits;
            memcpy(&bits, values + total * 32 + block * 2, 2);
            scale = redwood_bf16(bits);
        }
    } else {
        size_t value_width = dtype == REDWOOD_GRP_INT8 ? 32 : (dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16);
        size_t scale_start = total * value_width;
        uint16_t bits;
        memcpy(&bits, values + scale_start + block * 2, 2);
        scale = redwood_bf16(bits);
        if (dtype == REDWOOD_GRP_INT8) {
            codes = vld1q_s8((const int8_t *)values + block * 32 + offset);
        } else if (dtype == REDWOOD_GRP_BINARY) {
            const uint8_t *packed = values + block * 16 + offset / 8;
            uint8x16_t bytes = vcombine_u8(vdup_n_u8(packed[0]), vdup_n_u8(packed[1]));
            static const int8_t shifts[16] = {-7, -6, -5, -4, -3, -2, -1, 0, -7, -6, -5, -4, -3, -2, -1, 0};
            uint8x16_t code = vandq_u8(vshlq_u8(bytes, vld1q_s8(shifts)), vdupq_n_u8(1));
            codes = vsubq_s8(vreinterpretq_s8_u8(vshlq_n_u8(code, 1)), vdupq_n_s8(1));
        } else if (dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
            uint8x16_t packed = vld1q_u8(values + block * 16);
            uint8x16_t code = vandq_u8(vshlq_u8(packed, vdupq_n_s8(-(int8_t)((offset / 16) * 4))), vdupq_n_u8(15));
            if (dtype == REDWOOD_GRP_INT5) {
                const uint8_t *high = values + scale_start + total * 2 + block * 4 + offset / 8;
                uint8x16_t bytes = vcombine_u8(vdup_n_u8(high[0]), vdup_n_u8(high[1]));
                static const int8_t shifts[16] = {0, -1, -2, -3, -4, -5, -6, -7, 0, -1, -2, -3, -4, -5, -6, -7};
                uint8x16_t upper = vshlq_n_u8(vandq_u8(vshlq_u8(bytes, vld1q_s8(shifts)), vdupq_n_u8(1)), 4);
                code = vorrq_u8(code, upper);
            }
            codes = vsubq_s8(vreinterpretq_s8_u8(code), vdupq_n_s8(dtype == REDWOOD_GRP_INT4 ? 8 : 16));
        } else {
            size_t half = offset / 128;
            size_t lane = (offset % 128) / 32;
            uint8x16_t packed = vld1q_u8(values + block * 128 + half * 64 + (lane / 2) * 32 + offset % 32);
            uint8x16_t high = vld1q_u8(values + scale_start + total * 2 + block * 64 + half * 32 + offset % 32);
            uint8x16_t low = vandq_u8(vshlq_u8(packed, vdupq_n_s8(-(int8_t)((lane % 2) * 4))), vdupq_n_u8(15));
            uint8x16_t upper = vshlq_n_u8(vandq_u8(vshlq_u8(high, vdupq_n_s8(-(int8_t)(lane * 2))), vdupq_n_u8(3)), 4);
            codes = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, upper)), vdupq_n_s8(32));
            int8_t subscale;
            memcpy(&subscale, values + scale_start + total * (2 + 64) + block * 16 + offset / 16, 1);
            int16x8_t a = vmulq_n_s16(vmovl_s8(vget_low_s8(codes)), subscale);
            int16x8_t b = vmulq_n_s16(vmovl_s8(vget_high_s8(codes)), subscale);
            result[0] = redwood_packed_neon_convert4(vget_low_s16(a), scale);
            result[1] = redwood_packed_neon_convert4(vget_high_s16(a), scale);
            result[2] = redwood_packed_neon_convert4(vget_low_s16(b), scale);
            result[3] = redwood_packed_neon_convert4(vget_high_s16(b), scale);
            return;
        }
    }
    int16x8_t low = vmovl_s8(vget_low_s8(codes)), high = vmovl_s8(vget_high_s8(codes));
    result[0] = redwood_packed_neon_convert4(vget_low_s16(low), scale);
    result[1] = redwood_packed_neon_convert4(vget_high_s16(low), scale);
    result[2] = redwood_packed_neon_convert4(vget_low_s16(high), scale);
    result[3] = redwood_packed_neon_convert4(vget_high_s16(high), scale);
    if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        int32x4_t code[4] = {vmovl_s16(vget_low_s16(low)), vmovl_s16(vget_high_s16(low)),
            vmovl_s16(vget_low_s16(high)), vmovl_s16(vget_high_s16(high))};
        for (size_t i = 0; i < 4; ++i) {
            result[i] = vbslq_f32(vceqq_s32(code[i], vdupq_n_s32(2)), vdupq_n_f32(NAN), result[i]);
        }
    }
}

#if defined(__apple_build_version__) && __clang_major__ <= 17
/* Older Apple assemblers discard .arch when C is emitted as assembly text. */
__asm__(
    ".irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
    ".set redwood_asm_v\\reg,\\reg\n"
    ".endr\n"
);
#define BF16
static inline float32x4_t dot_bf16(float32x4_t sum, uint16x8_t a, uint16x8_t b) {
    __asm__ volatile(".inst 0x6e40fc00 | redwood_asm_%0 | (redwood_asm_%1 << 5) | (redwood_asm_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
#else
/* Function targets disappear before the builder's separate assembly step. */
__asm__(".arch armv8.6-a+bf16");
#if defined(__clang__)
#define BF16 __attribute__((target("bf16")))
#else
#define BF16 __attribute__((target("+bf16")))
#endif
BF16 static inline float32x4_t dot_bf16(float32x4_t sum, uint16x8_t a, uint16x8_t b) {
    return vbfdotq_f32(sum, vreinterpretq_bf16_u16(a), vreinterpretq_bf16_u16(b));
}
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
#include <string.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#define BLAS_MAX_QUERIES 512
#define BLAS_DENSE_KEYS 2048
#define BLAS_EXP_KEYS 256
#define BLAS_16BIT_QUERIES 64
#define BLAS_16BIT_KEYS 128
#define BLAS_16BIT_LONG_QUERIES 128
#define BLAS_16BIT_LONG_KEYS 256
#define BLAS_16BIT_LONG_MIN_LENGTH 512
#define BLAS_16BIT_SLOTS 32
#define BF16_DECODE_STAGED_MIN_KEYS 256
#define BF16_DECODE_STAGED_KEY_TILE 32
#define BF16_DECODE_STAGED_VALUE_TILE 32

static inline float32x4_t exp_reduced(float32x4_t x, float32x4_t exponent) {
    float32x4_t r = vfmsq_n_f32(x, exponent, 0.693359375f);
    r = vfmaq_n_f32(r, exponent, 0.00021219444005469058f);
    /* Range reduction keeps |r| <= ln(2)/2 for the degree-seven polynomial. */
    float32x4_t value = vdupq_n_f32(1.0f / 5040.0f);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(0.5f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    return value;
}

static inline float32x4_t exp_negative(float32x4_t original) {
    float32x4_t x = vmaxq_f32(vdupq_n_f32(-104.0f), vminq_f32(original, vdupq_n_f32(0.0f)));
    float32x4_t exponent = vrndmq_f32(vfmaq_n_f32(vdupq_n_f32(0.5f), x, 1.4426950408889634f));
    float32x4_t value = exp_reduced(x, exponent);
    int32x4_t n = vcvtq_s32_f32(exponent);
    int32x4_t low = vminq_s32(vaddq_s32(n, vdupq_n_s32(126)), vdupq_n_s32(0));
    int32x4_t high = vsubq_s32(n, low);
    float32x4_t main_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(high, vdupq_n_s32(127)), 23));
    float32x4_t tail_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(low, vdupq_n_s32(127)), 23));
    value = vmulq_f32(vmulq_f32(value, main_scale), tail_scale);
    return vbslq_f32(vceqq_f32(original, original), value, original);
}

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
    bool use_bf16;
    atomic_bool *ordinary;
    size_t blas_queries;
    size_t blas_keys;
    size_t blas_jobs;
    size_t blas_kv_capacity;
} RedwoodAttentionTask;

static bool redwood_attention_blocked(const RedwoodAttentionParameters *p) {
    return p->heads && p->kv_heads && p->queries >= 4 && p->length >= 8 &&
        p->q_dtype == REDWOOD_FP32 && p->k_dtype == REDWOOD_FP32 &&
        p->v_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        !p->causal && !p->windowed && p->key_dim == 64 && p->value_dim == 64 &&
        p->q_strides[2] == 1 && p->k_strides[2] == 1 && p->v_strides[2] == 1;
}

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows, size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) &&
        redwood_span(3, shape, strides, &span) && span <= rows * columns;
}

static size_t attention_partitions(const RedwoodAttentionParameters *p) {
    size_t jobs = p->heads * p->queries;
    if (!jobs) {
        return 1;
    }
    size_t target = 128 / jobs + (128 % jobs != 0);
    size_t available = p->length / 256;
    if (!available) {
        available = 1;
    }
    if (target > available) {
        target = available;
    }
    return target < 16 ? target : 16;
}

static bool optimized_layout(const RedwoodAttentionParameters *p) {
    return p->output_dtype == REDWOOD_FP32 && redwood_float(p->q_dtype) && redwood_float(p->k_dtype) &&
        redwood_float(p->v_dtype) && p->q_strides[2] == 1 && p->k_strides[2] == 1 && p->v_strides[2] == 1 &&
        p->key_dim <= 4096 && p->value_dim <= 4096;
}

static bool pack_attention_layout(const RedwoodAttentionParameters *p) {
    return p->q_dtype == REDWOOD_FP32 && p->k_dtype == REDWOOD_FP32 &&
        p->v_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        p->queries >= 4 && p->length >= 8 && p->key_dim <= 4096 && p->value_dim <= 4096 &&
        p->v_strides[2] == 1 && (p->q_strides[2] != 1 || p->k_strides[2] != 1);
}

static size_t legacy_query_tile(const RedwoodAttentionParameters *p, size_t workers) {
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    if (p->output_dtype == REDWOOD_BF16 && p->q_dtype == REDWOOD_BF16 &&
        p->k_dtype == REDWOOD_BF16 && p->v_dtype == REDWOOD_BF16 &&
        p->heads <= 4 && p->queries <= 64 && p->heads * tiles < workers) {
        return 4;
    }
    return 16;
}

static bool attention_16bit_types(const RedwoodAttentionParameters *p) {
    return (p->q_dtype == REDWOOD_BF16 || p->q_dtype == REDWOOD_FP16) &&
        p->k_dtype == p->q_dtype && p->v_dtype == p->q_dtype && p->output_dtype == p->q_dtype;
}

#ifdef __APPLE__
static bool blas_16bit_layout(const RedwoodAttentionParameters *p) {
    return attention_16bit_types(p) && p->key_dim >= 64 && p->key_dim <= 256 &&
        p->value_dim >= 64 && p->value_dim <= 256 &&
        p->q_strides[2] == 1 && p->k_strides[2] == 1 && p->v_strides[2] == 1;
}

#endif
static size_t blas_16bit_stride(size_t key_dim, size_t value_dim, size_t queries, size_t keys) {
    size_t channels = key_dim > value_dim ? key_dim : value_dim;
    return queries * (key_dim + value_dim + keys) + keys * channels;
}

static inline RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodAttentionParameters *p = (const RedwoodAttentionParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    inputs[2] = 0;
    outputs[0] = 0;
    *scratch = 0;
    if (p->heads == 0 || p->queries == 0) {
        return REDWOOD_OK;
    }
    if (p->rank != 3 || p->kv_heads == 0 || p->heads % p->kv_heads != 0 ||
        p->key_dim == 0 || p->value_dim == 0 || !redwood_float(p->output_dtype) || p->causal > 1 || p->windowed > 1 || p->default_scale > 1 ||
        p->queries > INT64_MAX || p->length > INT64_MAX ||
        p->heads > SIZE_MAX / p->queries || p->heads * p->queries > SIZE_MAX / redwood_itemsize(p->output_dtype) / p->value_dim) {
        return REDWOOD_ERROR;
    }
    size_t query_shape[] = {p->heads, p->queries, p->key_dim};
    size_t key_shape[] = {p->kv_heads, p->length, p->key_dim};
    size_t value_shape[] = {p->kv_heads, p->length, p->value_dim};
    if (!redwood_attention_span(query_shape, p->q_strides, p->q_rows, p->q_columns) ||
        !redwood_packed_payload_size(p->q_rows, p->q_columns, p->q_dtype, &inputs[0])) {
        return REDWOOD_ERROR;
    }
    if (p->length != 0 && (!redwood_attention_span(key_shape, p->k_strides, p->k_rows, p->k_columns) ||
        !redwood_attention_span(value_shape, p->v_strides, p->v_rows, p->v_columns) ||
        !redwood_packed_payload_size(p->k_rows, p->k_columns, p->k_dtype, &inputs[1]) ||
        !redwood_packed_payload_size(p->v_rows, p->v_columns, p->v_dtype, &inputs[2]))) {
        return REDWOOD_ERROR;
    }
    size_t tiles = p->queries / 16 + (p->queries % 16 != 0);
    if (p->output_dtype == REDWOOD_BF16 && p->q_dtype == REDWOOD_BF16 &&
        p->k_dtype == REDWOOD_BF16 && p->v_dtype == REDWOOD_BF16) {
        size_t queries = p->queries < 64 ? p->queries : 64;
        size_t short_tiles = queries / 4 + (queries % 4 != 0);
        if (tiles < short_tiles) {
            tiles = short_tiles;
        }
    }
    if (p->value_dim > SIZE_MAX - 64 || p->heads > SIZE_MAX / tiles ||
        p->heads * tiles > SIZE_MAX / sizeof(float) / (p->value_dim + 64)) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->heads * p->queries * p->value_dim * redwood_itemsize(p->output_dtype);
    *scratch = p->heads * tiles * (p->value_dim + 64) * sizeof(float);
    size_t fallback_bytes = *scratch;
    if (p->q_dtype == REDWOOD_BF16 && attention_16bit_types(p) && p->length >= BF16_DECODE_STAGED_MIN_KEYS) {
        /* Ignore window and layout for the maximum-shape decode reservation. */
        if (p->heads > SIZE_MAX / sizeof(float) / p->length) {
            return REDWOOD_ERROR;
        }
        size_t bytes = p->heads * p->length * sizeof(float);
        if (bytes > *scratch) {
            *scratch = bytes;
        }
    }

    if (p->output_dtype == REDWOOD_FP32 && redwood_float(p->q_dtype) && redwood_float(p->k_dtype) && redwood_float(p->v_dtype)) {
        size_t key_dim = p->key_dim < 4096 ? p->key_dim : 4096;
        size_t value_dim = p->value_dim < 4096 ? p->value_dim : 4096;
        size_t tile_groups = p->queries / 4 + (p->queries % 4 != 0);
        size_t tile_slots = p->heads * tile_groups < 128 ? p->heads * tile_groups : 128;
        size_t tile_bytes = tile_slots * 4 * (key_dim + value_dim + 64) * sizeof(float);
        if (tile_bytes > *scratch) {
            *scratch = tile_bytes;
        }
        if (p->length >= 512) {
            /* Reserve a monotonic bound for every smaller decode shape. */
            size_t rows = p->queries < 4 ? p->queries : 4;
            size_t jobs = p->heads * rows;
            size_t slots = jobs < 16 ? jobs * 16 : 256;
            if (jobs > slots) {
                slots = jobs;
            }
            if (slots > SIZE_MAX / sizeof(float) / (value_dim + 66)) {
                return REDWOOD_ERROR;
            }
            size_t bytes = slots * (value_dim + 66) * sizeof(float);
            if (bytes > *scratch) {
                *scratch = bytes;
            }
        }
        if (p->q_dtype == REDWOOD_FP32 && p->k_dtype == REDWOOD_FP32 && p->v_dtype == REDWOOD_FP32 &&
            p->queries >= 32 && p->length >= 64) {
            /* Library availability and smaller execution shapes cannot reduce this envelope. */
            static const size_t blas_tiles[][2] = {{64, 128}, {64, 256}, {128, 256}};
            size_t blas_value_dim = p->value_dim < 256 ? p->value_dim : 256;
            for (size_t tile = 0; tile < sizeof(blas_tiles) / sizeof(blas_tiles[0]); ++tile) {
                size_t queries = blas_tiles[tile][0], keys = blas_tiles[tile][1];
                size_t groups = p->queries / queries + (p->queries % queries != 0);
                size_t slots = p->heads * groups < 128 ? p->heads * groups : 128;
                size_t bytes = slots * queries * (blas_value_dim + keys) * sizeof(float);
                if (bytes > SIZE_MAX - fallback_bytes) {
                    return REDWOOD_ERROR;
                }
                bytes += fallback_bytes;
                if (bytes > *scratch) {
                    *scratch = bytes;
                }
            }
        }
    }
#ifdef __APPLE__
    if (attention_16bit_types(p) && p->queries >= BLAS_16BIT_QUERIES && p->length >= 64 &&
        p->key_dim >= 64 && p->value_dim >= 64) {
        /* Maximum shapes must cover smaller eligible widths and strides. */
        size_t key_dim = p->key_dim < 256 ? p->key_dim : 256;
        size_t value_dim = p->value_dim < 256 ? p->value_dim : 256;
        static const size_t blas_tiles[][2] = {
            {BLAS_16BIT_QUERIES, BLAS_16BIT_KEYS},
            {BLAS_16BIT_LONG_QUERIES, BLAS_16BIT_LONG_KEYS},
        };
        size_t tile_count = p->queries >= BLAS_16BIT_LONG_MIN_LENGTH && p->length >= BLAS_16BIT_LONG_MIN_LENGTH ? 2 : 1;
        for (size_t tile = 0; tile < tile_count; ++tile) {
            size_t queries = blas_tiles[tile][0], keys = blas_tiles[tile][1];
            size_t groups = p->queries / queries + (p->queries % queries != 0);
            size_t slots = p->heads * groups < BLAS_16BIT_SLOTS ? p->heads * groups : BLAS_16BIT_SLOTS;
            size_t bytes = slots * blas_16bit_stride(key_dim, value_dim, queries, keys) * sizeof(float);
            if (bytes > *scratch) {
                *scratch = bytes;
            }
        }
    }
#endif
    if (p->heads && p->kv_heads && p->queries >= 4 && p->length >= 8 &&
        p->q_dtype == REDWOOD_FP32 && p->k_dtype == REDWOOD_FP32 &&
        p->v_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        !p->causal && !p->windowed && p->key_dim >= 64 && p->value_dim >= 64) {
        size_t width = (p->length + 7) & ~(size_t)7;
        size_t query_tiles = p->queries / 4 + (p->queries % 4 != 0);
        if (p->kv_heads > SIZE_MAX / 128 || p->heads > SIZE_MAX / 4 / query_tiles) {
            return REDWOOD_ERROR;
        }
        size_t rows = p->kv_heads * 128;
        size_t slots = p->heads * query_tiles < 64 ? p->heads * query_tiles : 64;
        size_t scores = slots * 4;
        if (scores > SIZE_MAX - rows || rows + scores > SIZE_MAX / sizeof(float) / width) {
            return REDWOOD_ERROR;
        }
        size_t blocked = (rows + scores) * width * sizeof(float);
        if (blocked > *scratch) {
            *scratch = blocked;
        }
    }
    /* Strides may change at smaller execution shapes, so reserve packing for either layout. */
    if (p->q_dtype == REDWOOD_FP32 && p->k_dtype == REDWOOD_FP32 &&
        p->v_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        p->queries >= 4 && p->length >= 8) {
        size_t width = p->key_dim < 4096 ? p->key_dim : 4096;
        size_t query_rows = p->heads * p->queries;
        if (p->kv_heads > (SIZE_MAX - query_rows) / p->length ||
            query_rows + p->kv_heads * p->length > SIZE_MAX / sizeof(float) / width) {
            return REDWOOD_ERROR;
        }
        size_t bytes = (query_rows + p->kv_heads * p->length) * width * sizeof(float);
        if (bytes > SIZE_MAX - *scratch) {
            return REDWOOD_ERROR;
        }
        *scratch += bytes;
    }
    return REDWOOD_OK;
}

static inline float32x4_t attention_load4(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    if (redwood_float(dtype)) {
        return redwood_neon_load4(data, index, dtype);
    }
    float lanes[4];
    for (size_t i = 0; i < 4; ++i) {
        lanes[i] = redwood_packed_read_float(data, index + i, dtype, rows, columns);
    }
    return vld1q_f32(lanes);
}

static RedwoodStatus redwood_attention_pack(void *opaque, size_t head, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t width = (p->length + 7) & ~(size_t)7;
    float *keys = task->scratch + head * 64 * width;
    float *values = task->scratch + p->kv_heads * 64 * width + head * 64 * width;
    const float *source = (const float *)task->keys + head * p->k_strides[0];
    for (size_t channel = 0; channel < 64; ++channel) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t key = 0; key < p->length; ++key) {
            keys[channel * width + key] = source[key * p->k_strides[1] + channel];
        }
        for (size_t key = p->length; key < width; ++key) {
            keys[channel * width + key] = 0;
        }
    }
    for (size_t key = 0; key < p->length; ++key) {
        if ((key & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        memcpy(values + key * 64, (const float *)task->values + head * p->v_strides[0] + key * p->v_strides[1], 64 * sizeof(float));
    }
    return REDWOOD_OK;
}

static RedwoodStatus redwood_attention_block(void *opaque, size_t tile, size_t slot) {
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t tiles = p->queries / 4 + (p->queries % 4 != 0);
    size_t head = tile / tiles, first = tile % tiles * 4;
    size_t rows = p->queries - first < 4 ? p->queries - first : 4;
    size_t kv_head = head / (p->heads / p->kv_heads);
    size_t width = (p->length + 7) & ~(size_t)7;
    const float *keys = task->scratch + kv_head * 64 * width;
    const float *values = task->scratch + p->kv_heads * 64 * width + kv_head * 64 * width;
    float *scores = task->scratch + p->kv_heads * 128 * width + slot * 4 * width;
    const float *q[4];
    for (size_t row = 0; row < 4; ++row) {
        q[row] = (const float *)task->query + head * p->q_strides[0] + (first + (row < rows ? row : 0)) * p->q_strides[1];
    }
    float32x4_t scale = vdupq_n_f32(p->default_scale ? 0.125f : p->scale);
    for (size_t key = 0; key < width; key += 4) {
        if ((key & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
        for (size_t channel = 0; channel < 64; ++channel) {
            float32x4_t k = vld1q_f32(keys + channel * width + key);
            a = vfmaq_n_f32(a, k, q[0][channel]);
            b = vfmaq_n_f32(b, k, q[1][channel]);
            c = vfmaq_n_f32(c, k, q[2][channel]);
            d = vfmaq_n_f32(d, k, q[3][channel]);
        }
        vst1q_f32(scores + key, vmulq_f32(a, scale));
        vst1q_f32(scores + width + key, vmulq_f32(b, scale));
        vst1q_f32(scores + width * 2 + key, vmulq_f32(c, scale));
        vst1q_f32(scores + width * 3 + key, vmulq_f32(d, scale));
    }
    for (size_t row = 0; row < rows; ++row) {
        float *probability = scores + row * width;
        for (size_t key = p->length; key < width; ++key) {
            probability[key] = -INFINITY;
        }
        float32x4_t peak = vdupq_n_f32(-INFINITY);
        for (size_t key = 0; key < width; key += 4) {
            peak = vmaxq_f32(peak, vld1q_f32(probability + key));
        }
        float maximum = vmaxvq_f32(peak);
        float32x4_t total = vdupq_n_f32(0);
        for (size_t key = 0; key < width; key += 4) {
            float32x4_t value = exp_negative(vsubq_f32(vld1q_f32(probability + key), vdupq_n_f32(maximum)));
            vst1q_f32(probability + key, value);
            total = vaddq_f32(total, value);
        }
        float inverse = 1.0f / vaddvq_f32(total);
        for (size_t key = 0; key < width; key += 4) {
            vst1q_f32(probability + key, vmulq_f32(vld1q_f32(probability + key), vdupq_n_f32(inverse)));
        }
    }
    for (size_t channel = 0; channel < 64; channel += 8) {
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, b0 = a0, b1 = a0;
        float32x4_t c0 = a0, c1 = a0, d0 = a0, d1 = a0;
        for (size_t key = 0; key < p->length; ++key) {
            if ((key & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t v0 = vld1q_f32(values + key * 64 + channel);
            float32x4_t v1 = vld1q_f32(values + key * 64 + channel + 4);
            float32x4_t p0 = vdupq_n_f32(scores[key]);
            float32x4_t p1 = vdupq_n_f32(scores[width + key]);
            float32x4_t p2 = vdupq_n_f32(scores[width * 2 + key]);
            float32x4_t p3 = vdupq_n_f32(scores[width * 3 + key]);
            a0 = vfmaq_f32(a0, v0, p0);
            a1 = vfmaq_f32(a1, v1, p0);
            b0 = vfmaq_f32(b0, v0, p1);
            b1 = vfmaq_f32(b1, v1, p1);
            c0 = vfmaq_f32(c0, v0, p2);
            c1 = vfmaq_f32(c1, v1, p2);
            d0 = vfmaq_f32(d0, v0, p3);
            d1 = vfmaq_f32(d1, v1, p3);
        }
        float32x4_t result[4][2] = {{a0, a1}, {b0, b1}, {c0, c1}, {d0, d1}};
        for (size_t row = 0; row < rows; ++row) {
            float *output = (float *)task->output + ((first + row) * p->heads + head) * 64 + channel;
            vst1q_f32(output, result[row][0]);
            vst1q_f32(output + 4, result[row][1]);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus redwood_attention_blocks(void *opaque, size_t slot, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t count = p->heads * (p->queries / 4 + (p->queries % 4 != 0));
    /* Reuse score storage instead of materializing a quadratic attention matrix. */
    size_t slots = count < 64 ? count : 64;
    for (size_t tile = slot; tile < count; tile += slots) {
        RedwoodStatus status = redwood_attention_block(opaque, tile, slot);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static inline void attention_load16(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns, float32x4_t values[4]
) {
    if (dtype >= REDWOOD_ROW_INT8 && dtype <= REDWOOD_MXFP4 && columns != 0) {
        size_t column = index % columns;
        if (column % 16 == 0 && columns - column >= 16) {
            RedwoodPackedNeonRow row = redwood_packed_neon_row(data, dtype, index / columns, columns, rows);
            redwood_packed_neon_decode16(&row, column, values);
            return;
        }
    }
    for (size_t i = 0; i < 4; ++i) {
        values[i] = attention_load4(data, index + i * 4, dtype, rows, columns);
    }
}

static inline float scalar_float(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    if (dtype == REDWOOD_FP32) {
        return ((const float *)data)[index];
    }
    if (dtype == REDWOOD_FP16) {
        return (float)((const float16_t *)data)[index];
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(((const uint16_t *)data)[index]);
    }
    return redwood_packed_read_float(data, index, dtype, rows, columns);
}

static bool available_bf16(void) {
    static atomic_int cached = ATOMIC_VAR_INIT(0);
    int value = atomic_load_explicit(&cached, memory_order_relaxed);
    if (value) {
        return value == 2;
    }
    bool available = false;
#if defined(__APPLE__)
    int flag = 0;
    size_t size = sizeof(flag);
    available = sysctlbyname("hw.optional.arm.FEAT_BF16", &flag, &size, NULL, 0) == 0 && flag != 0;
#elif defined(__linux__) && defined(HWCAP2_BF16)
    available = (getauxval(AT_HWCAP2) & HWCAP2_BF16) != 0;
#endif
    atomic_store_explicit(&cached, available ? 2 : 1, memory_order_relaxed);
    return available;
}

static RedwoodStatus check_bf16(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!atomic_load_explicit(task->ordinary, memory_order_relaxed)) {
        return REDWOOD_OK;
    }
    size_t queries = p->queries * p->heads;
    size_t total = queries + p->length * p->kv_heads;
    size_t first = index * 128;
    size_t last = total - first < 128 ? total : first + 128;
    uint16x8_t minimum = vdupq_n_u16(UINT16_MAX), maximum = vdupq_n_u16(0);
    for (size_t row = first; row < last; ++row) {
        size_t base;
        const uint16_t *data;
        if (row < queries) {
            base = row / p->heads * p->q_strides[1] + row % p->heads * p->q_strides[0];
            data = task->query;
        } else {
            size_t key = row - queries;
            base = key / p->kv_heads * p->k_strides[1] + key % p->kv_heads * p->k_strides[0];
            data = task->keys;
        }
        size_t channel = 0;
        for (; p->key_dim - channel >= 8; channel += 8) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            uint16x8_t bits = vandq_u16(vld1q_u16(data + base + channel), vdupq_n_u16(0x7fff));
            maximum = vmaxq_u16(maximum, bits);
            bits = vbslq_u16(vceqq_u16(bits, vdupq_n_u16(0)), vdupq_n_u16(UINT16_MAX), bits);
            minimum = vminq_u16(minimum, bits);
        }
        for (; channel < p->key_dim; ++channel) {
            uint16_t bits = data[base + channel] & 0x7fff;
            if (bits && (bits < 0x2f80 || bits >= 0x4f80)) {
                atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
                return REDWOOD_OK;
            }
        }
    }
    /* Zeros and [2^-32, 2^32) keep BFDOT products and sums normal and finite. */
    if (vminvq_u16(minimum) < 0x2f80 || vmaxvq_u16(maximum) >= 0x4f80) {
        atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
    }
    return REDWOOD_OK;
}

BF16 static RedwoodStatus score_bf16(
    const RedwoodAttentionTask *task, size_t query, size_t key, float *score
) {
    const RedwoodAttentionParameters *p = task->parameters;
    const uint16_t *q = (const uint16_t *)task->query + query;
    const uint16_t *k = (const uint16_t *)task->keys + key;
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    size_t channel = 0;
    for (; p->key_dim - channel >= 32; channel += 32) {
        if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        a = dot_bf16(a, vld1q_u16(q + channel), vld1q_u16(k + channel));
        b = dot_bf16(b, vld1q_u16(q + channel + 8), vld1q_u16(k + channel + 8));
        c = dot_bf16(c, vld1q_u16(q + channel + 16), vld1q_u16(k + channel + 16));
        d = dot_bf16(d, vld1q_u16(q + channel + 24), vld1q_u16(k + channel + 24));
    }
    for (; p->key_dim - channel >= 8; channel += 8) {
        a = dot_bf16(a, vld1q_u16(q + channel), vld1q_u16(k + channel));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
    for (; channel < p->key_dim; ++channel) {
        sum += redwood_bf16(q[channel]) * redwood_bf16(k[channel]);
    }
    *score = sum;
    return REDWOOD_OK;
}

BF16 static RedwoodStatus score_bf16_rows(
    const RedwoodAttentionTask *task, size_t head, size_t first, size_t rows, size_t key, float *scores
) {
    const RedwoodAttentionParameters *p = task->parameters;
    const uint16_t *query = task->query;
    const uint16_t *keys = (const uint16_t *)task->keys + key;
    const uint16_t *q0 = query + head * p->q_strides[0] + first * p->q_strides[1];
    const uint16_t *q1 = q0 + (rows > 1 ? 1 * p->q_strides[1] : 0);
    const uint16_t *q2 = q0 + (rows > 2 ? 2 * p->q_strides[1] : 0);
    const uint16_t *q3 = q0 + (rows > 3 ? 3 * p->q_strides[1] : 0);
    float32x4_t a0 = vdupq_n_f32(0), b0 = a0;
    float32x4_t a1 = vdupq_n_f32(0), b1 = a1;
    float32x4_t a2 = vdupq_n_f32(0), b2 = a2;
    float32x4_t a3 = vdupq_n_f32(0), b3 = a3;
    size_t channel = 0;
    for (; p->key_dim - channel >= 16; channel += 16) {
        if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        uint16x8_t k0 = vld1q_u16(keys + channel), k1 = vld1q_u16(keys + channel + 8);
        a0 = dot_bf16(a0, vld1q_u16(q0 + channel), k0);
        b0 = dot_bf16(b0, vld1q_u16(q0 + channel + 8), k1);
        a1 = dot_bf16(a1, vld1q_u16(q1 + channel), k0);
        b1 = dot_bf16(b1, vld1q_u16(q1 + channel + 8), k1);
        a2 = dot_bf16(a2, vld1q_u16(q2 + channel), k0);
        b2 = dot_bf16(b2, vld1q_u16(q2 + channel + 8), k1);
        a3 = dot_bf16(a3, vld1q_u16(q3 + channel), k0);
        b3 = dot_bf16(b3, vld1q_u16(q3 + channel + 8), k1);
    }
    for (; p->key_dim - channel >= 8; channel += 8) {
        uint16x8_t k0 = vld1q_u16(keys + channel);
        a0 = dot_bf16(a0, vld1q_u16(q0 + channel), k0);
        a1 = dot_bf16(a1, vld1q_u16(q1 + channel), k0);
        a2 = dot_bf16(a2, vld1q_u16(q2 + channel), k0);
        a3 = dot_bf16(a3, vld1q_u16(q3 + channel), k0);
    }
    float sums[] = {
        vaddvq_f32(vaddq_f32(a0, b0)), vaddvq_f32(vaddq_f32(a1, b1)), vaddvq_f32(vaddq_f32(a2, b2)), vaddvq_f32(vaddq_f32(a3, b3))
    };
    for (; channel < p->key_dim; ++channel) {
        float k = redwood_bf16(keys[channel]);
        size_t base = head * p->q_strides[0] + first * p->q_strides[1] + channel;
        for (size_t row = 0; row < rows; ++row) {
            sums[row] += redwood_bf16(query[base + row * p->q_strides[1]]) * k;
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        scores[row] = sums[row];
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_attention_score(
    const RedwoodAttentionTask *task, size_t query, size_t key, float *score
) {
    const RedwoodAttentionParameters *p = task->parameters;
    if (task->use_bf16) {
        return score_bf16(task, query, key, score);
    }
    /* Low precision outputs must preserve the reference's rounding boundaries. */
    if (p->output_dtype != REDWOOD_FP32) {
        float sum = 0;
        for (size_t channel = 0; channel < p->key_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float q = scalar_float(task->query, query + channel * p->q_strides[2], p->q_dtype, p->q_rows, p->q_columns);
            float k = scalar_float(task->keys, key + channel * p->k_strides[2], p->k_dtype, p->k_rows, p->k_columns);
            sum += q * k;
        }
        *score = sum;
        return REDWOOD_OK;
    }
    size_t channel = 0;
    float32x4_t a = vdupq_n_f32(0.0f), b = a, c = a, d = a;
    if (p->q_strides[2] == 1 && p->k_strides[2] == 1) {
        for (; p->key_dim - channel >= 16; channel += 16) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t q[4], k[4];
            attention_load16(task->query, query + channel, p->q_dtype, p->q_rows, p->q_columns, q);
            attention_load16(task->keys, key + channel, p->k_dtype, p->k_rows, p->k_columns, k);
            a = vfmaq_f32(a, q[0], k[0]);
            b = vfmaq_f32(b, q[1], k[1]);
            c = vfmaq_f32(c, q[2], k[2]);
            d = vfmaq_f32(d, q[3], k[3]);
        }
        for (; p->key_dim - channel >= 4; channel += 4) {
            a = vfmaq_f32(a,
                attention_load4(task->query, query + channel, p->q_dtype, p->q_rows, p->q_columns),
                attention_load4(task->keys, key + channel, p->k_dtype, p->k_rows, p->k_columns));
        }
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
    for (; channel < p->key_dim; ++channel) {
        if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float q = redwood_packed_read_float(task->query, query + channel * p->q_strides[2], p->q_dtype, p->q_rows, p->q_columns);
        float k = redwood_packed_read_float(task->keys, key + channel * p->k_strides[2], p->k_dtype, p->k_rows, p->k_columns);
        sum += q * k;
    }
    *score = sum;
    return REDWOOD_OK;
}

static inline __attribute__((always_inline)) float32x4_t accumulate_bf16_keys4(
    float32x4_t sums, float32x4_t q0, float32x4_t q1, const uint16_t *keys, size_t stride
) {
    /* Transpose four keys eight channels at a time, preserving channel order. */
    uint16x8_t a = vld1q_u16(keys), b = vld1q_u16(keys + stride);
    uint16x8_t c = vld1q_u16(keys + 2 * stride), d = vld1q_u16(keys + 3 * stride);
    uint32x4_t ab0 = vreinterpretq_u32_u16(vzip1q_u16(a, b));
    uint32x4_t ab1 = vreinterpretq_u32_u16(vzip2q_u16(a, b));
    uint32x4_t cd0 = vreinterpretq_u32_u16(vzip1q_u16(c, d));
    uint32x4_t cd1 = vreinterpretq_u32_u16(vzip2q_u16(c, d));
    uint16x8_t k01 = vreinterpretq_u16_u32(vzip1q_u32(ab0, cd0));
    uint16x8_t k23 = vreinterpretq_u16_u32(vzip2q_u32(ab0, cd0));
    uint16x8_t k45 = vreinterpretq_u16_u32(vzip1q_u32(ab1, cd1));
    uint16x8_t k67 = vreinterpretq_u16_u32(vzip2q_u32(ab1, cd1));
    sums = vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(k01), 16)), q0, 0);
    sums = vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_high_n_u16(k01, 16)), q0, 1);
    sums = vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(k23), 16)), q0, 2);
    sums = vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_high_n_u16(k23, 16)), q0, 3);
    sums = vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(k45), 16)), q1, 0);
    sums = vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_high_n_u16(k45, 16)), q1, 1);
    sums = vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(k67), 16)), q1, 2);
    return vfmaq_laneq_f32(sums, vreinterpretq_f32_u32(vshll_high_n_u16(k67, 16)), q1, 3);
}

static inline void redwood_attention_scores16_bf16(
    const RedwoodAttentionTask *task, size_t query, size_t key, float *scores
) {
    const RedwoodAttentionParameters *p = task->parameters;
    const uint16_t *q = (const uint16_t *)task->query + query;
    const uint16_t *k0 = (const uint16_t *)task->keys + key;
    size_t stride = p->k_strides[1];
    const uint16_t *k1 = k0 + 4 * stride, *k2 = k0 + 8 * stride, *k3 = k0 + 12 * stride;
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    /* Four independent sums avoid stalling on every FMA result. */
    for (size_t channel = 0; channel < p->key_dim; channel += 8) {
        uint16x8_t bits = vld1q_u16(q + channel);
        float32x4_t q0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16));
        float32x4_t q1 = vreinterpretq_f32_u32(vshll_high_n_u16(bits, 16));
        a = accumulate_bf16_keys4(a, q0, q1, k0 + channel, stride);
        b = accumulate_bf16_keys4(b, q0, q1, k1 + channel, stride);
        c = accumulate_bf16_keys4(c, q0, q1, k2 + channel, stride);
        d = accumulate_bf16_keys4(d, q0, q1, k3 + channel, stride);
    }
    vst1q_f32(scores, a);
    vst1q_f32(scores + 4, b);
    vst1q_f32(scores + 8, c);
    vst1q_f32(scores + 12, d);
}

static inline RedwoodStatus redwood_attention_scores4_bf16(
    const RedwoodAttentionTask *task, size_t query, size_t key, float *scores
) {
    const RedwoodAttentionParameters *p = task->parameters;
    const uint16_t *q = (const uint16_t *)task->query + query;
    const uint16_t *k0 = (const uint16_t *)task->keys + key;
    size_t stride = p->k_strides[1];
    const uint16_t *k1 = k0 + stride;
    const uint16_t *k2 = k1 + stride;
    const uint16_t *k3 = k2 + stride;
    float32x4_t sums = vdupq_n_f32(0.0f);
    size_t channel = 0;
    for (; p->key_dim - channel >= 8; channel += 8) {
        if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        uint16x8_t bits = vld1q_u16(q + channel);
        float32x4_t q0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16));
        float32x4_t q1 = vreinterpretq_f32_u32(vshll_high_n_u16(bits, 16));
        sums = accumulate_bf16_keys4(sums, q0, q1, k0 + channel, stride);
    }
    for (; channel < p->key_dim; ++channel) {
        if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        uint16x4_t keys = {k0[channel], k1[channel], k2[channel], k3[channel]};
        sums = vfmaq_n_f32(sums, vreinterpretq_f32_u32(vshll_n_u16(keys, 16)), redwood_bf16(q[channel]));
    }
    vst1q_f32(scores, sums);
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_attention_scores4(
    const RedwoodAttentionTask *task, size_t query, size_t key, float *scores
) {
    const RedwoodAttentionParameters *p = task->parameters;
    if (p->q_dtype == REDWOOD_BF16 && p->k_dtype == REDWOOD_BF16 &&
        p->q_strides[2] == 1 && p->k_strides[2] == 1) {
        return redwood_attention_scores4_bf16(task, query, key, scores);
    }
    float32x4_t sums = vdupq_n_f32(0);
    for (size_t channel = 0; channel < p->key_dim; ++channel) {
        if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t offset = key + channel * p->k_strides[2];
        float32x4_t keys;
        if (p->k_dtype == REDWOOD_FP16 || p->k_dtype == REDWOOD_BF16) {
            const uint16_t *input = task->keys;
            uint16x4_t bits = {
                input[offset], input[offset + p->k_strides[1]],
                input[offset + 2 * p->k_strides[1]], input[offset + 3 * p->k_strides[1]]
            };
            keys = p->k_dtype == REDWOOD_FP16 ? vcvt_f32_f16(vreinterpret_f16_u16(bits)) :
                vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
        } else {
            float lanes[] = {
                scalar_float(task->keys, offset, p->k_dtype, p->k_rows, p->k_columns),
                scalar_float(task->keys, offset + p->k_strides[1], p->k_dtype, p->k_rows, p->k_columns),
                scalar_float(task->keys, offset + 2 * p->k_strides[1], p->k_dtype, p->k_rows, p->k_columns),
                scalar_float(task->keys, offset + 3 * p->k_strides[1], p->k_dtype, p->k_rows, p->k_columns)
            };
            keys = vld1q_f32(lanes);
        }
        float q = scalar_float(task->query, query + channel * p->q_strides[2], p->q_dtype, p->q_rows, p->q_columns);
        sums = vfmaq_n_f32(sums, keys, q);
    }
    vst1q_f32(scores, sums);
    return REDWOOD_OK;
}


static RedwoodStatus attention_short_queries(
    const RedwoodAttentionTask *task, size_t head, size_t kv_head, size_t first, size_t last
) {
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t rows = last - first;
    float scores[4][64];
    float accumulator[4][256];
    size_t ends[4], queries[4];
    float denominator[4];
    size_t common = p->length;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int64_t position = (int64_t)p->length - (int64_t)p->queries + (int64_t)(first + row);
        ends[row] = p->causal ? (position < 0 ? 0 : (size_t)position + 1) : p->length;
        if (ends[row] < common) {
            common = ends[row];
        }
        queries[row] = head * p->q_strides[0] + (first + row) * p->q_strides[1];
    }
    common -= common % 4;
    for (size_t key = 0; key < common; key += 4) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const uint16_t *k0 = (const uint16_t *)task->keys + kv_head * p->k_strides[0] + key * p->k_strides[1];
        const uint16_t *k1 = k0 + p->k_strides[1];
        const uint16_t *k2 = k1 + p->k_strides[1];
        const uint16_t *k3 = k2 + p->k_strides[1];
        float32x4_t sums[4];
        for (size_t row = 0; row < rows; ++row) {
            sums[row] = vdupq_n_f32(0);
        }
        for (size_t channel = 0; channel < p->key_dim; channel += 4) {
            uint16x4_t a = vld1_u16(k0 + channel), b = vld1_u16(k1 + channel);
            uint16x4_t c = vld1_u16(k2 + channel), d = vld1_u16(k3 + channel);
            uint32x2_t ab_even = vreinterpret_u32_u16(vtrn1_u16(a, b));
            uint32x2_t ab_odd = vreinterpret_u32_u16(vtrn2_u16(a, b));
            uint32x2_t cd_even = vreinterpret_u32_u16(vtrn1_u16(c, d));
            uint32x2_t cd_odd = vreinterpret_u32_u16(vtrn2_u16(c, d));
            float32x4_t keys0 = vreinterpretq_f32_u32(vshll_n_u16(vreinterpret_u16_u32(vtrn1_u32(ab_even, cd_even)), 16));
            float32x4_t keys1 = vreinterpretq_f32_u32(vshll_n_u16(vreinterpret_u16_u32(vtrn1_u32(ab_odd, cd_odd)), 16));
            float32x4_t keys2 = vreinterpretq_f32_u32(vshll_n_u16(vreinterpret_u16_u32(vtrn2_u32(ab_even, cd_even)), 16));
            float32x4_t keys3 = vreinterpretq_f32_u32(vshll_n_u16(vreinterpret_u16_u32(vtrn2_u32(ab_odd, cd_odd)), 16));
            for (size_t row = 0; row < rows; ++row) {
                const uint16_t *q = (const uint16_t *)task->query + queries[row] + channel;
                float32x4_t query = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(q), 16));
                sums[row] = vfmaq_laneq_f32(sums[row], keys0, query, 0);
                sums[row] = vfmaq_laneq_f32(sums[row], keys1, query, 1);
                sums[row] = vfmaq_laneq_f32(sums[row], keys2, query, 2);
                sums[row] = vfmaq_laneq_f32(sums[row], keys3, query, 3);
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            vst1q_f32(scores[row] + key, sums[row]);
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t key = common; key < ends[row]; ++key) {
            size_t base = kv_head * p->k_strides[0] + key * p->k_strides[1];
            RedwoodStatus status = REDWOOD_OK;
            if (ends[row] - key / 4 * 4 >= 4) {
                if (key % 4 == 0) {
                    status = redwood_attention_scores4(task, queries[row], base, scores[row] + key);
                }
            } else {
                status = redwood_attention_score(task, queries[row], base, &scores[row][key]);
            }
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        float maximum = -INFINITY;
        for (size_t key = 0; key < ends[row]; ++key) {
            scores[row][key] *= scale;
            maximum = fmaxf(maximum, scores[row][key]);
        }
        float peak = maximum == -INFINITY ? 0.0f : maximum;
        float total = 0.0f;
        for (size_t key = 0; key < ends[row]; ++key) {
            scores[row][key] = expf(scores[row][key] - peak);
            total += scores[row][key];
        }
        denominator[row] = total;
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            accumulator[row][channel] = 0.0f;
        }
    }
    size_t max_end = ends[rows - 1];
    uint32x4_t nan_flags = vdupq_n_u32(0);
    for (size_t channel = 0; channel < p->value_dim; channel += 16) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t sums[4][4];
        for (size_t row = 0; row < rows; ++row) {
            for (size_t part = 0; part < 4; ++part) {
                sums[row][part] = vdupq_n_f32(0.0f);
            }
        }
        for (size_t key = 0; key < max_end; ++key) {
            float32x4_t values[4];
            size_t base = kv_head * p->v_strides[0] + key * p->v_strides[1] + channel;
            attention_load16(task->values, base, p->v_dtype, p->v_rows, p->v_columns, values);
            for (size_t row = 0; row < rows; ++row) {
                if (key < ends[row]) {
                    for (size_t part = 0; part < 4; ++part) {
                        sums[row][part] = vfmaq_n_f32(sums[row][part], values[part], scores[row][key]);
                    }
                }
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            for (size_t part = 0; part < 4; ++part) {
                vst1q_f32(accumulator[row] + channel + 4 * part, sums[row][part]);
                uint32x4_t magnitude = vandq_u32(vreinterpretq_u32_f32(sums[row][part]), vdupq_n_u32(0x7fffffff));
                nan_flags = vorrq_u32(nan_flags, vcgtq_u32(magnitude, vdupq_n_u32(0x7f800000)));
            }
        }
    }
    if (vmaxvq_u32(nan_flags)) {
        return REDWOOD_ERROR;
    }
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t output = ((first + row) * p->heads + head) * p->value_dim;
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            RedwoodValue value;
            value.f = accumulator[row][channel] / (denominator[row] > 0.0f ? denominator[row] : 1.0f);
            redwood_store(task->output, output + channel, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

static bool attention_default_fpcr(void);

static bool grouped_16bit_layout(const RedwoodAttentionTask *task) {
    const RedwoodAttentionParameters *p = task->parameters;
    return attention_16bit_types(p) && p->key_dim <= 256 && p->key_dim % 8 == 0 &&
        p->value_dim <= 256 && p->value_dim % 8 == 0 &&
        p->q_strides[2] == 1 && p->k_strides[2] == 1 && p->v_strides[2] == 1 &&
        (((uintptr_t)task->query | (uintptr_t)task->keys | (uintptr_t)task->values) & 1) == 0;
}

static inline float32x4_t widen_16bit(uint16x4_t bits, bool fp16) {
    return fp16 ? vcvt_f32_f16(vreinterpret_f16_u16(bits)) :
        vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline float32x4_t widen_high_16bit(uint16x8_t bits, bool fp16) {
    return fp16 ? vcvt_high_f32_f16(vreinterpretq_f16_u16(bits)) :
        vreinterpretq_f32_u32(vshll_high_n_u16(bits, 16));
}

static inline __attribute__((always_inline)) float32x4_t grouped_score_channels(
    float32x4_t sum, float32x4x4_t q, const uint16_t *key, bool fp16
) {
    float32x4_t k = widen_16bit(vld1_u16(key), fp16);
    sum = vfmaq_laneq_f32(sum, q.val[0], k, 0);
    sum = vfmaq_laneq_f32(sum, q.val[1], k, 1);
    sum = vfmaq_laneq_f32(sum, q.val[2], k, 2);
    return vfmaq_laneq_f32(sum, q.val[3], k, 3);
}

static inline void grouped_store_scores(
    float *const scores[4], size_t offset, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d
) {
    float32x4_t ab0 = vtrn1q_f32(a, b), ab1 = vtrn2q_f32(a, b);
    float32x4_t cd0 = vtrn1q_f32(c, d), cd1 = vtrn2q_f32(c, d);
    vst1q_f32(scores[0] + offset, vcombine_f32(vget_low_f32(ab0), vget_low_f32(cd0)));
    vst1q_f32(scores[1] + offset, vcombine_f32(vget_low_f32(ab1), vget_low_f32(cd1)));
    vst1q_f32(scores[2] + offset, vcombine_f32(vget_high_f32(ab0), vget_high_f32(cd0)));
    vst1q_f32(scores[3] + offset, vcombine_f32(vget_high_f32(ab1), vget_high_f32(cd1)));
}

static inline __attribute__((always_inline)) void grouped_scores(
    const float *queries, const uint16_t *keys, size_t width, size_t stride,
    float *const scores[4], size_t offset, size_t count, bool fp16
) {
    float32x4_t sums[16];
    for (size_t j = 0; j < count; ++j) {
        sums[j] = vdupq_n_f32(0);
    }
    for (size_t channel = 0; channel < width; channel += 4) {
        float32x4x4_t q = vld1q_f32_x4(queries + 4 * channel);
        for (size_t j = 0; j < count; ++j) {
            sums[j] = grouped_score_channels(sums[j], q, keys + channel + j * stride, fp16);
        }
    }
    for (size_t j = 0; j < count; j += 4) {
        grouped_store_scores(scores, offset + j, sums[j], sums[j + 1], sums[j + 2], sums[j + 3]);
    }
}

static void grouped_pack_queries(
    const RedwoodAttentionTask *task, const size_t queries[4], float *transposed
) {
    const RedwoodAttentionParameters *p = task->parameters;
    const uint16_t *query[4];
    bool fp16 = p->q_dtype == REDWOOD_FP16;
    for (size_t row = 0; row < 4; ++row) {
        query[row] = (const uint16_t *)task->query + queries[row];
    }
    /* SIMD lanes are independent queries, preserving each dot product's channel order. */
    for (size_t channel = 0; channel < p->key_dim; channel += 4) {
        float32x4x4_t q = {{
            widen_16bit(vld1_u16(query[0] + channel), fp16),
            widen_16bit(vld1_u16(query[1] + channel), fp16),
            widen_16bit(vld1_u16(query[2] + channel), fp16),
            widen_16bit(vld1_u16(query[3] + channel), fp16)
        }};
        vst4q_f32(transposed + channel * 4, q);
    }
}

static bool grouped_normalize_scores(
    float *scores, size_t count, float scale, float *maximum, float *denominator, float *previous,
    bool vectorize
) {
    float32x4_t peaks = vdupq_n_f32(-INFINITY);
    size_t key = 0;
    for (; vectorize && count - key >= 4; key += 4) {
        float32x4_t scaled = vmulq_n_f32(vld1q_f32(scores + key), scale);
        vst1q_f32(scores + key, scaled);
        peaks = vmaxq_f32(peaks, scaled);
    }
    float peak = vmaxvq_f32(peaks);
    if (isnan(peak)) {
        return false;
    }
    for (; key < count; ++key) {
        if (isnan(scores[key])) {
            return false;
        }
        scores[key] *= scale;
        peak = fmaxf(peak, scores[key]);
    }
    float next = fmaxf(*maximum, peak);
    float normalizer = next == -INFINITY ? 0.0f : next;
    *previous = *maximum == -INFINITY ? 0.0f : expf(*maximum - normalizer);
    /* Keep the reduction order stable across attention tiles. */
    float sum = 0;
    for (key = 0; key < count; ++key) {
        scores[key] = expf(scores[key] - normalizer);
        sum += scores[key];
    }
    *denominator = *denominator * *previous + sum;
    *maximum = next;
    return true;
}

static inline __attribute__((always_inline)) void grouped_values(
    float *const accumulator[4], const uint16_t *values, size_t stride, float *const scores[4],
    size_t rows, size_t width, size_t count, size_t channel, bool fp16
) {
    float32x4_t sums[16];
    for (size_t row = 0; row < rows; ++row) {
        for (size_t i = 0; i < width / 4; ++i) {
            sums[row * (width / 4) + i] = vld1q_f32(accumulator[row] + channel + 4 * i);
        }
    }
    /* Load four weights per head together, keeping the FMA order across keys. */
    size_t key = 0;
    for (; count - key >= 4; key += 4) {
        float32x4_t weights[4];
        for (size_t row = 0; row < rows; ++row) {
            weights[row] = vld1q_f32(scores[row] + key);
        }
        for (size_t lane = 0; lane < 4; ++lane) {
            for (size_t i = 0; i < width / 8; ++i) {
                uint16x8_t bits = vld1q_u16(values + channel + (key + lane) * stride + 8 * i);
                float32x4_t lo = widen_16bit(vget_low_u16(bits), fp16);
                float32x4_t hi = widen_high_16bit(bits, fp16);
                for (size_t row = 0; row < rows; ++row) {
                    size_t j = row * (width / 4) + i * 2;
                    sums[j] = vfmaq_n_f32(sums[j], lo, weights[row][lane]);
                    sums[j + 1] = vfmaq_n_f32(sums[j + 1], hi, weights[row][lane]);
                }
            }
        }
    }
    for (; key < count; ++key) {
        for (size_t i = 0; i < width / 8; ++i) {
            uint16x8_t bits = vld1q_u16(values + channel + key * stride + 8 * i);
            float32x4_t lo = widen_16bit(vget_low_u16(bits), fp16);
            float32x4_t hi = widen_high_16bit(bits, fp16);
            for (size_t row = 0; row < rows; ++row) {
                size_t j = row * (width / 4) + i * 2;
                sums[j] = vfmaq_n_f32(sums[j], lo, scores[row][key]);
                sums[j + 1] = vfmaq_n_f32(sums[j + 1], hi, scores[row][key]);
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t i = 0; i < width / 4; ++i) {
            vst1q_f32(accumulator[row] + channel + 4 * i, sums[row * (width / 4) + i]);
        }
    }
}

static bool store_bf16_attention(
    uint16_t *output, const float *accumulator, size_t width, float divisor
) {
    uint32x4_t valid = vdupq_n_u32(UINT32_MAX);
    for (size_t channel = 0; channel < width; channel += 4) {
        float32x4_t v = vdivq_f32(vld1q_f32(accumulator + channel), vdupq_n_f32(divisor));
        valid = vandq_u32(valid, vceqq_f32(v, v));
        uint32x4_t bits = vreinterpretq_u32_f32(v);
        /* Match redwood_to_bf16 round-to-nearest, ties-to-even. */
        uint32x4_t odd = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
        uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), odd);
        vst1_u16(output + channel, vshrn_n_u32(vaddq_u32(bits, bias), 16));
    }
    return vminvq_u32(valid) != 0;
}

static RedwoodStatus grouped_16bit_attention(
    const RedwoodAttentionTask *task, size_t kv_head, size_t begin,
    const size_t queries[4], const size_t outputs[4], const size_t ends[4], size_t rows
) {
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    bool fp16 = p->q_dtype == REDWOOD_FP16;
    size_t key_base = kv_head * p->k_strides[0];
    size_t value_base = kv_head * p->v_strides[0];
    float score_rows[4][64], accumulator_rows[4][256];
    float *scores[4], *accumulator[4];
    float maximum[4], denominator[4];
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    for (size_t row = 0; row < 4; ++row) {
        scores[row] = score_rows[row];
        accumulator[row] = accumulator_rows[row];
        memset(accumulator[row], 0, p->value_dim * sizeof(float));
        maximum[row] = -INFINITY;
        denominator[row] = 0;
    }
    float transposed[256 * 4];
    grouped_pack_queries(task, queries, transposed);
    bool bf16_decode = p->queries == 1 && !fp16;
    for (size_t block = begin; block < ends[3]; block += 64) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t counts[4];
        for (size_t row = 0; row < 4; ++row) {
            size_t remaining = ends[row] > block ? ends[row] - block : 0;
            counts[row] = remaining < 64 ? remaining : 64;
        }
        size_t max_count = counts[3], common_count = counts[0];
        size_t key = 0;
        while (max_count - key >= 8) {
            size_t tile = bf16_decode && max_count - key >= 16 ? 16 : 8;
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const uint16_t *keys = (const uint16_t *)task->keys + key_base + (block + key) * p->k_strides[1];
            if (p->queries == 1 && p->k_strides[1] > p->key_dim && ends[3] - block - key >= tile + 16) {
                const uint16_t *values = (const uint16_t *)task->values + value_base + (block + key) * p->v_strides[1];
                for (size_t i = 0; i < tile; ++i) {
                    for (size_t channel = 0; channel < p->key_dim; channel += 64) {
                        __builtin_prefetch(keys + (i + 16) * p->k_strides[1] + channel);
                    }
                    for (size_t channel = 0; channel < p->value_dim; channel += 64) {
                        __builtin_prefetch(values + i * p->v_strides[1] + channel);
                    }
                }
            }
            if (tile == 16) {
                grouped_scores(transposed, keys, p->key_dim, p->k_strides[1], scores, key, 16, false);
            } else {
                grouped_scores(transposed, keys, p->key_dim, p->k_strides[1], scores, key, 8, fp16);
            }
            key += tile;
        }
        if (max_count - key >= 4) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const uint16_t *keys = (const uint16_t *)task->keys + key_base + (block + key) * p->k_strides[1];
            grouped_scores(transposed, keys, p->key_dim, p->k_strides[1], scores, key, 4, fp16);
            key += 4;
        }
        for (; key < max_count; ++key) {
            const uint16_t *k = (const uint16_t *)task->keys + key_base + (block + key) * p->k_strides[1];
            float32x4_t sum = vdupq_n_f32(0);
            for (size_t channel = 0; channel < p->key_dim; channel += 4) {
                float32x4x4_t q = vld1q_f32_x4(transposed + 4 * channel);
                sum = grouped_score_channels(sum, q, k + channel, fp16);
            }
            for (size_t row = 0; row < 4; ++row) {
                scores[row][key] = sum[row];
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            if (!counts[row]) {
                continue;
            }
            float previous;
            if (!grouped_normalize_scores(scores[row], counts[row], scale, &maximum[row],
                                          &denominator[row], &previous, bf16_decode)) {
                return REDWOOD_ERROR;
            }
            for (size_t channel = 0; channel < p->value_dim; ++channel) {
                accumulator[row][channel] *= previous;
            }
        }
        const uint16_t *values = (const uint16_t *)task->values + value_base + block * p->v_strides[1];
        /* Keep 16 vector sums live and reuse each value across the active heads. */
        size_t width = rows == 2 && p->value_dim % 32 == 0 ? 32 : p->value_dim % 16 == 0 ? 16 : 8;
        for (size_t channel = 0; channel < p->value_dim; channel += width) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            if (width == 32) {
                grouped_values(accumulator, values, p->v_strides[1], scores, 2, 32, common_count, channel, fp16);
            } else if (width == 16) {
                grouped_values(accumulator, values, p->v_strides[1], scores, 4, 16, common_count, channel, fp16);
            } else {
                grouped_values(accumulator, values, p->v_strides[1], scores, 4, 8, common_count, channel, fp16);
            }
        }
        if (common_count < max_count) {
            for (size_t row = 0; row < 4; ++row) {
                for (size_t channel = 0; channel < p->value_dim; channel += 8) {
                    if (context->is_cancelled(context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    float32x4_t a = vld1q_f32(accumulator[row] + channel);
                    float32x4_t b = vld1q_f32(accumulator[row] + channel + 4);
                    for (size_t key = common_count; key < counts[row]; ++key) {
                        const uint16_t *value = (const uint16_t *)task->values +
                            value_base + (block + key) * p->v_strides[1] + channel;
                        uint16x8_t bits = vld1q_u16(value);
                        float32x4_t v0 = widen_16bit(vget_low_u16(bits), fp16);
                        float32x4_t v1 = widen_high_16bit(bits, fp16);
                        a = vfmaq_n_f32(a, v0, scores[row][key]);
                        b = vfmaq_n_f32(b, v1, scores[row][key]);
                    }
                    vst1q_f32(accumulator[row] + channel, a);
                    vst1q_f32(accumulator[row] + channel + 4, b);
                }
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float divisor = denominator[row] > 0.0f ? denominator[row] : 1.0f;
        if (bf16_decode && ((uintptr_t)task->output & 1) == 0) {
            uint16_t *output = (uint16_t *)task->output + outputs[row];
            if (!store_bf16_attention(output, accumulator[row], p->value_dim, divisor)) {
                return REDWOOD_ERROR;
            }
            continue;
        }
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            float value = accumulator[row][channel] / divisor;
            if (isnan(value)) {
                return REDWOOD_ERROR;
            }
            redwood_store(task->output, outputs[row] + channel, p->output_dtype, (RedwoodValue){.f = value});
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus grouped_prefill(
    const RedwoodAttentionTask *task, size_t head, size_t kv_head, size_t first
) {
    const RedwoodAttentionParameters *p = task->parameters;
    size_t queries[4], outputs[4], ends[4];
    for (size_t row = 0; row < 4; ++row) {
        size_t position = first + row;
        queries[row] = head * p->q_strides[0] + position * p->q_strides[1];
        outputs[row] = (position * p->heads + head) * p->value_dim;
        int64_t end = (int64_t)p->length - (int64_t)(p->queries - position) + 1;
        ends[row] = p->causal ? (end < 0 ? 0 : (size_t)end) : p->length;
    }
    return grouped_16bit_attention(task, kv_head, 0, queries, outputs, ends, 4);
}

static void accumulate_bf16_values64(
    float *accumulator, const uint16_t *values, size_t stride,
    const float *scores, size_t count, float previous
) {
    float32x4_t sums[16];
    for (size_t i = 0; i < 16; ++i) {
        sums[i] = vmulq_n_f32(vld1q_f32(accumulator + 4 * i), previous);
    }
    for (size_t key = 0; key < count; ++key) {
        for (size_t i = 0; i < 8; ++i) {
            uint16x8_t bits = vld1q_u16(values + key * stride + 8 * i);
            sums[2 * i] = vfmaq_n_f32(sums[2 * i], widen_16bit(vget_low_u16(bits), false), scores[key]);
            sums[2 * i + 1] = vfmaq_n_f32(sums[2 * i + 1], widen_high_16bit(bits, false), scores[key]);
        }
    }
    for (size_t i = 0; i < 16; ++i) {
        vst1q_f32(accumulator + 4 * i, sums[i]);
    }
}

static inline RedwoodStatus redwood_attention_task(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = (const RedwoodAttentionTask *)opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    bool score16 = p->output_dtype == REDWOOD_BF16 && p->q_dtype == REDWOOD_BF16 &&
        p->k_dtype == REDWOOD_BF16 && p->q_strides[2] == 1 && p->k_strides[2] == 1 &&
        p->key_dim <= 256 && p->key_dim % 8 == 0 &&
        (((uintptr_t)task->query | (uintptr_t)task->keys) & 1) == 0;
    size_t query_tile = legacy_query_tile(p, task->context->thread_pool->worker_count);
    size_t tiles = p->queries / query_tile + (p->queries % query_tile != 0);
    size_t head = index / tiles;
    size_t kv_head = head / (p->heads / p->kv_heads);
    size_t first = (index % tiles) * query_tile;
    size_t last = p->queries - first < query_tile ? p->queries : first + query_tile;
    if (last - first >= 2 && p->queries <= 64 && p->length <= 64 &&
        p->q_dtype == REDWOOD_BF16 && p->k_dtype == REDWOOD_BF16 &&
        p->v_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 &&
        p->key_dim <= 256 && p->key_dim % 16 == 0 &&
        p->value_dim <= 256 && p->value_dim % 16 == 0 &&
        p->q_strides[2] == 1 && p->k_strides[2] == 1 && p->v_strides[2] == 1 &&
        (!p->windowed || p->window >= p->length) &&
        (((uintptr_t)task->query | (uintptr_t)task->keys | (uintptr_t)task->values) & 1) == 0) {
        bool complete = true;
        for (size_t begin = first; begin < last; begin += 4) {
            size_t end = last - begin < 4 ? last : begin + 4;
            RedwoodStatus status = attention_short_queries(task, head, kv_head, begin, end);
            if (status == REDWOOD_ERROR) {
                complete = false;
                break;
            }
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        if (complete) {
            return REDWOOD_OK;
        }
    }
    if (last - first >= 4 && p->length >= 64 &&
        grouped_16bit_layout(task) && (!p->windowed || p->window >= p->length) &&
        attention_default_fpcr()) {
        for (; last - first >= 4; first += 4) {
            RedwoodStatus status = grouped_prefill(task, head, kv_head, first);
            if (status == REDWOOD_ERROR) {
                break;
            }
            if (status != REDWOOD_OK) {
                return status;
            }
        }
    }
    float *scores = task->scratch + index * (p->value_dim + 64);
    float *accumulator = scores + 64;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    bool bf16_decode = score16 && p->queries == 1 && p->heads == p->kv_heads && attention_default_fpcr();
    bool values64 = p->v_dtype == REDWOOD_BF16 && p->v_strides[2] == 1 && ((uintptr_t)task->values & 1) == 0 &&
        (p->value_dim == 64 || (bf16_decode && p->value_dim <= 256 && p->value_dim % 64 == 0));
    for (size_t qi = first; qi < last; ++qi) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            accumulator[channel] = 0.0f;
        }
        int64_t position = (int64_t)p->length - (int64_t)p->queries + (int64_t)qi;
        size_t end = p->causal ? (position < 0 ? 0 : (size_t)position + 1) : p->length;
        size_t begin = 0;
        if (p->windowed && position >= 0 && (uint64_t)position + 1 > p->window) {
            begin = (size_t)position + 1 - p->window;
        }
        size_t query = head * p->q_strides[0] + qi * p->q_strides[1];
        float maximum = -INFINITY;
        float denominator = 0.0f;
        for (size_t block = begin; block < end; block += 64) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = end - block < 64 ? end - block : 64;
            float block_maximum = -INFINITY;
            size_t scored = 0;
            if (score16) {
                for (; count - scored >= 16; scored += 16) {
                    if (task->context->is_cancelled(task->context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    size_t key = kv_head * p->k_strides[0] + (block + scored) * p->k_strides[1];
                    /* With interleaved heads, bring in upcoming keys and the current values together. */
                    if (values64 && p->k_strides[1] > p->key_dim && end - block - scored >= 32) {
                        size_t value = kv_head * p->v_strides[0] + (block + scored) * p->v_strides[1];
                        const uint16_t *keys = (const uint16_t *)task->keys + key + 16 * p->k_strides[1];
                        const uint16_t *values = (const uint16_t *)task->values + value;
                        for (size_t row = 0; row < 16; ++row) {
                            __builtin_prefetch(keys + row * p->k_strides[1]);
                            __builtin_prefetch(values + row * p->v_strides[1]);
                        }
                        /* A misaligned BF16 row can straddle two 128-byte cache lines. */
                        if (bf16_decode && p->key_dim == 64 && p->value_dim == 64 &&
                            (((uintptr_t)keys | (uintptr_t)values) & 127)) {
                            for (size_t row = 0; row < 16; ++row) {
                                __builtin_prefetch(keys + row * p->k_strides[1] + 63);
                                __builtin_prefetch(values + row * p->v_strides[1] + 63);
                            }
                        }
                    }
                    redwood_attention_scores16_bf16(task, query, key, scores + scored);
                }
            }
            /* Overlap the previous tile to keep partial groups on the SIMD path. */
            if (bf16_decode && scored && scored < count) {
                size_t key = kv_head * p->k_strides[0] + (block + count - 16) * p->k_strides[1];
                redwood_attention_scores16_bf16(task, query, key, scores + count - 16);
                scored = count;
            }
            for (size_t j = scored; j < count; ++j) {
                size_t key = kv_head * p->k_strides[0] + (block + j) * p->k_strides[1];
                if (p->output_dtype != REDWOOD_FP32 && count - (j / 4) * 4 >= 4) {
                    if (j % 4 == 0) {
                        RedwoodStatus status = redwood_attention_scores4(task, query, key, scores + j);
                        if (status != REDWOOD_OK) {
                            return status;
                        }
                    }
                } else {
                    RedwoodStatus status = redwood_attention_score(task, query, key, &scores[j]);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                }
            }
            size_t j = 0;
            if (bf16_decode) {
                float32x4_t peaks = vdupq_n_f32(-INFINITY);
                for (; count - j >= 4; j += 4) {
                    float32x4_t scaled = vmulq_n_f32(vld1q_f32(scores + j), scale);
                    vst1q_f32(scores + j, scaled);
                    peaks = vmaxnmq_f32(peaks, scaled);
                }
                block_maximum = vmaxnmvq_f32(peaks);
            }
            for (; j < count; ++j) {
                scores[j] *= scale;
                block_maximum = fmaxf(block_maximum, scores[j]);
            }
            float next_maximum = fmaxf(maximum, block_maximum);
            float normalization_peak = next_maximum == -INFINITY ? 0.0f : next_maximum;
            float previous = maximum == -INFINITY ? 0.0f : expf(maximum - normalization_peak);
            float32x4_t block_total = vdupq_n_f32(0);
            j = 0;
            for (; p->output_dtype == REDWOOD_FP32 && count - j >= 4; j += 4) {
                float32x4_t values = exp_negative(vsubq_f32(vld1q_f32(scores + j), vdupq_n_f32(normalization_peak)));
                vst1q_f32(scores + j, values);
                block_total = vaddq_f32(block_total, values);
            }
            float block_sum = vaddvq_f32(block_total);
            for (; j < count; ++j) {
                scores[j] = expf(scores[j] - normalization_peak);
                block_sum += scores[j];
            }
            denominator = denominator * previous + block_sum;
            maximum = next_maximum;
            if (values64) {
                size_t value = kv_head * p->v_strides[0] + block * p->v_strides[1];
                for (size_t channel = 0; channel < p->value_dim; channel += 64) {
                    accumulate_bf16_values64(accumulator + channel, (const uint16_t *)task->values + value + channel,
                        p->v_strides[1], scores, count, previous);
                }
                continue;
            }
            for (size_t channel = 0; channel < p->value_dim; ++channel) {
                if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                accumulator[channel] *= previous;
            }
            size_t channel = 0;
            if (p->v_strides[2] == 1) {
                for (; p->value_dim - channel >= 16; channel += 16) {
                    if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    float32x4_t a = vld1q_f32(accumulator + channel);
                    float32x4_t b = vld1q_f32(accumulator + channel + 4);
                    float32x4_t c = vld1q_f32(accumulator + channel + 8);
                    float32x4_t d = vld1q_f32(accumulator + channel + 12);
                    for (size_t j = 0; j < count; ++j) {
                        size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1] + channel;
                        float32x4_t v[4];
                        attention_load16(task->values, value, p->v_dtype, p->v_rows, p->v_columns, v);
                        a = vfmaq_n_f32(a, v[0], scores[j]);
                        b = vfmaq_n_f32(b, v[1], scores[j]);
                        c = vfmaq_n_f32(c, v[2], scores[j]);
                        d = vfmaq_n_f32(d, v[3], scores[j]);
                    }
                    vst1q_f32(accumulator + channel, a);
                    vst1q_f32(accumulator + channel + 4, b);
                    vst1q_f32(accumulator + channel + 8, c);
                    vst1q_f32(accumulator + channel + 12, d);
                }
                for (; p->value_dim - channel >= 4; channel += 4) {
                    float32x4_t a = vld1q_f32(accumulator + channel);
                    for (size_t j = 0; j < count; ++j) {
                        size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1] + channel;
                        a = vfmaq_n_f32(a, attention_load4(task->values, value, p->v_dtype, p->v_rows, p->v_columns), scores[j]);
                    }
                    vst1q_f32(accumulator + channel, a);
                }
            }
            for (; channel < p->value_dim; ++channel) {
                if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                for (size_t j = 0; j < count; ++j) {
                    size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1] + channel * p->v_strides[2];
                    accumulator[channel] += scores[j] * redwood_packed_read_float(task->values, value, p->v_dtype, p->v_rows, p->v_columns);
                }
            }
        }
        size_t output = (qi * p->heads + head) * p->value_dim;
        if (bf16_decode && values64 && ((uintptr_t)task->output & 1) == 0 &&
            store_bf16_attention((uint16_t *)task->output + output, accumulator, p->value_dim,
                                 denominator > 0.0f ? denominator : 1.0f)) {
            continue;
        }
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            RedwoodValue value;
            value.f = accumulator[channel] / (denominator > 0.0f ? denominator : 1.0f);
            redwood_store(task->output, output + channel, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

static inline float32x4_t tiled_load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static void decode_scores64(
    float *scores, const float *query, const float *keys, size_t stride, size_t count, float scale
) {
    for (size_t key = 0; key < count; ++key) {
        const float *k = keys + key * stride;
        float32x4_t a = vdupq_n_f32(0), b = a;
        for (size_t channel = 0; channel < 64; channel += 8) {
            a = vfmaq_f32(a, vld1q_f32(query + channel), vld1q_f32(k + channel));
            b = vfmaq_f32(b, vld1q_f32(query + channel + 4), vld1q_f32(k + channel + 4));
        }
        scores[key] = vaddvq_f32(vaddq_f32(a, b)) * scale;
    }
}

static void decode_values64(
    float *accumulator, const float *scores, const float *values, size_t stride, size_t count
) {
    float32x4_t sums[16];
    for (size_t i = 0; i < 16; ++i) {
        sums[i] = vld1q_f32(accumulator + 4 * i);
    }
    for (size_t key = 0; key < count; ++key) {
        const float *value = values + key * stride;
        for (size_t i = 0; i < 16; ++i) {
            sums[i] = vfmaq_n_f32(sums[i], vld1q_f32(value + 4 * i), scores[key]);
        }
    }
    for (size_t i = 0; i < 16; ++i) {
        vst1q_f32(accumulator + 4 * i, sums[i]);
    }
}

static RedwoodStatus redwood_attention_tile(const RedwoodAttentionTask *task, size_t index, size_t slot) {
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t groups = p->queries / 4 + (p->queries % 4 != 0);
    size_t head = index / groups;
    size_t kv_head = head / (p->heads / p->kv_heads);
    size_t first = index % groups * 4;
    size_t rows = p->queries - first < 4 ? p->queries - first : 4;
    float *queries = task->scratch + slot * 4 * (p->key_dim + p->value_dim + 64);
    float *accumulator = queries + 4 * p->key_dim;
    float *scores = accumulator + 4 * p->value_dim;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    float maximum[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float denominator[4] = {0, 0, 0, 0};
    size_t begin[4], end[4];
    size_t first_key = p->length, last_key = 0;
    for (size_t row = 0; row < rows; ++row) {
        size_t query = head * p->q_strides[0] + (first + row) * p->q_strides[1];
        size_t channel = 0;
        for (; p->key_dim - channel >= 4; channel += 4) {
            if ((channel & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            vst1q_f32(queries + row * p->key_dim + channel, tiled_load4(task->query, query + channel, p->q_dtype));
        }
        for (; channel < p->key_dim; ++channel) {
            queries[row * p->key_dim + channel] = redwood_load(task->query, query + channel, p->q_dtype).f;
        }
        for (channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            accumulator[row * p->value_dim + channel] = 0;
        }
        int64_t position = (int64_t)p->length - (int64_t)p->queries + (int64_t)(first + row);
        begin[row] = p->windowed && position >= 0 && (uint64_t)position + 1 > p->window ?
            (size_t)position + 1 - p->window : 0;
        end[row] = p->causal ? (position < 0 ? 0 : (size_t)position + 1) : p->length;
        if (begin[row] < first_key) {
            first_key = begin[row];
        }
        if (end[row] > last_key) {
            last_key = end[row];
        }
    }
    bool decode64 = rows == 1 && p->key_dim == 64 && p->value_dim == 64 &&
        p->k_dtype == REDWOOD_FP32 && p->v_dtype == REDWOOD_FP32 &&
        (((uintptr_t)task->keys | (uintptr_t)task->values) & 3) == 0;
    for (size_t block = first_key; block < last_key; block += 64) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = last_key - block < 64 ? last_key - block : 64;
        size_t scored = 0;
        if (decode64) {
            size_t base = kv_head * p->k_strides[0] + block * p->k_strides[1];
            decode_scores64(scores, queries, (const float *)task->keys + base, p->k_strides[1], count, scale);
            scored = count;
        }
        for (size_t key = scored; key < count; ++key) {
            if (task->use_bf16) {
                float sums[4];
                size_t base = kv_head * p->k_strides[0] + (block + key) * p->k_strides[1];
                RedwoodStatus status = score_bf16_rows(task, head, first, rows, base, sums);
                if (status != REDWOOD_OK) {
                    return status;
                }
                for (size_t row = 0; row < rows; ++row) {
                    scores[row * 64 + key] = block + key >= begin[row] && block + key < end[row] ? sums[row] * scale : -INFINITY;
                }
                continue;
            }
            float32x4_t sums[4][2];
            for (size_t row = 0; row < rows; ++row) {
                sums[row][0] = sums[row][1] = vdupq_n_f32(0);
            }
            size_t base = kv_head * p->k_strides[0] + (block + key) * p->k_strides[1];
            size_t channel = 0;
            for (; p->key_dim - channel >= 8; channel += 8) {
                if ((channel & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float32x4_t k0 = tiled_load4(task->keys, base + channel, p->k_dtype);
                float32x4_t k1 = tiled_load4(task->keys, base + channel + 4, p->k_dtype);
                for (size_t row = 0; row < rows; ++row) {
                    const float *q = queries + row * p->key_dim + channel;
                    sums[row][0] = vfmaq_f32(sums[row][0], vld1q_f32(q), k0);
                    sums[row][1] = vfmaq_f32(sums[row][1], vld1q_f32(q + 4), k1);
                }
            }
            for (; p->key_dim - channel >= 4; channel += 4) {
                float32x4_t k0 = tiled_load4(task->keys, base + channel, p->k_dtype);
                for (size_t row = 0; row < rows; ++row) {
                    sums[row][0] = vfmaq_f32(sums[row][0], vld1q_f32(queries + row * p->key_dim + channel), k0);
                }
            }
            for (size_t row = 0; row < rows; ++row) {
                float sum = vaddvq_f32(vaddq_f32(sums[row][0], sums[row][1]));
                for (size_t tail = channel; tail < p->key_dim; ++tail) {
                    sum += queries[row * p->key_dim + tail] * redwood_load(task->keys, base + tail, p->k_dtype).f;
                }
                scores[row * 64 + key] = block + key >= begin[row] && block + key < end[row] ? sum * scale : -INFINITY;
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            float peak = -INFINITY;
            for (size_t key = 0; key < count; ++key) {
                peak = fmaxf(peak, scores[row * 64 + key]);
            }
            if (block >= end[row] || block + count <= begin[row]) {
                for (size_t key = 0; key < count; ++key) {
                    scores[row * 64 + key] = 0;
                }
                continue;
            }
            peak = fmaxf(peak, maximum[row]);
            float normalization_peak = peak == -INFINITY ? 0.0f : peak;
            float previous = maximum[row] == -INFINITY ? 0 : expf(maximum[row] - normalization_peak);
            maximum[row] = peak;
            float32x4_t total = vdupq_n_f32(0);
            size_t key = 0;
            for (; count - key >= 4; key += 4) {
                float *target = scores + row * 64 + key;
                float32x4_t value = exp_negative(vsubq_f32(vld1q_f32(target), vdupq_n_f32(normalization_peak)));
                vst1q_f32(target, value);
                total = vaddq_f32(total, value);
            }
            float sum = vaddvq_f32(total);
            for (; key < count; ++key) {
                float value = expf(scores[row * 64 + key] - normalization_peak);
                scores[row * 64 + key] = value;
                sum += value;
            }
            denominator[row] = denominator[row] * previous + sum;
            size_t channel = 0;
            for (; p->value_dim - channel >= 4; channel += 4) {
                if ((channel & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float *output = accumulator + row * p->value_dim + channel;
                vst1q_f32(output, vmulq_n_f32(vld1q_f32(output), previous));
            }
            for (; channel < p->value_dim; ++channel) {
                accumulator[row * p->value_dim + channel] *= previous;
            }
        }
        if (decode64) {
            size_t base = kv_head * p->v_strides[0] + block * p->v_strides[1];
            decode_values64(accumulator, scores, (const float *)task->values + base, p->v_strides[1], count);
            continue;
        }
        size_t channel = 0;
        for (; p->value_dim - channel >= 8; channel += 8) {
            if ((channel & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t sums[4][2];
            for (size_t row = 0; row < rows; ++row) {
                const float *output = accumulator + row * p->value_dim + channel;
                sums[row][0] = vld1q_f32(output);
                sums[row][1] = vld1q_f32(output + 4);
            }
            for (size_t key = 0; key < count; ++key) {
                size_t base = kv_head * p->v_strides[0] + (block + key) * p->v_strides[1] + channel;
                float32x4_t v0 = tiled_load4(task->values, base, p->v_dtype);
                float32x4_t v1 = tiled_load4(task->values, base + 4, p->v_dtype);
                for (size_t row = 0; row < rows; ++row) {
                    if (block + key >= begin[row] && block + key < end[row]) {
                        float probability = scores[row * 64 + key];
                        sums[row][0] = vfmaq_n_f32(sums[row][0], v0, probability);
                        sums[row][1] = vfmaq_n_f32(sums[row][1], v1, probability);
                    }
                }
            }
            for (size_t row = 0; row < rows; ++row) {
                float *output = accumulator + row * p->value_dim + channel;
                vst1q_f32(output, sums[row][0]);
                vst1q_f32(output + 4, sums[row][1]);
            }
        }
        for (; channel < p->value_dim; ++channel) {
            for (size_t key = 0; key < count; ++key) {
                size_t base = kv_head * p->v_strides[0] + (block + key) * p->v_strides[1] + channel;
                float value = redwood_load(task->values, base, p->v_dtype).f;
                for (size_t row = 0; row < rows; ++row) {
                    if (block + key >= begin[row] && block + key < end[row]) {
                        accumulator[row * p->value_dim + channel] += value * scores[row * 64 + key];
                    }
                }
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        size_t output = ((first + row) * p->heads + head) * p->value_dim;
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            RedwoodValue value = {.f = accumulator[row * p->value_dim + channel] / (denominator[row] > 0.0f ? denominator[row] : 1.0f)};
            redwood_store(task->output, output + channel, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus redwood_attention_tiled_task(void *opaque, size_t slot, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t groups = p->queries / 4 + (p->queries % 4 != 0);
    size_t tiles = p->heads * groups;
    size_t slots = tiles < 128 ? tiles : 128;
    for (size_t index = slot; index < tiles;) {
        RedwoodStatus status = redwood_attention_tile(task, index, slot);
        if (status != REDWOOD_OK) {
            return status;
        }
        if (tiles - index <= slots) {
            break;
        }
        index += slots;
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_attention_decode_task(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = (const RedwoodAttentionTask *)opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t parts = attention_partitions(p);
    size_t part = index % parts;
    size_t head = index / parts / p->queries;
    size_t kv_head = head / (p->heads / p->kv_heads);
    size_t first = index / parts % p->queries;
    size_t last = first + 1;
    size_t blocks = p->length / 64 + (p->length % 64 != 0);
    size_t first_block = blocks / parts * part + (part < blocks % parts ? part : blocks % parts);
    size_t last_block = first_block + blocks / parts + (part < blocks % parts);
    size_t partition_begin = first_block * 64;
    size_t partition_end = last_block * 64 < p->length ? last_block * 64 : p->length;
    float *scores = task->scratch + index * (p->value_dim + 66);
    float *accumulator = scores + 64;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    for (size_t qi = first; qi < last; ++qi) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t channel = 0; channel < p->value_dim; ++channel) {
            if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            accumulator[channel] = 0.0f;
        }
        int64_t position = (int64_t)p->length - (int64_t)p->queries + (int64_t)qi;
        size_t end = p->causal ? (position < 0 ? 0 : (size_t)position + 1) : p->length;
        size_t begin = 0;
        if (p->windowed && position >= 0 && (uint64_t)position + 1 > p->window) {
            begin = (size_t)position + 1 - p->window;
        }
        if (begin < partition_begin) {
            begin = partition_begin;
        }
        if (end > partition_end) {
            end = partition_end;
        }
        size_t query = head * p->q_strides[0] + qi * p->q_strides[1];
        float maximum = -INFINITY;
        float denominator = 0.0f;
        for (size_t block = begin; block < end; block += 64) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = end - block < 64 ? end - block : 64;
            float block_maximum = -INFINITY;
            for (size_t j = 0; j < count; ++j) {
                size_t key = kv_head * p->k_strides[0] + (block + j) * p->k_strides[1];
                RedwoodStatus status = redwood_attention_score(task, query, key, &scores[j]);
                if (status != REDWOOD_OK) {
                    return status;
                }
                scores[j] *= scale;
                block_maximum = fmaxf(block_maximum, scores[j]);
            }
            float next_maximum = fmaxf(maximum, block_maximum);
            float normalization_peak = next_maximum == -INFINITY ? 0.0f : next_maximum;
            float previous = maximum == -INFINITY ? 0.0f : expf(maximum - normalization_peak);
            float32x4_t block_total = vdupq_n_f32(0);
            size_t j = 0;
            for (; p->output_dtype == REDWOOD_FP32 && count - j >= 4; j += 4) {
                float32x4_t values = exp_negative(vsubq_f32(vld1q_f32(scores + j), vdupq_n_f32(normalization_peak)));
                vst1q_f32(scores + j, values);
                block_total = vaddq_f32(block_total, values);
            }
            float block_sum = vaddvq_f32(block_total);
            for (; j < count; ++j) {
                scores[j] = expf(scores[j] - normalization_peak);
                block_sum += scores[j];
            }
            for (size_t channel = 0; channel < p->value_dim; ++channel) {
                if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                accumulator[channel] *= previous;
            }
            denominator = denominator * previous + block_sum;
            maximum = next_maximum;
            size_t channel = 0;
            if (p->v_strides[2] == 1) {
                for (; p->value_dim - channel >= 16; channel += 16) {
                    if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    float32x4_t a = vld1q_f32(accumulator + channel);
                    float32x4_t b = vld1q_f32(accumulator + channel + 4);
                    float32x4_t c = vld1q_f32(accumulator + channel + 8);
                    float32x4_t d = vld1q_f32(accumulator + channel + 12);
                    for (size_t j = 0; j < count; ++j) {
                        size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1] + channel;
                        float32x4_t v[4];
                        attention_load16(task->values, value, p->v_dtype, p->v_rows, p->v_columns, v);
                        a = vfmaq_n_f32(a, v[0], scores[j]);
                        b = vfmaq_n_f32(b, v[1], scores[j]);
                        c = vfmaq_n_f32(c, v[2], scores[j]);
                        d = vfmaq_n_f32(d, v[3], scores[j]);
                    }
                    vst1q_f32(accumulator + channel, a);
                    vst1q_f32(accumulator + channel + 4, b);
                    vst1q_f32(accumulator + channel + 8, c);
                    vst1q_f32(accumulator + channel + 12, d);
                }
                for (; p->value_dim - channel >= 4; channel += 4) {
                    float32x4_t a = vld1q_f32(accumulator + channel);
                    for (size_t j = 0; j < count; ++j) {
                        size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1] + channel;
                        a = vfmaq_n_f32(a, attention_load4(task->values, value, p->v_dtype, p->v_rows, p->v_columns), scores[j]);
                    }
                    vst1q_f32(accumulator + channel, a);
                }
            }
            for (; channel < p->value_dim; ++channel) {
                if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                for (size_t j = 0; j < count; ++j) {
                    size_t value = kv_head * p->v_strides[0] + (block + j) * p->v_strides[1] + channel * p->v_strides[2];
                    accumulator[channel] += scores[j] * redwood_packed_read_float(task->values, value, p->v_dtype, p->v_rows, p->v_columns);
                }
            }
        }
        accumulator[p->value_dim] = maximum;
        accumulator[p->value_dim + 1] = denominator;
    }
    return REDWOOD_OK;
}

static RedwoodStatus redwood_attention_merge(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t parts = attention_partitions(p);
    size_t head = index / p->queries;
    size_t query = index % p->queries;
    const float *partial = task->scratch + index * parts * (p->value_dim + 66) + 64;
    float maximum = -INFINITY;
    for (size_t part = 0; part < parts; ++part) {
        maximum = fmaxf(maximum, partial[part * (p->value_dim + 66) + p->value_dim]);
    }
    float weights[16];
    float denominator = 0;
    for (size_t part = 0; part < parts; ++part) {
        const float *source = partial + part * (p->value_dim + 66);
        weights[part] = source[p->value_dim] == -INFINITY ? 0 : expf(source[p->value_dim] - maximum);
        denominator += source[p->value_dim + 1] * weights[part];
    }
    float reciprocal = 1.0f / (denominator > 0 ? denominator : 1.0f);
    float *output = (float *)task->output + (query * p->heads + head) * p->value_dim;
    size_t channel = 0;
    for (; p->value_dim - channel >= 4; channel += 4) {
        if ((channel & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t sum = vdupq_n_f32(0);
        for (size_t part = 0; part < parts; ++part) {
            sum = vfmaq_n_f32(sum, vld1q_f32(partial + part * (p->value_dim + 66) + channel), weights[part]);
        }
        vst1q_f32(output + channel, vmulq_n_f32(sum, reciprocal));
    }
    for (; channel < p->value_dim; ++channel) {
        float sum = 0;
        for (size_t part = 0; part < parts; ++part) {
            sum += partial[part * (p->value_dim + 66) + channel] * weights[part];
        }
        output[channel] = sum * reciprocal;
    }
    return REDWOOD_OK;
}

typedef void (*Sgemm)(int, int, int, int, int, int, float, const float *, int,
                      const float *, int, float, float *, int);
static Sgemm sgemm;
#ifdef __APPLE__
typedef unsigned (*GetThreading)(void);
typedef int (*SetThreading)(unsigned);
typedef void (*VectorExp)(float *, const float *, const int *);
static GetThreading get_threading;
static SetThreading set_threading;
static VectorExp vector_exp;
#endif
#if !defined(_WIN32)
static atomic_uint blas_state;
#endif

static bool initialize_blas(const RedwoodKernelContext *context) {
#if defined(_WIN32)
    (void)context;
    return false;
#else
    if (atomic_load_explicit(&blas_state, memory_order_acquire) == 2) {
        return sgemm != NULL;
    }
    unsigned expected = 0;
    if (atomic_compare_exchange_strong_explicit(&blas_state, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
#ifdef __APPLE__
        static const char *const names[] = {"/System/Library/Frameworks/Accelerate.framework/Accelerate"};
#else
        static const char *const names[] = {"libopenblas.so.0", "libopenblas.so"};
#endif
        for (size_t index = 0; index < sizeof(names) / sizeof(names[0]); ++index) {
            void *library = dlopen(names[index], RTLD_LOCAL | RTLD_LAZY);
            if (!library) {
                continue;
            }
#ifdef __APPLE__
            void *address = dlsym(library, "cblas_sgemm$NEWLAPACK");
            if (!address) {
                address = dlsym(library, "cblas_sgemm");
            }
#else
            void *address = dlsym(library, "cblas_sgemm");
#endif
            if (address) {
                _Static_assert(sizeof(sgemm) == sizeof(address), "function pointer size");
                memcpy(&sgemm, &address, sizeof(sgemm));
#ifdef __APPLE__
                void *getter = dlsym(library, "BLASGetThreading");
                void *setter = dlsym(library, "BLASSetThreading");
                if (getter && setter) {
                    memcpy(&get_threading, &getter, sizeof(get_threading));
                    memcpy(&set_threading, &setter, sizeof(set_threading));
                    void *exponential = dlsym(library, "vvexpf");
                    if (exponential != NULL) {
                        memcpy(&vector_exp, &exponential, sizeof(vector_exp));
                    }
                } else {
                    sgemm = NULL;
                }
#endif
                if (sgemm) {
                    break;
                }
            }
            dlclose(library);
        }
        atomic_store_explicit(&blas_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&blas_state, memory_order_acquire) != 2) {
            if (context->is_cancelled(context->cancellation_context)) {
                return false;
            }
            atomic_signal_fence(memory_order_acquire);
        }
    }
    return sgemm != NULL;
#endif
}

static size_t blas_first_key(const RedwoodAttentionParameters *p) {
    if (p->windowed && p->length >= p->queries && p->length - p->queries + 1 > p->window) {
        return p->length - p->queries + 1 - p->window;
    }
    return 0;
}

static void convert_16bit(float *dst, const uint16_t *src, size_t rows, size_t width, size_t stride,
                          uint32_t dtype) {
    bool fp16 = dtype == REDWOOD_FP16;
    for (size_t row = 0; row < rows; ++row) {
        const uint16_t *input = src + row * stride;
        float *output = dst + row * width;
        size_t channel = 0;
        for (; width - channel >= 8; channel += 8) {
            uint16x8_t bits = vld1q_u16(input + channel);
            vst1q_f32(output + channel, widen_16bit(vget_low_u16(bits), fp16));
            vst1q_f32(output + channel + 4, widen_high_16bit(bits, fp16));
        }
        for (; channel < width; ++channel) {
            output[channel] = fp16 ? redwood_fp16(input[channel]) : redwood_bf16(input[channel]);
        }
    }
}

static RedwoodStatus ordinary_inputs(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!atomic_load_explicit(task->ordinary, memory_order_relaxed)) {
        return REDWOOD_OK;
    }
    size_t queries = p->heads * p->queries;
    size_t first_key = blas_first_key(p);
    size_t keys = p->kv_heads * (p->length - first_key);
    size_t total = queries + 2 * keys;
    size_t first = index * 128;
    size_t last = total - first < 128 ? total : first + 128;
    uint32x4_t minimum = vdupq_n_u32(UINT32_MAX), maximum = vdupq_n_u32(0);
    uint16x8_t min_16bit = vdupq_n_u16(UINT16_MAX), max_16bit = vdupq_n_u16(0);
    bool fp16 = p->q_dtype == REDWOOD_FP16;
    /* Keep large logits on the channel-ordered 64-wide kernel. */
    uint32_t fp32_limit = redwood_attention_blocked(p) ? UINT32_C(0x41000000) : UINT32_C(0x4f800000);
    uint16_t low = fp16 ? 0 : 0x2f80;
    uint16_t high = fp16 ? 0x5c00 : 0x4380;  /* 256 in either format */
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : fabsf(p->scale);
    for (size_t row = first; row < last; ++row) {
        if ((row & 7) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        const void *data;
        size_t base, channels;
        if (row < queries) {
            base = row / p->heads * p->q_strides[1] + row % p->heads * p->q_strides[0];
            data = task->query;
            channels = p->key_dim;
        } else {
            bool values = row - queries >= keys;
            size_t key = row - queries - (values ? keys : 0);
            const size_t *strides = values ? p->v_strides : p->k_strides;
            base = (key / p->kv_heads + first_key) * strides[1] + key % p->kv_heads * strides[0];
            data = values ? task->values : task->keys;
            channels = values ? p->value_dim : p->key_dim;
        }
        size_t channel = 0;
        if (p->q_dtype != REDWOOD_FP32) {
            const uint16_t *bits = (const uint16_t *)data + base;
            bool score_operand = row < queries || row - queries < keys;
            float32x4_t energy0 = vdupq_n_f32(0), energy1 = energy0;
            for (; channels - channel >= 8; channel += 8) {
                uint16x8_t value = vandq_u16(vld1q_u16(bits + channel), vdupq_n_u16(0x7fff));
                max_16bit = vmaxq_u16(max_16bit, value);
                if (score_operand) {
                    float32x4_t lo = widen_16bit(vget_low_u16(value), fp16);
                    float32x4_t hi = widen_high_16bit(value, fp16);
                    energy0 = vfmaq_f32(energy0, lo, lo);
                    energy1 = vfmaq_f32(energy1, hi, hi);
                }
                value = vbslq_u16(vceqq_u16(value, vdupq_n_u16(0)), vdupq_n_u16(UINT16_MAX), value);
                min_16bit = vminq_u16(min_16bit, value);
            }
            float energy = vaddvq_f32(vaddq_f32(energy0, energy1));
            for (; channel < channels; ++channel) {
                uint16_t value = bits[channel] & 0x7fff;
                if (value && (value < low || value >= high)) {
                    atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
                    return REDWOOD_OK;
                }
                if (score_operand) {
                    float x = fp16 ? redwood_fp16(value) : redwood_bf16(value);
                    energy += x * x;
                }
            }
            /* The row energies bound the scaled sum of absolute dot terms.
               At width <= 256, this keeps reassociation error below 0.008. */
            if (score_operand && !(scale * energy <= 256.0f)) {
                atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
                return REDWOOD_OK;
            }
            continue;
        }
        for (; channels - channel >= 4; channel += 4) {
            uint32x4_t bits = vandq_u32(vreinterpretq_u32_f32(vld1q_f32((const float *)data + base + channel)), vdupq_n_u32(0x7fffffff));
            maximum = vmaxq_u32(maximum, bits);
            bits = vbslq_u32(vceqq_u32(bits, vdupq_n_u32(0)), vdupq_n_u32(UINT32_MAX), bits);
            minimum = vminq_u32(minimum, bits);
        }
        for (; channel < channels; ++channel) {
            uint32_t bits;
            memcpy(&bits, (const float *)data + base + channel, sizeof(bits));
            bits &= UINT32_C(0x7fffffff);
            if (bits && (bits < UINT32_C(0x2f800000) || bits >= fp32_limit)) {
                atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
                return REDWOOD_OK;
            }
        }
    }
    /* Keep large low-precision cancellation cases on the channel-ordered fallback. */
    if (vminvq_u16(min_16bit) < low || vmaxvq_u16(max_16bit) >= high ||
        vminvq_u32(minimum) < UINT32_C(0x2f800000) || vmaxvq_u32(maximum) >= fp32_limit) {
        atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
    }
    return REDWOOD_OK;
}

#ifdef __APPLE__
static inline float32x4_t dense_exp(float32x4_t x) {
    /* For -86 <= x <= 0 the scaled result is normal. The bias leaves the rounded
       power of two in the low mantissa bits for direct exponent adjustment. */
    float32x4_t bias = vdupq_n_f32(0x1.8p23f);
    float32x4_t t = vfmaq_n_f32(bias, x, 1.4426950408889634f);
    float32x4_t value = exp_reduced(x, vsubq_f32(t, bias));
    uint32x4_t shift = vshlq_n_u32(vreinterpretq_u32_f32(t), 23);
    return vreinterpretq_f32_u32(vaddq_u32(vreinterpretq_u32_f32(value), shift));
}
#endif

static RedwoodStatus blas_tile(const RedwoodAttentionTask *task, size_t index, size_t slot) {
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t groups = p->queries / task->blas_queries + (p->queries % task->blas_queries != 0);
    size_t head = index / groups, kv_head = head / (p->heads / p->kv_heads);
    size_t first = index % groups * task->blas_queries;
    size_t rows = p->queries - first < task->blas_queries ? p->queries - first : task->blas_queries;
    size_t fallback_groups = p->queries / 16 + (p->queries % 16 != 0);
    size_t fallback_size = p->heads * fallback_groups * (p->value_dim + 64);
    bool packed = p->q_dtype != REDWOOD_FP32;
    size_t stride = packed ? blas_16bit_stride(p->key_dim, p->value_dim, task->blas_queries, task->blas_keys) :
        task->blas_queries * (p->value_dim + task->blas_keys);
    float *workspace = task->scratch + (packed ? 0 : fallback_size);
    float *scores = workspace + slot * stride;
#ifdef __APPLE__
    float shifted[BLAS_EXP_KEYS];
#endif
    float *accumulator = scores + task->blas_queries * task->blas_keys;
    float *packed_query = accumulator + task->blas_queries * p->value_dim;
    float *packed_kv = packed_query + (packed ? task->blas_queries * p->key_dim : 0);
    size_t ratio = p->heads / p->kv_heads;
    bool cache_kv = packed && !p->windowed && groups * ratio >= 3 &&
        p->length <= task->blas_kv_capacity / (p->key_dim + p->value_dim);
    if (cache_kv && first == 0 && head % ratio == 0) {
        for (size_t start = 0; start < p->length; start += 128) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = p->length - start < 128 ? p->length - start : 128;
            size_t key = kv_head * p->k_strides[0] + start * p->k_strides[1];
            size_t value = kv_head * p->v_strides[0] + start * p->v_strides[1];
            convert_16bit(packed_kv + start * p->key_dim, (const uint16_t *)task->keys + key,
                          count, p->key_dim, p->k_strides[1], p->k_dtype);
            convert_16bit(packed_kv + p->length * p->key_dim + start * p->value_dim,
                          (const uint16_t *)task->values + value, count, p->value_dim, p->v_strides[1], p->v_dtype);
        }
    }
    float maximum[BLAS_MAX_QUERIES], denominator[BLAS_MAX_QUERIES];
    size_t begin[BLAS_MAX_QUERIES], end[BLAS_MAX_QUERIES];
    size_t first_key = p->length, last_key = 0;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        maximum[row] = -INFINITY;
        denominator[row] = 0;
        int64_t position = (int64_t)p->length - (int64_t)p->queries + (int64_t)(first + row);
        end[row] = p->causal ? (position < 0 ? 0 : (size_t)position + 1) : p->length;
        begin[row] = p->windowed && position >= 0 && (uint64_t)position + 1 > p->window ?
            (size_t)position + 1 - p->window : 0;
        if (begin[row] < first_key) {
            first_key = begin[row];
        }
        if (end[row] > last_key) {
            last_key = end[row];
        }
    }
    if (first_key >= last_key) {
        memset(accumulator, 0, rows * p->value_dim * sizeof(float));
    }
    size_t query_start = head * p->q_strides[0] + first * p->q_strides[1];
    const float *query;
    if (packed) {
        convert_16bit(packed_query, (const uint16_t *)task->query + query_start, rows, p->key_dim, p->q_strides[1], p->q_dtype);
        query = packed_query;
    } else {
        query = (const float *)task->query + query_start;
    }
    for (size_t block = first_key; block < last_key; block += task->blas_keys) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = last_key - block < task->blas_keys ? last_key - block : task->blas_keys;
        size_t key_start = kv_head * p->k_strides[0] + block * p->k_strides[1];
        const float *keys;
        if (cache_kv) {
            keys = packed_kv + block * p->key_dim;
        } else if (packed) {
            convert_16bit(packed_kv, (const uint16_t *)task->keys + key_start, count, p->key_dim, p->k_strides[1], p->k_dtype);
            keys = packed_kv;
        } else {
            keys = (const float *)task->keys + key_start;
        }
        sgemm(101, 111, 112, (int)rows, (int)count, (int)p->key_dim, scale,
              query, (int)(packed ? p->key_dim : p->q_strides[1]), keys,
              (int)(packed ? p->key_dim : p->k_strides[1]), 0, scores, task->blas_keys);
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t row = 0; row < rows; ++row) {
            float peak = -INFINITY;
            float *probabilities = scores + row * task->blas_keys;
            size_t begin_row = begin[row] > block ? begin[row] - block : 0;
            size_t end_row = end[row] > block ? end[row] - block : 0;
            begin_row = begin_row < count ? begin_row : count;
            end_row = end_row < count ? end_row : count;
            if (begin_row) {
                memset(probabilities, 0, begin_row * sizeof(float));
            }
            if (end_row < count) {
                memset(probabilities + end_row, 0, (count - end_row) * sizeof(float));
            }
            if (begin_row >= end_row) {
                continue;
            }
            size_t max_key = begin_row;
            float32x4_t peaks = vdupq_n_f32(-INFINITY);
            float32x4_t peaks1 = peaks, peaks2 = peaks, peaks3 = peaks;
            for (; end_row - max_key >= 16; max_key += 16) {
                float32x4x4_t v = vld1q_f32_x4(probabilities + max_key);
                peaks = vmaxq_f32(peaks, v.val[0]);
                peaks1 = vmaxq_f32(peaks1, v.val[1]);
                peaks2 = vmaxq_f32(peaks2, v.val[2]);
                peaks3 = vmaxq_f32(peaks3, v.val[3]);
            }
            peaks = vmaxq_f32(vmaxq_f32(peaks, peaks1), vmaxq_f32(peaks2, peaks3));
            for (; end_row - max_key >= 4; max_key += 4) {
                peaks = vmaxq_f32(peaks, vld1q_f32(probabilities + max_key));
            }
            peak = vmaxvq_f32(peaks);
            for (; max_key < end_row; ++max_key) {
                peak = fmaxf(peak, probabilities[max_key]);
            }
            peak = fmaxf(peak, maximum[row]);
            float normalization_peak = peak == -INFINITY ? 0 : peak;
            float previous = maximum[row] == -INFINITY ? 0 : expf(maximum[row] - normalization_peak);
            maximum[row] = peak;
            float32x4_t sum = vdupq_n_f32(0);
            size_t key = begin_row;
            float block_sum;
#ifdef __APPLE__
            if (task->blas_queries == BLAS_MAX_QUERIES || (packed && !p->causal && context->thread_pool->worker_count > 1)) {
                float32x4_t s1 = sum, s2 = sum, s3 = sum;
                for (; end_row - key >= 16; key += 16) {
                    float32x4x4_t v = vld1q_f32_x4(probabilities + key);
                    float32x4_t least = vminq_f32(vminq_f32(v.val[0], v.val[1]), vminq_f32(v.val[2], v.val[3]));
                    bool normal = vminvq_f32(least) - normalization_peak >= -86.0f;
                    for (size_t i = 0; i < 4; ++i) {
                        float32x4_t x = vsubq_f32(v.val[i], vdupq_n_f32(normalization_peak));
                        v.val[i] = normal ? dense_exp(x) : exp_negative(x);
                    }
                    vst1q_f32_x4(probabilities + key, v);
                    sum = vaddq_f32(sum, v.val[0]);
                    s1 = vaddq_f32(s1, v.val[1]);
                    s2 = vaddq_f32(s2, v.val[2]);
                    s3 = vaddq_f32(s3, v.val[3]);
                }
                sum = vaddq_f32(vaddq_f32(sum, s1), vaddq_f32(s2, s3));
                block_sum = vaddvq_f32(sum);
                for (; key < end_row; ++key) {
                    probabilities[key] = expf(probabilities[key] - normalization_peak);
                    block_sum += probabilities[key];
                }
            } else if (vector_exp != NULL && end_row <= BLAS_EXP_KEYS && end_row - begin_row >= 64) {
                for (; end_row - key >= 4; key += 4) {
                    vst1q_f32(shifted + key, vsubq_f32(vld1q_f32(probabilities + key), vdupq_n_f32(normalization_peak)));
                }
                for (; key < end_row; ++key) {
                    shifted[key] = probabilities[key] - normalization_peak;
                }
                int elements = (int)(end_row - begin_row);
                vector_exp(probabilities + begin_row, shifted + begin_row, &elements);
                for (key = begin_row; end_row - key >= 4; key += 4) {
                    sum = vaddq_f32(sum, vld1q_f32(probabilities + key));
                }
                block_sum = vaddvq_f32(sum);
                for (; key < end_row; ++key) {
                    block_sum += probabilities[key];
                }
            } else
#endif
            {
                for (; end_row - key >= 4; key += 4) {
                    float32x4_t value = exp_negative(vsubq_f32(vld1q_f32(probabilities + key), vdupq_n_f32(normalization_peak)));
                    vst1q_f32(probabilities + key, value);
                    sum = vaddq_f32(sum, value);
                }
                block_sum = vaddvq_f32(sum);
                for (; key < end_row; ++key) {
                    probabilities[key] = expf(probabilities[key] - normalization_peak);
                    block_sum += probabilities[key];
                }
            }
            denominator[row] = denominator[row] * previous + block_sum;
            if (previous == 1.0f || block == first_key) {
                continue;
            }
            size_t channel = 0;
            float *output = accumulator + row * p->value_dim;
            for (; p->value_dim - channel >= 4; channel += 4) {
                vst1q_f32(output + channel, vmulq_n_f32(vld1q_f32(output + channel), previous));
            }
            for (; channel < p->value_dim; ++channel) {
                output[channel] *= previous;
            }
        }
        size_t value_start = kv_head * p->v_strides[0] + block * p->v_strides[1];
        const float *values;
        if (cache_kv) {
            values = packed_kv + p->length * p->key_dim + block * p->value_dim;
        } else if (packed) {
            convert_16bit(packed_kv, (const uint16_t *)task->values + value_start, count, p->value_dim, p->v_strides[1], p->v_dtype);
            values = packed_kv;
        } else {
            values = (const float *)task->values + value_start;
        }
        sgemm(101, 111, 111, (int)rows, (int)p->value_dim, (int)count, 1, scores, task->blas_keys,
              values, (int)(packed ? p->value_dim : p->v_strides[1]), block == first_key ? 0 : 1, accumulator, (int)p->value_dim);
    }
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float reciprocal = 1.0f / (denominator[row] > 0 ? denominator[row] : 1.0f);
        size_t output_start = ((first + row) * p->heads + head) * p->value_dim;
        const float *input = accumulator + row * p->value_dim;
        if (p->output_dtype == REDWOOD_FP16) {
            uint16_t *output = (uint16_t *)task->output + output_start;
            size_t channel = 0;
            for (; p->value_dim - channel >= 4; channel += 4) {
                vst1_u16(output + channel, vreinterpret_u16_f16(vcvt_f16_f32(
                    vmulq_n_f32(vld1q_f32(input + channel), reciprocal))));
            }
            for (; channel < p->value_dim; ++channel) {
                output[channel] = redwood_to_fp16(input[channel] * reciprocal);
            }
            continue;
        }
        if (packed) {
            for (size_t channel = 0; channel < p->value_dim; ++channel) {
                RedwoodValue result = {.f = input[channel] * reciprocal};
                redwood_store(task->output, output_start + channel, REDWOOD_BF16, result);
            }
            continue;
        }
        float *output = (float *)task->output + output_start;
        size_t channel = 0;
        for (; p->value_dim - channel >= 4; channel += 4) {
            vst1q_f32(output + channel, vmulq_n_f32(vld1q_f32(input + channel), reciprocal));
        }
        for (; channel < p->value_dim; ++channel) {
            output[channel] = input[channel] * reciprocal;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus fallback_blas_tile(void *opaque, size_t index, size_t worker) {
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t groups = p->queries / task->blas_queries + (p->queries % task->blas_queries != 0);
    size_t fallback_groups = p->queries / 16 + (p->queries % 16 != 0);
    size_t head = index / groups, first = index % groups * task->blas_queries;
    size_t last = p->queries - first < task->blas_queries ? p->queries : first + task->blas_queries;
    for (size_t query = first; query < last; query += 16) {
        RedwoodStatus status = redwood_attention_task(opaque, head * fallback_groups + query / 16, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus blas_task(void *opaque, size_t slot, size_t worker) {
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t groups = p->queries / task->blas_queries + (p->queries % task->blas_queries != 0);
    size_t tiles = p->heads * groups;
    size_t slots = task->blas_jobs;
    size_t workspace = slots >= task->context->thread_pool->worker_count ? worker : slot;
    bool enabled = true;
#ifdef __APPLE__
    bool packed = p->q_dtype != REDWOOD_FP32;
    if (packed && !attention_default_fpcr()) {
        atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
        return REDWOOD_OK;
    }
    unsigned previous = get_threading();
    if (previous != 1) {
        enabled = set_threading(1) == 0;
    }
    if (packed && !enabled) {
        atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
        return REDWOOD_OK;
    }
#endif
    RedwoodStatus status = REDWOOD_OK;
    for (size_t index = slot; index < tiles;) {
#ifdef __APPLE__
        if (packed && !atomic_load_explicit(task->ordinary, memory_order_relaxed)) {
            break;
        }
#endif
        /* Schedule longer causal rows first to balance the final tasks. */
        size_t tile = p->causal && slots > 1 ? (index % p->heads) * groups + (groups - 1 - index / p->heads) : index;
        status = enabled ? blas_tile(task, tile, workspace) : fallback_blas_tile(opaque, tile, worker);
        if (status != REDWOOD_OK || tiles - index <= slots) {
            break;
        }
        index += slots;
    }
#ifdef __APPLE__
    if (enabled && previous != 1) {
        (void)set_threading(previous);
    }
#endif
    return status;
}

static bool attention_default_fpcr(void) {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr == 0;
}

static size_t decode_group_width(const RedwoodAttentionParameters *p, size_t workers) {
    /* With two workers per group, run each pair independently. */
    if (p->q_dtype == REDWOOD_BF16 && (p->heads / p->kv_heads) % 4 == 0 && workers / (p->heads / 4) == 2) {
        return 2;
    }
    return 4;
}

static RedwoodStatus grouped_decode(void *opaque, size_t index, size_t worker) {
    const RedwoodAttentionTask *task = opaque;
    const RedwoodAttentionParameters *p = task->parameters;
    size_t ratio = p->heads / p->kv_heads;
    size_t group_size = decode_group_width(p, task->context->thread_pool->worker_count);
    size_t groups_per_kv = ratio / group_size + (ratio % group_size != 0);
    size_t kv_head = index / groups_per_kv;
    size_t offset = group_size * (index % groups_per_kv);
    size_t first_head = kv_head * ratio + offset;
    size_t heads = ratio - offset < group_size ? ratio - offset : group_size;
    if (heads > 1 && attention_default_fpcr()) {
        size_t begin = p->windowed && p->length > p->window ? p->length - p->window : 0;
        size_t queries[4], outputs[4], ends[4];
        for (size_t row = 0; row < 4; ++row) {
            size_t head = first_head + (row < heads ? row : 0);
            queries[row] = head * p->q_strides[0];
            outputs[row] = head * p->value_dim;
            ends[row] = p->length;
        }
        RedwoodStatus status = grouped_16bit_attention(task, kv_head, begin, queries, outputs, ends, heads);
        if (status != REDWOOD_ERROR) {
            return status;
        }
    }
    for (size_t head = first_head; head < first_head + heads; ++head) {
        RedwoodStatus status = redwood_attention_task(opaque, head, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

typedef struct {
    const RedwoodAttentionTask *attention;
    size_t groups, parts, visible, value_parts;
} RedwoodStagedDecode;

static RedwoodStatus staged_decode_scores(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodStagedDecode *decode = opaque;
    const RedwoodAttentionTask *task = decode->attention;
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    if (!attention_default_fpcr()) {
        atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
        return REDWOOD_OK;
    }
    if (!atomic_load_explicit(task->ordinary, memory_order_relaxed)) {
        return REDWOOD_OK;
    }

    size_t part = index / decode->groups;
    size_t group = index % decode->groups;
    size_t ratio = p->heads / p->kv_heads;
    size_t per_kv = ratio / 4 + (ratio % 4 != 0);
    size_t kv_head = group / per_kv;
    size_t offset = (group % per_kv) * 4;
    size_t first_head = kv_head * ratio + offset;
    size_t heads = ratio - offset < 4 ? ratio - offset : 4;
    size_t tiles = decode->visible / BF16_DECODE_STAGED_KEY_TILE +
        (decode->visible % BF16_DECODE_STAGED_KEY_TILE != 0);
    size_t width = tiles / decode->parts;
    size_t remainder = tiles % decode->parts;
    size_t first = (part * width + (part < remainder ? part : remainder)) * BF16_DECODE_STAGED_KEY_TILE;
    size_t past = (part + 1) * width + (part + 1 < remainder ? part + 1 : remainder);
    size_t last = past == tiles ? decode->visible : past * BF16_DECODE_STAGED_KEY_TILE;
    size_t queries[4];
    float transposed[256 * 4];
    for (size_t row = 0; row < 4; ++row) {
        queries[row] = (first_head + (row < heads ? row : 0)) * p->q_strides[0];
    }
    grouped_pack_queries(task, queries, transposed);
    size_t begin = p->length - decode->visible;
    size_t base = kv_head * p->k_strides[0];
    float discard[3][16];
    for (size_t key = first; key < last;) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t start = base + (begin + key) * p->k_strides[1];
        float *scores[4];
        for (size_t row = 0; row < 4; ++row) {
            scores[row] = row < heads ? task->scratch + (first_head + row) * decode->visible + key :
                discard[row - heads];
        }
        size_t count = last - key;
        const uint16_t *keys = (const uint16_t *)task->keys + start;
        if (count >= 16) {
            grouped_scores(transposed, keys, p->key_dim, p->k_strides[1], scores, 0, 16, false);
            key += 16;
        } else if (count >= 8) {
            grouped_scores(transposed, keys, p->key_dim, p->k_strides[1], scores, 0, 8, false);
            key += 8;
        } else if (count >= 4) {
            grouped_scores(transposed, keys, p->key_dim, p->k_strides[1], scores, 0, 4, false);
            key += 4;
        } else {
            for (size_t row = 0; row < heads; ++row) {
                RedwoodStatus status = redwood_attention_score(task, queries[row], start, scores[row]);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
            ++key;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus staged_decode_values(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodStagedDecode *decode = opaque;
    const RedwoodAttentionTask *task = decode->attention;
    const RedwoodAttentionParameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    if (!attention_default_fpcr()) {
        atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
        return REDWOOD_OK;
    }
    if (!atomic_load_explicit(task->ordinary, memory_order_relaxed)) {
        return REDWOOD_OK;
    }
    size_t head = index / decode->value_parts;
    size_t part = index % decode->value_parts;
    size_t kv_head = head / (p->heads / p->kv_heads);
    size_t tiles = p->value_dim / 8;
    size_t width = tiles / decode->value_parts;
    size_t remainder = tiles % decode->value_parts;
    size_t first_channel = (part * width + (part < remainder ? part : remainder)) * 8;
    size_t channels = (width + (part < remainder)) * 8;
    size_t begin = p->length - decode->visible;
    size_t base = kv_head * p->v_strides[0] + first_channel;
    const float *raw = task->scratch + head * decode->visible;
    float accum[256] = {0};
    float maximum = -INFINITY, denominator = 0.0f;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    /* Preserve the legacy 64-key rescale and per-channel FMA order. */
    for (size_t block = 0; block < decode->visible; block += 64) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = decode->visible - block < 64 ? decode->visible - block : 64;
        float scores[64], previous;
        memcpy(scores, raw + block, count * sizeof(float));
        if (!grouped_normalize_scores(scores, count, scale, &maximum, &denominator, &previous, true)) {
            atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
        const uint16_t *values = (const uint16_t *)task->values + base + (begin + block) * p->v_strides[1];
        size_t channel = 0;
        for (; channels - channel >= 64; channel += 64) {
            accumulate_bf16_values64(accum + channel, values + channel, p->v_strides[1], scores, count, previous);
        }
        for (; channel < channels; channel += 8) {
            float32x4_t a = vmulq_n_f32(vld1q_f32(accum + channel), previous);
            float32x4_t b = vmulq_n_f32(vld1q_f32(accum + channel + 4), previous);
            for (size_t key = 0; key < count; ++key) {
                const uint16_t *value = values + key * p->v_strides[1] + channel;
                uint16x8_t bits = vld1q_u16(value);
                float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16));
                float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bits), 16));
                a = vfmaq_n_f32(a, v0, scores[key]);
                b = vfmaq_n_f32(b, v1, scores[key]);
            }
            vst1q_f32(accum + channel, a);
            vst1q_f32(accum + channel + 4, b);
        }
    }
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    float divisor = denominator > 0.0f ? denominator : 1.0f;
    size_t out = head * p->value_dim + first_channel;
    for (size_t channel = 0; channel < channels; ++channel) {
        float value = accum[channel] / divisor;
        if (isnan(value)) {
            atomic_store_explicit(task->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
        redwood_store(task->output, out + channel, REDWOOD_BF16, (RedwoodValue){.f = value});
    }
    return REDWOOD_OK;
}

typedef struct {
    const RedwoodAttentionParameters *p;
    const float *query, *key;
    float *packed_query, *packed_key;
    const RedwoodKernelContext *context;
} RedwoodAttentionPacking;

static RedwoodStatus pack_attention_row(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const RedwoodAttentionPacking *job = opaque;
    const RedwoodAttentionParameters *p = job->p;
    if (job->context->is_cancelled(job->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t query_rows = p->heads * p->queries;
    bool key = row >= query_rows;
    size_t index = key ? row - query_rows : row;
    size_t length = key ? p->length : p->queries;
    const size_t *strides = key ? p->k_strides : p->q_strides;
    const float *source = key ? job->key : job->query;
    float *destination = (key ? job->packed_key : job->packed_query) + index * p->key_dim;
    size_t offset = index / length * strides[0] + index % length * strides[1];
    if (strides[2] == 1) {
        memcpy(destination, source + offset, p->key_dim * sizeof(float));
    } else {
        for (size_t c = 0; c < p->key_dim; ++c) {
            memcpy(destination + c, (const uint8_t *)source +
                (offset + c * strides[2]) * sizeof(float), sizeof(float));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_attention(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodAttentionParameters *p = (const RedwoodAttentionParameters *)parameters;
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    RedwoodAttentionParameters packed;
    size_t query_strides[3], key_strides[3];
    const void *query = inputs[0], *key = inputs[1];
    if (pack_attention_layout(p)) {
        size_t query_rows = p->heads * p->queries, key_rows = p->kv_heads * p->length;
        float *packed_query = scratch;
        float *packed_key = packed_query + query_rows * p->key_dim;
        RedwoodAttentionPacking job = {p, query, key, packed_query, packed_key, context};
        RedwoodStatus status = context->thread_pool->run(
            context->thread_pool->context, query_rows + key_rows, pack_attention_row, &job
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        packed = *p;
        query_strides[0] = p->queries * p->key_dim;
        query_strides[1] = p->key_dim;
        query_strides[2] = 1;
        key_strides[0] = p->length * p->key_dim;
        key_strides[1] = p->key_dim;
        key_strides[2] = 1;
        packed.q_strides = query_strides;
        packed.k_strides = key_strides;
        packed.q_rows = query_rows;
        packed.q_columns = p->key_dim;
        packed.k_rows = key_rows;
        packed.k_columns = p->key_dim;
        scratch = packed_key + key_rows * p->key_dim;
        query = packed_query;
        key = packed_key;
        p = &packed;
    }
    atomic_bool ordinary = ATOMIC_VAR_INIT(true);
    RedwoodAttentionTask task = {
        outputs[0], query, key, inputs[2], scratch, p, context, false, &ordinary, 64, 128, 0, 0
    };
    size_t visible = p->windowed && p->window < p->length ? p->window : p->length;
    size_t ratio = p->heads / p->kv_heads;
    bool paired = ratio == 2 && p->q_dtype == REDWOOD_BF16;
    if (p->queries == 1 && (ratio >= 3 || paired) && visible >= 8 && grouped_16bit_layout(&task) &&
        attention_default_fpcr()) {
        size_t workers = context->thread_pool->worker_count;
        size_t groups = p->kv_heads * (ratio / 4 + (ratio % 4 != 0));
        if (p->q_dtype == REDWOOD_BF16 && visible >= BF16_DECODE_STAGED_MIN_KEYS && workers / groups >= 3 &&
            ratio % 4 != 1 && p->heads <= SIZE_MAX / sizeof(float) / p->length) {
            size_t parts = workers / groups + (workers % groups != 0);
            size_t tiles = visible / BF16_DECODE_STAGED_KEY_TILE + (visible % BF16_DECODE_STAGED_KEY_TILE != 0);
            parts = parts < tiles ? parts : tiles;
            size_t value_parts = workers / p->heads;
            if (value_parts < 1) {
                value_parts = 1;
            }
            size_t max_value_parts = p->value_dim / BF16_DECODE_STAGED_VALUE_TILE;
            if (value_parts > max_value_parts) {
                value_parts = max_value_parts > 0 ? max_value_parts : 1;
            }
            const RedwoodThreadPool *pool = context->thread_pool;
            RedwoodStagedDecode decode = {&task, groups, parts, visible, value_parts};
            RedwoodStatus status = pool->run(pool->context, groups * parts, staged_decode_scores, &decode);
            if (status != REDWOOD_OK) {
                return status;
            }
            if (atomic_load_explicit(&ordinary, memory_order_relaxed)) {
                status = pool->run(pool->context, p->heads * value_parts, staged_decode_values, &decode);
                if (status != REDWOOD_OK || atomic_load_explicit(&ordinary, memory_order_relaxed)) {
                    return status;
                }
            }
        }
        if (decode_group_width(p, workers) == 2) {
            groups = p->heads / 2;
        }
        if (groups == 1) {
            return grouped_decode(&task, 0, 0);
        }
        /* Keep enough groups to use the workers when each key block is small. */
        if (groups >= workers / 4 + (workers % 4 != 0) || visible >= 512 ||
            (p->q_dtype == REDWOOD_BF16 && visible >= 64)) {
            return context->thread_pool->run(context->thread_pool->context, groups, grouped_decode, &task);
        }
    }
    bool optimized = optimized_layout(p);
    task.blas_queries = p->queries >= 512 && visible >= 512 ? 128 : 64;
    task.blas_keys = visible >= 256 ? 256 : 128;
    float scale = p->default_scale ? 1.0f / sqrtf((float)p->key_dim) : p->scale;
    bool blas_rows = !p->length || p->kv_heads <= (SIZE_MAX - p->heads * p->queries) / 2 / p->length;
    bool blas_fp32 = optimized && p->q_dtype == REDWOOD_FP32 &&
        p->k_dtype == REDWOOD_FP32 && p->v_dtype == REDWOOD_FP32;
    bool blas_16bit = false;
#ifdef __APPLE__
    blas_16bit = blas_16bit_layout(p) && p->queries >= BLAS_16BIT_QUERIES && attention_default_fpcr() &&
        (((uintptr_t)inputs[0] | (uintptr_t)inputs[1] | (uintptr_t)inputs[2] | (uintptr_t)outputs[0]) & 1) == 0;
#else
    blas_fp32 = blas_fp32 && !redwood_attention_blocked(p);
#endif
    if (blas_16bit) {
        task.blas_queries = BLAS_16BIT_QUERIES;
        task.blas_keys = BLAS_16BIT_KEYS;
        if (p->queries >= BLAS_16BIT_LONG_MIN_LENGTH && visible >= BLAS_16BIT_LONG_MIN_LENGTH) {
            task.blas_queries = BLAS_16BIT_LONG_QUERIES;
            task.blas_keys = BLAS_16BIT_LONG_KEYS;
        }
    }
    // Long, dense FP32 attention has at least four query tiles to share scratch.
    size_t max_dim = blas_fp32 && !p->causal && !p->windowed && p->queries >= 512 && visible >= 512 ? 1024 : 256;
    if ((blas_16bit || blas_fp32) &&
        p->queries >= 32 && visible >= 64 && p->key_dim >= 64 && p->key_dim <= max_dim &&
        p->value_dim >= 64 && p->value_dim <= max_dim && p->q_strides[1] >= p->key_dim &&
        p->k_strides[1] >= p->key_dim && p->v_strides[1] >= p->value_dim && p->q_strides[1] <= INT32_MAX &&
        p->k_strides[1] <= INT32_MAX && p->v_strides[1] <= INT32_MAX && blas_rows &&
        isfinite(scale) && fabsf(scale) <= (blas_16bit ? 0.25f : 1.0f) && initialize_blas(context)) {
        size_t rows = p->heads * p->queries + 2 * p->kv_heads * (p->length - blas_first_key(p));
        size_t groups = rows / 128 + (rows % 128 != 0);
        RedwoodStatus status = context->thread_pool->run(context->thread_pool->context, groups, ordinary_inputs, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        if (atomic_load_explicit(&ordinary, memory_order_relaxed)) {
            size_t groups = p->queries / task.blas_queries + (p->queries % task.blas_queries != 0);
            size_t max_slots = blas_16bit ? BLAS_16BIT_SLOTS : 128;
            task.blas_jobs = p->heads * groups < max_slots ? p->heads * groups : max_slots;
            if (p->value_dim > 256) {
                // Trade concurrent tiles for wider accumulators within the reserved FP32 workspace.
                task.blas_jobs = task.blas_jobs * (256 + task.blas_keys) / (p->value_dim + task.blas_keys);
            }
            size_t workers = context->thread_pool->worker_count;
            if (workers == 1) {
                if (blas_16bit) {
                    /* Reuse spare worker slots for a wider dense tile and one KV head. */
                    size_t capacity = task.blas_jobs * blas_16bit_stride(
                        p->key_dim, p->value_dim, task.blas_queries, task.blas_keys
                    );
                    if (!p->causal && !p->windowed && p->queries >= BLAS_MAX_QUERIES) {
                        size_t keys = p->length < BLAS_DENSE_KEYS ? (p->length + 15) & ~(size_t)15 : BLAS_DENSE_KEYS;
                        if (blas_16bit_stride(p->key_dim, p->value_dim, BLAS_MAX_QUERIES, keys) <= capacity) {
                            task.blas_queries = BLAS_MAX_QUERIES;
                            task.blas_keys = keys;
                        }
                    }
                    task.blas_kv_capacity = capacity - task.blas_queries * (task.blas_keys + p->key_dim + p->value_dim);
                }
                task.blas_jobs = 1;
            } else if (workers <= task.blas_jobs) {
                /* Each worker can reuse one slot while the pool assigns tiles dynamically. */
                if (blas_16bit && !p->causal && !p->windowed) {
                    size_t capacity = task.blas_jobs * blas_16bit_stride(
                        p->key_dim, p->value_dim, task.blas_queries, task.blas_keys
                    );
                    while (task.blas_keys < BLAS_DENSE_KEYS && task.blas_keys < p->length) {
                        size_t keys = task.blas_keys * 2;
                        if (blas_16bit_stride(p->key_dim, p->value_dim, task.blas_queries, keys) > capacity / workers) {
                            break;
                        }
                        task.blas_keys = keys;
                    }
                }
                task.blas_jobs = p->heads * groups;
            }
            status = context->thread_pool->run(context->thread_pool->context, task.blas_jobs, blas_task, &task);
            if (status != REDWOOD_OK || !blas_16bit ||
                atomic_load_explicit(&ordinary, memory_order_relaxed)) {
                return status;
            }
            /* BLAS has drained, so the legacy path can reuse scratch and overwrite output. */
        }
    }
    if (redwood_attention_blocked(p)) {
        RedwoodStatus status = context->thread_pool->run(context->thread_pool->context, p->kv_heads, redwood_attention_pack, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        size_t tiles = p->queries / 4 + (p->queries % 4 != 0);
        size_t count = p->heads * tiles < 64 ? p->heads * tiles : 64;
        return context->thread_pool->run(context->thread_pool->context, count, redwood_attention_blocks, &task);
    }
    bool checked_rows = !p->length || p->kv_heads <= (SIZE_MAX - p->heads * p->queries) / p->length;
    if (optimized && visible != 0 && p->q_dtype == REDWOOD_BF16 && p->k_dtype == REDWOOD_BF16 && checked_rows &&
        (p->queries >= 16 || (visible >= 256 && (!p->windowed || p->window >= p->length / 4))) && available_bf16()) {
        size_t rows = p->queries * p->heads + p->length * p->kv_heads;
        size_t groups = rows / 128 + (rows % 128 != 0);
        RedwoodStatus status = context->thread_pool->run(context->thread_pool->context, groups, check_bf16, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        task.use_bf16 = atomic_load_explicit(&ordinary, memory_order_relaxed);
    }
    if (optimized && p->queries <= 4 && visible >= 1024 && context->thread_pool->worker_count > p->heads) {
        size_t jobs = p->heads * p->queries;
        RedwoodStatus status = context->thread_pool->run(
            context->thread_pool->context, jobs * attention_partitions(p), redwood_attention_decode_task, &task
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        return context->thread_pool->run(context->thread_pool->context, jobs, redwood_attention_merge, &task);
    }
    if (optimized && visible != 0 && (p->queries >= 16 || !task.use_bf16)) {
        size_t groups = p->queries / 4 + (p->queries % 4 != 0);
        size_t slots = p->heads * groups < 128 ? p->heads * groups : 128;
        return context->thread_pool->run(context->thread_pool->context, slots, redwood_attention_tiled_task, &task);
    }
    size_t query_tile = legacy_query_tile(p, context->thread_pool->worker_count);
    size_t tiles = p->queries / query_tile + (p->queries % query_tile != 0);
    return context->thread_pool->run(context->thread_pool->context, p->heads * tiles, redwood_attention_task, &task);
}

REDWOOD_KERNEL const char *redwood_neon_attention_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention as bind\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale = None, window = None, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_attention_parameters(void) {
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
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodAttentionParameters), REDWOOD_ALIGNOF(RedwoodAttentionParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 3, 1,
        redwood_attention_requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_attention_capabilities(void) {
    /* NEON is mandatory in the AArch64 baseline used by Apple builds. */
#if defined(__APPLE__)
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
#else
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
#endif
    return &capabilities;
}
