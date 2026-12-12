#include "common.h"
#include <arm_neon.h>
#include <math.h>
#include <stdatomic.h>
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <stdlib.h>
#include <time.h>
#include <sys/sysctl.h>
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(__FLT16_MANT_DIG__)
__extension__ typedef _Float16 RedwoodFloat16;
#endif

#define BLOCK_M 64
#define BF16_BLOCK_M 256
#define BLOCK_N 128
#define BLOCK_K 1024
#define LANES 32
#define WORKSPACE (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N + BLOCK_M * BLOCK_N)

static bool initialize_blas(void);


typedef struct {
    size_t batches;
    size_t m;
    size_t n;
    size_t k;
    size_t rank;
    const size_t *batch_shape;
    const size_t *a_batch_strides;
    const size_t *b_batch_strides;
    size_t a_row_stride;
    size_t a_col_stride;
    size_t b_row_stride;
    size_t b_col_stride;
    uint32_t a_dtype;
    uint32_t b_dtype;
    uint32_t out_dtype;
    size_t a_storage_rows;
    size_t a_storage_columns;
    size_t b_storage_rows;
    size_t b_storage_columns;
} Parameters;

typedef struct {
    void *output;
    const void *a;
    const void *b;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static bool precise(const Parameters *p) {
    return p->out_dtype != REDWOOD_FP32;
}

static bool compact_bf16(const Parameters *p) {
    return p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
        p->out_dtype == REDWOOD_BF16 && p->rank == 0 && p->batches == 1 &&
        p->a_col_stride == 1 && p->a_row_stride == p->k &&
        p->b_row_stride == 1 && p->b_col_stride == p->k;
}

static size_t activation_workspace(const Parameters *p) {
    return (compact_bf16(p) ? BF16_BLOCK_M : BLOCK_M) * BLOCK_K;
}

static size_t tile_workspace(const Parameters *p) {
    size_t rows = compact_bf16(p) ? BF16_BLOCK_M : BLOCK_M;
    return rows * (BLOCK_K + BLOCK_N) + BLOCK_K * BLOCK_N;
}

static size_t block_n(const Parameters *p) {
    return p->n <= 1024 ? 64 : 128;
}

static size_t block_k(const Parameters *p) {
    return compact_bf16(p) || p->m < 64 || p->n <= 1024 ? 1024 : 512;
}

static size_t block_m(const Parameters *p) {
    if (compact_bf16(p)) {
        return BF16_BLOCK_M;
    }
    bool direct_f32 = p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32 &&
        p->out_dtype == REDWOOD_FP32 && p->m >= 1024 && p->n >= 512 && p->n <= 2048 &&
        ((p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) ||
         (p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX));
    if (direct_f32) {
        return 256;
    }
    /* Direct A/C access permits taller tiles without larger packing buffers. */
    bool direct = p->a_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32 &&
        p->b_dtype != REDWOOD_FP32 && p->n >= 2560 &&
        ((p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) ||
         (p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX));
    return direct && p->m >= 128 ? 256 : BLOCK_M;
}


static bool bf16_blas_shape(const Parameters *p) {
#if defined(__APPLE__)
    return p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
        p->out_dtype == REDWOOD_BF16 &&
        p->rank == 0 && p->batches == 1 &&
        p->m >= 32 && p->n >= 128 && p->k >= 256;
#else
    (void)p;
    return false;
#endif
}

static bool direct_activation(const Parameters *p) {
    return p->a_dtype == REDWOOD_FP32 &&
        ((p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) ||
         (p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX));
}

static bool direct_weight(const Parameters *p) {
    return p->b_dtype == REDWOOD_FP32 &&
        ((p->b_col_stride == 1 && p->b_row_stride >= p->n && p->b_row_stride <= INT32_MAX) ||
         (p->b_row_stride == 1 && p->b_col_stride >= p->k && p->b_col_stride <= INT32_MAX));
}

static bool blas_shape(const Parameters *p, size_t workers) {
    bool bf16_contiguous = bf16_blas_shape(p) && compact_bf16(p);
    if ((precise(p) && !bf16_contiguous) || p->n > INT32_MAX || p->n < 32 || p->k < 32) {
        return false;
    }
    bool large = p->m >= 64 && p->n > 65535 / p->k;
    bool medium = p->m >= 32 && p->n > 2097152 / p->k;
    bool vocabulary = p->m >= 16 && p->n >= 32768 && p->k >= 512;
    bool contiguous = p->b_col_stride == 1 && p->k >= 256 && p->n > 32767 / p->k;
    bool column_major = p->a_row_stride == 1 && p->a_col_stride != 1;
    bool small_direct = column_major ? p->m >= 8 && (p->m >= 32 || workers <= 8) :
        p->m >= 16 && workers <= 8;
    bool direct = small_direct && direct_activation(p) && direct_weight(p) &&
        p->k >= 256 && p->n > 262143 / p->k;
    bool single = workers == 1 && p->k >= 256 && p->n > 32767 / p->k &&
        (direct_weight(p) || (p->m >= 8 && direct_activation(p)));
    bool parallel = workers > 1 && direct_weight(p) && p->m >= 16 && p->k >= 256 && p->n > 262143 / p->k;
    return large || medium || vocabulary || contiguous || direct || single || parallel;
}

static bool reserve_blas(const Parameters *p) {
    /* Runtime dimensions can make bounded strides contiguous. */
    if ((precise(p) && !bf16_blas_shape(p)) || p->n < 32 || p->k < 32) {
        return false;
    }
    bool large = p->m >= 64 && p->n > 65535 / p->k;
    bool medium = p->m >= 32 && p->n > 2097152 / p->k;
    bool vocabulary = p->m >= 16 && p->n >= 32768 && p->k >= 512;
    bool possibly_contiguous = p->k >= 256 && p->n > 32767 / p->k;
    return large || medium || vocabulary || possibly_contiguous;
}

static bool use_blas(const Parameters *p, const RedwoodKernelContext *context) {
    return blas_shape(p, context->thread_pool->worker_count) && initialize_blas();
}

static bool matrix_span(size_t base, size_t rows, size_t columns,
                        size_t row_stride, size_t col_stride, size_t capacity) {
    if (rows == 0 || columns == 0) {
        return true;
    }
    if (base >= capacity || (row_stride != 0 && rows - 1 > (capacity - 1 - base) / row_stride)) {
        return false;
    }
    base += (rows - 1) * row_stride;
    return col_stride == 0 || columns - 1 <= (capacity - 1 - base) / col_stride;
}

#if defined(__APPLE__)
enum { WIDE_BF16_ROWS = 512, WIDE_BF16_PACK_ROWS = 16 };

static size_t wide_bf16_rows(const Parameters *p) {
    if (p->rank != 0 || p->batches != 1 || p->m < 64 || p->k < 512 || p->n < 1024 ||
        (p->a_dtype != REDWOOD_BF16 && p->a_dtype != REDWOOD_FP32) ||
        (p->out_dtype != REDWOOD_BF16 && p->out_dtype != REDWOOD_FP32) ||
        (p->out_dtype == REDWOOD_BF16 && p->a_dtype != REDWOOD_BF16) ||
        p->b_dtype != REDWOOD_BF16 || p->a_col_stride != 1 || p->a_row_stride != p->k ||
        p->b_row_stride != 1 || p->b_col_stride != p->k ||
        p->n > (1 << 27) / p->k ||
        (1 << 23) / p->k < 64) {
        return 0;
    }
    size_t rows = (1 << 23) / p->k;
    if (rows > WIDE_BF16_ROWS) {
        rows = WIDE_BF16_ROWS;
    }
    return rows < p->m ? rows : p->m;
}

static size_t wide_bf16_workspace(const Parameters *p) {
    if (p->rank != 0 || p->batches != 1 || p->m < 64 || p->k < 512 || p->n < 1024 ||
        (p->a_dtype != REDWOOD_BF16 && p->a_dtype != REDWOOD_FP32) ||
        (p->out_dtype != REDWOOD_BF16 && p->out_dtype != REDWOOD_FP32) ||
        (p->out_dtype == REDWOOD_BF16 && p->a_dtype != REDWOOD_BF16) || p->b_dtype != REDWOOD_BF16) {
        return 0;
    }
    /* Maximum dimensions must also cover smaller eligible widths and layouts. */
    size_t rows = p->m < WIDE_BF16_ROWS ? p->m : WIDE_BF16_ROWS;
    size_t weights = p->n > (1 << 27) / p->k ? (1 << 27) : p->n * p->k;
    size_t width = p->k < (1 << 17) ? p->k : (1 << 17);
    size_t columns = p->n < (1 << 18) ? p->n : (1 << 18);
    size_t activation = rows * width < (1 << 23) ? rows * width : (1 << 23);
    size_t output = rows * columns;
    return (weights + (p->a_dtype == REDWOOD_FP32 ? 0 : activation) +
        (p->out_dtype == REDWOOD_FP32 ? 0 : output)) * sizeof(float);
}

#endif

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) ||
        !redwood_float(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    if (p->batches == 0 || p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    size_t a_span, b_span;
    if (!redwood_span(p->rank, p->batch_shape, p->a_batch_strides, &a_span) ||
        !redwood_span(p->rank, p->batch_shape, p->b_batch_strides, &b_span) ||
        p->m > SIZE_MAX / p->n || p->batches > SIZE_MAX / (p->m * p->n) ||
        p->batches * p->m * p->n > SIZE_MAX / redwood_itemsize(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t batches = 1;
    for (size_t axis = 0; axis < p->rank; ++axis) {
        if (p->batch_shape[axis] != 0 && batches > SIZE_MAX / p->batch_shape[axis]) {
            return REDWOOD_ERROR;
        }
        batches *= p->batch_shape[axis];
    }
    if (batches != p->batches) {
        return REDWOOD_ERROR;
    }
    if (p->k != 0) {
        if ((p->a_storage_columns != 0 && p->a_storage_rows > SIZE_MAX / redwood_itemsize(p->a_dtype) / p->a_storage_columns) ||
            (p->b_storage_columns != 0 && p->b_storage_rows > SIZE_MAX / redwood_itemsize(p->b_dtype) / p->b_storage_columns)) {
            return REDWOOD_ERROR;
        }
        size_t a_count = p->a_storage_rows * p->a_storage_columns;
        size_t b_count = p->b_storage_rows * p->b_storage_columns;
        if (!matrix_span(a_span ? a_span - 1 : 0, p->m, p->k, p->a_row_stride, p->a_col_stride, a_count) ||
            !matrix_span(b_span ? b_span - 1 : 0, p->k, p->n, p->b_row_stride, p->b_col_stride, b_count)) {
            return REDWOOD_ERROR;
        }
        inputs[0] = a_count * redwood_itemsize(p->a_dtype);
        inputs[1] = b_count * redwood_itemsize(p->b_dtype);
    }
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    /* Reserve optional-library workspace independently of host availability. */
    if (reserve_blas(p)) {
        (void)initialize_blas();
        size_t rows = p->m / BLOCK_M + (p->m % BLOCK_M != 0);
        size_t columns = p->n / 64 + (p->n % 64 != 0);
        size_t count = p->batches * rows * columns;
        /* Smaller dimensions can enable the taller contiguous BF16 tiles. */
        size_t workspace = WORKSPACE;
        if (p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
            p->out_dtype == REDWOOD_BF16 && p->rank == 0 && p->batches == 1) {
            workspace = BF16_BLOCK_M * (BLOCK_K + BLOCK_N) + BLOCK_K * BLOCK_N;
        }
        *scratch = (count < LANES ? count : LANES) * workspace * sizeof(float);
    }
#if defined(__APPLE__)
    size_t wide = wide_bf16_workspace(p);
    if (wide > *scratch) {
        *scratch = wide;
    }
#endif
    return REDWOOD_OK;
}

static inline float32x4_t load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline void store(const Task *t, size_t index, float value) {
    RedwoodValue result = {.f = value};
    redwood_store(t->output, index, t->p->out_dtype, result);
}

static inline bool ordered_narrow_shape(const Parameters *p) {
    return p->a_col_stride == 1 && p->b_row_stride == 1 &&
        p->a_dtype == p->b_dtype && p->a_dtype != REDWOOD_FP32 &&
        p->n % 8 == 0 && p->k >= 4 && p->k % 4 == 0;
}

static size_t tile_rows(const Parameters *p, size_t workers) {
    if (precise(p)) {
        size_t columns = p->n / 64 + (p->n % 64 != 0);
        size_t tiles = p->batches * (p->m / 8) * columns;
        return p->m >= 8 && tiles >= workers && ordered_narrow_shape(p) ? 8 : 4;
    }
    return p->m >= 12 && p->a_col_stride == 1 && p->b_row_stride == 1 ? 6 : 4;
}

static size_t tile_columns(const Parameters *p, size_t workers) {
    if (workers > 1 && p->m == 1 && p->b_dtype == REDWOOD_BF16 && p->b_row_stride == 1 && p->n / workers >= 2048) {
        return 256;
    }
    if (workers > 1 && p->m == 1 && !precise(p) && direct_weight(p)) {
        if (p->n / 256 >= workers) {
            return 128;
        }
        if (p->n / 64 < workers) {
            return 32;
        }
    }
    if (p->m == 1 && precise(p) && p->a_col_stride == 1 && p->b_row_stride == 1 &&
        p->k >= 256 && p->n >= 256 && p->batches * (p->n / 64) < workers) {
        return p->batches * (p->n / 32) >= workers ? 32 : 16;
    }
    return 64;
}

static inline float32x4_t ordered_widen(uint16x4_t value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(value));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(value, 16));
}

static inline __attribute__((always_inline)) float32x4x4_t ordered_narrow_weights(
    const uint16_t *weights, size_t stride, uint32_t dtype
) {
    uint16x4x2_t first = vzip_u16(vld1_u16(weights), vld1_u16(weights + stride));
    uint16x4x2_t second = vzip_u16(vld1_u16(weights + 2 * stride), vld1_u16(weights + 3 * stride));
    uint32x2x2_t low = vzip_u32(vreinterpret_u32_u16(first.val[0]), vreinterpret_u32_u16(second.val[0]));
    uint32x2x2_t high = vzip_u32(vreinterpret_u32_u16(first.val[1]), vreinterpret_u32_u16(second.val[1]));
    return (float32x4x4_t){{
        ordered_widen(vreinterpret_u16_u32(low.val[0]), dtype),
        ordered_widen(vreinterpret_u16_u32(low.val[1]), dtype),
        ordered_widen(vreinterpret_u16_u32(high.val[0]), dtype),
        ordered_widen(vreinterpret_u16_u32(high.val[1]), dtype),
    }};
}

static inline __attribute__((always_inline)) RedwoodStatus ordered_narrow_block(
    const Task *t, size_t a_base, size_t b_base, size_t output,
    size_t first, size_t last, uint32_t dtype, size_t rows
) {
    const Parameters *p = t->p;
    const uint16_t *input = (const uint16_t *)t->a + a_base;
    const uint16_t *weights = (const uint16_t *)t->b + b_base;
    size_t input_stride = p->a_row_stride;
    size_t weight_stride = p->b_col_stride;
    size_t depth = p->k;
    for (size_t column = first; column < last; column += 8) {
        float32x4_t sums[8][2] = {0};
        const uint16_t *left = weights + column * weight_stride;
        const uint16_t *right = left + 4 * weight_stride;
        /* Each lane accumulates its dot product in depth order. */
        for (size_t k = 0; k < depth; k += 4) {
            if ((k & 255) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4x4_t w0 = ordered_narrow_weights(left + k, weight_stride, dtype);
            float32x4x4_t w1 = ordered_narrow_weights(right + k, weight_stride, dtype);
            for (size_t row = 0; row < rows; ++row) {
                float32x4_t x = ordered_widen(vld1_u16(input + row * input_stride + k), dtype);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[0], x, 0);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[0], x, 0);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[1], x, 1);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[1], x, 1);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[2], x, 2);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[2], x, 2);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[3], x, 3);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[3], x, 3);
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            float values[8];
            vst1q_f32(values, sums[row][0]);
            vst1q_f32(values + 4, sums[row][1]);
            size_t index = output + row * p->n + column;
            for (size_t lane = 0; lane < 8; ++lane) {
                store(t, index + lane, values[lane]);
            }
        }
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus ordered_narrow_tile(
    const Task *t, size_t a_base, size_t b_base, size_t output,
    size_t first, size_t last, size_t rows
) {
    if (t->p->a_dtype == REDWOOD_BF16) {
        return rows == 8 ?
            ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_BF16, 8) :
            ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_BF16, 4);
    }
    return rows == 8 ?
        ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_FP16, 8) :
        ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_FP16, 4);
}

typedef struct {
    float32x4_t low;
    float32x4_t high;
} VectorPair;

static inline VectorPair load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        const float *p = (const float *)data + index;
        VectorPair value = {vld1q_f32(p), vld1q_f32(p + 4)};
        return value;
    }
    uint16x8_t bits = vld1q_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        VectorPair value = {vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(bits))),
                            vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(bits)))};
        return value;
    }
    VectorPair value = {vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16)),
                        vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bits), 16))};
    return value;
}

#if defined(__APPLE__) && (!defined(__apple_build_version__) || __clang_major__ > 17)
/* The stock builder reassembles with baseline CPU flags. */
__asm__(".arch armv8.6-a+bf16");
static bool has_bfdot;
static pthread_once_t bfdot_once = PTHREAD_ONCE_INIT;

static void detect_bfdot(void) {
    int enabled = 0;
    size_t size = sizeof(enabled);
    has_bfdot = sysctlbyname("hw.optional.arm.FEAT_BF16", &enabled, &size, NULL, 0) == 0 && enabled;
}

__attribute__((target("bf16")))
static RedwoodStatus decode_bfdot(const Task *t, size_t a_base, size_t b_base,
                                  size_t output, size_t first, size_t last) {
    const Parameters *p = t->p;
    const uint16_t *a = (const uint16_t *)t->a + a_base;
    for (size_t column = first; column < last; column += 2) {
        const uint16_t *b = (const uint16_t *)t->b + b_base + column * p->b_col_stride;
        const uint16_t *next = column + 1 < last ? b + p->b_col_stride : b;
        float32x4_t sums[2][8] = {0};
        for (size_t k = 0; k < p->k; k += 64) {
            if ((k & 8191) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t i = 0; i < 8; ++i) {
                size_t offset = k + 8 * i;
                bfloat16x8_t x = vreinterpretq_bf16_u16(vld1q_u16(a + offset));
                bfloat16x8_t w0 = vreinterpretq_bf16_u16(vld1q_u16(b + offset));
                bfloat16x8_t w1 = vreinterpretq_bf16_u16(vld1q_u16(next + offset));
                sums[0][i] = vbfdotq_f32(sums[0][i], x, w0);
                sums[1][i] = vbfdotq_f32(sums[1][i], x, w1);
            }
        }
        for (size_t c = 0; c < 2 && column + c < last; ++c) {
            for (size_t n = 4; n != 0; n /= 2) {
                for (size_t i = 0; i < n; ++i) {
                    sums[c][i] = vaddq_f32(sums[c][i], sums[c][i + n]);
                }
            }
            store(t, output + column + c, vaddvq_f32(sums[c][0]));
        }
    }
    return REDWOOD_OK;
}
#endif

/* Stream one weight row at a time when paired rows displace a wide FP32 activation. */
static RedwoodStatus decode_wide(const Task *t, size_t a_base, size_t b_base,
                                size_t output, size_t first, size_t last) {
    const Parameters *p = t->p;
    const float *a = (const float *)t->a + a_base;
    for (size_t column = first; column < last; ++column) {
        const uint16_t *b = (const uint16_t *)t->b + b_base + column * p->b_col_stride;
        float32x4_t sums[8] = {0};
        for (size_t k = 0; k < p->k; k += 32) {
            if ((k & 8191) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t i = 0; i < 8; ++i) {
                float32x4_t x = vld1q_f32(a + k + i * 4);
                float32x4_t w = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + k + i * 4), 16));
                sums[i] = vfmaq_f32(sums[i], x, w);
            }
        }
        for (size_t i = 0; i < 4; ++i) {
            sums[i] = vaddq_f32(sums[i], sums[i + 4]);
        }
        float32x4_t total = vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3]));
        store(t, output + column, vaddvq_f32(total));
    }
    return REDWOOD_OK;
}

static inline __attribute__((always_inline)) RedwoodStatus decode_typed_tile(const Task *t, size_t a_base, size_t b_base,
                                 size_t output, size_t first, size_t last, uint32_t a_dtype, uint32_t b_dtype) {
    const Parameters *p = t->p;
    const void *activation = t->a;
    const void *weights = t->b;
    size_t depth = p->k;
    size_t stride = p->b_col_stride;
    for (size_t column = first; column < last; column += 2) {
        size_t columns = last - column < 2 ? last - column : 2;
        size_t w0 = b_base + column * stride;
        size_t w1 = columns == 2 ? w0 + stride : w0;
        float32x4_t s00 = vdupq_n_f32(0);
        float32x4_t s01 = vdupq_n_f32(0);
        float32x4_t s02 = vdupq_n_f32(0);
        float32x4_t s03 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0);
        float32x4_t s11 = vdupq_n_f32(0);
        float32x4_t s12 = vdupq_n_f32(0);
        float32x4_t s13 = vdupq_n_f32(0);
        size_t k = 0;
        for (; depth - k >= 16; k += 16) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            VectorPair x0 = load8(activation, a_base + k, a_dtype);
            VectorPair x1 = load8(activation, a_base + k + 8, a_dtype);
            VectorPair w0_0 = load8(weights, w0 + k, b_dtype);
            s00 = vfmaq_f32(s00, x0.low, w0_0.low);
            s01 = vfmaq_f32(s01, x0.high, w0_0.high);
            VectorPair w0_1 = load8(weights, w0 + k + 8, b_dtype);
            s02 = vfmaq_f32(s02, x1.low, w0_1.low);
            s03 = vfmaq_f32(s03, x1.high, w0_1.high);
            VectorPair w1_0 = load8(weights, w1 + k, b_dtype);
            s10 = vfmaq_f32(s10, x0.low, w1_0.low);
            s11 = vfmaq_f32(s11, x0.high, w1_0.high);
            VectorPair w1_1 = load8(weights, w1 + k + 8, b_dtype);
            s12 = vfmaq_f32(s12, x1.low, w1_1.low);
            s13 = vfmaq_f32(s13, x1.high, w1_1.high);
        }
        float sums[2] = {vaddvq_f32(vaddq_f32(vaddq_f32(s00, s01), vaddq_f32(s02, s03))), vaddvq_f32(vaddq_f32(vaddq_f32(s10, s11), vaddq_f32(s12, s13)))};
        for (; k < depth; ++k) {
            float x = redwood_load(activation, a_base + k, a_dtype).f;
            for (size_t c = 0; c < columns; ++c) {
                float w = redwood_load(weights, w0 + c * stride + k, b_dtype).f;
                sums[c] = fmaf(x, w, sums[c]);
            }
        }
        for (size_t c = 0; c < columns; ++c) {
            store(t, output + column + c, sums[c]);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus decode_tile(const Task *t, size_t a_base, size_t b_base,
                                 size_t output, size_t first, size_t last) {
    const Parameters *p = t->p;
    if (p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_FP32) {
        return decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_BF16, REDWOOD_FP32);
    }
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_BF16) {
        if (p->k > 4096 && p->k % 32 == 0) {
            return decode_wide(t, a_base, b_base, output, first, last);
        }
        return decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_FP32, REDWOOD_BF16);
    }
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32) {
        return decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_FP32, REDWOOD_FP32);
    }
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP16) {
        return decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_FP32, REDWOOD_FP16);
    }
    return decode_typed_tile(t, a_base, b_base, output, first, last, p->a_dtype, p->b_dtype);
}

static inline __attribute__((always_inline)) float32x4x4_t ordered_weights(const Task *t, size_t base, size_t column, size_t k, uint32_t dtype) {
    size_t stride = t->p->b_col_stride;
    float32x4_t w0 = load4(t->b, base + column * stride + k, dtype);
    float32x4_t w1 = load4(t->b, base + (column + 1) * stride + k, dtype);
    float32x4_t w2 = load4(t->b, base + (column + 2) * stride + k, dtype);
    float32x4_t w3 = load4(t->b, base + (column + 3) * stride + k, dtype);
    float32x4x2_t even = vtrnq_f32(w0, w1);
    float32x4x2_t odd = vtrnq_f32(w2, w3);
    float32x4x4_t result = {{
        vcombine_f32(vget_low_f32(even.val[0]), vget_low_f32(odd.val[0])),
        vcombine_f32(vget_low_f32(even.val[1]), vget_low_f32(odd.val[1])),
        vcombine_f32(vget_high_f32(even.val[0]), vget_high_f32(odd.val[0])),
        vcombine_f32(vget_high_f32(even.val[1]), vget_high_f32(odd.val[1]))
    }};
    return result;
}

static inline __attribute__((always_inline)) RedwoodStatus ordered_decode16_typed(const Task *t, size_t a_base, size_t b_base, size_t output, size_t column, uint32_t a_dtype, uint32_t b_dtype) {
    const Parameters *p = t->p;
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t k = 0;
    for (; p->k - k >= 4; k += 4) {
        if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t x = load4(t->a, a_base + k, a_dtype);
        float32x4x4_t w0 = ordered_weights(t, b_base, column + 0, k, b_dtype);
        float32x4x4_t w1 = ordered_weights(t, b_base, column + 4, k, b_dtype);
        float32x4x4_t w2 = ordered_weights(t, b_base, column + 8, k, b_dtype);
        float32x4x4_t w3 = ordered_weights(t, b_base, column + 12, k, b_dtype);
        s0 = vfmaq_laneq_f32(s0, w0.val[0], x, 0);
        s1 = vfmaq_laneq_f32(s1, w1.val[0], x, 0);
        s2 = vfmaq_laneq_f32(s2, w2.val[0], x, 0);
        s3 = vfmaq_laneq_f32(s3, w3.val[0], x, 0);
        s0 = vfmaq_laneq_f32(s0, w0.val[1], x, 1);
        s1 = vfmaq_laneq_f32(s1, w1.val[1], x, 1);
        s2 = vfmaq_laneq_f32(s2, w2.val[1], x, 1);
        s3 = vfmaq_laneq_f32(s3, w3.val[1], x, 1);
        s0 = vfmaq_laneq_f32(s0, w0.val[2], x, 2);
        s1 = vfmaq_laneq_f32(s1, w1.val[2], x, 2);
        s2 = vfmaq_laneq_f32(s2, w2.val[2], x, 2);
        s3 = vfmaq_laneq_f32(s3, w3.val[2], x, 2);
        s0 = vfmaq_laneq_f32(s0, w0.val[3], x, 3);
        s1 = vfmaq_laneq_f32(s1, w1.val[3], x, 3);
        s2 = vfmaq_laneq_f32(s2, w2.val[3], x, 3);
        s3 = vfmaq_laneq_f32(s3, w3.val[3], x, 3);
    }
    float32x4_t sums[4] = {s0, s1, s2, s3};
    for (; k < p->k; ++k) {
        float x = redwood_load(t->a, a_base + k, a_dtype).f;
        for (size_t group = 0; group < 4; ++group) {
            float weights[4];
            for (size_t lane = 0; lane < 4; ++lane) {
                weights[lane] = redwood_load(t->b, b_base + (column + group * 4 + lane) * p->b_col_stride + k, b_dtype).f;
            }
            sums[group] = vfmaq_n_f32(sums[group], vld1q_f32(weights), x);
        }
    }
    for (size_t group = 0; group < 4; ++group) {
        float values[4];
        vst1q_f32(values, sums[group]);
        for (size_t lane = 0; lane < 4; ++lane) {
            store(t, output + column + group * 4 + lane, values[lane]);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus ordered_decode16(const Task *t, size_t a_base, size_t b_base, size_t output, size_t column) {
    const Parameters *p = t->p;
    if (p->a_dtype == REDWOOD_FP16 && p->b_dtype == REDWOOD_FP16) {
        return ordered_decode16_typed(t, a_base, b_base, output, column, REDWOOD_FP16, REDWOOD_FP16);
    }
    if (p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16) {
        return ordered_decode16_typed(t, a_base, b_base, output, column, REDWOOD_BF16, REDWOOD_BF16);
    }
    return ordered_decode16_typed(t, a_base, b_base, output, column, p->a_dtype, p->b_dtype);
}

static RedwoodStatus ordered_dot_tile(const Task *t, size_t a_base, size_t b_base,
                                      size_t output, size_t rows, size_t first, size_t last) {
    const Parameters *p = t->p;
    if (rows >= 4 && ordered_narrow_shape(p)) {
        size_t full_rows = rows == 8 ? 8 : 4;
        RedwoodStatus status = ordered_narrow_tile(t, a_base, b_base, output, first, last, full_rows);
        if (status != REDWOOD_OK || rows == full_rows) {
            return status;
        }
        a_base += full_rows * p->a_row_stride;
        output += full_rows * p->n;
        rows -= full_rows;
    }
    if (rows == 1) {
        for (; last - first >= 16; first += 16) {
            RedwoodStatus status = ordered_decode16(t, a_base, b_base, output, first);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
    }
    for (size_t column = first; column < last; column += 4) {
        size_t columns = last - column < 4 ? last - column : 4;
        size_t b0 = b_base + column * p->b_col_stride;
        size_t b1 = columns > 1 ? b0 + p->b_col_stride : b0;
        size_t b2 = columns > 2 ? b1 + p->b_col_stride : b0;
        size_t b3 = columns > 3 ? b2 + p->b_col_stride : b0;
        float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
        size_t k = 0;
        for (; p->k - k >= 4; k += 4) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t w0 = load4(t->b, b0 + k, p->b_dtype);
            float32x4_t w1 = load4(t->b, b1 + k, p->b_dtype);
            float32x4_t w2 = load4(t->b, b2 + k, p->b_dtype);
            float32x4_t w3 = load4(t->b, b3 + k, p->b_dtype);
            float32x4x2_t even = vtrnq_f32(w0, w1);
            float32x4x2_t odd = vtrnq_f32(w2, w3);
            float32x4_t c0 = vcombine_f32(vget_low_f32(even.val[0]), vget_low_f32(odd.val[0]));
            float32x4_t c1 = vcombine_f32(vget_low_f32(even.val[1]), vget_low_f32(odd.val[1]));
            float32x4_t c2 = vcombine_f32(vget_high_f32(even.val[0]), vget_high_f32(odd.val[0]));
            float32x4_t c3 = vcombine_f32(vget_high_f32(even.val[1]), vget_high_f32(odd.val[1]));
            float32x4_t x0 = load4(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype);
            s0 = vfmaq_laneq_f32(s0, c0, x0, 0);
            s0 = vfmaq_laneq_f32(s0, c1, x0, 1);
            s0 = vfmaq_laneq_f32(s0, c2, x0, 2);
            s0 = vfmaq_laneq_f32(s0, c3, x0, 3);
            if (rows > 1) {
                float32x4_t x1 = load4(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype);
                s1 = vfmaq_laneq_f32(s1, c0, x1, 0);
                s1 = vfmaq_laneq_f32(s1, c1, x1, 1);
                s1 = vfmaq_laneq_f32(s1, c2, x1, 2);
                s1 = vfmaq_laneq_f32(s1, c3, x1, 3);
            }
            if (rows > 2) {
                float32x4_t x2 = load4(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                s2 = vfmaq_laneq_f32(s2, c0, x2, 0);
                s2 = vfmaq_laneq_f32(s2, c1, x2, 1);
                s2 = vfmaq_laneq_f32(s2, c2, x2, 2);
                s2 = vfmaq_laneq_f32(s2, c3, x2, 3);
            }
            if (rows > 3) {
                float32x4_t x3 = load4(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                s3 = vfmaq_laneq_f32(s3, c0, x3, 0);
                s3 = vfmaq_laneq_f32(s3, c1, x3, 1);
                s3 = vfmaq_laneq_f32(s3, c2, x3, 2);
                s3 = vfmaq_laneq_f32(s3, c3, x3, 3);
            }
        }
        for (; k < p->k; ++k) {
            float weights[4] = {0};
            for (size_t c = 0; c < columns; ++c) {
                weights[c] = redwood_load(t->b, b_base + (column + c) * p->b_col_stride + k, p->b_dtype).f;
            }
            float32x4_t w = vld1q_f32(weights);
            float x0 = redwood_load(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype).f;
            s0 = vfmaq_n_f32(s0, w, x0);
            if (rows > 1) {
                float x1 = redwood_load(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype).f;
                s1 = vfmaq_n_f32(s1, w, x1);
            }
            if (rows > 2) {
                float x2 = redwood_load(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype).f;
                s2 = vfmaq_n_f32(s2, w, x2);
            }
            if (rows > 3) {
                float x3 = redwood_load(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype).f;
                s3 = vfmaq_n_f32(s3, w, x3);
            }
        }
        float sums[4][4];
        vst1q_f32(sums[0], s0);
        vst1q_f32(sums[1], s1);
        vst1q_f32(sums[2], s2);
        vst1q_f32(sums[3], s3);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t c = 0; c < columns; ++c) {
                store(t, output + row * p->n + column + c, sums[row][c]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus dot_tile(const Task *t, size_t a_base, size_t b_base,
                              size_t output, size_t rows, size_t first, size_t last) {
    const Parameters *p = t->p;
    for (size_t column = first; column < last; column += 4) {
        size_t columns = last - column < 4 ? last - column : 4;
        size_t b0 = b_base + column * p->b_col_stride;
        size_t b1 = columns > 1 ? b0 + p->b_col_stride : b0;
        size_t b2 = columns > 2 ? b1 + p->b_col_stride : b0;
        size_t b3 = columns > 3 ? b2 + p->b_col_stride : b0;
        float32x4_t s00 = vdupq_n_f32(0), s01 = vdupq_n_f32(0), s02 = vdupq_n_f32(0), s03 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0), s11 = vdupq_n_f32(0), s12 = vdupq_n_f32(0), s13 = vdupq_n_f32(0);
        float32x4_t s20 = vdupq_n_f32(0), s21 = vdupq_n_f32(0), s22 = vdupq_n_f32(0), s23 = vdupq_n_f32(0);
        float32x4_t s30 = vdupq_n_f32(0), s31 = vdupq_n_f32(0), s32 = vdupq_n_f32(0), s33 = vdupq_n_f32(0);
        size_t k = 0;
        for (; p->k - k >= 4; k += 4) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t w0 = load4(t->b, b0 + k, p->b_dtype);
            float32x4_t w1 = load4(t->b, b1 + k, p->b_dtype);
            float32x4_t w2 = load4(t->b, b2 + k, p->b_dtype);
            float32x4_t w3 = load4(t->b, b3 + k, p->b_dtype);
            float32x4_t x0 = load4(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype);
            s00 = vfmaq_f32(s00, x0, w0);
            s01 = vfmaq_f32(s01, x0, w1);
            s02 = vfmaq_f32(s02, x0, w2);
            s03 = vfmaq_f32(s03, x0, w3);
            if (rows > 1) {
                float32x4_t x1 = load4(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype);
                s10 = vfmaq_f32(s10, x1, w0);
                s11 = vfmaq_f32(s11, x1, w1);
                s12 = vfmaq_f32(s12, x1, w2);
                s13 = vfmaq_f32(s13, x1, w3);
            }
            if (rows > 2) {
                float32x4_t x2 = load4(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                s20 = vfmaq_f32(s20, x2, w0);
                s21 = vfmaq_f32(s21, x2, w1);
                s22 = vfmaq_f32(s22, x2, w2);
                s23 = vfmaq_f32(s23, x2, w3);
            }
            if (rows > 3) {
                float32x4_t x3 = load4(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                s30 = vfmaq_f32(s30, x3, w0);
                s31 = vfmaq_f32(s31, x3, w1);
                s32 = vfmaq_f32(s32, x3, w2);
                s33 = vfmaq_f32(s33, x3, w3);
            }
        }
        float sums[4][4] = {
            {vaddvq_f32(s00), vaddvq_f32(s01), vaddvq_f32(s02), vaddvq_f32(s03)},
            {vaddvq_f32(s10), vaddvq_f32(s11), vaddvq_f32(s12), vaddvq_f32(s13)},
            {vaddvq_f32(s20), vaddvq_f32(s21), vaddvq_f32(s22), vaddvq_f32(s23)},
            {vaddvq_f32(s30), vaddvq_f32(s31), vaddvq_f32(s32), vaddvq_f32(s33)},
        };
        for (; k < p->k; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                float a = redwood_load(t->a, a_base + r * p->a_row_stride + k, p->a_dtype).f;
                for (size_t c = 0; c < columns; ++c) {
                    float b = redwood_load(t->b, b_base + (column + c) * p->b_col_stride + k, p->b_dtype).f;
                    sums[r][c] = fmaf(a, b, sums[r][c]);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < columns; ++c) {
                store(t, output + r * p->n + column + c, sums[r][c]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus dot_tile6(const Task *t, size_t a_base, size_t b_base,
                              size_t output, size_t rows, size_t first, size_t last) {
    const Parameters *p = t->p;
    for (size_t column = first; column < last; column += 4) {
        size_t columns = last - column < 4 ? last - column : 4;
        float32x4_t s0_0 = vdupq_n_f32(0);
        float32x4_t s0_1 = vdupq_n_f32(0);
        float32x4_t s0_2 = vdupq_n_f32(0);
        float32x4_t s0_3 = vdupq_n_f32(0);
        float32x4_t s1_0 = vdupq_n_f32(0);
        float32x4_t s1_1 = vdupq_n_f32(0);
        float32x4_t s1_2 = vdupq_n_f32(0);
        float32x4_t s1_3 = vdupq_n_f32(0);
        float32x4_t s2_0 = vdupq_n_f32(0);
        float32x4_t s2_1 = vdupq_n_f32(0);
        float32x4_t s2_2 = vdupq_n_f32(0);
        float32x4_t s2_3 = vdupq_n_f32(0);
        float32x4_t s3_0 = vdupq_n_f32(0);
        float32x4_t s3_1 = vdupq_n_f32(0);
        float32x4_t s3_2 = vdupq_n_f32(0);
        float32x4_t s3_3 = vdupq_n_f32(0);
        float32x4_t s4_0 = vdupq_n_f32(0);
        float32x4_t s4_1 = vdupq_n_f32(0);
        float32x4_t s4_2 = vdupq_n_f32(0);
        float32x4_t s4_3 = vdupq_n_f32(0);
        float32x4_t s5_0 = vdupq_n_f32(0);
        float32x4_t s5_1 = vdupq_n_f32(0);
        float32x4_t s5_2 = vdupq_n_f32(0);
        float32x4_t s5_3 = vdupq_n_f32(0);
        size_t k = 0;
        for (; p->k - k >= 4; k += 4) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t w0 = load4(t->b, b_base + (column + (columns > 0 ? 0 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t w1 = load4(t->b, b_base + (column + (columns > 1 ? 1 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t w2 = load4(t->b, b_base + (column + (columns > 2 ? 2 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t w3 = load4(t->b, b_base + (column + (columns > 3 ? 3 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t x0 = load4(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype);
            s0_0 = vfmaq_f32(s0_0, x0, w0);
            s0_1 = vfmaq_f32(s0_1, x0, w1);
            s0_2 = vfmaq_f32(s0_2, x0, w2);
            s0_3 = vfmaq_f32(s0_3, x0, w3);
            if (rows > 1) {
                float32x4_t x1 = load4(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype);
                s1_0 = vfmaq_f32(s1_0, x1, w0);
                s1_1 = vfmaq_f32(s1_1, x1, w1);
                s1_2 = vfmaq_f32(s1_2, x1, w2);
                s1_3 = vfmaq_f32(s1_3, x1, w3);
            }
            if (rows > 2) {
                float32x4_t x2 = load4(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                s2_0 = vfmaq_f32(s2_0, x2, w0);
                s2_1 = vfmaq_f32(s2_1, x2, w1);
                s2_2 = vfmaq_f32(s2_2, x2, w2);
                s2_3 = vfmaq_f32(s2_3, x2, w3);
            }
            if (rows > 3) {
                float32x4_t x3 = load4(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                s3_0 = vfmaq_f32(s3_0, x3, w0);
                s3_1 = vfmaq_f32(s3_1, x3, w1);
                s3_2 = vfmaq_f32(s3_2, x3, w2);
                s3_3 = vfmaq_f32(s3_3, x3, w3);
            }
            if (rows > 4) {
                float32x4_t x4 = load4(t->a, a_base + 4 * p->a_row_stride + k, p->a_dtype);
                s4_0 = vfmaq_f32(s4_0, x4, w0);
                s4_1 = vfmaq_f32(s4_1, x4, w1);
                s4_2 = vfmaq_f32(s4_2, x4, w2);
                s4_3 = vfmaq_f32(s4_3, x4, w3);
            }
            if (rows > 5) {
                float32x4_t x5 = load4(t->a, a_base + 5 * p->a_row_stride + k, p->a_dtype);
                s5_0 = vfmaq_f32(s5_0, x5, w0);
                s5_1 = vfmaq_f32(s5_1, x5, w1);
                s5_2 = vfmaq_f32(s5_2, x5, w2);
                s5_3 = vfmaq_f32(s5_3, x5, w3);
            }
        }
        float sums[6][4] = {
            {vaddvq_f32(s0_0), vaddvq_f32(s0_1), vaddvq_f32(s0_2), vaddvq_f32(s0_3)},
            {vaddvq_f32(s1_0), vaddvq_f32(s1_1), vaddvq_f32(s1_2), vaddvq_f32(s1_3)},
            {vaddvq_f32(s2_0), vaddvq_f32(s2_1), vaddvq_f32(s2_2), vaddvq_f32(s2_3)},
            {vaddvq_f32(s3_0), vaddvq_f32(s3_1), vaddvq_f32(s3_2), vaddvq_f32(s3_3)},
            {vaddvq_f32(s4_0), vaddvq_f32(s4_1), vaddvq_f32(s4_2), vaddvq_f32(s4_3)},
            {vaddvq_f32(s5_0), vaddvq_f32(s5_1), vaddvq_f32(s5_2), vaddvq_f32(s5_3)},
        };
        for (; k < p->k; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                float a = redwood_load(t->a, a_base + r * p->a_row_stride + k, p->a_dtype).f;
                for (size_t c = 0; c < columns; ++c) {
                    float b = redwood_load(t->b, b_base + (column + c) * p->b_col_stride + k, p->b_dtype).f;
                    sums[r][c] = fmaf(a, b, sums[r][c]);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < columns; ++c) {
                store(t, output + r * p->n + column + c, sums[r][c]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus outer_tile(const Task *t, size_t a_base, size_t b_base,
                                size_t output, size_t rows, size_t first, size_t last) {
    const Parameters *p = t->p;
    size_t column = first;
    for (; last - column >= 8; column += 8) {
        float32x4_t s00 = vdupq_n_f32(0), s01 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0), s11 = vdupq_n_f32(0);
        float32x4_t s20 = vdupq_n_f32(0), s21 = vdupq_n_f32(0);
        float32x4_t s30 = vdupq_n_f32(0), s31 = vdupq_n_f32(0);
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 255) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t b_index = b_base + k * p->b_row_stride + column;
            float32x4_t w0 = load4(t->b, b_index, p->b_dtype);
            float32x4_t w1 = load4(t->b, b_index + 4, p->b_dtype);
            float x0 = redwood_load(t->a, a_base + 0 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
            s00 = vfmaq_n_f32(s00, w0, x0);
            s01 = vfmaq_n_f32(s01, w1, x0);
            if (rows > 1) {
                float x1 = redwood_load(t->a, a_base + 1 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                s10 = vfmaq_n_f32(s10, w0, x1);
                s11 = vfmaq_n_f32(s11, w1, x1);
            }
            if (rows > 2) {
                float x2 = redwood_load(t->a, a_base + 2 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                s20 = vfmaq_n_f32(s20, w0, x2);
                s21 = vfmaq_n_f32(s21, w1, x2);
            }
            if (rows > 3) {
                float x3 = redwood_load(t->a, a_base + 3 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                s30 = vfmaq_n_f32(s30, w0, x3);
                s31 = vfmaq_n_f32(s31, w1, x3);
            }
        }
        float sums[4][8];
        vst1q_f32(sums[0] + 0, s00);
        vst1q_f32(sums[0] + 4, s01);
        vst1q_f32(sums[1] + 0, s10);
        vst1q_f32(sums[1] + 4, s11);
        vst1q_f32(sums[2] + 0, s20);
        vst1q_f32(sums[2] + 4, s21);
        vst1q_f32(sums[3] + 0, s30);
        vst1q_f32(sums[3] + 4, s31);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                store(t, output + r * p->n + column + c, sums[r][c]);
            }
        }
    }
    for (; column < last; ++column) {
        float sums[4] = {0};
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float b = redwood_load(t->b, b_base + k * p->b_row_stride + column * p->b_col_stride, p->b_dtype).f;
            for (size_t r = 0; r < rows; ++r) {
                float a = redwood_load(t->a, a_base + r * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                sums[r] = fmaf(a, b, sums[r]);
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            store(t, output + r * p->n + column, sums[r]);
        }
    }
    return REDWOOD_OK;
}

static inline __attribute__((always_inline)) RedwoodStatus row_vector_typed_tile(
    const Task *t, size_t a_base, size_t b_base, size_t output, size_t rows,
    size_t first, size_t last, uint32_t a_dtype, uint32_t b_dtype) {
    const Parameters *p = t->p;
    for (size_t column = first; column < last; column += 16) {
        size_t columns = last - column < 16 ? last - column : 16;
        float32x4_t s0 = vdupq_n_f32(0);
        float32x4_t s1 = vdupq_n_f32(0);
        float32x4_t s2 = vdupq_n_f32(0);
        float32x4_t s3 = vdupq_n_f32(0);
        float32x4_t s4 = vdupq_n_f32(0);
        float32x4_t s5 = vdupq_n_f32(0);
        float32x4_t s6 = vdupq_n_f32(0);
        float32x4_t s7 = vdupq_n_f32(0);
        float32x4_t s8 = vdupq_n_f32(0);
        float32x4_t s9 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0);
        float32x4_t s11 = vdupq_n_f32(0);
        float32x4_t s12 = vdupq_n_f32(0);
        float32x4_t s13 = vdupq_n_f32(0);
        float32x4_t s14 = vdupq_n_f32(0);
        float32x4_t s15 = vdupq_n_f32(0);
        size_t k = 0;
        if (p->b_row_stride == 1) {
            for (; p->k - k >= 4; k += 4) {
                if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float32x4_t x0;
                if (rows == 4) {
                    x0 = load4(t->a, a_base + (k + 0) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 0) * p->a_col_stride + r, a_dtype).f;
                    }
                    x0 = vld1q_f32(values);
                }
                float32x4_t x1;
                if (rows == 4) {
                    x1 = load4(t->a, a_base + (k + 1) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 1) * p->a_col_stride + r, a_dtype).f;
                    }
                    x1 = vld1q_f32(values);
                }
                float32x4_t x2;
                if (rows == 4) {
                    x2 = load4(t->a, a_base + (k + 2) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 2) * p->a_col_stride + r, a_dtype).f;
                    }
                    x2 = vld1q_f32(values);
                }
                float32x4_t x3;
                if (rows == 4) {
                    x3 = load4(t->a, a_base + (k + 3) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 3) * p->a_col_stride + r, a_dtype).f;
                    }
                    x3 = vld1q_f32(values);
                }
                {
                    float32x4_t w0 = load4(t->b, b_base + k + (column + (columns > 0 ? 0 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w1 = load4(t->b, b_base + k + (column + (columns > 1 ? 1 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w2 = load4(t->b, b_base + k + (column + (columns > 2 ? 2 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w3 = load4(t->b, b_base + k + (column + (columns > 3 ? 3 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w4 = load4(t->b, b_base + k + (column + (columns > 4 ? 4 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w5 = load4(t->b, b_base + k + (column + (columns > 5 ? 5 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w6 = load4(t->b, b_base + k + (column + (columns > 6 ? 6 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w7 = load4(t->b, b_base + k + (column + (columns > 7 ? 7 : 0)) * p->b_col_stride, b_dtype);
                    s0 = vfmaq_laneq_f32(s0, x0, w0, 0);
                    s1 = vfmaq_laneq_f32(s1, x0, w1, 0);
                    s2 = vfmaq_laneq_f32(s2, x0, w2, 0);
                    s3 = vfmaq_laneq_f32(s3, x0, w3, 0);
                    s4 = vfmaq_laneq_f32(s4, x0, w4, 0);
                    s5 = vfmaq_laneq_f32(s5, x0, w5, 0);
                    s6 = vfmaq_laneq_f32(s6, x0, w6, 0);
                    s7 = vfmaq_laneq_f32(s7, x0, w7, 0);
                    s0 = vfmaq_laneq_f32(s0, x1, w0, 1);
                    s1 = vfmaq_laneq_f32(s1, x1, w1, 1);
                    s2 = vfmaq_laneq_f32(s2, x1, w2, 1);
                    s3 = vfmaq_laneq_f32(s3, x1, w3, 1);
                    s4 = vfmaq_laneq_f32(s4, x1, w4, 1);
                    s5 = vfmaq_laneq_f32(s5, x1, w5, 1);
                    s6 = vfmaq_laneq_f32(s6, x1, w6, 1);
                    s7 = vfmaq_laneq_f32(s7, x1, w7, 1);
                    s0 = vfmaq_laneq_f32(s0, x2, w0, 2);
                    s1 = vfmaq_laneq_f32(s1, x2, w1, 2);
                    s2 = vfmaq_laneq_f32(s2, x2, w2, 2);
                    s3 = vfmaq_laneq_f32(s3, x2, w3, 2);
                    s4 = vfmaq_laneq_f32(s4, x2, w4, 2);
                    s5 = vfmaq_laneq_f32(s5, x2, w5, 2);
                    s6 = vfmaq_laneq_f32(s6, x2, w6, 2);
                    s7 = vfmaq_laneq_f32(s7, x2, w7, 2);
                    s0 = vfmaq_laneq_f32(s0, x3, w0, 3);
                    s1 = vfmaq_laneq_f32(s1, x3, w1, 3);
                    s2 = vfmaq_laneq_f32(s2, x3, w2, 3);
                    s3 = vfmaq_laneq_f32(s3, x3, w3, 3);
                    s4 = vfmaq_laneq_f32(s4, x3, w4, 3);
                    s5 = vfmaq_laneq_f32(s5, x3, w5, 3);
                    s6 = vfmaq_laneq_f32(s6, x3, w6, 3);
                    s7 = vfmaq_laneq_f32(s7, x3, w7, 3);
                }
                {
                    float32x4_t w0 = load4(t->b, b_base + k + (column + (columns > 8 ? 8 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w1 = load4(t->b, b_base + k + (column + (columns > 9 ? 9 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w2 = load4(t->b, b_base + k + (column + (columns > 10 ? 10 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w3 = load4(t->b, b_base + k + (column + (columns > 11 ? 11 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w4 = load4(t->b, b_base + k + (column + (columns > 12 ? 12 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w5 = load4(t->b, b_base + k + (column + (columns > 13 ? 13 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w6 = load4(t->b, b_base + k + (column + (columns > 14 ? 14 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w7 = load4(t->b, b_base + k + (column + (columns > 15 ? 15 : 0)) * p->b_col_stride, b_dtype);
                    s8 = vfmaq_laneq_f32(s8, x0, w0, 0);
                    s9 = vfmaq_laneq_f32(s9, x0, w1, 0);
                    s10 = vfmaq_laneq_f32(s10, x0, w2, 0);
                    s11 = vfmaq_laneq_f32(s11, x0, w3, 0);
                    s12 = vfmaq_laneq_f32(s12, x0, w4, 0);
                    s13 = vfmaq_laneq_f32(s13, x0, w5, 0);
                    s14 = vfmaq_laneq_f32(s14, x0, w6, 0);
                    s15 = vfmaq_laneq_f32(s15, x0, w7, 0);
                    s8 = vfmaq_laneq_f32(s8, x1, w0, 1);
                    s9 = vfmaq_laneq_f32(s9, x1, w1, 1);
                    s10 = vfmaq_laneq_f32(s10, x1, w2, 1);
                    s11 = vfmaq_laneq_f32(s11, x1, w3, 1);
                    s12 = vfmaq_laneq_f32(s12, x1, w4, 1);
                    s13 = vfmaq_laneq_f32(s13, x1, w5, 1);
                    s14 = vfmaq_laneq_f32(s14, x1, w6, 1);
                    s15 = vfmaq_laneq_f32(s15, x1, w7, 1);
                    s8 = vfmaq_laneq_f32(s8, x2, w0, 2);
                    s9 = vfmaq_laneq_f32(s9, x2, w1, 2);
                    s10 = vfmaq_laneq_f32(s10, x2, w2, 2);
                    s11 = vfmaq_laneq_f32(s11, x2, w3, 2);
                    s12 = vfmaq_laneq_f32(s12, x2, w4, 2);
                    s13 = vfmaq_laneq_f32(s13, x2, w5, 2);
                    s14 = vfmaq_laneq_f32(s14, x2, w6, 2);
                    s15 = vfmaq_laneq_f32(s15, x2, w7, 2);
                    s8 = vfmaq_laneq_f32(s8, x3, w0, 3);
                    s9 = vfmaq_laneq_f32(s9, x3, w1, 3);
                    s10 = vfmaq_laneq_f32(s10, x3, w2, 3);
                    s11 = vfmaq_laneq_f32(s11, x3, w3, 3);
                    s12 = vfmaq_laneq_f32(s12, x3, w4, 3);
                    s13 = vfmaq_laneq_f32(s13, x3, w5, 3);
                    s14 = vfmaq_laneq_f32(s14, x3, w6, 3);
                    s15 = vfmaq_laneq_f32(s15, x3, w7, 3);
                }
            }
        }
        for (; k < p->k; ++k) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t x;
            if (rows == 4) {
                x = load4(t->a, a_base + k * p->a_col_stride, a_dtype);
            } else {
                float values[4] = {0};
                for (size_t r = 0; r < rows; ++r) {
                    values[r] = redwood_load(t->a, a_base + k * p->a_col_stride + r, a_dtype).f;
                }
                x = vld1q_f32(values);
            }
            if (columns > 0) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 0) * p->b_col_stride, b_dtype).f;
                s0 = vfmaq_n_f32(s0, x, w);
            }
            if (columns > 1) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 1) * p->b_col_stride, b_dtype).f;
                s1 = vfmaq_n_f32(s1, x, w);
            }
            if (columns > 2) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 2) * p->b_col_stride, b_dtype).f;
                s2 = vfmaq_n_f32(s2, x, w);
            }
            if (columns > 3) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 3) * p->b_col_stride, b_dtype).f;
                s3 = vfmaq_n_f32(s3, x, w);
            }
            if (columns > 4) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 4) * p->b_col_stride, b_dtype).f;
                s4 = vfmaq_n_f32(s4, x, w);
            }
            if (columns > 5) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 5) * p->b_col_stride, b_dtype).f;
                s5 = vfmaq_n_f32(s5, x, w);
            }
            if (columns > 6) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 6) * p->b_col_stride, b_dtype).f;
                s6 = vfmaq_n_f32(s6, x, w);
            }
            if (columns > 7) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 7) * p->b_col_stride, b_dtype).f;
                s7 = vfmaq_n_f32(s7, x, w);
            }
            if (columns > 8) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 8) * p->b_col_stride, b_dtype).f;
                s8 = vfmaq_n_f32(s8, x, w);
            }
            if (columns > 9) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 9) * p->b_col_stride, b_dtype).f;
                s9 = vfmaq_n_f32(s9, x, w);
            }
            if (columns > 10) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 10) * p->b_col_stride, b_dtype).f;
                s10 = vfmaq_n_f32(s10, x, w);
            }
            if (columns > 11) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 11) * p->b_col_stride, b_dtype).f;
                s11 = vfmaq_n_f32(s11, x, w);
            }
            if (columns > 12) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 12) * p->b_col_stride, b_dtype).f;
                s12 = vfmaq_n_f32(s12, x, w);
            }
            if (columns > 13) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 13) * p->b_col_stride, b_dtype).f;
                s13 = vfmaq_n_f32(s13, x, w);
            }
            if (columns > 14) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 14) * p->b_col_stride, b_dtype).f;
                s14 = vfmaq_n_f32(s14, x, w);
            }
            if (columns > 15) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 15) * p->b_col_stride, b_dtype).f;
                s15 = vfmaq_n_f32(s15, x, w);
            }
        }
        float values[16][4];
        vst1q_f32(values[0], s0);
        vst1q_f32(values[1], s1);
        vst1q_f32(values[2], s2);
        vst1q_f32(values[3], s3);
        vst1q_f32(values[4], s4);
        vst1q_f32(values[5], s5);
        vst1q_f32(values[6], s6);
        vst1q_f32(values[7], s7);
        vst1q_f32(values[8], s8);
        vst1q_f32(values[9], s9);
        vst1q_f32(values[10], s10);
        vst1q_f32(values[11], s11);
        vst1q_f32(values[12], s12);
        vst1q_f32(values[13], s13);
        vst1q_f32(values[14], s14);
        vst1q_f32(values[15], s15);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < columns; ++c) {
                store(t, output + r * p->n + column + c, values[c][r]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus row_vector_tile(const Task *t, size_t a_base, size_t b_base,
                              size_t output, size_t rows, size_t first, size_t last) {
    const Parameters *p = t->p;
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32) {
        return row_vector_typed_tile(t, a_base, b_base, output, rows, first, last, REDWOOD_FP32, REDWOOD_FP32);
    }
    return row_vector_typed_tile(t, a_base, b_base, output, rows, first, last, p->a_dtype, p->b_dtype);
}

static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t width = tile_columns(p, t->context->thread_pool->worker_count);
    size_t columns = p->n / width + (p->n % width != 0);
    size_t height = tile_rows(p, t->context->thread_pool->worker_count);
    size_t row_tiles = p->m / height + (p->m % height != 0);
    size_t batch = index / columns / row_tiles;
    size_t row = index / columns % row_tiles * height;
    size_t first = index % columns * width;
    size_t last = p->n - first < width ? p->n : first + width;
    size_t rows = p->m - row < height ? p->m - row : height;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    size_t output = (batch * p->m + row) * p->n;
    if (p->a_col_stride == 1 && p->b_row_stride == 1) {
        if (precise(p)) {
            if (p->m == 1 && p->k >= 64 && p->a_dtype == REDWOOD_BF16 &&
                p->b_dtype == REDWOOD_BF16 && p->out_dtype == REDWOOD_BF16) {
#if defined(__APPLE__) && (!defined(__apple_build_version__) || __clang_major__ > 17)
                pthread_once(&bfdot_once, detect_bfdot);
                if (has_bfdot && p->k % 64 == 0) {
                    return decode_bfdot(t, a_base, b_base, output, first, last);
                }
#endif
                if (t->context->thread_pool->worker_count == 1) {
                    return decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_BF16, REDWOOD_BF16);
                }
            }
            return ordered_dot_tile(t, a_base, b_base, output, rows, first, last);
        }
        if (height == 6) {
            return dot_tile6(t, a_base, b_base, output, rows, first, last);
        }
        return rows == 1 && p->k >= 64 ?
            decode_tile(t, a_base, b_base, output, first, last) :
            dot_tile(t, a_base, b_base, output, rows, first, last);
    }
    if (p->b_col_stride == 1) {
        return outer_tile(t, a_base, b_base, output, rows, first, last);
    }
    if (p->a_row_stride == 1 && rows <= 4) {
        return row_vector_tile(t, a_base, b_base, output, rows, first, last);
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = first; c < last; ++c) {
            float sum = 0.0f;
            for (size_t k = 0; k < p->k; ++k) {
                if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                sum += redwood_load(t->a, a_base + r * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f *
                       redwood_load(t->b, b_base + k * p->b_row_stride + c * p->b_col_stride, p->b_dtype).f;
            }
            store(t, output + r * p->n + c, sum);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus project_columns(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t columns = p->n / 16 + (p->n % 16 != 0);
    size_t batch = index / columns;
    size_t first = index % columns * 16;
    size_t last = p->n - first < 16 ? p->n : first + 16;
    size_t height = tile_rows(p, t->context->thread_pool->worker_count);
    size_t a_batch = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides);
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    /* Reuse this weight tile in one worker before advancing to other columns. */
    for (size_t row = 0; row < p->m;) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t rows = p->m - row < height ? p->m - row : height;
        RedwoodStatus status = dot_tile6(t, a_batch + row * p->a_row_stride, b_base,
                                        (batch * p->m + row) * p->n, rows, first, last);
        if (status != REDWOOD_OK) {
            return status;
        }
        row += rows;
    }
    return REDWOOD_OK;
}

typedef void (*Sgemm)(int, int, int, int, int, int, float, const float *, int,
                      const float *, int, float, float *, int);
static Sgemm sgemm;
#ifdef __APPLE__
typedef unsigned (*GetThreading)(void);
typedef int (*SetThreading)(unsigned);
static GetThreading get_threading;
static SetThreading set_threading;
static ssize_t (*matmul_workspace)(bool, bool, float, const BNNSNDArrayDescriptor *,
    const BNNSNDArrayDescriptor *, const BNNSNDArrayDescriptor *, const BNNSFilterParameters *);
static int (*matmul)(bool, bool, float, const BNNSNDArrayDescriptor *,
    const BNNSNDArrayDescriptor *, const BNNSNDArrayDescriptor *, void *, const BNNSFilterParameters *);
#endif
static atomic_uint blas_state = 0;

static bool initialize_blas(void) {
    if (atomic_load_explicit(&blas_state, memory_order_acquire) == 2) {
        return sgemm != NULL;
    }
    unsigned expected = 0;
    if (atomic_compare_exchange_strong_explicit(&blas_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
#ifdef _WIN32
        static const char *const names[] = {"libopenblas.dll", "openblas.dll"};
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            HMODULE library = LoadLibraryA(names[i]);
            if (library != NULL) {
                FARPROC address = GetProcAddress(library, "cblas_sgemm");
                if (address != NULL) {
                    _Static_assert(sizeof(sgemm) == sizeof(address), "function pointer size");
                    memcpy(&sgemm, &address, sizeof(sgemm));
#ifdef __APPLE__
                    void *getter = dlsym(library, "BLASGetThreading");
                    void *setter = dlsym(library, "BLASSetThreading");
                    if (getter != NULL && setter != NULL) {
                        memcpy(&get_threading, &getter, sizeof(get_threading));
                        memcpy(&set_threading, &setter, sizeof(set_threading));
                    }
#endif
                    break;
                }
                FreeLibrary(library);
            }
        }
#else
#ifdef __APPLE__
        static const char *const names[] = {"/System/Library/Frameworks/Accelerate.framework/Accelerate"};
#else
        static const char *const names[] = {"libopenblas.so.0", "libopenblas.so"};
#endif
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            void *library = dlopen(names[i], RTLD_LOCAL | RTLD_LAZY);
            if (library != NULL) {
#ifdef __APPLE__
                void *address = dlsym(library, "cblas_sgemm$NEWLAPACK");
                if (address == NULL) {
                    address = dlsym(library, "cblas_sgemm");
                }
                if (address != NULL) {
                    void *size = dlsym(library, "BNNSMatMulWorkspaceSize");
                    void *multiply = dlsym(library, "BNNSMatMul");
                    memcpy(&matmul_workspace, &size, sizeof(matmul_workspace));
                    memcpy(&matmul, &multiply, sizeof(matmul));
                }
#else
                void *address = dlsym(library, "cblas_sgemm");
#endif
                if (address != NULL) {
                    _Static_assert(sizeof(sgemm) == sizeof(address), "function pointer size");
                    memcpy(&sgemm, &address, sizeof(sgemm));
#ifdef __APPLE__
                    void *getter = dlsym(library, "BLASGetThreading");
                    void *setter = dlsym(library, "BLASSetThreading");
                    if (getter != NULL && setter != NULL) {
                        memcpy(&get_threading, &getter, sizeof(get_threading));
                        memcpy(&set_threading, &setter, sizeof(set_threading));
                    }
#endif
                    break;
                }
                dlclose(library);
            }
        }
#endif
        atomic_store_explicit(&blas_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&blas_state, memory_order_acquire) != 2) {
            atomic_signal_fence(memory_order_acquire);
        }
    }
    return sgemm != NULL;
}

static inline float load(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        float value;
        memcpy(&value, (const uint8_t *)data + index * sizeof(value), sizeof(value));
        return value;
    }
    uint16_t bits;
    memcpy(&bits, (const uint8_t *)data + index * sizeof(bits), sizeof(bits));
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(bits);
    }
#if defined(__FLT16_MANT_DIG__)
    RedwoodFloat16 value;
    memcpy(&value, &bits, sizeof(value));
    return (float)value;
#else
    return redwood_fp16(bits);
#endif
}

static RedwoodStatus pack(const void *source, uint32_t dtype, size_t base,
                          size_t rows, size_t columns, size_t row_stride,
                          size_t col_stride, float *target,
                          const RedwoodKernelContext *context) {
    for (size_t row = 0; row < rows; ++row) {
        if ((row & 7) == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t index = base + row * row_stride;
        if (dtype == REDWOOD_FP32 && col_stride == 1) {
            memcpy(target + row * columns, (const uint8_t *)source + index * sizeof(float), columns * sizeof(float));
        } else if (dtype == REDWOOD_BF16 && col_stride == 1) {
            for (size_t column = 0; column < columns; ++column) {
                uint16_t bits;
                memcpy(&bits, (const uint8_t *)source + (index + column) * sizeof(bits), sizeof(bits));
                target[row * columns + column] = redwood_bf16(bits);
            }
#if defined(__FLT16_MANT_DIG__)
        } else if (dtype == REDWOOD_FP16 && col_stride == 1) {
            for (size_t column = 0; column < columns; ++column) {
                RedwoodFloat16 value;
                memcpy(&value, (const uint8_t *)source + (index + column) * sizeof(value), sizeof(value));
                target[row * columns + column] = (float)value;
            }
#endif
        } else {
            for (size_t column = 0; column < columns; ++column) {
                target[row * columns + column] = load(source, index + column * col_stride, dtype);
            }
        }
    }
    return REDWOOD_OK;
}

static size_t row_reuse(const Parameters *p, const RedwoodKernelContext *context) {
    size_t workers = context->thread_pool->worker_count;
    size_t minimum_rows = workers <= 8 || p->n >= 2048 ? 128 : 512;
    if (p->m < minimum_rows || p->out_dtype != REDWOOD_FP32 || p->b_dtype == REDWOOD_FP32 || p->k == 0) {
        return 1;
    }
    size_t rows = p->m / block_m(p) + (p->m % block_m(p) != 0);
    size_t columns = p->n / block_n(p) + (p->n % block_n(p) != 0);
    if (columns == 0) {
        return 1;
    }
    size_t target = workers == 0 ? 1 : (workers < LANES / 2 ? workers * 2 : LANES);
    size_t groups = target / columns + (target % columns != 0);
    size_t reuse = rows / groups;
    return reuse < 2 ? 1 : (reuse < 8 ? reuse : 8);
}

typedef struct {
    Task task;
    float *scratch;
    size_t count;
    size_t lanes;
    size_t row_reuse;
    size_t height, width, depth;
    float *shared_activation;
} BlasTask;

static RedwoodStatus pack_shared_activation(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const BlasTask *job = opaque;
    const Task *task = &job->task;
    const Parameters *p = task->p;
    const size_t row = tile * BLOCK_M;
    const size_t rows = p->m - row < BLOCK_M ? p->m - row : BLOCK_M;
    const size_t depth = job->depth;
    for (size_t first = 0; first < p->k; first += depth) {
        const size_t k = p->k - first < depth ? p->k - first : depth;
        const RedwoodStatus status = pack(task->a, p->a_dtype, row * p->a_row_stride + first,
            rows, k, p->a_row_stride, 1, job->shared_activation + first * p->m + row * k, task->context);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static inline uint16x4_t to_bf16(float32x4_t value) {
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t rounded = vaddq_u32(bits, vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1))));
    uint32x4_t magnitude = vandq_u32(bits, vdupq_n_u32(0x7fffffff));
    uint16x4_t nan = vorr_u16(vmovn_u32(upper), vdup_n_u16(64));
    return vbsl_u16(vmovn_u32(vcgtq_u32(magnitude, vdupq_n_u32(0x7f800000))), nan, vshrn_n_u32(rounded, 16));
}

static RedwoodStatus ungrouped_project_impl(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const BlasTask *job = opaque;
    const Task *t = &job->task;
    const Parameters *p = t->p;
    size_t width = job->width;
    size_t depth = job->depth;
    size_t columns = p->n / width + (p->n % width != 0);
    size_t row_tiles = p->m / job->height + (p->m % job->height != 0);
    size_t a_workspace = activation_workspace(p);
    size_t lane_workspace = tile_workspace(p);
    float *a_pack = job->scratch + index * lane_workspace;
    float *b_pack = job->shared_activation != NULL
        ? job->scratch + index * (lane_workspace - a_workspace) : a_pack + a_workspace;
    float *c_pack = b_pack + BLOCK_K * BLOCK_N;
    for (size_t tile = index; tile < job->count; tile += job->lanes) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t batch = tile / columns / row_tiles;
        size_t row = tile / columns % row_tiles * job->height;
        size_t column = tile % columns * width;
        size_t m = p->m - row < job->height ? p->m - row : job->height;
        size_t n = p->n - column < width ? p->n - column : width;
        size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
        size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides) + column * p->b_col_stride;
        size_t output = (batch * p->m + row) * p->n + column;
        float *c = p->out_dtype == REDWOOD_FP32 ? (float *)t->output + output : c_pack;
        int ldc = p->out_dtype == REDWOOD_FP32 ? (int)p->n : (int)n;
        if (p->k == 0) {
            for (size_t r = 0; r < m; ++r) {
                memset(c + r * (size_t)ldc, 0, n * sizeof(float));
            }
        }
        for (size_t first = 0; first < p->k; first += depth) {
            if (t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t k = p->k - first < depth ? p->k - first : depth;
            size_t a_index = a_base + first * p->a_col_stride;
            size_t b_index = b_base + first * p->b_row_stride;
            const float *a = a_pack;
            const float *b = b_pack;
            int a_trans = 111, b_trans = 111, lda = (int)k, ldb = (int)n;
            RedwoodStatus status;
            if (job->shared_activation != NULL) {
                a = job->shared_activation + first * p->m + row * k;
            } else if (p->a_dtype == REDWOOD_FP32 && p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) {
                a = (const float *)t->a + a_index;
                lda = (int)p->a_row_stride;
            } else if (p->a_dtype == REDWOOD_FP32 && p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX) {
                a = (const float *)t->a + a_index;
                a_trans = 112;
                lda = (int)p->a_col_stride;
            } else {
                status = pack(t->a, p->a_dtype, a_index, m, k, p->a_row_stride, p->a_col_stride, a_pack, t->context);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
            if (p->b_dtype == REDWOOD_FP32 && p->b_col_stride == 1 && p->b_row_stride >= p->n && p->b_row_stride <= INT32_MAX) {
                b = (const float *)t->b + b_index;
                ldb = (int)p->b_row_stride;
            } else if (p->b_dtype == REDWOOD_FP32 && p->b_row_stride == 1 && p->b_col_stride >= p->k && p->b_col_stride <= INT32_MAX) {
                b = (const float *)t->b + b_index;
                b_trans = 112;
                ldb = (int)p->b_col_stride;
            } else if (p->b_row_stride == 1) {
                status = pack(t->b, p->b_dtype, b_index, n, k, p->b_col_stride, 1, b_pack, t->context);
                if (status != REDWOOD_OK) {
                    return status;
                }
                b_trans = 112;
                ldb = (int)k;
            } else {
                status = pack(t->b, p->b_dtype, b_index, k, n, p->b_row_stride, p->b_col_stride, b_pack, t->context);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
            sgemm(101, a_trans, b_trans, (int)m, (int)n, (int)k, 1.0f,
                  a, lda, b, ldb, first == 0 ? 0.0f : 1.0f, c, ldc);
        }
        if (p->out_dtype != REDWOOD_FP32) {
            for (size_t r = 0; r < m; ++r) {
                size_t col = 0;
                if (p->out_dtype == REDWOOD_BF16) {
                    for (; n - col >= 4; col += 4) {
                        uint16x4_t bits = to_bf16(vld1q_f32(c_pack + r * n + col));
                        memcpy((uint8_t *)t->output + (output + r * p->n + col) * sizeof(uint16_t), &bits, sizeof(bits));
                    }
                }
                for (; col < n; ++col) {
                    RedwoodValue value = {.f = c_pack[r * n + col]};
                    redwood_store(t->output, output + r * p->n + col, p->out_dtype, value);
                }
            }
        }
    }
    return t->context->is_cancelled(t->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus grouped_project_impl(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const BlasTask *job = opaque;
    const Task *t = &job->task;
    const Parameters *p = t->p;
    size_t width = job->width, depth = job->depth;
    size_t columns = p->n / width + (p->n % width != 0);
    size_t rows = p->m / job->height + (p->m % job->height != 0);
    size_t groups = rows / job->row_reuse + (rows % job->row_reuse != 0);
    float *a_pack = job->scratch + index * WORKSPACE;
    float *b_pack = job->shared_activation != NULL
        ? job->scratch + index * (WORKSPACE - BLOCK_M * BLOCK_K) : a_pack + BLOCK_M * BLOCK_K;
    for (size_t tile = index; tile < job->count; tile += job->lanes) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t batch = tile / columns / groups;
        size_t group = tile / columns % groups;
        size_t first_row = group * job->row_reuse;
        size_t last_row = rows - first_row < job->row_reuse ? rows : first_row + job->row_reuse;
        size_t column = tile % columns * width;
        size_t n = p->n - column < width ? p->n - column : width;
        size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides);
        size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides) + column * p->b_col_stride;
        for (size_t first = 0; first < p->k; first += depth) {
            if (t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t k = p->k - first < depth ? p->k - first : depth;
            /* Partial C stays in output while packed B is shared across row tiles. */
            size_t b_index = b_base + first * p->b_row_stride;
            int b_trans = 111, ldb = (int)n;
            RedwoodStatus status;
            if (p->b_row_stride == 1) {
                status = pack(t->b, p->b_dtype, b_index, n, k, p->b_col_stride, 1, b_pack, t->context);
                b_trans = 112;
                ldb = (int)k;
            } else {
                status = pack(t->b, p->b_dtype, b_index, k, n, p->b_row_stride, p->b_col_stride, b_pack, t->context);
            }
            if (status != REDWOOD_OK) {
                return status;
            }
            for (size_t block = first_row; block < last_row; ++block) {
                if (t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t row = block * job->height;
                size_t m = p->m - row < job->height ? p->m - row : job->height;
                size_t a_index = a_base + row * p->a_row_stride + first * p->a_col_stride;
                const float *a = a_pack;
                int a_trans = 111, lda = (int)k;
                if (job->shared_activation != NULL) {
                    a = job->shared_activation + first * p->m + row * k;
                } else if (p->a_dtype == REDWOOD_FP32 && p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) {
                    a = (const float *)t->a + a_index;
                    lda = (int)p->a_row_stride;
                } else if (p->a_dtype == REDWOOD_FP32 && p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX) {
                    a = (const float *)t->a + a_index;
                    a_trans = 112;
                    lda = (int)p->a_col_stride;
                } else {
                    status = pack(t->a, p->a_dtype, a_index, m, k, p->a_row_stride, p->a_col_stride, a_pack, t->context);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                }
                size_t output = (batch * p->m + row) * p->n + column;
                float *c = (float *)t->output + output;
                sgemm(101, a_trans, b_trans, (int)m, (int)n, (int)k, 1.0f,
                      a, lda, b_pack, ldb, first == 0 ? 0.0f : 1.0f, c, (int)p->n);
            }
        }
    }
    return t->context->is_cancelled(t->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus blas_project_impl(void *opaque, size_t index, size_t worker) {
    const BlasTask *job = opaque;
    return job->row_reuse > 1 ? grouped_project_impl(opaque, index, worker) :
        ungrouped_project_impl(opaque, index, worker);
}

static RedwoodStatus blas_project(void *opaque, size_t index, size_t worker) {
#ifdef __APPLE__
    if (get_threading != NULL && set_threading != NULL) {
        unsigned previous = get_threading();
        if (previous != 1 && set_threading(1) == 0) {
            RedwoodStatus status = blas_project_impl(opaque, index, worker);
            (void)set_threading(previous);
            return status;
        }
    }
#endif
    return blas_project_impl(opaque, index, worker);
}

#if defined(__APPLE__)
typedef struct {
    const Task *task;
    const float *activation;
    float *weight, *accumulator;
    size_t row, rows, lanes;
    atomic_bool ordinary;
} WideBf16Task;

static bool default_fpcr(void) {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr == 0;
}

static RedwoodStatus pack_wide_range(
    WideBf16Task *job, const void *input, uint32_t dtype, size_t first, size_t count, float *output
) {
    const RedwoodKernelContext *context = job->task->context;
    if (!atomic_load_explicit(&job->ordinary, memory_order_relaxed)) {
        return REDWOOD_OK;
    }
    // Bound the products and the FP32 sum even if GEMM changes their order.
    const uint32x4_t minimum = vdupq_n_u32(79u << 23);
    const uint32x4_t span = vdupq_n_u32((96u << 23) - 1);
    uint32x4_t invalid = vdupq_n_u32(0);
    size_t k = 0;
    for (; count - k >= 4; k += 4) {
        if ((k & 1023) == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t values = load4(input, first + k, dtype);
        uint32x4_t magnitude = vandq_u32(vreinterpretq_u32_f32(values), vdupq_n_u32(0x7fffffff));
        uint32x4_t outside = vcgtq_u32(vsubq_u32(magnitude, minimum), span);
        invalid = vorrq_u32(invalid, vbicq_u32(outside, vceqzq_u32(magnitude)));
        if (output != NULL) {
            vst1q_f32(output + k, values);
        }
    }
    bool ordinary = vmaxvq_u32(invalid) == 0;
    for (; k < count; ++k) {
        float value = load(input, first + k, dtype);
        float magnitude = fabsf(value);
        ordinary = ordinary && (magnitude == 0.0f || (magnitude >= 0x1p-48f && magnitude < 0x1p48f));
        if (output != NULL) {
            output[k] = value;
        }
    }
    if (!ordinary) {
        atomic_store_explicit(&job->ordinary, false, memory_order_relaxed);
    }
    return REDWOOD_OK;
}

static RedwoodStatus pack_wide_bf16(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    WideBf16Task *job = opaque;
    const Task *task = job->task;
    const Parameters *p = task->p;
    size_t first = tile * WIDE_BF16_PACK_ROWS;
    size_t rows = p->n - first < WIDE_BF16_PACK_ROWS ? p->n - first : WIDE_BF16_PACK_ROWS;
    size_t offset = first * p->k;
    return pack_wide_range(job, task->b, p->b_dtype, offset, rows * p->k, job->weight + offset);
}

typedef struct {
    WideBf16Task *job;
    float *output;
} WideBf16Activation;

static RedwoodStatus pack_wide_bf16_activation(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const WideBf16Activation *activation = opaque;
    WideBf16Task *job = activation->job;
    const Task *task = job->task;
    const Parameters *p = task->p;
    float *output = activation->output == NULL ? NULL : activation->output + row * p->k;
    return pack_wide_range(job, task->a, p->a_dtype, (job->row + row) * p->k, p->k, output);
}

static RedwoodStatus cast_wide_bf16(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const WideBf16Task *job = opaque;
    const Task *task = job->task;
    const Parameters *p = task->p;
    const float *value = job->accumulator + row * p->n;
    size_t offset = (job->row + row) * p->n;
    size_t column = 0;
    for (; p->n - column >= 4; column += 4) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        uint16x4_t bits = to_bf16(vld1q_f32(value + column));
        memcpy((uint8_t *)task->output + (offset + column) * sizeof(uint16_t), &bits, sizeof(bits));
    }
    for (; column < p->n; ++column) {
        redwood_store(task->output, offset + column, p->out_dtype, (RedwoodValue){.f = value[column]});
    }
    return REDWOOD_OK;
}

static bool blas_thread_limit(size_t workers) {
    const char *limit = getenv("VECLIB_MAXIMUM_THREADS");
    if (limit == NULL || workers < 4 || workers > 32) {
        return false;
    }
    size_t threads = 0;
    for (; *limit != '\0'; ++limit) {
        if (*limit < '0' || *limit > '9') {
            return false;
        }
        threads = threads * 10 + (size_t)(*limit - '0');
        if (threads > workers) {
            return false;
        }
    }
    return threads >= 4;
}

typedef struct {
    const WideBf16Task *job;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    uint64_t deadline;
    size_t workers, arrived;
    bool declined, done;
} SharedBlas;

static RedwoodStatus multiply_blas(const WideBf16Task *job) {
    const Parameters *p = job->task->p;
    const RedwoodKernelContext *context = job->task->context;
    // Bound the work between cancellation checks inside a large projection.
    size_t columns = UINT64_C(16000000000) / (job->rows * p->k);
    columns = columns / 128 * 128;
    if (columns < 128) {
        columns = 128;
    }
    for (size_t first = 0; first < p->n; first += columns) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = p->n - first < columns ? p->n - first : columns;
        sgemm(101, 111, 112, (int)job->rows, (int)count, (int)p->k, 1.0f,
            job->activation, (int)p->k, job->weight + first * p->k, (int)p->k,
            0.0f, job->accumulator + first, (int)p->n);
    }
    return context->is_cancelled(context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus run_shared_blas(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    SharedBlas *shared = opaque;
    const RedwoodKernelContext *context = shared->job->task->context;
    pthread_mutex_lock(&shared->mutex);
    uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (!now || now >= shared->deadline || (tile == 0 && (!default_fpcr() || get_threading() != 0))) {
        shared->declined = true;
    }
    if (++shared->arrived == shared->workers || shared->declined) {
        pthread_cond_broadcast(&shared->changed);
    }
    // The pool may provide fewer concurrent workers than it advertises.
    while (!shared->declined && shared->arrived < shared->workers) {
        now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (!now || now >= shared->deadline || context->is_cancelled(context->cancellation_context)) {
            shared->declined = true;
        } else {
            const struct timespec remaining = {.tv_sec = 0, .tv_nsec = (long)(shared->deadline - now)};
            if (pthread_cond_timedwait_relative_np(&shared->changed, &shared->mutex, &remaining) != 0 &&
                shared->arrived < shared->workers) {
                shared->declined = true;
            }
        }
        if (shared->declined) {
            pthread_cond_broadcast(&shared->changed);
        }
    }
    if (shared->declined) {
        pthread_mutex_unlock(&shared->mutex);
        return context->is_cancelled(context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
    }
    if (tile != 0) {
        while (!shared->done) {
            pthread_cond_wait(&shared->changed, &shared->mutex);
        }
        pthread_mutex_unlock(&shared->mutex);
        return REDWOOD_OK;
    }
    pthread_mutex_unlock(&shared->mutex);
    const RedwoodStatus status = multiply_blas(shared->job);
    pthread_mutex_lock(&shared->mutex);
    shared->done = true;
    pthread_cond_broadcast(&shared->changed);
    pthread_mutex_unlock(&shared->mutex);
    return status;
}

static RedwoodStatus try_shared_blas(const WideBf16Task *job, bool *completed) {
    const RedwoodThreadPool *pool = job->task->context->thread_pool;
    uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    if (!now) {
        *completed = false;
        return REDWOOD_OK;
    }
    SharedBlas shared = {
        .job = job, .mutex = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER,
        .deadline = now + UINT64_C(2000000), .workers = pool->worker_count,
    };
    const RedwoodStatus status = pool->run(pool->context, pool->worker_count, run_shared_blas, &shared);
    pthread_cond_destroy(&shared.changed);
    pthread_mutex_destroy(&shared.mutex);
    *completed = status == REDWOOD_OK && shared.done;
    return status;
}

static RedwoodStatus direct_bf16(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    WideBf16Task *job = opaque;
    const Task *task = job->task;
    const Parameters *p = task->p;
    size_t begin = lane * p->n / job->lanes;
    size_t end = (lane + 1) * p->n / job->lanes;
    float *scratch = job->weight + begin * p->k;
    BNNSFilterParameters options = {.n_threads = 1};
    size_t columns = UINT64_C(16000000000) / (job->rows * p->k);
    BNNSNDArrayDescriptor a = {.layout = BNNSDataLayoutRowMajorMatrix,
        .size = {p->k, job->rows}, .data = (uint16_t *)task->a + job->row * p->k,
        .data_type = BNNSDataTypeBFloat16};
    for (size_t first = begin; first < end; first += columns) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = end - first < columns ? end - first : columns;
        BNNSNDArrayDescriptor b = {.layout = BNNSDataLayoutRowMajorMatrix,
            .size = {p->k, count}, .data = (uint16_t *)task->b + first * p->k,
            .data_type = BNNSDataTypeBFloat16};
        BNNSNDArrayDescriptor c = {.layout = BNNSDataLayoutRowMajorMatrix,
            .size = {count, job->rows}, .stride = {1, p->n},
            .data = job->accumulator + first, .data_type = BNNSDataTypeFloat32};
        ssize_t needed = matmul_workspace(false, true, 1.0f, &a, &b, &c, &options);
        if (needed < 0 || (size_t)needed > (end - begin) * p->k * sizeof(float) ||
            matmul(false, true, 1.0f, &a, &b, &c, scratch, &options) != 0) {
            atomic_store_explicit(&job->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus try_wide_bf16(const Task *task, float *scratch, bool *handled) {
    *handled = false;
    const Parameters *p = task->p;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    size_t rows = wide_bf16_rows(p);
    if (!rows || !initialize_blas() || !default_fpcr()) {
        return REDWOOD_OK;
    }
    if (compact_bf16(p) && matmul && matmul_workspace) {
        /* The unused FP32 weight buffer provides workspace for a direct BF16 product. */
        size_t lanes = p->n / 256;
        if (lanes > pool->worker_count) {
            lanes = pool->worker_count;
        }
        WideBf16Task job = {task, NULL, scratch, scratch + p->n * p->k, 0, 0, lanes, ATOMIC_VAR_INIT(true)};
        for (job.row = 0; job.row < p->m; job.row += rows) {
            job.rows = p->m - job.row < rows ? p->m - job.row : rows;
            RedwoodStatus status = lanes == 1 ? direct_bf16(&job, 0, 0) :
                pool->run(pool->context, lanes, direct_bf16, &job);
            if (status != REDWOOD_OK || !atomic_load_explicit(&job.ordinary, memory_order_relaxed)) {
                return status;
            }
            status = pool->run(pool->context, job.rows, cast_wide_bf16, &job);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        *handled = true;
        return REDWOOD_OK;
    }
    if (!blas_thread_limit(pool->worker_count) || get_threading == NULL) {
        return REDWOOD_OK;
    }
    float *activation = p->a_dtype == REDWOOD_FP32 ? NULL : scratch + p->n * p->k;
    float *accumulator = scratch + p->n * p->k + (activation != NULL ? rows * p->k : 0);
    WideBf16Task job = {task, activation, scratch, accumulator, 0, 0, 0, ATOMIC_VAR_INIT(true)};
    size_t weight_tiles = p->n / WIDE_BF16_PACK_ROWS + (p->n % WIDE_BF16_PACK_ROWS != 0);
    RedwoodStatus status = pool->run(pool->context, weight_tiles, pack_wide_bf16, &job);
    if (status != REDWOOD_OK || !atomic_load_explicit(&job.ordinary, memory_order_relaxed)) {
        return status;
    }
    while (job.row < p->m) {
        job.rows = p->m - job.row < rows ? p->m - job.row : rows;
        WideBf16Activation pack_job = {&job, activation};
        status = pool->run(pool->context, job.rows, pack_wide_bf16_activation, &pack_job);
        if (status != REDWOOD_OK || !atomic_load_explicit(&job.ordinary, memory_order_relaxed)) {
            return status;
        }
        if (activation == NULL) {
            job.activation = (const float *)task->a + job.row * p->k;
        }
        if (p->out_dtype == REDWOOD_FP32) {
            job.accumulator = (float *)task->output + job.row * p->n;
        }
        bool completed;
        status = try_shared_blas(&job, &completed);
        if (status != REDWOOD_OK || !completed) {
            return status;
        }
        if (p->out_dtype == REDWOOD_BF16) {
            status = pool->run(pool->context, job.rows, cast_wide_bf16, &job);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        job.row += job.rows;
    }
    *handled = true;
    return REDWOOD_OK;
}
#endif

REDWOOD_KERNEL RedwoodStatus redwood_neon_dense(void *const *outputs, const void *const *inputs,
                                  void *scratch, const void *parameters,
                                  const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (p->batches == 0 || p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    Task task = {outputs[0], inputs[0], inputs[1], p, context};
#if defined(__APPLE__)
    bool wide;
    RedwoodStatus status = try_wide_bf16(&task, scratch, &wide);
    if (status != REDWOOD_OK || wide) {
        return status;
    }
#endif
    if (use_blas(p, context)) {
        size_t height = block_m(p), width = block_n(p), depth = block_k(p);
        size_t workers = context->thread_pool->worker_count;
        bool direct_input = direct_activation(p);
        bool direct_weights = direct_weight(p);
        bool serial_tiles = workers == 1 && (direct_input || direct_weights);
        if (direct_weights) {
            if (workers == 1) {
                /* Keep short edge tiles unchanged to preserve BLAS reduction order. */
                width = p->m == 1 && p->n % 1024 == 0 ? 4096 : 1024;
            } else {
                /* Distribute whole column panels before splitting rows. */
                size_t panels = p->n / 64 + (p->n % 64 != 0);
                width = 64 * (panels / workers + (panels % workers != 0));
                if (width > 1024) {
                    width = 1024;
                }
            }
            if (direct_input) {
                height = 256;
                depth = 4096;
            } else if (p->m <= 16) {
                depth = BLOCK_M * BLOCK_K / 16;
            } else if (workers > 1) {
                /* Direct weights leave room for two activation tiles per lane. */
                height = 2 * BLOCK_M;
            } else if (p->a_dtype != REDWOOD_FP32 && p->m % 4 == 0 && p->n % 64 == 0) {
                /* One lane can pack eight row tiles into their combined scratch. */
                height = 8 * BLOCK_M;
            }
        } else if (serial_tiles) {
            /* Reuse each packed weight panel across a full group of rows. */
            height = 512;
            width = BLOCK_N;
            depth = BLOCK_K;
        }
        size_t rows = p->m / height + (p->m % height != 0);
        size_t columns = p->n / width + (p->n % width != 0);
        size_t reuse = serial_tiles ? 1 : row_reuse(p, context);
        size_t groups = rows / reuse + (rows % reuse != 0);
        size_t count = p->batches * groups * columns;
        size_t lanes = serial_tiles ? 1 : (count < LANES ? count : LANES);
        BlasTask job = {task, scratch, count, lanes, reuse, height, width, depth, NULL};
        const RedwoodThreadPool *pool = context->thread_pool;
        if (!direct_weights && p->rank == 0 && p->batches == 1 && p->a_dtype != REDWOOD_FP32 &&
            p->a_col_stride == 1 && p->m >= 32 && columns >= 4 && count >= pool->worker_count &&
            p->k <= lanes * activation_workspace(p) / p->m) {
            /* Share each depth panel without changing its BLAS stride. */
            job.shared_activation = (float *)scratch + lanes * (tile_workspace(p) - activation_workspace(p));
            const size_t tiles = p->m / BLOCK_M + (p->m % BLOCK_M != 0);
            const RedwoodStatus status = pool->run(pool->context, tiles, pack_shared_activation, &job);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return pool->run(pool->context, lanes, blas_project, &job);
    }
    size_t height = tile_rows(p, context->thread_pool->worker_count);
    size_t rows = p->m / height + (p->m % height != 0);
    size_t width = tile_columns(p, context->thread_pool->worker_count);
    size_t columns = p->n / width + (p->n % width != 0);
    if (p->m >= 12 && p->m <= 32 && columns / 2 >= context->thread_pool->worker_count &&
        height == 6 && p->a_col_stride == 1 && p->b_row_stride == 1) {
        size_t tiles = p->n / 16 + (p->n % 16 != 0);
        return context->thread_pool->run(context->thread_pool->context, p->batches * tiles, project_columns, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, p->batches * rows * columns, project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_dense_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear as bind\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_dense_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(Parameters, batches), NULL},
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"batch_shape", "size_t", offsetof(Parameters, batch_shape), "rank"},
        {"a_batch_strides", "size_t", offsetof(Parameters, a_batch_strides), "rank"},
        {"b_batch_strides", "size_t", offsetof(Parameters, b_batch_strides), "rank"},
        {"a_row_stride", "size_t", offsetof(Parameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(Parameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(Parameters, b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(Parameters, out_dtype), NULL},
        {"a_storage_rows", "size_t", offsetof(Parameters, a_storage_rows), NULL},
        {"a_storage_columns", "size_t", offsetof(Parameters, a_storage_columns), NULL},
        {"b_storage_rows", "size_t", offsetof(Parameters, b_storage_rows), NULL},
        {"b_storage_columns", "size_t", offsetof(Parameters, b_storage_columns), NULL},
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 64
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_dense_capabilities(void) {
    /* Advanced SIMD is part of the AArch64 baseline. */
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
