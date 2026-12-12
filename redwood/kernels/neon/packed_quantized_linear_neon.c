#include "common.h"
#include <arm_neon.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

#if defined(__apple_build_version__) && __clang_major__ <= 17
/* Older Apple Clang drops operands on optional ARM instructions in assembly output. */
__asm__(
    ".irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
    ".set packed_qlinear_v\\reg,\\reg\n"
    ".endr\n"
);
#define DOTPROD
#define I8MM
static inline int32x4_t dot_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    __asm__(".inst 0x4e809400 | packed_qlinear_%0 | (packed_qlinear_%1 << 5) | (packed_qlinear_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
static inline int32x4_t matrix_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    __asm__(".inst 0x4e80a400 | packed_qlinear_%0 | (packed_qlinear_%1 << 5) | (packed_qlinear_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
#else
/* The catalog reassembles compiler output with baseline flags. */
__asm__(".arch armv8.6-a+dotprod+i8mm");
#if defined(__clang__)
#define DOTPROD __attribute__((target("dotprod")))
#define I8MM __attribute__((target("i8mm")))
#elif defined(__GNUC__)
#define DOTPROD __attribute__((target("+dotprod")))
#define I8MM __attribute__((target("+i8mm")))
#endif
DOTPROD static inline int32x4_t dot_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    return vdotq_s32(sum, a, b);
}
I8MM static inline int32x4_t matrix_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    return vmmlaq_s32(sum, a, b);
}
#endif

#ifdef DOTPROD
#include <stdatomic.h>
#endif

enum { PACKED_ROWS = 4, PACKED_COLUMNS = 16, LOWBIT_COLUMNS = 4, LOWBIT_WIDTH = 128, GROUP32_WIDTH = 32, Q6_WIDTH = 256, I8MM_ROWS = 8 };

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
    const Parameters *p;
    const Layout *layout;
    size_t groups, columns, column_tiles;
    const RedwoodKernelContext *context;
} Task;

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

enum { PREFILL_ROWS = 256, PREFILL_WIDTH = 4096 };

static size_t panel_rows(size_t tokens) {
    return tokens >= PREFILL_ROWS ? PREFILL_ROWS : (tokens + PACKED_ROWS - 1) / PACKED_ROWS * PACKED_ROWS;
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
    if (p->tokens >= 16 && p->outputs >= 8) {
        size_t width = p->width < PREFILL_WIDTH ? p->width : PREFILL_WIDTH;
        *scratch = panel_rows(p->tokens) * width;
    }
    return REDWOOD_OK;
}

static float weight_scale(const Task *task, size_t block) {
    if (task->p->weight_dtype == REDWOOD_MXFP4) {
        // The integer E2M1 palette contains twice each decoded value.
        return redwood_mxfp4_scale(task->scales[block]) * 0.5f;
    }
    uint16_t bits;
    memcpy(&bits, task->scales + block * 2, sizeof(bits));
    return redwood_bf16(bits);
}

static inline uint8x16_t spread_bits(const uint8_t *packed, uint8x16_t mask) {
    uint8x16_t bytes = vcombine_u8(vdup_n_u8(packed[0]), vdup_n_u8(packed[1]));
    return vceqq_u8(vandq_u8(bytes, mask), mask);
}

static inline int8x16_t decode(const Block *block, size_t k) {
    const uint8_t *values = block->values;
    const uint8x16_t one = vdupq_n_u8(1);
    const uint8x16_t nibbles = vdupq_n_u8(15);
    switch (block->dtype) {
    case REDWOOD_GRP_BINARY: {
        const uint8x16_t mask = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
        uint8x16_t bits = spread_bits(values + k / 8, mask);
        return vreinterpretq_s8_u8(vsubq_u8(vdupq_n_u8(0), vorrq_u8(bits, one)));
    }
    case REDWOOD_GRP_TERNARY: {
        int8x16_t shift = vdupq_n_s8((int)(k / 32) * 2 - 6);
        uint8x16_t packed = vld1q_u8(values + k % 32);
        uint8x16_t codes = vandq_u8(vshlq_u8(packed, shift), vdupq_n_u8(3));
        return vreinterpretq_s8_u8(vsubq_u8(codes, one));
    }
    case REDWOOD_GRP_INT4:
    case REDWOOD_GRP_INT5: {
        uint8x16_t packed = vld1q_u8(values);
        uint8x16_t codes = k == 0 ? vandq_u8(packed, nibbles) : vshrq_n_u8(packed, 4);
        if (block->dtype == REDWOOD_GRP_INT5) {
            const uint8x16_t mask = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
            uint8x16_t high = spread_bits(block->high + k / 8, mask);
            codes = vorrq_u8(codes, vandq_u8(high, vdupq_n_u8(16)));
            return vreinterpretq_s8_u8(vsubq_u8(codes, vdupq_n_u8(16)));
        }
        return vreinterpretq_s8_u8(vsubq_u8(codes, vdupq_n_u8(8)));
    }
    case REDWOOD_DUBGRP_INT6: {
        size_t half = k / 128;
        size_t lane = k % 128 / 32;
        uint8x16_t low = vld1q_u8(values + half * 64 + lane / 2 * 32 + k % 32);
        uint8x16_t high = vld1q_u8(block->high + half * 32 + k % 32);
        low = lane % 2 == 0 ? vandq_u8(low, nibbles) : vshrq_n_u8(low, 4);
        high = vshlq_u8(high, vdupq_n_s8(-(int)lane * 2));
        high = vshlq_n_u8(vandq_u8(high, vdupq_n_u8(3)), 4);
        return vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(low, high), vdupq_n_u8(32)));
    }
    case REDWOOD_MXFP4: {
        const int8x16_t palette = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        uint8x8_t packed = vld1_u8(values + k / 2);
        uint8x8_t low = vand_u8(packed, vdup_n_u8(15));
        uint8x8_t high = vshr_n_u8(packed, 4);
        uint8x8x2_t codes = vzip_u8(low, high);
        return vqtbl1q_s8(palette, vcombine_u8(codes.val[0], codes.val[1]));
    }
    default:
        return vdupq_n_s8(0);
    }
}

static inline int32x4_t products(int8x16_t x, int8x16_t w) {
    // Weight codes have magnitude at most 32, so paired products fit in int16.
    int16x8_t low = vmull_s8(vget_low_s8(x), vget_low_s8(w));
    int16x8_t pairs = vmlal_high_s8(low, x, w);
    return vpaddlq_s16(pairs);
}

static inline bool packed_dot(const Block *block, const int8_t *input, size_t stride, size_t rows,
                              size_t count, int32_t *sums) {
    int32x4_t acc[PACKED_ROWS] = {0};
    for (size_t k = 0; k < count; k += 16) {
        int8x16_t weights = decode(block, k);
        size_t lanes = count - k < 16 ? count - k : 16;
        if (block->dtype == REDWOOD_GRP_TERNARY) {
            int8x16_t valid = weights;
            if (lanes < 16) {
                const uint8x16_t indices = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
                uint8x16_t mask = vcltq_u8(indices, vdupq_n_u8((uint8_t)lanes));
                valid = vandq_s8(weights, vreinterpretq_s8_u8(mask));
            }
            if (vmaxvq_s8(valid) == 2) {
                return false;
            }
        }
        for (size_t row = 0; row < PACKED_ROWS; ++row) {
            if (row == rows) {
                break;
            }
            const int8_t *src = input + row * stride + k;
            int8x16_t x;
            if (lanes < 16) {
                int8_t tail[16] = {0};
                memcpy(tail, src, lanes);
                x = vld1q_s8(tail);
            } else {
                x = vld1q_s8(src);
            }
            int32x4_t dot = products(x, weights);
            if (block->dtype == REDWOOD_DUBGRP_INT6) {
                acc[row] = vmlaq_n_s32(acc[row], dot, block->subscales[k / 16]);
            } else {
                acc[row] = vaddq_s32(acc[row], dot);
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        sums[row] = vaddvq_s32(acc[row]);
    }
    return true;
}

static RedwoodStatus project_columns(const Task *task, size_t row, size_t rows, size_t first, size_t end) {
    const Parameters *p = task->p;
    const Layout *layout = task->layout;
    for (size_t column = first; column < end; ++column) {
        float totals[PACKED_ROWS] = {0};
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
            int32_t sums[PACKED_ROWS] = {0};
            if (!packed_dot(&block, task->input + row * p->width + k, p->width, rows, count, sums)) {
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

static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t row = tile / task->column_tiles * PACKED_ROWS;
    size_t rows = p->tokens - row < PACKED_ROWS ? p->tokens - row : PACKED_ROWS;
    size_t first = tile % task->column_tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    return project_columns(task, row, rows, first, end);
}

#ifdef DOTPROD
static inline bool group32_dtype(uint32_t dtype) {
    return dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5 || dtype == REDWOOD_MXFP4;
}

static void add_lowbit_tail(const Task *task, size_t row, size_t rows, size_t column, float32x4_t *totals) {
    const Parameters *p = task->p;
    const size_t group = task->groups - 1;
    const size_t start = group * LOWBIT_WIDTH;
    float values[PACKED_ROWS][LOWBIT_COLUMNS];
    float scales[LOWBIT_COLUMNS];
    for (size_t c = 0; c < LOWBIT_COLUMNS; ++c) {
        const size_t index = (column + c) * task->groups + group;
        const Block block = {
            task->values + index * task->layout->values,
            NULL,
            NULL,
            p->weight_dtype,
        };
        int32_t sums[PACKED_ROWS];
        const bool valid = packed_dot(&block, task->input + row * p->width + start, p->width, rows,
                                      p->width - start, sums);
        scales[c] = weight_scale(task, index);
        for (size_t r = 0; r < rows; ++r) {
            values[r][c] = valid ? (float)sums[r] : NAN;
        }
    }
    const float32x4_t weight_scales = vld1q_f32(scales);
    for (size_t r = 0; r < rows; ++r) {
        totals[r] = vfmaq_f32(totals[r], vld1q_f32(values[r]), weight_scales);
    }
}

static inline void store_tile(const Task *task, size_t row, size_t column, float32x4_t totals) {
    const Parameters *p = task->p;
    const float32x4_t values = vdivq_f32(totals, vdupq_n_f32(task->activation_scales[row]));
    const size_t index = row * p->outputs + column;
    if (p->output_dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)task->output + index * sizeof(float), &values, sizeof(values));
    } else if (p->output_dtype == REDWOOD_BF16) {
        const uint32x4_t bits = vreinterpretq_u32_f32(values);
        const uint32x4_t highest = vshrq_n_u32(bits, 16);
        const uint32x4_t rounded = vaddq_u32(bits, vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(highest, vdupq_n_u32(1))));
        const uint32x4_t magnitude = vandq_u32(bits, vdupq_n_u32(0x7fffffff));
        const uint16x4_t nan_mask = vmovn_u32(vcgtq_u32(magnitude, vdupq_n_u32(0x7f800000)));
        const uint16x4_t nan_bits = vorr_u16(vmovn_u32(highest), vdup_n_u16(64));
        const uint16x4_t result = vbsl_u16(nan_mask, nan_bits, vshrn_n_u32(rounded, 16));
        memcpy((uint8_t *)task->output + index * sizeof(uint16_t), &result, sizeof(result));
    } else {
        float results[LOWBIT_COLUMNS];
        vst1q_f32(results, values);
        for (size_t c = 0; c < LOWBIT_COLUMNS; ++c) {
            RedwoodValue result = {.f = results[c]};
            redwood_store(task->output, index + c, p->output_dtype, result);
        }
    }
}

static bool has_dotprod(void) {
    static atomic_int cached;
    int support = atomic_load_explicit(&cached, memory_order_relaxed);
    if (support == 0) {
        bool available = false;
#if defined(__APPLE__)
        int value = 0;
        size_t size = sizeof(value);
        available = sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, NULL, 0) == 0 && value;
#elif defined(__linux__) && defined(HWCAP_ASIMDDP)
        available = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__ARM_FEATURE_DOTPROD)
        available = true;
#endif
        support = available ? 2 : 1;
        atomic_store_explicit(&cached, support, memory_order_relaxed);
    }
    return support == 2;
}

DOTPROD static inline int32x4_t dot_int6(const Block *block, const int8_t *input) {
    int32x4_t sum = vdupq_n_s32(0);
    int8x16_t subscales = vld1q_s8(block->subscales);
    for (size_t half = 0; half < 2; ++half) {
        uint8x16_t upper[2] = {
            vld1q_u8(block->high + half * 32), vld1q_u8(block->high + half * 32 + 16),
        };
        int16x8_t scales = vmovl_s8(half ? vget_high_s8(subscales) : vget_low_s8(subscales));
        for (size_t part = 0; part < 2; ++part) {
            int32x4_t dots[4];
            for (size_t j = 0; j < 4; ++j) {
                size_t lane = part * 2 + j / 2;
                uint8x16_t lo = vld1q_u8(block->values + half * 64 + part * 32 + (j % 2) * 16);
                // Flip each two-bit sign before extending the selected pair.
                uint8x16_t hi = veorq_u8(upper[j % 2], vdupq_n_u8(0xaa));
                hi = vshlq_u8(hi, vdupq_n_s8(6 - (int)lane * 2));
                hi = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(hi), 2));
                uint8x16_t code = j < 2 ? vbslq_u8(vdupq_n_u8(15), lo, hi) : vsriq_n_u8(hi, lo, 4);
                int8x16_t w = vreinterpretq_s8_u8(code);
                int8x16_t x = vld1q_s8(input + half * 128 + part * 64 + j * 16);
                dots[j] = dot_product(vdupq_n_s32(0), x, w);
            }
            // Reduce four independent 16-value subgroups before scaling.
            int32x4_t total = vpaddq_s32(vpaddq_s32(dots[0], dots[1]), vpaddq_s32(dots[2], dots[3]));
            int16x4_t scale = part ? vget_high_s16(scales) : vget_low_s16(scales);
            sum = vmlaq_s32(sum, total, vmovl_s16(scale));
        }
    }
    return sum;
}

enum { MAX_DECODE_WIDTH = 8192 };

DOTPROD __attribute__((always_inline))
static inline RedwoodStatus project_dotprod_columns(const Task *task, size_t row, size_t rows,
                                                size_t first, size_t end, uint32_t dtype,
                                                const int32_t *activation_sums) {
    const Parameters *p = task->p;
    const bool ternary = dtype == REDWOOD_GRP_TERNARY;
    const bool q6 = dtype == REDWOOD_DUBGRP_INT6;
    const bool group32 = group32_dtype(dtype);
    const bool direct_decode = group32 || q6;
    const size_t group_width = q6 ? Q6_WIDTH : group32 ? GROUP32_WIDTH : LOWBIT_WIDTH;
    const size_t block_bytes = q6 ? 128 : ternary ? 32 : 16;
    const bool lowbit_tail = !direct_decode && p->width % LOWBIT_WIDTH != 0;
    const size_t full_groups = task->groups - lowbit_tail;
    const size_t chunks = q6 && rows == 1 ? 0 : group_width / 16;
    const uint8x16_t sign_mask = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
    const uint8x16_t first_pair = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    const uint8x16_t one = vdupq_n_u8(1);
    const size_t cancel_interval = rows == 1 ? 2048 / group_width : (q6 ? 1 : group32 ? 8 : 2);
    const bool binary = dtype == REDWOOD_GRP_BINARY && activation_sums && p->width <= MAX_DECODE_WIDTH;
    int8x16_t planes[MAX_DECODE_WIDTH / 16];
    if (binary) {
        // Group activations by bit position so every SDOT can use a whole packed block.
        for (size_t g = 0; g < full_groups; ++g) {
            if ((g & 15) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const int8_t *x = task->input + row * p->width + g * LOWBIT_WIDTH;
            int8x16x4_t a = vld4q_s8(x), b = vld4q_s8(x + 64);
            for (size_t i = 0; i < 4; ++i) {
                planes[g * 8 + i] = vuzp1q_s8(a.val[i], b.val[i]);
                planes[g * 8 + i + 4] = vuzp2q_s8(a.val[i], b.val[i]);
            }
        }
    }
    size_t column = first;
    for (; end - column >= LOWBIT_COLUMNS; column += LOWBIT_COLUMNS) {
        float32x4_t totals[PACKED_ROWS] = {0};
        uint8x16_t invalid = vdupq_n_u8(0);
        for (size_t g = 0; g < full_groups; ++g) {
            if ((g & (cancel_interval - 1)) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            uint8x16_t packed[2][LOWBIT_COLUMNS];
            Block blocks[LOWBIT_COLUMNS];
            uint16_t scale_bits[LOWBIT_COLUMNS];
            float mxfp4_scales[LOWBIT_COLUMNS];
            for (size_t c = 0; c < LOWBIT_COLUMNS; ++c) {
                size_t block = (column + c) * task->groups + g;
                const uint8_t *values = task->values + block * block_bytes;
                if (dtype == REDWOOD_MXFP4) {
                    if (rows == 1) {
                        scale_bits[c] = task->scales[block];
                    } else {
                        mxfp4_scales[c] = redwood_mxfp4_scale(task->scales[block]) * 0.5f;
                    }
                } else {
                    memcpy(&scale_bits[c], task->scales + block * 2, sizeof(scale_bits[c]));
                }
                if (direct_decode) {
                    blocks[c] = (Block){
                        values,
                        task->high + block * task->layout->high,
                        task->subscales + block * task->layout->subscales,
                        dtype,
                    };
                } else {
                    packed[0][c] = vld1q_u8(values);
                }
                if (ternary) {
                    packed[1][c] = vld1q_u8(values + 16);
                    uint8x16_t low = vandq_u8(packed[0][c], vshrq_n_u8(packed[0][c], 1));
                    uint8x16_t high = vandq_u8(packed[1][c], vshrq_n_u8(packed[1][c], 1));
                    invalid = vorrq_u8(invalid, vorrq_u8(low, high));
                }
            }

            int32x4_t dots[PACKED_ROWS][LOWBIT_COLUMNS] = {0};
            const int8_t *input = task->input + row * p->width + g * group_width;
            if (q6 && rows == 1) {
                for (size_t c = 0; c < LOWBIT_COLUMNS; ++c) {
                    dots[0][c] = dot_int6(&blocks[c], input);
                }
            }
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (size_t chunk = 0; chunk < chunks; ++chunk) {
                int8x16_t activations[PACKED_ROWS];
                for (size_t r = 0; r < rows; ++r) {
                    if (binary) {
                        activations[r] = planes[g * 8 + chunk];
                    } else if (dtype == REDWOOD_MXFP4 && rows == 1) {
                        activations[r] = vld2q_s8(input).val[chunk];
                    } else {
                        activations[r] = vld1q_s8(input + r * p->width + chunk * 16);
                    }
                }
                for (size_t c = 0; c < LOWBIT_COLUMNS; ++c) {
                    int8x16_t weights;
                    if (binary) {
                        weights = vreinterpretq_s8_u8(vtstq_u8(packed[0][c], vdupq_n_u8(128 >> chunk)));
                    } else if (rows == 1 && group32) {
                        uint8x16_t bytes = vld1q_u8(blocks[c].values);
                        uint8x16_t codes = chunk ? vshrq_n_u8(bytes, 4) : vandq_u8(bytes, vdupq_n_u8(15));
                        if (dtype == REDWOOD_MXFP4) {
                            const int8x16_t palette = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
                            weights = vqtbl1q_s8(palette, codes);
                        } else if (dtype == REDWOOD_GRP_INT5) {
                            const uint8x16_t mask = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
                            uint32_t high;
                            memcpy(&high, blocks[c].high, sizeof(high));
                            uint8x16_t indices = vaddq_u8(first_pair, vdupq_n_u8(chunk * 2));
                            uint8x16_t bits = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(high)), indices);
                            // A clear high bit means the low nibble represents a negative value.
                            uint8x16_t sign = vorrq_u8(vtstq_u8(bits, mask), vdupq_n_u8(15));
                            weights = vreinterpretq_s8_u8(vornq_u8(codes, sign));
                        } else {
                            weights = vreinterpretq_s8_u8(activation_sums ? codes : vsubq_u8(codes, vdupq_n_u8(8)));
                        }
                    } else if (direct_decode) {
                        weights = decode(&blocks[c], chunk * 16);
                    } else if (ternary) {
                        int8x16_t shift = vdupq_n_s8((int)(chunk / 2) * 2 - 6);
                        uint8x16_t codes = vshlq_u8(packed[chunk % 2][c], shift);
                        codes = vandq_u8(codes, vdupq_n_u8(3));
                        weights = vreinterpretq_s8_u8(activation_sums ? codes : vsubq_u8(codes, one));
                    } else {
                        uint8x16_t indices = vaddq_u8(first_pair, vdupq_n_u8((uint8_t)(chunk * 2)));
                        uint8x16_t bytes = vqtbl1q_u8(packed[0][c], indices);
                        uint8x16_t bits = vtstq_u8(bytes, sign_mask);
                        weights = vreinterpretq_s8_u8(activation_sums ? bits : vornq_u8(one, bits));
                    }
                    for (size_t r = 0; r < rows; ++r) {
                        if (q6) {
                            int32x4_t dot = dot_product(vdupq_n_s32(0), activations[r], weights);
                            dots[r][c] = vmlaq_n_s32(dots[r][c], dot, blocks[c].subscales[chunk]);
                        } else {
                            dots[r][c] = dot_product(dots[r][c], activations[r], weights);
                        }
                    }
                }
            }
            float32x4_t scales;
            if (dtype != REDWOOD_MXFP4) {
                scales = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(scale_bits), 16));
            } else if (rows == 1) {
                // E8M0 has one subnormal scale and reserves exponent 255 for NaN.
                uint32x4_t e = vmovl_u16(vld1_u16(scale_bits));
                uint32x4_t bits = vmaxq_u32(vshlq_n_u32(e, 23), vdupq_n_u32(0x00400000));
                bits = vbslq_u32(vceqq_u32(e, vdupq_n_u32(255)), vdupq_n_u32(0x7fc00000), bits);
                scales = vmulq_n_f32(vreinterpretq_f32_u32(bits), 0.5f);
            } else {
                scales = vld1q_f32(mxfp4_scales);
            }
            for (size_t r = 0; r < rows; ++r) {
                int32x4_t first_pair_sum = vpaddq_s32(dots[r][0], dots[r][1]);
                int32x4_t second_pair_sum = vpaddq_s32(dots[r][2], dots[r][3]);
                int32x4_t sums = vpaddq_s32(first_pair_sum, second_pair_sum);
                if (activation_sums) {
                    if (dtype == REDWOOD_GRP_BINARY) {
                        sums = vshlq_n_s32(vnegq_s32(sums), 1);
                    }
                    sums = vsubq_s32(sums, vdupq_n_s32(activation_sums[g]));
                }
                totals[r] = vfmaq_f32(totals[r], vcvtq_f32_s32(sums), scales);
            }
        }
        if (ternary && vmaxvq_u8(vandq_u8(invalid, vdupq_n_u8(0x55)))) {
            RedwoodStatus status = project_columns(task, row, rows, column, column + LOWBIT_COLUMNS);
            if (status != REDWOOD_OK) {
                return status;
            }
            continue;
        }
        if (lowbit_tail) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            add_lowbit_tail(task, row, rows, column, totals);
        }
        for (size_t r = 0; r < rows; ++r) {
            store_tile(task, row + r, column, totals[r]);
        }
    }
    return project_columns(task, row, rows, column, end);
}

DOTPROD __attribute__((always_inline))
static inline RedwoodStatus project_dotprod_dtype(const Task *task, size_t row, size_t rows, size_t first, size_t end) {
    switch (task->p->weight_dtype) {
    case REDWOOD_GRP_INT4:
        return project_dotprod_columns(task, row, rows, first, end, REDWOOD_GRP_INT4, NULL);
    case REDWOOD_GRP_INT5:
        return project_dotprod_columns(task, row, rows, first, end, REDWOOD_GRP_INT5, NULL);
    case REDWOOD_DUBGRP_INT6:
        return project_dotprod_columns(task, row, rows, first, end, REDWOOD_DUBGRP_INT6, NULL);
    case REDWOOD_GRP_BINARY:
        return project_dotprod_columns(task, row, rows, first, end, REDWOOD_GRP_BINARY, NULL);
    case REDWOOD_GRP_TERNARY:
        return project_dotprod_columns(task, row, rows, first, end, REDWOOD_GRP_TERNARY, NULL);
    case REDWOOD_MXFP4:
        return project_dotprod_columns(task, row, rows, first, end, REDWOOD_MXFP4, NULL);
    default:
        return project_columns(task, row, rows, first, end);
    }
}

enum { MAX_SUM_GROUPS = 256 };

DOTPROD
static inline __attribute__((always_inline)) RedwoodStatus decode_nibbles(
    const Task *task, size_t row, size_t first, size_t end, const int32_t *int4_bias
) {
    const size_t groups = task->groups;
    const int8_t *input = task->input + row * task->p->width;
    const uint8x16_t mask = vdupq_n_u8(15);
    for (size_t column = first; column < end; column += 4) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t total = vdupq_n_f32(0);
        for (size_t g = 0; g < groups; g += 4) {
            // Follow the four interleaved column reads with a single linear stream 4 KiB ahead.
            if (int4_bias && (end - column - 4) * groups >= 256) {
                size_t next = column * groups + 4 * g + 256;
                __builtin_prefetch(task->values + next * 16);
                __builtin_prefetch(task->values + next * 16 + 128);
                if ((g & 15) == 0) {
                    __builtin_prefetch(task->scales + next * 2);
                }
            }
            // Load four adjacent BF16 scales per column and transpose to preserve group order.
            uint16x4_t bits[4];
            uint8x16_t high[4];
            for (size_t c = 0; c < 4; ++c) {
                memcpy(&bits[c], task->scales + ((column + c) * groups + g) * 2, sizeof(bits[c]));
                if (!int4_bias) {
                    // In INT5 a clear high bit denotes a negative value.
                    high[c] = vmvnq_u8(vld1q_u8(task->high + ((column + c) * groups + g) * 4));
                }
            }
            uint16x4x2_t even = vzip_u16(bits[0], bits[2]);
            uint16x4x2_t odd = vzip_u16(bits[1], bits[3]);
            uint16x4x2_t lo = vzip_u16(even.val[0], odd.val[0]);
            uint16x4x2_t hi = vzip_u16(even.val[1], odd.val[1]);
            uint16x4_t scales[4] = {lo.val[0], lo.val[1], hi.val[0], hi.val[1]};
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (size_t j = 0; j < 4; ++j) {
                const int8_t *x = input + (g + j) * GROUP32_WIDTH;
                int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
                int32x4_t seed = vdupq_n_s32(int4_bias ? int4_bias[g + j] : 0);
                int32x4_t dots[4];
                for (size_t c = 0; c < 4; ++c) {
                    size_t block = (column + c) * groups + g + j;
                    uint8x16_t values = vld1q_u8(task->values + block * 16);
                    uint8x16_t lower = vandq_u8(values, mask);
                    uint8x16_t upper = vshrq_n_u8(values, 4);
                    if (!int4_bias) {
                        const uint8x16_t flags = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
                        const uint8x16_t pair = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
                        uint8x16_t a = vqtbl1q_u8(high[c], vaddq_u8(pair, vdupq_n_u8(j * 4)));
                        uint8x16_t b = vqtbl1q_u8(high[c], vaddq_u8(pair, vdupq_n_u8(j * 4 + 2)));
                        lower = vsliq_n_u8(values, vtstq_u8(a, flags), 4);
                        upper = vsliq_n_u8(upper, vtstq_u8(b, flags), 4);
                    }
                    int32x4_t dot = dot_product(seed, x0, vreinterpretq_s8_u8(lower));
                    dots[c] = dot_product(dot, x1, vreinterpretq_s8_u8(upper));
                }
                int32x4_t sums = vpaddq_s32(vpaddq_s32(dots[0], dots[1]), vpaddq_s32(dots[2], dots[3]));
                float32x4_t scale = vreinterpretq_f32_u32(vshll_n_u16(scales[j], 16));
                total = vfmaq_f32(total, vcvtq_f32_s32(sums), scale);
            }
        }
        store_tile(task, row, column, total);
    }
    return REDWOOD_OK;
}

DOTPROD
static RedwoodStatus project_lowbit_decode(const Task *task, size_t row, size_t first, size_t end) {
    int32_t sums[MAX_SUM_GROUPS];
    const int8_t *input = task->input + row * task->p->width;
    const bool int4 = task->p->weight_dtype == REDWOOD_GRP_INT4;
    const size_t width = int4 ? GROUP32_WIDTH : LOWBIT_WIDTH;
    const size_t groups = task->p->width / width;
    const bool tiled = int4 && groups % 4 == 0 && (end - first) % 4 == 0;
    // The four SDOT lanes each contribute a quarter of the INT4 zero-point correction.
    const int multiplier = tiled ? -2 : int4 ? 8 : 1;
    for (size_t g = 0; g < groups; ++g) {
        if ((g & 15) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int16x8_t sum = vdupq_n_s16(0);
        for (size_t k = 0; k < width; k += 16) {
            sum = vpadalq_s8(sum, vld1q_s8(input + g * width + k));
        }
        sums[g] = vaddvq_s16(sum) * multiplier;
    }
    if (int4) {
        if (tiled) {
            return decode_nibbles(task, row, first, end, sums);
        }
        return project_dotprod_columns(task, row, 1, first, end, REDWOOD_GRP_INT4, sums);
    }
    if (task->p->weight_dtype == REDWOOD_GRP_BINARY) {
        return project_dotprod_columns(task, row, 1, first, end, REDWOOD_GRP_BINARY, sums);
    }
    return project_dotprod_columns(task, row, 1, first, end, REDWOOD_GRP_TERNARY, sums);
}

DOTPROD
static RedwoodStatus project_dotprod_rows(const Task *task, size_t row, size_t rows, size_t first, size_t end) {
    if (rows == PACKED_ROWS) {
        return project_dotprod_dtype(task, row, PACKED_ROWS, first, end);
    }
    if (rows == 1) {
        const uint32_t dtype = task->p->weight_dtype;
        if (dtype == REDWOOD_GRP_INT5 && task->groups % 4 == 0 &&
            task->groups <= MAX_SUM_GROUPS && (end - first) % 4 == 0) {
            return decode_nibbles(task, row, first, end, NULL);
        }
        if ((dtype == REDWOOD_GRP_BINARY || dtype == REDWOOD_GRP_TERNARY || dtype == REDWOOD_GRP_INT4) &&
            task->groups <= MAX_SUM_GROUPS && end - first >= LOWBIT_COLUMNS * 2) {
            return project_lowbit_decode(task, row, first, end);
        }
        return project_dotprod_dtype(task, row, 1, first, end);
    }
    switch (task->p->weight_dtype) {
    case REDWOOD_GRP_BINARY:
        return rows == 2 ? project_dotprod_columns(task, row, 2, first, end, REDWOOD_GRP_BINARY, NULL)
                         : project_dotprod_columns(task, row, 3, first, end, REDWOOD_GRP_BINARY, NULL);
    case REDWOOD_GRP_TERNARY:
        return rows == 2 ? project_dotprod_columns(task, row, 2, first, end, REDWOOD_GRP_TERNARY, NULL)
                         : project_dotprod_columns(task, row, 3, first, end, REDWOOD_GRP_TERNARY, NULL);
    default:
        return project_columns(task, row, rows, first, end);
    }
}

DOTPROD
static RedwoodStatus project_dotprod(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t row = tile / task->column_tiles * PACKED_ROWS;
    size_t rows = p->tokens - row < PACKED_ROWS ? p->tokens - row : PACKED_ROWS;
    size_t first = tile % task->column_tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    return project_dotprod_rows(task, row, rows, first, end);
}

static bool has_i8mm(void) {
    static atomic_int cached;
    int support = atomic_load_explicit(&cached, memory_order_relaxed);
    if (support == 0) {
        bool available = false;
#if defined(__APPLE__)
        int value = 0;
        size_t size = sizeof(value);
        available = sysctlbyname("hw.optional.arm.FEAT_I8MM", &value, &size, NULL, 0) == 0 && value;
#elif defined(__linux__) && defined(HWCAP2_I8MM)
        available = (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#elif defined(__ARM_FEATURE_MATMUL_INT8)
        available = true;
#endif
        support = available ? 2 : 1;
        atomic_store_explicit(&cached, support, memory_order_relaxed);
    }
    return support == 2;
}

static inline int8x16_t zip_low_s8(int8x16_t a, int8x16_t b) {
    return vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
}

static inline int8x16_t zip_high_s8(int8x16_t a, int8x16_t b) {
    return vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
}

static inline float32x4_t zip_low_f32(float32x4_t a, float32x4_t b) {
    return vreinterpretq_f32_u64(vzip1q_u64(vreinterpretq_u64_f32(a), vreinterpretq_u64_f32(b)));
}

static inline float32x4_t zip_high_f32(float32x4_t a, float32x4_t b) {
    return vreinterpretq_f32_u64(vzip2q_u64(vreinterpretq_u64_f32(a), vreinterpretq_u64_f32(b)));
}

static RedwoodStatus project_i8mm_edges(const Task *task, size_t row, size_t rows, size_t first, size_t end) {
    for (size_t r = 0; r < rows; r += PACKED_ROWS) {
        size_t count = rows - r < PACKED_ROWS ? rows - r : PACKED_ROWS;
        RedwoodStatus status = project_dotprod_rows(task, row + r, count, first, end);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

I8MM __attribute__((always_inline))
static inline RedwoodStatus project_i8mm_columns(
    const Task *task, size_t row, size_t first, size_t end, uint32_t dtype, const int8x16_t *packed_input
) {
    const Parameters *p = task->p;
    const bool ternary = dtype == REDWOOD_GRP_TERNARY;
    const bool q6 = dtype == REDWOOD_DUBGRP_INT6;
    const bool group32 = group32_dtype(dtype);
    const bool direct_decode = group32 || q6;
    const size_t group_width = q6 ? Q6_WIDTH : group32 ? GROUP32_WIDTH : LOWBIT_WIDTH;
    const size_t block_bytes = q6 ? 128 : ternary ? 32 : 16;
    const bool lowbit_tail = !direct_decode && p->width % LOWBIT_WIDTH != 0;
    const size_t full_groups = task->groups - lowbit_tail;
    const uint8x16_t sign_mask = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
    const uint8x16_t first_pair = {0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8};
    const uint8x16_t one = vdupq_n_u8(1);
    size_t column = first;
    for (; end - column >= LOWBIT_COLUMNS; column += LOWBIT_COLUMNS) {
        float32x4_t totals[I8MM_ROWS / 2][LOWBIT_COLUMNS / 2] = {0};
        uint8x16_t invalid = vdupq_n_u8(0);
        for (size_t g = 0; g < full_groups; ++g) {
            if ((g & (group32 ? 3 : 0)) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            int8x16_t packed[2][LOWBIT_COLUMNS];
            Block blocks[LOWBIT_COLUMNS];
            uint16_t scale_bits[LOWBIT_COLUMNS];
            float mxfp4_scales[LOWBIT_COLUMNS];
            for (size_t c = 0; c < LOWBIT_COLUMNS; ++c) {
                size_t block = (column + c) * task->groups + g;
                const uint8_t *values = task->values + block * block_bytes;
                if (dtype == REDWOOD_MXFP4) {
                    mxfp4_scales[c] = redwood_mxfp4_scale(task->scales[block]) * 0.5f;
                } else {
                    memcpy(&scale_bits[c], task->scales + block * 2, sizeof(scale_bits[c]));
                }
                if (direct_decode) {
                    blocks[c] = (Block){
                        values,
                        task->high + block * task->layout->high,
                        task->subscales + block * task->layout->subscales,
                        dtype,
                    };
                } else {
                    packed[0][c] = vld1q_s8((const int8_t *)values);
                }
                if (ternary) {
                    packed[1][c] = vld1q_s8((const int8_t *)values + 16);
                    uint8x16_t lo = vreinterpretq_u8_s8(packed[0][c]);
                    uint8x16_t hi = vreinterpretq_u8_s8(packed[1][c]);
                    invalid = vorrq_u8(invalid, vandq_u8(lo, vshrq_n_u8(lo, 1)));
                    invalid = vorrq_u8(invalid, vandq_u8(hi, vshrq_n_u8(hi, 1)));
                }
            }

            uint8x16_t pairs[2][2][LOWBIT_COLUMNS / 2];
            if (!direct_decode) {
                for (size_t h = 0; h < (ternary ? 2u : 1u); ++h) {
                    for (size_t c = 0; c < LOWBIT_COLUMNS / 2; ++c) {
                        int8x16_t a = packed[h][c * 2];
                        int8x16_t b = packed[h][c * 2 + 1];
                        pairs[h][0][c] = vreinterpretq_u8_s8(zip_low_s8(a, b));
                        pairs[h][1][c] = vreinterpretq_u8_s8(zip_high_s8(a, b));
                    }
                }
            }

            // SMMLA accumulates a pair of token rows by a pair of output columns.
            int32x4_t dots[I8MM_ROWS / 2][LOWBIT_COLUMNS / 2] = {0};
            const int8_t *input = task->input + row * p->width + g * group_width;
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (size_t chunk = 0; chunk < group_width / 16; ++chunk) {
                if (q6 && chunk == 8 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                int8x16_t local[I8MM_ROWS];
                const int8x16_t *activations;
                if (packed_input) {
                    activations = packed_input + (g * (group_width / 16) + chunk) * I8MM_ROWS;
                } else {
                    for (size_t r = 0; r < I8MM_ROWS / 2; ++r) {
                        const int8_t *a = input + r * 2 * p->width + chunk * 16;
                        int8x16_t first = vld1q_s8(a);
                        int8x16_t second = vld1q_s8(a + p->width);
                        local[r] = zip_low_s8(first, second);
                        local[I8MM_ROWS / 2 + r] = zip_high_s8(first, second);
                    }
                    activations = local;
                }
                if (q6) {
                    // Apply the shared subscale to each complete 16-element dot.
                    for (size_t c = 0; c < LOWBIT_COLUMNS / 2; ++c) {
                        const Block *left = &blocks[c * 2];
                        const Block *right = &blocks[c * 2 + 1];
                        int8x16_t a = decode(left, chunk * 16);
                        int8x16_t b = decode(right, chunk * 16);
                        int8x16_t lo = zip_low_s8(a, b);
                        int8x16_t hi = zip_high_s8(a, b);
                        int32x2_t subscales = {left->subscales[chunk], right->subscales[chunk]};
                        int32x4_t scales = vcombine_s32(subscales, subscales);
                        for (size_t r = 0; r < I8MM_ROWS / 2; ++r) {
                            int32x4_t dot = matrix_product(vdupq_n_s32(0), activations[r], lo);
                            dot = matrix_product(dot, activations[I8MM_ROWS / 2 + r], hi);
                            dots[r][c] = vmlaq_s32(dots[r][c], dot, scales);
                        }
                    }
                    continue;
                }
                for (size_t part = 0; part < 2; ++part) {
                    for (size_t c = 0; c < LOWBIT_COLUMNS / 2; ++c) {
                        int8x16_t weights;
                        if (group32) {
                            int8x16_t first_weights = decode(&blocks[c * 2], chunk * 16);
                            int8x16_t second_weights = decode(&blocks[c * 2 + 1], chunk * 16);
                            weights = part == 0 ? zip_low_s8(first_weights, second_weights) : zip_high_s8(first_weights, second_weights);
                        } else if (ternary) {
                            int8x16_t shift = vdupq_n_s8((int)(chunk / 2) * 2 - 6);
                            uint8x16_t codes = vshlq_u8(pairs[chunk % 2][part][c], shift);
                            weights = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(codes, vdupq_n_u8(3)), one));
                        } else {
                            uint8x16_t indices = vaddq_u8(first_pair, vdupq_n_u8((uint8_t)(chunk * 2 + part) % 8));
                            uint8x16_t bytes = vqtbl1q_u8(pairs[0][chunk / 4][c], indices);
                            weights = vreinterpretq_s8_u8(vornq_u8(one, vtstq_u8(bytes, sign_mask)));
                        }
                        for (size_t r = 0; r < I8MM_ROWS / 2; ++r) {
                            dots[r][c] = matrix_product(dots[r][c], activations[part * (I8MM_ROWS / 2) + r], weights);
                        }
                    }
                }
            }
            const float32x4_t scales = dtype == REDWOOD_MXFP4 ? vld1q_f32(mxfp4_scales)
                : vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(scale_bits), 16));
            const float32x4_t scales0 = zip_low_f32(scales, scales);
            const float32x4_t scales1 = zip_high_f32(scales, scales);
            for (size_t r = 0; r < I8MM_ROWS / 2; ++r) {
                totals[r][0] = vfmaq_f32(totals[r][0], vcvtq_f32_s32(dots[r][0]), scales0);
                totals[r][1] = vfmaq_f32(totals[r][1], vcvtq_f32_s32(dots[r][1]), scales1);
            }
        }
        if (ternary && vmaxvq_u8(vandq_u8(invalid, vdupq_n_u8(0x55)))) {
            RedwoodStatus status = project_i8mm_edges(task, row, I8MM_ROWS, column, column + LOWBIT_COLUMNS);
            if (status != REDWOOD_OK) {
                return status;
            }
            continue;
        }
        if (lowbit_tail && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t r = 0; r < I8MM_ROWS / 2; ++r) {
            float32x4_t row_totals[2] = {zip_low_f32(totals[r][0], totals[r][1]), zip_high_f32(totals[r][0], totals[r][1])};
            if (lowbit_tail) {
                add_lowbit_tail(task, row + r * 2, 2, column, row_totals);
            }
            for (size_t part = 0; part < 2; ++part) {
                store_tile(task, row + r * 2 + part, column, row_totals[part]);
            }
        }
    }
    return project_i8mm_edges(task, row, I8MM_ROWS, column, end);
}

enum { BINARY_PREFILL_MAX_WIDTH = 8192 };

I8MM __attribute__((noinline))
static RedwoodStatus project_i8mm_binary(const Task *task, size_t row, size_t first, size_t end) {
    const size_t width = task->p->width;
    const size_t full_width = width / LOWBIT_WIDTH * LOWBIT_WIDTH;
    const int8_t *input = task->input + row * width;
    // Each group of output columns reuses the same interleaved token pairs.
    int8x16_t packed_input[BINARY_PREFILL_MAX_WIDTH / 16 * I8MM_ROWS];
    for (size_t k = 0; k < full_width; k += 16) {
        if ((k & 511) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int8x16_t *packed = packed_input + k / 16 * I8MM_ROWS;
        for (size_t r = 0; r < I8MM_ROWS / 2; ++r) {
            const int8_t *pair = input + r * 2 * width + k;
            int8x16_t first_row = vld1q_s8(pair);
            int8x16_t second_row = vld1q_s8(pair + width);
            packed[r] = zip_low_s8(first_row, second_row);
            packed[I8MM_ROWS / 2 + r] = zip_high_s8(first_row, second_row);
        }
    }
    return project_i8mm_columns(task, row, first, end, REDWOOD_GRP_BINARY, packed_input);
}

I8MM
static RedwoodStatus project_i8mm(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t row = tile / task->column_tiles * I8MM_ROWS;
    size_t rows = p->tokens - row < I8MM_ROWS ? p->tokens - row : I8MM_ROWS;
    size_t first = tile % task->column_tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    if (rows < I8MM_ROWS) {
        return project_i8mm_edges(task, row, rows, first, end);
    }
    switch (p->weight_dtype) {
    case REDWOOD_GRP_INT4:
        return project_i8mm_columns(task, row, first, end, REDWOOD_GRP_INT4, NULL);
    case REDWOOD_GRP_INT5:
        return project_i8mm_columns(task, row, first, end, REDWOOD_GRP_INT5, NULL);
    case REDWOOD_DUBGRP_INT6:
        return project_i8mm_columns(task, row, first, end, REDWOOD_DUBGRP_INT6, NULL);
    case REDWOOD_GRP_BINARY:
        if (p->width <= BINARY_PREFILL_MAX_WIDTH && end - first >= PACKED_COLUMNS) {
            return project_i8mm_binary(task, row, first, end);
        }
        return project_i8mm_columns(task, row, first, end, REDWOOD_GRP_BINARY, NULL);
    case REDWOOD_GRP_TERNARY:
        return project_i8mm_columns(task, row, first, end, REDWOOD_GRP_TERNARY, NULL);
    case REDWOOD_MXFP4:
        return project_i8mm_columns(task, row, first, end, REDWOOD_MXFP4, NULL);
    default:
        return project_i8mm_edges(task, row, rows, first, end);
    }
}

enum { ROW_PAIRS = PACKED_ROWS / 2, MAX_COLUMN_PAIRS = 8 };

static inline float prefill_scale(const Task *task, size_t index, const Block *block) {
    if (block->dtype == REDWOOD_GRP_TERNARY) {
        uint8x16_t a = vld1q_u8(block->values);
        uint8x16_t b = vld1q_u8(block->values + 16);
        uint8x16_t invalid = vorrq_u8(vandq_u8(a, vshrq_n_u8(a, 1)), vandq_u8(b, vshrq_n_u8(b, 1)));
        if (vmaxvq_u8(vandq_u8(invalid, vdupq_n_u8(0x55)))) {
            return NAN;
        }
    }
    return weight_scale(task, index);
}

I8MM __attribute__((always_inline))
static inline void prefill_group(const Task *task, const int8x16_t *input, size_t rows, size_t column,
                                 size_t group, size_t width, size_t column_pairs, float32x4_t *totals) {
    int8x16_t weights[Q6_WIDTH / 8][MAX_COLUMN_PAIRS];
    int32x4_t subscales[Q6_WIDTH / 16][MAX_COLUMN_PAIRS];
    float32x4_t scales[MAX_COLUMN_PAIRS];
    const Layout *layout = task->layout;
    for (size_t c = 0; c < column_pairs; ++c) {
        size_t a = (column + 2 * c) * task->groups + group;
        size_t b = a + task->groups;
        Block left = {task->values + a * layout->values, task->high + a * layout->high,
                      task->subscales + a * layout->subscales, task->p->weight_dtype};
        Block right = {task->values + b * layout->values, task->high + b * layout->high,
                       task->subscales + b * layout->subscales, task->p->weight_dtype};
        float32x2_t pair = {prefill_scale(task, a, &left), prefill_scale(task, b, &right)};
        scales[c] = vcombine_f32(pair, pair);
        for (size_t k = 0; k < width / 16; ++k) {
            int8x16_t x = decode(&left, k * 16);
            int8x16_t y = decode(&right, k * 16);
            weights[2 * k][c] = zip_low_s8(x, y);
            weights[2 * k + 1][c] = zip_high_s8(x, y);
            if (width == Q6_WIDTH) {
                int32x2_t s = {left.subscales[k], right.subscales[k]};
                subscales[k][c] = vcombine_s32(s, s);
            }
        }
    }
    for (size_t r = 0; r < rows; r += 2 * ROW_PAIRS) {
        int32x4_t dots[ROW_PAIRS][MAX_COLUMN_PAIRS] = {0};
        for (size_t k = 0; k < width / 16; ++k) {
            for (size_t i = 0; i < ROW_PAIRS; ++i) {
                for (size_t c = 0; c < column_pairs; ++c) {
                    int32x4_t dot = width == Q6_WIDTH ? vdupq_n_s32(0) : dots[i][c];
                    dot = matrix_product(dot, input[i], weights[2 * k][c]);
                    dot = matrix_product(dot, input[ROW_PAIRS + i], weights[2 * k + 1][c]);
                    dots[i][c] = width == Q6_WIDTH ? vmlaq_s32(dots[i][c], dot, subscales[k][c]) : dot;
                }
            }
            input += 2 * ROW_PAIRS;
        }
        for (size_t i = 0; i < ROW_PAIRS; ++i) {
            for (size_t c = 0; c < column_pairs; ++c) {
                totals[c] = vfmaq_f32(totals[c], vcvtq_f32_s32(dots[i][c]), scales[c]);
            }
            totals += column_pairs;
        }
    }
}

typedef struct {
    const Task *task;
    int8x16_t *packed;
    size_t row, rows, pack_tiles;
} PrefillPanel;

I8MM
static RedwoodStatus prefill_columns(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const PrefillPanel *panel = opaque;
    const Task *task = panel->task;
    const Parameters *p = task->p;
    size_t width = task->layout->width;
    size_t row = panel->row, rows = panel->rows;
    size_t valid = p->tokens - row < rows ? p->tokens - row : rows;
    size_t first = tile * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    size_t column = first;
    while (end - column >= 8) {
        size_t column_pairs = width == LOWBIT_WIDTH && end - column >= 16 ? 8 : 4;
        float32x4_t totals[PREFILL_ROWS / 2 * MAX_COLUMN_PAIRS];
        memset(totals, 0, rows / 2 * column_pairs * sizeof(*totals));
        for (size_t g = 0; g < task->groups; ++g) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const int8x16_t *input = panel->packed + g * rows * width / 16;
            if (width == Q6_WIDTH) {
                prefill_group(task, input, rows, column, g, Q6_WIDTH, 4, totals);
            } else if (column_pairs == 8) {
                prefill_group(task, input, rows, column, g, LOWBIT_WIDTH, 8, totals);
            } else if (width == LOWBIT_WIDTH) {
                prefill_group(task, input, rows, column, g, LOWBIT_WIDTH, 4, totals);
            } else {
                prefill_group(task, input, rows, column, g, GROUP32_WIDTH, 4, totals);
            }
        }
        for (size_t r = 0; r < valid; r += 2) {
            for (size_t c = 0; c < column_pairs; c += 2) {
                float32x4_t a = totals[r / 2 * column_pairs + c];
                float32x4_t b = totals[r / 2 * column_pairs + c + 1];
                store_tile(task, row + r, column + 2 * c, zip_low_f32(a, b));
                if (r + 1 < valid) {
                    store_tile(task, row + r + 1, column + 2 * c, zip_high_f32(a, b));
                }
            }
        }
        column += 2 * column_pairs;
    }
    return column < end ? project_i8mm_edges(task, row, valid, column, end) : REDWOOD_OK;
}

static RedwoodStatus pack_prefill(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const PrefillPanel *panel = opaque;
    const Task *task = panel->task;
    const Parameters *p = task->p;
    size_t width = task->layout->width;
    size_t row = panel->row, rows = panel->rows;
    size_t first = tile * task->groups / panel->pack_tiles;
    size_t end = (tile + 1) * task->groups / panel->pack_tiles;
    // Group-major panels let every row reuse the same decoded weight group.
    int8x16_t *packed = panel->packed + first * rows * width / 16;
    for (size_t g = first; g < end; ++g) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t r = 0; r < rows; r += 2 * ROW_PAIRS) {
            for (size_t k = 0; k < width; k += 16) {
                for (size_t i = 0; i < ROW_PAIRS; ++i) {
                    // Repeat the last input row to complete the I8MM tile. Only valid rows are stored.
                    size_t index = row + r + 2 * i;
                    size_t last = p->tokens - 1;
                    const int8_t *base = task->input + g * width + k;
                    int8x16_t x = vld1q_s8(base + (index < last ? index : last) * p->width);
                    int8x16_t y = vld1q_s8(base + (index < last ? index + 1 : last) * p->width);
                    packed[i] = zip_low_s8(x, y);
                    packed[ROW_PAIRS + i] = zip_high_s8(x, y);
                }
                packed += 2 * ROW_PAIRS;
            }
        }
    }
    return REDWOOD_OK;
}

I8MM
static RedwoodStatus prefill(const Task *task, int8x16_t *scratch, size_t capacity) {
    const Parameters *p = task->p;
    for (size_t row = 0; row < p->tokens; row += capacity) {
        size_t remaining = p->tokens - row;
        size_t rows = remaining < capacity ? panel_rows(remaining) : capacity;
        const RedwoodThreadPool *pool = task->context->thread_pool;
        size_t tiles = 1;
        if (pool->worker_count >= 8 && rows * p->width >= 128 * 1024) {
            tiles = pool->worker_count < task->groups ? pool->worker_count : task->groups;
        }
        PrefillPanel panel = {task, scratch, row, rows, tiles};
        RedwoodStatus status = tiles == 1 ? pack_prefill(&panel, 0, 0) :
            pool->run(pool->context, tiles, pack_prefill, &panel);
        if (status != REDWOOD_OK) {
            return status;
        }
        status = task->column_tiles == 1 ? prefill_columns(&panel, 0, 0) :
            pool->run(pool->context, task->column_tiles, prefill_columns, &panel);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

#endif

REDWOOD_KERNEL RedwoodStatus redwood_neon_packed_quantized_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Layout *layout = packed_layout(p->weight_dtype);
    if (!layout || !redwood_float(p->output_dtype) || !p->width) {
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
    size_t columns = p->outputs / workers;
    if (p->tokens == 1 && p->weight_dtype == REDWOOD_GRP_INT4) {
        // One contiguous range per worker amortizes activation sums and keeps the stream intact.
        columns = (columns + (p->outputs % workers != 0) + 3) / 4 * 4;
    } else if (p->tokens == 1 && workers > 1 &&
               (p->weight_dtype == REDWOOD_GRP_INT5 || p->weight_dtype == REDWOOD_DUBGRP_INT6)) {
        // Round up to pairs of four-column tiles to avoid extra tasks for short rows.
        columns = (columns / 4 + 7) / 8 * 8;
    } else {
        columns = columns / (4 * PACKED_COLUMNS) * PACKED_COLUMNS;
    }
    if (columns < PACKED_COLUMNS) {
        columns = PACKED_COLUMNS;
    }
    size_t tiles = p->outputs / columns + (p->outputs % columns != 0);
    size_t tile_rows = PACKED_ROWS;
    Task task = {
        outputs[0], inputs[0], values, scales, high, subscales, inputs[2],
        p, layout, groups, columns, tiles, context,
    };
    RedwoodTask project_task = project;
#ifdef DOTPROD
    bool group32 = group32_dtype(p->weight_dtype);
    const bool lowbit = p->weight_dtype == REDWOOD_GRP_BINARY || p->weight_dtype == REDWOOD_GRP_TERNARY;
    const bool supported_width = lowbit ? p->width >= LOWBIT_WIDTH : p->width % layout->width == 0;
    if (supported_width && (group32 || lowbit || p->weight_dtype == REDWOOD_DUBGRP_INT6) && has_dotprod()) {
        // Keep row parallelism when there isn't a full column tile per worker.
        bool enough_columns = workers == 1 || p->outputs / workers >= PACKED_COLUMNS;
        // For wide projections, pack fewer rows into the same scratch reservation.
        size_t capacity = PREFILL_ROWS;
        if (p->width > PREFILL_WIDTH && p->tokens >= 16) {
            capacity = panel_rows(p->tokens) * PREFILL_WIDTH / p->width;
            capacity -= capacity % PACKED_ROWS;
        }
        if (enough_columns && scratch && p->tokens >= 16 && p->outputs >= 8 &&
            capacity >= 16 && p->width % layout->width == 0 && has_i8mm()) {
            if (workers == 1) {
                task.columns = p->outputs;
                task.column_tiles = 1;
            } else if (p->weight_dtype == REDWOOD_GRP_INT4 || (workers >= 8 && !lowbit && p->tokens >= 128)) {
                // Schedule each eight-column I8MM tile independently to balance uneven partitions.
                task.columns = 8;
                task.column_tiles = p->outputs / 8 + (p->outputs % 8 != 0);
            }
            return prefill(&task, scratch, capacity);
        }
        project_task = project_dotprod;
        bool prefer_i8mm = p->tokens >= I8MM_ROWS;
#if defined(__APPLE__)
        // SDOT is faster for 32-value groups with small Apple Silicon thread pools.
        prefer_i8mm = prefer_i8mm && (!group32 || workers > 4);
#endif
        if (prefer_i8mm && has_i8mm()) {
            project_task = project_i8mm;
            tile_rows = I8MM_ROWS;
        }
    }
#endif
    size_t rows = p->tokens / tile_rows + (p->tokens % tile_rows != 0);
    return rows * tiles == 1 ? project_task(&task, 0, 0)
                            : context->thread_pool->run(context->thread_pool->context, rows * tiles, project_task, &task);
}

REDWOOD_KERNEL const char *redwood_neon_packed_quantized_linear_rdl(void) {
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

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_packed_quantized_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1, requirements, NULL, inputs, outputs, 16,
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_packed_quantized_linear_capabilities(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
#else
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
#endif
    return &capabilities;
}
