#include "common.h"
#include <arm_neon.h>
#include <stdatomic.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <dlfcn.h>
#include <pthread.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif

#if defined(__apple_build_version__) && __clang_major__ <= 17
/* Apple's older assembly printer drops operands on optional ARM instructions. */
__asm__(
    ".irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
    ".set redwood_asm_v\\reg,\\reg\n"
    ".endr\n"
);
#define DOTPROD
#define I8MM
static inline int32x4_t dot_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    __asm__(".inst 0x4e809400 | redwood_asm_%0 | (redwood_asm_%1 << 5) | (redwood_asm_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
static inline int32x4_t matrix_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    __asm__(".inst 0x4e80a400 | redwood_asm_%0 | (redwood_asm_%1 << 5) | (redwood_asm_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
#else
/* Assembly is rebuilt with baseline flags after function target attributes vanish. */
__asm__(".arch armv8.6-a+dotprod+i8mm");
#if defined(__clang__)
#define DOTPROD __attribute__((target("dotprod")))
#define I8MM __attribute__((target("i8mm")))
#else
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

typedef struct {
    size_t tokens, width, outputs;
    uint32_t output_dtype;
} Parameters;

typedef struct {
    void *output;
    const int8_t *input, *weight;
    const float *scales;
    const Parameters *p;
    size_t columns;
    const RedwoodKernelContext *context;
} Task;

static unsigned features(void) {
    static atomic_uint cached;
    unsigned value = atomic_load_explicit(&cached, memory_order_relaxed);
    if (value) {
        return value;
    }
    value = 1;
#if defined(__APPLE__)
    int enabled = 0;
    size_t size = sizeof(enabled);
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &enabled, &size, NULL, 0) == 0 && enabled) {
        value |= 2;
    }
    enabled = 0;
    size = sizeof(enabled);
    if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &enabled, &size, NULL, 0) == 0 && enabled) {
        value |= 4;
    }
#elif defined(__linux__) && defined(__aarch64__)
    if (getauxval(AT_HWCAP) & (1UL << 20)) {
        value |= 2;
    }
    if (getauxval(AT_HWCAP2) & (1UL << 13)) {
        value |= 4;
    }
#elif defined(__ARM_FEATURE_DOTPROD)
    value |= 2;
#endif
    atomic_store_explicit(&cached, value, memory_order_relaxed);
    return value;
}

#if defined(__APPLE__)
enum { PANEL_COLUMNS = 256 };

static size_t panel_rows(const Parameters *p) {
    size_t limit = (2 * 1024 * 1024) / (p->width + PANEL_COLUMNS);
    return p->tokens < limit ? p->tokens : limit;
}

static size_t prefill_bytes(const Parameters *p) {
    if (p->tokens < 96 || p->outputs < 128 || p->width < 256 || p->width > 4096) {
        return 0;
    }
    size_t rows = panel_rows(p);
    return ((rows + PANEL_COLUMNS) * p->width + rows * PANEL_COLUMNS) * sizeof(float);
}
#endif

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    size_t bytes = redwood_itemsize(p->output_dtype);
    if (!redwood_float(p->output_dtype) || !p->width || p->width % 32 || p->width / 32 > SIZE_MAX / 34 ||
        p->outputs > SIZE_MAX / (p->width / 32 * 34) || p->tokens > SIZE_MAX / p->width ||
        p->tokens > SIZE_MAX / sizeof(float) || (p->outputs && p->tokens > SIZE_MAX / bytes / p->outputs))
        return REDWOOD_ERROR;
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->outputs * (p->width / 32 * 34);
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * bytes;
#if defined(__APPLE__)
    *scratch = prefill_bytes(p);
#endif
    return REDWOOD_OK;
}

static float weight_scale(const Task *task, size_t column, size_t k) {
    uint16_t bits;
    memcpy(&bits, (const uint8_t *)task->weight + task->p->outputs * task->p->width +
        (column * (task->p->width / 32) + k / 32) * 2, sizeof(bits));
    return redwood_bf16(bits);
}

static inline __attribute__((always_inline)) void store(const Task *task, size_t row, size_t column, float total) {
    RedwoodValue value = {.f = total * (1.0f / task->scales[row])};
    size_t index = row * task->p->outputs + column;
    if (task->p->output_dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)task->output + index * 4, &value.f, sizeof(value.f));
    } else {
        uint16_t encoded = task->p->output_dtype == REDWOOD_BF16 ?
            redwood_to_bf16(value.f) : redwood_to_fp16(value.f);
        memcpy((uint8_t *)task->output + index * 2, &encoded, sizeof(encoded));
    }
}

static int32x4_t multiply(int32x4_t sum, int8x16_t a, int8x16_t b) {
    sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    return vpadalq_s16(sum, vmull_s8(vget_high_s8(a), vget_high_s8(b)));
}

static RedwoodStatus project_neon(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = (p->outputs + task->columns - 1) / task->columns;
    size_t row = tile / tiles * 4;
    size_t rows = p->tokens - row < 4 ? p->tokens - row : 4;
    size_t first = tile % tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    const int8_t *x0 = task->input + row * p->width;
    const int8_t *x1 = rows > 1 ? x0 + p->width : x0;
    const int8_t *x2 = rows > 2 ? x1 + p->width : x0;
    const int8_t *x3 = rows > 3 ? x2 + p->width : x0;
    for (size_t column = first; column < end; column += 2) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t second = column + 1 < end ? column + 1 : column;
        const int8_t *w0 = task->weight + column * p->width;
        const int8_t *w1 = task->weight + second * p->width;
        float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
        float s20 = 0, s21 = 0, s30 = 0, s31 = 0;
        for (size_t k = 0; k < p->width; k += 32) {
            if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            int8x16_t b00 = vld1q_s8(w0 + k), b01 = vld1q_s8(w0 + k + 16);
            int8x16_t b10 = vld1q_s8(w1 + k), b11 = vld1q_s8(w1 + k + 16);
            float scale0 = weight_scale(task, column, k);
            float scale1 = weight_scale(task, second, k);
            int8x16_t a0 = vld1q_s8(x0 + k), a1 = vld1q_s8(x0 + k + 16);
            int32x4_t t0 = multiply(vdupq_n_s32(0), a0, b00);
            t0 = multiply(t0, a1, b01);
            s00 += (float)vaddvq_s32(t0) * scale0;
            int32x4_t t1 = multiply(vdupq_n_s32(0), a0, b10);
            t1 = multiply(t1, a1, b11);
            s01 += (float)vaddvq_s32(t1) * scale1;
            if (rows > 1) {
                int8x16_t a0 = vld1q_s8(x1 + k), a1 = vld1q_s8(x1 + k + 16);
                int32x4_t t0 = multiply(vdupq_n_s32(0), a0, b00);
                t0 = multiply(t0, a1, b01);
                s10 += (float)vaddvq_s32(t0) * scale0;
                int32x4_t t1 = multiply(vdupq_n_s32(0), a0, b10);
                t1 = multiply(t1, a1, b11);
                s11 += (float)vaddvq_s32(t1) * scale1;
            }
            if (rows > 2) {
                int8x16_t a0 = vld1q_s8(x2 + k), a1 = vld1q_s8(x2 + k + 16);
                int32x4_t t0 = multiply(vdupq_n_s32(0), a0, b00);
                t0 = multiply(t0, a1, b01);
                s20 += (float)vaddvq_s32(t0) * scale0;
                int32x4_t t1 = multiply(vdupq_n_s32(0), a0, b10);
                t1 = multiply(t1, a1, b11);
                s21 += (float)vaddvq_s32(t1) * scale1;
            }
            if (rows > 3) {
                int8x16_t a0 = vld1q_s8(x3 + k), a1 = vld1q_s8(x3 + k + 16);
                int32x4_t t0 = multiply(vdupq_n_s32(0), a0, b00);
                t0 = multiply(t0, a1, b01);
                s30 += (float)vaddvq_s32(t0) * scale0;
                int32x4_t t1 = multiply(vdupq_n_s32(0), a0, b10);
                t1 = multiply(t1, a1, b11);
                s31 += (float)vaddvq_s32(t1) * scale1;
            }
        }
        store(task, row + 0, column, s00);
        if (second != column) {
            store(task, row + 0, second, s01);
        }
        if (rows > 1) {
            store(task, row + 1, column, s10);
            if (second != column) {
                store(task, row + 1, second, s11);
            }
        }
        if (rows > 2) {
            store(task, row + 2, column, s20);
            if (second != column) {
                store(task, row + 2, second, s21);
            }
        }
        if (rows > 3) {
            store(task, row + 3, column, s30);
            if (second != column) {
                store(task, row + 3, second, s31);
            }
        }
    }
    return REDWOOD_OK;
}

DOTPROD static RedwoodStatus project_dotprod(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = (p->outputs + task->columns - 1) / task->columns;
    size_t row = tile / tiles * 4;
    size_t rows = p->tokens - row < 4 ? p->tokens - row : 4;
    size_t first = tile % tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    const int8_t *x0 = task->input + row * p->width;
    const int8_t *x1 = rows > 1 ? x0 + p->width : x0;
    const int8_t *x2 = rows > 2 ? x1 + p->width : x0;
    const int8_t *x3 = rows > 3 ? x2 + p->width : x0;
    for (size_t column = first; column < end; column += 2) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t second = column + 1 < end ? column + 1 : column;
        const int8_t *w0 = task->weight + column * p->width;
        const int8_t *w1 = task->weight + second * p->width;
        float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
        float s20 = 0, s21 = 0, s30 = 0, s31 = 0;
        for (size_t k = 0; k < p->width; k += 32) {
            if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            int8x16_t b00 = vld1q_s8(w0 + k), b01 = vld1q_s8(w0 + k + 16);
            int8x16_t b10 = vld1q_s8(w1 + k), b11 = vld1q_s8(w1 + k + 16);
            float scale0 = weight_scale(task, column, k);
            float scale1 = weight_scale(task, second, k);
            int8x16_t a0 = vld1q_s8(x0 + k), a1 = vld1q_s8(x0 + k + 16);
            int32x4_t t0 = dot_product(vdupq_n_s32(0), a0, b00);
            t0 = dot_product(t0, a1, b01);
            s00 += (float)vaddvq_s32(t0) * scale0;
            int32x4_t t1 = dot_product(vdupq_n_s32(0), a0, b10);
            t1 = dot_product(t1, a1, b11);
            s01 += (float)vaddvq_s32(t1) * scale1;
            if (rows > 1) {
                int8x16_t a0 = vld1q_s8(x1 + k), a1 = vld1q_s8(x1 + k + 16);
                int32x4_t t0 = dot_product(vdupq_n_s32(0), a0, b00);
                t0 = dot_product(t0, a1, b01);
                s10 += (float)vaddvq_s32(t0) * scale0;
                int32x4_t t1 = dot_product(vdupq_n_s32(0), a0, b10);
                t1 = dot_product(t1, a1, b11);
                s11 += (float)vaddvq_s32(t1) * scale1;
            }
            if (rows > 2) {
                int8x16_t a0 = vld1q_s8(x2 + k), a1 = vld1q_s8(x2 + k + 16);
                int32x4_t t0 = dot_product(vdupq_n_s32(0), a0, b00);
                t0 = dot_product(t0, a1, b01);
                s20 += (float)vaddvq_s32(t0) * scale0;
                int32x4_t t1 = dot_product(vdupq_n_s32(0), a0, b10);
                t1 = dot_product(t1, a1, b11);
                s21 += (float)vaddvq_s32(t1) * scale1;
            }
            if (rows > 3) {
                int8x16_t a0 = vld1q_s8(x3 + k), a1 = vld1q_s8(x3 + k + 16);
                int32x4_t t0 = dot_product(vdupq_n_s32(0), a0, b00);
                t0 = dot_product(t0, a1, b01);
                s30 += (float)vaddvq_s32(t0) * scale0;
                int32x4_t t1 = dot_product(vdupq_n_s32(0), a0, b10);
                t1 = dot_product(t1, a1, b11);
                s31 += (float)vaddvq_s32(t1) * scale1;
            }
        }
        store(task, row + 0, column, s00);
        if (second != column) {
            store(task, row + 0, second, s01);
        }
        if (rows > 1) {
            store(task, row + 1, column, s10);
            if (second != column) {
                store(task, row + 1, second, s11);
            }
        }
        if (rows > 2) {
            store(task, row + 2, column, s20);
            if (second != column) {
                store(task, row + 2, second, s21);
            }
        }
        if (rows > 3) {
            store(task, row + 3, column, s30);
            if (second != column) {
                store(task, row + 3, second, s31);
            }
        }
    }
    return REDWOOD_OK;
}

DOTPROD static RedwoodStatus project_decode(void *opaque, size_t tile, size_t worker) {
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t first = tile * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    const size_t width = p->width;
    if (width % 128) {
        return project_dotprod(opaque, tile, worker);
    }
    const int8_t *scales = task->weight + p->outputs * width;
    for (size_t column = first; column < end; column += 4) {
        float32x4_t total = vdupq_n_f32(0);
        for (size_t k = 0; k < width; k += 128) {
            if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t offset = column * width + k;
            /* Transpose four columns of BF16 scales into one vector per group. */
            uint16x4_t bits[4];
            for (size_t c = 0; c < 4; ++c) {
                memcpy(&bits[c], scales + (offset + c * width) / 16, sizeof(bits[c]));
            }
            uint16x8x2_t pairs = vzipq_u16(vcombine_u16(bits[0], bits[1]), vcombine_u16(bits[2], bits[3]));
            uint16x8x2_t groups = vzipq_u16(pairs.val[0], pairs.val[1]);
            uint16x4_t scale[4] = {
                vget_low_u16(groups.val[0]), vget_high_u16(groups.val[0]),
                vget_low_u16(groups.val[1]), vget_high_u16(groups.val[1]),
            };
            for (size_t i = 0; i < 4; ++i) {
                int8x16_t a = vld1q_s8(task->input + k + 32 * i);
                int8x16_t b = vld1q_s8(task->input + k + 32 * i + 16);
                int32x4_t dots[4];
                for (size_t c = 0; c < 4; ++c) {
                    const int8_t *w = task->weight + offset + c * width + 32 * i;
                    dots[c] = dot_product(vdupq_n_s32(0), a, vld1q_s8(w));
                    dots[c] = dot_product(dots[c], b, vld1q_s8(w + 16));
                }
                int32x4_t sums = vpaddq_s32(vpaddq_s32(dots[0], dots[1]), vpaddq_s32(dots[2], dots[3]));
                total = vfmaq_f32(total, vcvtq_f32_s32(sums), vreinterpretq_f32_u32(vshll_n_u16(scale[i], 16)));
            }
        }
        for (size_t c = 0; c < 4; ++c) {
            store(task, 0, column + c, total[c]);
        }
    }
    return REDWOOD_OK;
}

static inline void load_pair(const int8_t *a, size_t stride, int8x16_t pair[4]) {
    for (size_t k = 0; k < 2; ++k) {
        int64x2_t x = vreinterpretq_s64_s8(vld1q_s8(a + k * 16));
        int64x2_t y = vreinterpretq_s64_s8(vld1q_s8(a + stride + k * 16));
        pair[k * 2] = vreinterpretq_s8_s64(vzip1q_s64(x, y));
        pair[k * 2 + 1] = vreinterpretq_s8_s64(vzip2q_s64(x, y));
    }
}

I8MM static RedwoodStatus project_i8mm(void *opaque, size_t tile, size_t worker) {
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = (p->outputs + task->columns - 1) / task->columns;
    size_t row = tile / tiles * 8;
    size_t first = tile % tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    if (p->tokens - row < 8 || (end - first) % 4) {
        for (size_t r = row; r < p->tokens && r < row + 8; r += 4) {
            RedwoodStatus status = project_dotprod(opaque, r / 4 * tiles + tile % tiles, worker);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return REDWOOD_OK;
    }
    // Reuse SMMLA row pairs across columns, limiting the packed tile to 32 KiB.
    enum { MAX_WIDTH = 4096 };
    int8x16_t packed[MAX_WIDTH / 32][4][4];
    if (p->width <= MAX_WIDTH) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t k = 0; k < p->width; k += 32) {
            for (size_t r = 0; r < 4; ++r) {
                load_pair(task->input + (row + r * 2) * p->width + k, p->width, packed[k / 32][r]);
            }
        }
    }
    for (size_t column = first; column < end; column += 4) {
        float32x4_t totals[4][2] = {0};
        for (size_t k = 0; k < p->width; k += 32) {
            if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            int8x16_t weights[2][4];
            float32x4_t scales[2];
            for (size_t c = 0; c < 2; ++c) {
                size_t col = column + c * 2;
                load_pair(task->weight + col * p->width + k, p->width, weights[c]);
                float32x2_t pair = {weight_scale(task, col, k), weight_scale(task, col + 1, k)};
                scales[c] = vcombine_f32(pair, pair);
            }
            for (size_t r = 0; r < 4; ++r) {
                int8x16_t local[4];
                const int8x16_t *input;
                if (p->width <= MAX_WIDTH) {
                    input = packed[k / 32][r];
                } else {
                    load_pair(task->input + (row + r * 2) * p->width + k, p->width, local);
                    input = local;
                }
                for (size_t c = 0; c < 2; ++c) {
                    int32x4_t dot = vdupq_n_s32(0);
                    for (size_t j = 0; j < 4; ++j) {
                        dot = matrix_product(dot, input[j], weights[c][j]);
                    }
                    totals[r][c] = vfmaq_f32(totals[r][c], vcvtq_f32_s32(dot), scales[c]);
                }
            }
        }
        for (size_t r = 0; r < 8; ++r) {
            for (size_t c = 0; c < 4; ++c) {
                store(task, row + r, column + c, totals[r / 2][c / 2][2 * (r % 2) + c % 2]);
            }
        }
    }
    return REDWOOD_OK;
}

#if defined(__APPLE__)
static void (*sgemm)(int, int, int, int, int, int, float, const float *, int,
                     const float *, int, float, float *, int);
static unsigned (*get_threading)(void);
static int (*set_threading)(unsigned);

static void load_blas(void) {
    void *library = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                           RTLD_LOCAL | RTLD_LAZY);
    if (library) {
        void *multiply = dlsym(library, "cblas_sgemm$NEWLAPACK");
        void *get = dlsym(library, "BLASGetThreading");
        void *set = dlsym(library, "BLASSetThreading");
        if (multiply && get && set) {
            memcpy(&sgemm, &multiply, sizeof(sgemm));
            memcpy(&get_threading, &get, sizeof(get_threading));
            memcpy(&set_threading, &set, sizeof(set_threading));
        } else {
            dlclose(library);
        }
    }
}

static uint16x4_t to_bf16(float32x4_t values) {
    uint32x4_t bits = vreinterpretq_u32_f32(values);
    uint32x4_t odd = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    uint32x4_t rounded = vaddq_u32(vaddq_u32(bits, vdupq_n_u32(0x7fff)), odd);
    uint32x4_t quiet = vorrq_u32(bits, vdupq_n_u32(0x400000));
    return vshrn_n_u32(vbslq_u32(vceqq_f32(values, values), rounded, quiet), 16);
}

typedef struct {
    const Task *task;
    float *input;
    size_t row, rows, columns;
} Panel;

static RedwoodStatus expand_input(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Panel *panel = opaque;
    const Task *task = panel->task;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t width = task->p->width;
    size_t start = tile * 16;
    size_t end = panel->rows - start < 16 ? panel->rows : start + 16;
    for (size_t i = start * width; i < end * width; ++i) {
        panel->input[i] = task->input[panel->row * width + i];
    }
    return REDWOOD_OK;
}

static RedwoodStatus prefill_columns(void *opaque, size_t tile, size_t worker) {
    const Panel *panel = opaque;
    const Task *task = panel->task;
    const Parameters *p = task->p;
    size_t row = panel->row, rows = panel->rows;
    size_t col = tile * panel->columns;
    size_t cols = p->outputs - col < panel->columns ? p->outputs - col : panel->columns;
    float *input = panel->input;
    float *weights = input + rows * p->width + worker * panel->columns * (p->width + rows);
    float *totals = weights + panel->columns * p->width;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }

    // INT8 times a BF16 scale fits exactly in the FP32 significand.
    for (size_t c = 0; c < cols; ++c) {
        for (size_t k = 0; k < p->width; k += 32) {
            float scale = weight_scale(task, col + c, k);
            const int8_t *w = task->weight + (col + c) * p->width + k;
            float *dst = weights + c * p->width + k;
            for (size_t j = 0; j < 32; j += 8) {
                int16x8_t values = vmovl_s8(vld1_s8(w + j));
                float32x4_t lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(values)));
                float32x4_t hi = vcvtq_f32_s32(vmovl_high_s16(values));
                vst1q_f32(dst + j, vmulq_n_f32(lo, scale));
                vst1q_f32(dst + j + 4, vmulq_n_f32(hi, scale));
            }
        }
    }
    sgemm(101, 111, 112, (int)rows, (int)cols, (int)p->width, 1.0f,
          input, (int)p->width, weights, (int)p->width, 0.0f, totals, (int)cols);
    for (size_t r = 0; r < rows; ++r) {
        float scale = 1.0f / task->scales[row + r];
        size_t offset = (row + r) * p->outputs + col;
        size_t c = 0;
        if (p->output_dtype == REDWOOD_BF16) {
            uint8_t *dst = (uint8_t *)task->output + offset * sizeof(uint16_t);
            for (; c + 4 <= cols; c += 4) {
                float32x4_t values = vmulq_n_f32(vld1q_f32(totals + r * cols + c), scale);
                uint16x4_t encoded = to_bf16(values);
                memcpy(dst + c * sizeof(uint16_t), &encoded, sizeof(encoded));
            }
        } else if (p->output_dtype == REDWOOD_FP32) {
            uint8_t *dst = (uint8_t *)task->output + offset * sizeof(float);
            for (; c + 4 <= cols; c += 4) {
                float32x4_t values = vmulq_n_f32(vld1q_f32(totals + r * cols + c), scale);
                memcpy(dst + c * sizeof(float), &values, sizeof(values));
            }
        }
        for (; c < cols; ++c) {
            store(task, row + r, col + c, totals[r * cols + c]);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus project_blas(void *opaque, size_t tile, size_t worker) {
    unsigned previous = get_threading();
    if (previous != 1 && set_threading(1) != 0) {
        return REDWOOD_ERROR;
    }
    RedwoodStatus status = prefill_columns(opaque, tile, worker);
    if (previous != 1) {
        set_threading(previous);
    }
    return status;
}

static RedwoodStatus prefill(const Task *task, float *input, size_t step, size_t columns) {
    const Parameters *p = task->p;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    for (size_t row = 0; row < p->tokens; row += step) {
        size_t rows = p->tokens - row < step ? p->tokens - row : step;
        Panel panel = {task, input, row, rows, columns};
        if (pool->worker_count == 1) {
            for (size_t i = 0; i < rows * p->width; ++i) {
                input[i] = task->input[row * p->width + i];
            }
            for (size_t col = 0; col < p->outputs; col += columns) {
                RedwoodStatus status = prefill_columns(&panel, col / columns, 0);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
            continue;
        }
        RedwoodStatus status = pool->run(pool->context, (rows + 15) / 16, expand_input, &panel);
        if (status != REDWOOD_OK) {
            return status;
        }
        status = pool->run(pool->context, (p->outputs + columns - 1) / columns, project_blas, &panel);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}
#endif

REDWOOD_KERNEL RedwoodStatus redwood_neon_group_int8(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    size_t workers = context->thread_pool->worker_count;
    if (!workers) {
        return REDWOOD_ERROR;
    }
    size_t task_factor = p->tokens >= 4 ? 1 : 4;
    if (workers > 1 && p->tokens == 1) {
        task_factor = 1;
    }
    size_t columns = p->outputs / workers / task_factor;
    columns = columns / 4 * 4;
    if (columns < 16) {
        columns = 16;
    }
    if (workers > 1 && p->tokens >= 128 && columns < 256) {
        columns = 256;
    }
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, columns, context};
#if defined(__APPLE__)
    if (workers <= 12 && scratch && prefill_bytes(p)) {
        static pthread_once_t once = PTHREAD_ONCE_INIT;
        pthread_once(&once, load_blas);
        if (sgemm && workers == 1) {
            unsigned previous = get_threading();
            if (previous == 1 || set_threading(1) == 0) {
                RedwoodStatus status = prefill(&task, scratch, panel_rows(p), PANEL_COLUMNS);
                if (previous != 1) {
                    set_threading(previous);
                }
                return status;
            }
        } else if (sgemm && p->output_dtype == REDWOOD_FP32) {
            // Share expanded activations and reserve private weights and sums per worker.
            size_t capacity = prefill_bytes(p) / sizeof(float);
            size_t tile = workers <= 4 && p->tokens >= 512 ? 128 : 64;
            size_t total_columns = workers * tile;
            if (total_columns * p->width < capacity) {
                size_t rows = (capacity - total_columns * p->width) / (p->width + total_columns);
                if (rows >= (workers <= 4 ? 96 : 256)) {
                    return prefill(&task, scratch, rows, tile);
                }
            }
        }
    }
#endif
    size_t rows = p->tokens / 4 + (p->tokens % 4 != 0);
    size_t tiles = p->outputs / columns + (p->outputs % columns != 0);
    unsigned available = features();
    RedwoodTask project = project_neon;
    if ((available & 6) == 6 && p->tokens >= 8) {
        rows = p->tokens / 8 + (p->tokens % 8 != 0);
        project = project_i8mm;
    } else if (available & 2) {
        project = p->tokens == 1 && p->outputs % 4 == 0 ? project_decode : project_dotprod;
    }
    if (p->width <= 65536 / (p->tokens * p->outputs)) {
        task.columns = p->outputs;
        for (size_t tile = 0; tile < rows; ++tile) {
            RedwoodStatus status = project(&task, tile, 0);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return REDWOOD_OK;
    }
    return context->thread_pool->run(context->thread_pool->context, rows * tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_group_int8_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _group_int8_linear as _bind, _storage_shape\n"
           "def bind(context):\n"
           "    weight = context.inputs['weight']\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('projection requires a complete packed weight matrix')\n"
           "    source = context.inputs['x']\n"
           "    width = source.shape[-1].value if source.shape else None\n"
           "    if width is None or width <= 0 or width % 32:\n"
           "        raise ValueError('group INT8 projection requires a fixed positive width divisible by 32')\n"
           "    return _bind(context)\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_group_int8_parameters(void) {
    static const RedwoodParameter fields[] = {{"tokens", "size_t", offsetof(Parameters, tokens), NULL},
                                              {"width", "size_t", offsetof(Parameters, width), NULL},
                                              {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
                                              {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}};
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_group_int8_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
