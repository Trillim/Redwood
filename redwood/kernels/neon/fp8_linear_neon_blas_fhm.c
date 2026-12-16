#include "common.h"
#include <arm_neon.h>
#include <float.h>

#if defined(__apple_build_version__) && __clang_major__ <= 17
/* Older Apple assemblers discard feature directives when compiling assembly text. */
__asm__(
    ".irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
    ".set redwood_fhm_v\\reg,\\reg\n"
    ".endr\n"
);
#define FHM
static inline float32x4_t fhm_low(float32x4_t sum, float16x8_t a, float16x8_t b) {
    __asm__ volatile(".inst 0x4e20ec00 | redwood_fhm_%0 | (redwood_fhm_%1 << 5) | (redwood_fhm_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
static inline float32x4_t fhm_high(float32x4_t sum, float16x8_t a, float16x8_t b) {
    __asm__ volatile(".inst 0x6e20cc00 | redwood_fhm_%0 | (redwood_fhm_%1 << 5) | (redwood_fhm_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
#else
/* Function targets disappear before the builder's separate assembly step. */
__asm__(".arch_extension fp16fml");
#if defined(__clang__)
#define FHM __attribute__((target("fp16fml")))
#else
#define FHM __attribute__((target("+fp16fml")))
#endif
FHM static inline float32x4_t fhm_low(float32x4_t sum, float16x8_t a, float16x8_t b) {
    return vfmlalq_low_f16(sum, a, b);
}
FHM static inline float32x4_t fhm_high(float32x4_t sum, float16x8_t a, float16x8_t b) {
    return vfmlalq_high_f16(sum, a, b);
}
#endif

#define MAX_FHM_WIDTH 8192
#define SCALE_BLOCK 128
#define DIRECT_COLUMNS 32
#define BLAS_COLUMNS 64
#define BLAS_DEPTH 512
#define BLAS_ROWS 256
#define BLAS_LANES 32

typedef struct {
    size_t tokens;
    size_t width;
    size_t outputs;
    uint32_t input_dtype;
    uint32_t output_dtype;
} Parameters;

typedef struct {
    const void *input;
    const uint8_t *weight;
    const uint8_t *scales;
    void *output;
    const Parameters *p;
    const RedwoodKernelContext *context;
    size_t scale_columns;
    float *scratch;
    size_t rows;
    size_t columns;
    const float16_t *scaled;
} Task;

static size_t ceil_div(size_t count, size_t block) {
    return count / block + (count % block != 0);
}

static bool blas_shape(const Parameters *p) {
    return p->tokens >= 16 && p->width >= 128 && p->width <= INT32_MAX &&
        p->outputs >= BLAS_COLUMNS && p->outputs <= INT32_MAX;
}

static size_t workspace(size_t rows, size_t columns) {
    return (rows + columns) * BLAS_DEPTH + rows * columns;
}

static size_t scratch_floats(const Parameters *p) {
    size_t tiles = ceil_div(p->tokens, BLAS_ROWS) * ceil_div(p->outputs, BLAS_COLUMNS);
    return (tiles < BLAS_LANES ? tiles : BLAS_LANES) * workspace(BLAS_ROWS, BLAS_COLUMNS);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (p->input_dtype != REDWOOD_BF16 || !redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    if (p->tokens == 0 || p->outputs == 0) {
        return REDWOOD_OK;
    }
    size_t input_size = redwood_itemsize(p->input_dtype);
    size_t output_size = redwood_itemsize(p->output_dtype);
    if ((p->width != 0 && p->tokens > SIZE_MAX / input_size / p->width) ||
        p->tokens > SIZE_MAX / output_size / p->outputs ||
        !redwood_packed_payload_size(p->outputs, p->width, REDWOOD_FP8_E4M3, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width * input_size;
    outputs[0] = p->tokens * p->outputs * output_size;
    if (blas_shape(p)) {
        *scratch = scratch_floats(p) * sizeof(float);
    }
    return REDWOOD_OK;
}

typedef struct {
    float32x4_t v0, v1, v2, v3;
} Values16;

static inline Values16 load_activation(const void *input, size_t index) {
    const uint8_t *values = (const uint8_t *)input + index * sizeof(uint16_t);
    uint16x8_t low = vreinterpretq_u16_u8(vld1q_u8(values));
    uint16x8_t high = vreinterpretq_u16_u8(vld1q_u8(values + 16));
    return (Values16){vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(low), 16)),
                      vreinterpretq_f32_u32(vshll_high_n_u16(low, 16)),
                      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(high), 16)),
                      vreinterpretq_f32_u32(vshll_high_n_u16(high, 16))};
}

static inline float16x8x2_t decode_weight(const uint8_t *weight) {
    uint8x16_t code = vld1q_u8(weight);
    /* E4M3 values divided by 256 fit FP16 exactly, including subnormals.
       Both 0x7f and 0xff represent NaN. */
    uint8x16_t magnitude = vandq_u8(code, vdupq_n_u8(127));
    uint8x16_t low = vshlq_n_u8(code, 7);
    uint8x16_t high = vsriq_n_u8(code, magnitude, 1);
    high = vorrq_u8(high, vceqq_u8(magnitude, vdupq_n_u8(127)));
    float16x8_t first = vreinterpretq_f16_u8(vzip1q_u8(low, high));
    float16x8_t last = vreinterpretq_f16_u8(vzip2q_u8(low, high));
    return (float16x8x2_t){{first, last}};
}

static inline Values16 load_weight(const uint8_t *weight, float32x4_t scale) {
    float16x8x2_t w = decode_weight(weight);
    float16x8_t first = w.val[0], last = w.val[1];
    return (Values16){vmulq_f32(vcvt_f32_f16(vget_low_f16(first)), scale),
                      vmulq_f32(vcvt_high_f32_f16(first), scale),
                      vmulq_f32(vcvt_f32_f16(vget_low_f16(last)), scale),
                      vmulq_f32(vcvt_high_f32_f16(last), scale)};
}

static inline float weight_scale(const Task *task, size_t output, size_t depth) {
    size_t index = output / SCALE_BLOCK * task->scale_columns + depth / SCALE_BLOCK;
    float scale;
    memcpy(&scale, task->scales + index * sizeof(scale), sizeof(scale));
    return scale;
}

static inline bool cancelled(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}

static inline void store_output(void *output, size_t index, uint32_t dtype, float value) {
    if (dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)output + index * sizeof(value), &value, sizeof(value));
    } else {
        uint16_t bits = dtype == REDWOOD_BF16 ? redwood_to_bf16(value) : redwood_to_fp16(value);
        memcpy((uint8_t *)output + index * sizeof(bits), &bits, sizeof(bits));
    }
}

static RedwoodStatus direct(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t columns = ceil_div(p->outputs, DIRECT_COLUMNS);
    size_t row = tile / columns;
    size_t first = tile % columns * DIRECT_COLUMNS;
    size_t last = p->outputs - first < DIRECT_COLUMNS ? p->outputs : first + DIRECT_COLUMNS;
    size_t input = row * p->width;
    size_t column = first;
    /* Four neighboring rows of the weight matrix share one scale per depth block. */
    if (p->tokens == 1 && p->width % SCALE_BLOCK == 0) {
        for (; last - column >= 4; column += 4) {
            Values16 sums[4] = {0};
            for (size_t k = 0; k < p->width; k += SCALE_BLOCK) {
                if ((k & 2047) == 0 && cancelled(task)) {
                    return REDWOOD_CANCELLED;
                }
                float scale = weight_scale(task, column, k);
                if (!(fabsf(scale) <= FLT_MAX / 256.0f)) {
                    goto remainder;
                }
                float32x4_t multiplier = vdupq_n_f32(scale * 256.0f);
                for (size_t j = 0; j < SCALE_BLOCK; j += 16) {
                    Values16 x = load_activation(task->input, k + j);
                    for (size_t c = 0; c < 4; ++c) {
                        Values16 w = load_weight(task->weight + (column + c) * p->width + k + j, multiplier);
                        sums[c].v0 = vfmaq_f32(sums[c].v0, w.v0, x.v0);
                        sums[c].v1 = vfmaq_f32(sums[c].v1, w.v1, x.v1);
                        sums[c].v2 = vfmaq_f32(sums[c].v2, w.v2, x.v2);
                        sums[c].v3 = vfmaq_f32(sums[c].v3, w.v3, x.v3);
                    }
                }
            }
            for (size_t c = 0; c < 4; ++c) {
                Values16 sum = sums[c];
                float value = vaddvq_f32(vaddq_f32(vaddq_f32(sum.v0, sum.v1), vaddq_f32(sum.v2, sum.v3)));
                store_output(task->output, column + c, p->output_dtype, value);
            }
        }
    }
remainder:
    for (; column < last; ++column) {
        if (cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        const uint8_t *weights = task->weight + column * p->width;
        Values16 sum = {0};
        size_t k = 0;
        for (size_t block = 0; block < task->scale_columns; ++block) {
            if ((block & 15) == 15 && cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            float scale = weight_scale(task, column, k);
            size_t end = p->width - k < SCALE_BLOCK ? p->width : k + SCALE_BLOCK;
            size_t vector_end = fabsf(scale) <= FLT_MAX / 256.0f ? end : k;
            float32x4_t vector_scale = vdupq_n_f32(scale * 256.0f);
            for (; vector_end - k >= 16; k += 16) {
                Values16 x = load_activation(task->input, input + k);
                Values16 w = load_weight(weights + k, vector_scale);
                sum.v0 = vfmaq_f32(sum.v0, w.v0, x.v0);
                sum.v1 = vfmaq_f32(sum.v1, w.v1, x.v1);
                sum.v2 = vfmaq_f32(sum.v2, w.v2, x.v2);
                sum.v3 = vfmaq_f32(sum.v3, w.v3, x.v3);
            }
            float tail = 0.0f;
            for (; k < end; ++k) {
                float w = redwood_fp8_e4m3(weights[k]) * scale;
                tail = fmaf(w, redwood_load(task->input, input + k, REDWOOD_BF16).f, tail);
            }
            sum.v0 = vsetq_lane_f32(vgetq_lane_f32(sum.v0, 0) + tail, sum.v0, 0);
        }
        float result = vaddvq_f32(vaddq_f32(vaddq_f32(sum.v0, sum.v1), vaddq_f32(sum.v2, sum.v3)));
        store_output(task->output, row * p->outputs + column, p->output_dtype, result);
    }
    return REDWOOD_OK;
}

static bool default_fpcr(void) {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return fpcr == 0;
}

FHM static RedwoodStatus project_fhm(void *opaque, size_t tile, size_t worker) {
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t first = tile * DIRECT_COLUMNS;
    if (p->outputs - first < DIRECT_COLUMNS || !default_fpcr()) {
        return direct(opaque, tile, worker);
    }
    for (size_t column = first; column < first + DIRECT_COLUMNS; column += 2) {
        float32x4_t sums[2] = {0};
        for (size_t k = 0; k < p->width; k += SCALE_BLOCK) {
            if ((k & 1023) == 0 && cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            float scale = weight_scale(task, column, k);
            /* Keep the scaled weights and products in the normal FP32 range. */
            if (scale != 0 && !(fabsf(scale) >= 0x1p-48f && fabsf(scale) <= 0x1p48f)) {
                return direct(opaque, tile, worker);
            }
            float32x4_t low[2] = {0}, high[2] = {0};
            for (size_t j = 0; j < SCALE_BLOCK; j += 16) {
                float16x8_t a = vld1q_f16(task->scaled + k + j);
                float16x8_t b = vld1q_f16(task->scaled + k + j + 8);
                for (size_t c = 0; c < 2; ++c) {
                    float16x8x2_t w = decode_weight(task->weight + (column + c) * p->width + k + j);
                    low[c] = fhm_low(low[c], a, w.val[0]);
                    high[c] = fhm_high(high[c], a, w.val[0]);
                    low[c] = fhm_low(low[c], b, w.val[1]);
                    high[c] = fhm_high(high[c], b, w.val[1]);
                }
            }
            for (size_t c = 0; c < 2; ++c) {
                sums[c] = vfmaq_n_f32(sums[c], vaddq_f32(low[c], high[c]), scale);
            }
        }
        for (size_t c = 0; c < 2; ++c) {
            store_output(task->output, column + c, p->output_dtype, vaddvq_f32(sums[c]));
        }
    }
    return REDWOOD_OK;
}

static __attribute__((noinline)) RedwoodStatus run_decode(Task *task, size_t tiles) {
    /* Compensate for the exponent bias in decode_weight once per activation.
       Only use FP16 when every scaled input is finite and round-trips exactly. */
    float16_t scaled[MAX_FHM_WIDTH];
    uint32x4_t exact = vdupq_n_u32(UINT32_MAX);
    for (size_t k = 0; k < task->p->width; k += 8) {
        if ((k & 1023) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        const uint8_t *input = (const uint8_t *)task->input + k * sizeof(uint16_t);
        uint16x8_t bits = vreinterpretq_u16_u8(vld1q_u8(input));
        float32x4_t low = vmulq_n_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16)), 256);
        float32x4_t high = vmulq_n_f32(vreinterpretq_f32_u32(vshll_high_n_u16(bits, 16)), 256);
        float16x8_t half = vcvt_high_f16_f32(vcvt_f16_f32(low), high);
        exact = vandq_u32(exact, vceqq_f32(low, vcvt_f32_f16(vget_low_f16(half))));
        exact = vandq_u32(exact, vceqq_f32(high, vcvt_high_f32_f16(half)));
        float32x4_t magnitude = vmaxq_f32(vabsq_f32(low), vabsq_f32(high));
        exact = vandq_u32(exact, vcleq_f32(magnitude, vdupq_n_f32(65504.0f)));
        vst1q_f16(scaled + k, half);
    }
    const RedwoodThreadPool *pool = task->context->thread_pool;
    task->scaled = scaled;
    RedwoodTask project = vminvq_u32(exact) ? project_fhm : direct;
    return tiles == 1 ? project(task, 0, 0) : pool->run(pool->context, tiles, project, task);
}

static void pack_weights(const Task *task, size_t first_column, size_t columns,
                         size_t first_depth, size_t depth, float *target) {
    const Parameters *p = task->p;
    for (size_t column = 0; column < columns; ++column) {
        size_t output = first_column + column;
        const uint8_t *weights = task->weight + output * p->width + first_depth;
        float *row = target + column * depth;
        size_t k = 0;
        while (k < depth) {
            float scale = weight_scale(task, output, first_depth + k);
            size_t end = depth - k < SCALE_BLOCK ? depth : k + SCALE_BLOCK;
            size_t vector_end = fabsf(scale) <= FLT_MAX / 256.0f ? end : k;
            float32x4_t vector_scale = vdupq_n_f32(scale * 256.0f);
            for (; vector_end - k >= 16; k += 16) {
                Values16 w = load_weight(weights + k, vector_scale);
                vst1q_f32(row + k, w.v0);
                vst1q_f32(row + k + 4, w.v1);
                vst1q_f32(row + k + 8, w.v2);
                vst1q_f32(row + k + 12, w.v3);
            }
            for (; k < end; ++k) {
                row[k] = redwood_fp8_e4m3(weights[k]) * scale;
            }
        }
    }
}

static void pack_activations(const Task *task, size_t first_row, size_t rows,
                             size_t first_depth, size_t depth, float *target) {
    const Parameters *p = task->p;
    for (size_t row = 0; row < rows; ++row) {
        size_t input = (first_row + row) * p->width + first_depth;
        float *values = target + row * depth;
        size_t k = 0;
        for (; depth - k >= 16; k += 16) {
            Values16 x = load_activation(task->input, input + k);
            vst1q_f32(values + k, x.v0);
            vst1q_f32(values + k + 4, x.v1);
            vst1q_f32(values + k + 8, x.v2);
            vst1q_f32(values + k + 12, x.v3);
        }
        for (; k < depth; ++k) {
            values[k] = redwood_load(task->input, input + k, p->input_dtype).f;
        }
    }
}

static RedwoodStatus project_blas(const Task *task, size_t tile, size_t worker) {
    const RedwoodBlas *blas = redwood_blas(task->context);
    const Parameters *p = task->p;
    size_t column_tiles = ceil_div(p->outputs, task->columns);
    size_t tiles = ceil_div(p->tokens, task->rows) * column_tiles;
    /* When workers outnumber buffers, each pool task owns a buffer and
       walks its share of the tiles. Otherwise workers can claim tiles freely. */
    size_t workers = task->context->thread_pool->worker_count;
    size_t lane = workers > BLAS_LANES || workers > tiles ? tile : worker;
    size_t stride = workers > BLAS_LANES ? BLAS_LANES : tiles;
    float *a_pack = task->scratch + lane * workspace(task->rows, task->columns);
    float *b_pack = a_pack + task->rows * BLAS_DEPTH;
    float *c_pack = b_pack + task->columns * BLAS_DEPTH;
    for (; tile < tiles; tile += stride) {
        size_t row = tile / column_tiles * task->rows;
        size_t column = tile % column_tiles * task->columns;
        size_t rows = p->tokens - row < task->rows ? p->tokens - row : task->rows;
        size_t columns = p->outputs - column < task->columns ? p->outputs - column : task->columns;
        size_t output = row * p->outputs + column;
        bool direct_output = p->output_dtype == REDWOOD_FP32;
        float *c = direct_output ? (float *)task->output + output : c_pack;
        int ldc = direct_output ? (int)p->outputs : (int)columns;
        for (size_t k = 0; k < p->width; k += BLAS_DEPTH) {
            if (cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            size_t depth = p->width - k < BLAS_DEPTH ? p->width - k : BLAS_DEPTH;
            pack_activations(task, row, rows, k, depth, a_pack);
            pack_weights(task, column, columns, k, depth, b_pack);
            if (cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            blas->sgemm(101, 111, 112, (int)rows, (int)columns, (int)depth, 1.0f,
                        a_pack, (int)depth, b_pack, (int)depth, k == 0 ? 0.0f : 1.0f, c, ldc);
        }
        if (!direct_output) {
            for (size_t r = 0; r < rows; ++r) {
                for (size_t col = 0; col < columns; ++col) {
                    store_output(task->output, output + r * p->outputs + col, p->output_dtype,
                                 c_pack[r * columns + col]);
                }
            }
        }
    }
    return cancelled(task) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus blas_task(void *opaque, size_t tile, size_t worker) {
    const Task *task = opaque;
    const RedwoodBlas *blas = redwood_blas(task->context);
    unsigned previous = blas->get_threading();
    if (previous != 1 && blas->set_threading(1) != 0) {
        return REDWOOD_ERROR;
    }
    RedwoodStatus status = project_blas(task, tile, worker);
    if (previous != 1) {
        (void)blas->set_threading(previous);
    }
    return status;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_fp8_linear_blas_fhm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    if (!p->width) {
        size_t bytes = p->tokens * p->outputs * redwood_itemsize(p->output_dtype);
        for (size_t offset = 0; offset < bytes;) {
            if (context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = bytes - offset < 65536 ? bytes - offset : 65536;
            memset((uint8_t *)outputs[0] + offset, 0, count);
            offset += count;
        }
        return REDWOOD_OK;
    }
    const uint8_t *weight = inputs[1];
    Task task = {inputs[0], weight, weight + p->outputs * p->width, outputs[0], p,
                 context, ceil_div(p->width, SCALE_BLOCK), scratch, BLAS_ROWS, BLAS_COLUMNS, NULL};
    const RedwoodThreadPool *pool = context->thread_pool;
    const RedwoodBlas *blas = redwood_blas(context);
    if (blas_shape(p) && blas->get_threading && blas->set_threading) {
        /* Use larger panels when there is room for private buffers and enough
           tiles to keep all workers busy. */
        size_t workers = pool->worker_count;
        size_t space = scratch_floats(p);
        static const size_t panels[][2] = {{1024, 512}, {512, 512}, {512, 256}, {256, 256}, {256, 128}};
        for (size_t i = 0; i < sizeof(panels) / sizeof(panels[0]); ++i) {
            size_t rows = panels[i][0], columns = panels[i][1];
            if (workers <= space / workspace(rows, columns) &&
                ceil_div(p->tokens, rows) * ceil_div(p->outputs, columns) >= workers) {
                task.rows = rows;
                task.columns = columns;
                break;
            }
        }
        size_t tiles = ceil_div(p->tokens, task.rows) * ceil_div(p->outputs, task.columns);
        if (workers > BLAS_LANES && tiles > BLAS_LANES) {
            tiles = BLAS_LANES;
        }
        return pool->run(pool->context, tiles, blas_task, &task);
    }
    size_t count = p->tokens * ceil_div(p->outputs, DIRECT_COLUMNS);
    if (p->tokens == 1 && p->width <= MAX_FHM_WIDTH && p->width % SCALE_BLOCK == 0 &&
        p->outputs >= DIRECT_COLUMNS && default_fpcr()) {
        return run_decode(&task, count);
    }
    return count == 1 ? direct(&task, 0, 0) : pool->run(pool->context, count, direct, &task);
}

REDWOOD_KERNEL const char *redwood_neon_fp8_linear_blas_fhm_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "physical_inputs = ('x', 'weight')\n"
           "def bind(c):\n"
           "    x, weight = (c.inputs[name] for name in physical_inputs)\n"
           "    if x.dtype != 'bf16' or c.outputs[0].dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires BF16 activations and floating output')\n"
           "    if weight.dtype != 'fp8_e4m3' or _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete FP8 E4M3 matrix')\n"
           "    for tensor in (x, weight):\n"
           "        if tensor.strides and tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    values = _linear(c)\n"
           "    outputs, width = weight.shape\n"
           "    return dict(tokens=values['m'], width=width, outputs=outputs, input_dtype=values['a_dtype'], output_dtype=values['out_dtype'])\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased FP8 linear projection')\n"
           "    output = Linear(x, weight)\n"
           "    return (output if dtype is None else Cast(output, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_fp8_linear_blas_fhm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 64
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_fp8_linear_blas_fhm_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_FHM | REDWOOD_CAP_LIBM | REDWOOD_CAP_ACCELERATE
    };
    return &capabilities;
}
