#include "common.h"
#include <arm_neon.h>
#include <limits.h>
#include <stdatomic.h>

/* Encode SDOT explicitly because Redwood reassembles with baseline Arm flags. */
__asm__(
    ".irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
    ".set redwood_affine_dot_v\\reg,\\reg\n"
    ".endr\n"
);

static inline int32x4_t affine_dot(int32x4_t sum, int8x16_t a, int8x16_t b) {
    __asm__(".inst 0x4e809400 | redwood_affine_dot_%0 | (redwood_affine_dot_%1 << 5) | (redwood_affine_dot_%2 << 16)"
            : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}

enum {
    BLOCK = 64, PANEL = 131072, LANES = 32,
    GROUP_PANEL = 256 * 1024, GROUP_COLUMNS = 512,
    GROUP_WORK = GROUP_PANEL + PANEL + 64 * GROUP_COLUMNS,
    GROUP_LANES = (34 * 1024 * 1024) / sizeof(float) / GROUP_WORK,
    PACK_BYTES = 16 * 1024 * 1024
};

typedef struct {
    int8_t bytes[3][BLOCK];
    float scale, sum;
} Activation;

typedef struct {
    size_t tokens, routes, experts, n, k, x_routes, x_stride;
} Parameters;

static bool use_groups(const Parameters *p) {
    return p->experts && p->tokens * p->routes / p->experts >= 8 &&
           p->k <= 4096 && p->n >= 16 && p->x_stride == p->x_routes * p->k;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t banks = p->experts ? p->experts : 1;
    const size_t shape[] = {p->tokens, p->x_routes, p->k};
    const size_t strides[] = {p->x_stride, p->k, 1};
    size_t span;
    if (!p->k || p->k % 64 || !p->n || !p->routes || (!p->experts && p->routes != 1) ||
        (p->x_routes != 1 && p->x_routes != p->routes) ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        banks > SIZE_MAX / p->n / (p->k / 2) ||
        p->tokens > SIZE_MAX / p->routes / p->n / sizeof(float) ||
        p->tokens > SIZE_MAX / p->routes / sizeof(int64_t)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[1] = banks * p->n * (p->k / 2);
    inputs[2] = inputs[3] = banks * p->n * (p->k / 64) * sizeof(uint16_t);
    inputs[4] = p->experts ? p->tokens * p->routes * sizeof(int64_t) : inputs[0];
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    size_t rows = p->tokens * p->x_routes;
    size_t groups = p->k / BLOCK;
    size_t limit = PACK_BYTES / sizeof(Activation);
    *scratch = p->n < 16 ? 0 : (rows > limit / groups ? limit : rows * groups) * sizeof(Activation);
    if (!p->experts && p->tokens >= 16 && *scratch < LANES * PANEL * sizeof(float)) {
        *scratch = LANES * PANEL * sizeof(float);
    }
    if (use_groups(p)) {
        size_t elements = p->tokens * p->routes + 2 * p->experts + 1;
        size_t bytes = GROUP_LANES * GROUP_WORK * sizeof(float);
        if (elements > (SIZE_MAX - bytes) / sizeof(size_t)) {
            return REDWOOD_ERROR;
        }
        *scratch = bytes + elements * sizeof(size_t);
    }
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *x;
    const uint8_t *weight;
    const uint16_t *scales, *biases;
    const void *indices;
    float *output, *panel;
    size_t columns, tiles, first_row;
    Activation *packed;
    size_t *offsets, *slots, *order;
    atomic_size_t next_expert;
} Task;

static inline bool cancelled(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}

static inline float32x4x4_t unpack(
    uint8x16_t codes, float32x4_t scale, float32x4_t bias
) {
    uint16x8_t lo = vmovl_u8(vget_low_u8(codes));
    uint16x8_t hi = vmovl_high_u8(codes);
    return (float32x4x4_t){{
        vfmaq_f32(bias, scale, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)))),
        vfmaq_f32(bias, scale, vcvtq_f32_u32(vmovl_high_u16(lo))),
        vfmaq_f32(bias, scale, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)))),
        vfmaq_f32(bias, scale, vcvtq_f32_u32(vmovl_high_u16(hi)))
    }};
}

static inline float32x4x4_t decode(
    const uint8_t *weight, float32x4_t scale, float32x4_t bias
) {
    uint8x8_t packed = vld1_u8(weight);
    uint8x8x2_t split = vzip_u8(vand_u8(packed, vdup_n_u8(15)), vshr_n_u8(packed, 4));
    return unpack(vcombine_u8(split.val[0], split.val[1]), scale, bias);
}

static RedwoodStatus project(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    size_t slot = tile / task->tiles;
    size_t expert = p->experts ? (size_t)redwood_load(task->indices, slot, REDWOOD_INT64).i : 0;
    if (p->experts && expert >= p->experts) {
        return REDWOOD_ERROR;
    }
    size_t first = tile % task->tiles * task->columns;
    size_t end = p->n - first < task->columns ? p->n : first + task->columns;
    size_t row = slot / p->routes * p->x_stride + (slot % p->x_routes) * p->k;
    const float *x = task->x + row;
    for (size_t col = first; col < end; ++col) {
        size_t base = (expert * p->n + col) * (p->k / BLOCK);
        float32x4_t sum[4] = {0};
        for (size_t k = 0; k < p->k; k += BLOCK) {
            if ((k & 16383) == 0 && cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            size_t group = base + k / BLOCK;
            float32x4_t scale = vdupq_n_f32(redwood_bf16(task->scales[group]));
            float32x4_t bias = vdupq_n_f32(redwood_bf16(task->biases[group]));
            for (size_t i = 0; i < BLOCK; i += 16) {
                float32x4x4_t w = decode(task->weight + group * (BLOCK / 2) + i / 2, scale, bias);
                for (size_t lane = 0; lane < 4; ++lane) {
                    sum[lane] = vfmaq_f32(sum[lane], w.val[lane], vld1q_f32(x + k + i + lane * 4));
                }
            }
        }
        float32x4_t left = vaddq_f32(sum[0], sum[1]), right = vaddq_f32(sum[2], sum[3]);
        task->output[slot * p->n + col] = vaddvq_f32(vaddq_f32(left, right));
    }
    return REDWOOD_OK;
}

/* Split rounded activations into three signed bytes. A dot lane sums 16 products,
   so even 16 * 15 * (127 << 16) fits in an int32. */
static bool encode(const float *x, Activation *out) {
    float32x4_t maximum = vdupq_n_f32(0);
    for (size_t k = 0; k < BLOCK; k += 4) {
        maximum = vmaxq_f32(maximum, vabsq_f32(vld1q_f32(x + k)));
    }
    float peak = vmaxvq_f32(maximum);
    if (!isfinite(peak) || peak > 0x1p48f || (peak > 0 && peak < 0x1p-48f)) {
        return false;
    }
    float factor = peak ? (127 << 16) / peak : 1.0f;
    int32x4_t sum = vdupq_n_s32(0);
    /* Carry signed low and middle bytes into the next more significant byte. */
    int32x4_t adjust = vdupq_n_s32(0x8080);
    for (size_t k = 0; k < BLOCK; k += 32) {
        int8x16_t bytes[2][3];
        for (size_t i = 0; i < 2; ++i) {
            int16x8_t v[4];
            for (size_t j = 0; j < 4; ++j) {
                float32x4_t input = vld1q_f32(x + k + 16 * i + 4 * j);
                int32x4_t q = vcvtnq_s32_f32(vmulq_n_f32(input, factor));
                sum = vaddq_s32(sum, q);
                v[j] = vreinterpretq_s16_s32(veorq_s32(vaddq_s32(q, adjust), adjust));
            }
            int8x16_t lo = vreinterpretq_s8_s16(vuzp1q_s16(v[0], v[1]));
            int8x16_t hi = vreinterpretq_s8_s16(vuzp1q_s16(v[2], v[3]));
            bytes[i][0] = vuzp1q_s8(lo, hi);
            bytes[i][1] = vuzp2q_s8(lo, hi);
            lo = vreinterpretq_s8_s16(vuzp2q_s16(v[0], v[1]));
            hi = vreinterpretq_s8_s16(vuzp2q_s16(v[2], v[3]));
            bytes[i][2] = vuzp1q_s8(lo, hi);
        }
        for (size_t j = 0; j < 3; ++j) {
            vst1q_s8(out->bytes[j] + k, vuzp1q_s8(bytes[0][j], bytes[1][j]));
            vst1q_s8(out->bytes[j] + k + 16, vuzp2q_s8(bytes[0][j], bytes[1][j]));
        }
    }
    out->scale = 1.0f / factor;
    /* Each of the four dot lanes contributes one quarter of the affine bias. */
    out->sum = (float)vaddvq_s32(sum) * (0.25f * out->scale);
    return true;
}

static RedwoodStatus prepare(void *data, size_t index, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    size_t row = task->first_row + index;
    const float *x = task->x + row / p->x_routes * p->x_stride + row % p->x_routes * p->k;
    Activation *groups = task->packed + index * (p->k / BLOCK);
    for (size_t k = 0; k < p->k; k += BLOCK) {
        if ((k & 16383) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        if (!encode(x + k, groups + k / BLOCK)) {
            groups->scale = 0;
            return REDWOOD_OK;
        }
    }
    return REDWOOD_OK;
}

static inline float32x4_t accumulate(
    const Activation *x, const uint8_t *weight, float scale, float bias, float32x4_t sum
) {
    int32x4_t dots[3] = {0};
    for (size_t i = 0; i < BLOCK; i += 32) {
        uint8x16_t values = vld1q_u8(weight + i / 2);
        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(values, vdupq_n_u8(15)));
        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(values, 4));
        for (size_t j = 0; j < 3; ++j) {
            dots[j] = affine_dot(dots[j], lo, vld1q_s8(x->bytes[j] + i));
            dots[j] = affine_dot(dots[j], hi, vld1q_s8(x->bytes[j] + i + 16));
        }
    }
    int32x4_t top = vaddq_s32(dots[1], vshlq_n_s32(dots[2], 8));
    int32x4_t dot = vaddq_s32(dots[0], vshlq_n_s32(top, 8));
    sum = vfmaq_n_f32(sum, vcvtq_f32_s32(dot), scale * x->scale);
    return vfmaq_n_f32(sum, vdupq_n_f32(x->sum), bias);
}

static RedwoodStatus project_packed(void *data, size_t tile, size_t worker) {
    const Task *task = data;
    const Parameters *p = task->p;
    size_t slot = tile / task->tiles + task->first_row * (p->routes / p->x_routes);
    size_t expert = p->experts ? (size_t)redwood_load(task->indices, slot, REDWOOD_INT64).i : 0;
    if (p->experts && expert >= p->experts) {
        return REDWOOD_ERROR;
    }
    size_t first = tile % task->tiles * task->columns;
    size_t end = p->n - first < task->columns ? p->n : first + task->columns;
    size_t row = slot / (p->routes / p->x_routes) - task->first_row;
    size_t groups = p->k / BLOCK;
    const Activation *x = task->packed + row * groups;
    if (!x->scale) {
        return project(data, slot * task->tiles + tile % task->tiles, worker);
    }
    for (size_t col = first; col < end; ++col) {
        size_t base = (expert * p->n + col) * groups;
        float32x4_t sum = vdupq_n_f32(0);
        for (size_t g = 0; g < groups; ++g) {
            if ((g & 255) == 0 && (g || (col & 15) == 0) && cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            uint16_t scale = task->scales[base + g], bias = task->biases[base + g];
            /* Use direct FP32 arithmetic if rescaling could underflow or overflow. */
            unsigned magnitude = scale & 0x7fff;
            if ((magnitude && magnitude < 0x2800) || magnitude >= 0x5800 || (bias & 0x7fff) >= 0x5800) {
                return project(data, slot * task->tiles + tile % task->tiles, worker);
            }
            sum = accumulate(x + g, task->weight + (base + g) * (BLOCK / 2),
                             redwood_bf16(scale), redwood_bf16(bias), sum);
        }
        task->output[slot * p->n + col] = vaddvq_f32(sum);
    }
    return REDWOOD_OK;
}

static void expand_weights(
    const Task *task, float *panel, size_t first, size_t n, size_t k, size_t depth
) {
    const Parameters *p = task->p;
    for (size_t col = 0; col < n; ++col) {
        for (size_t d = 0; d < depth; d += BLOCK) {
            size_t group = (first + col) * (p->k / BLOCK) + (k + d) / BLOCK;
            float32x4_t scale = vdupq_n_f32(redwood_bf16(task->scales[group]));
            float32x4_t bias = vdupq_n_f32(redwood_bf16(task->biases[group]));
            for (size_t i = 0; i < BLOCK; i += 16) {
                float32x4x4_t w = decode(task->weight + group * (BLOCK / 2) + i / 2, scale, bias);
                vst1q_f32_x4(panel + col * depth + d + i, w);
            }
        }
    }
}

static RedwoodStatus group_routes(const Task *task) {
    const Parameters *p = task->p;
    size_t total = p->tokens * p->routes;
    for (size_t i = 0; i <= p->experts; ++i) {
        if ((i & 4095) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        task->offsets[i] = 0;
    }
    for (size_t i = 0; i < total; ++i) {
        if ((i & 4095) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        uint64_t expert = (uint64_t)redwood_load(task->indices, i, REDWOOD_INT64).i;
        if (expert >= p->experts) {
            return REDWOOD_ERROR;
        }
        ++task->offsets[expert];
    }
    for (size_t i = 1; i <= p->experts; ++i) {
        if ((i & 4095) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        task->offsets[i] += task->offsets[i - 1];
    }
    /* Decrementing each end offset leaves the start offset for its expert. */
    for (size_t i = 0; i < total; ++i) {
        if ((i & 4095) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        size_t expert = (size_t)redwood_load(task->indices, i, REDWOOD_INT64).i;
        task->slots[--task->offsets[expert]] = i;
    }
    /* Start large experts first to limit the wait for the last lane. */
    size_t head = 0, end = p->experts;
    for (size_t i = 0; i < p->experts; ++i) {
        if ((i & 4095) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = task->offsets[i + 1] - task->offsets[i];
        if (count >= 64) {
            task->order[head++] = i;
        } else {
            task->order[--end] = i;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus grouped(void *data, size_t lane, size_t worker) {
    Task *task = data;
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    float *weights = task->panel + lane * GROUP_WORK;
    float *x = weights + GROUP_PANEL;
    float *out = x + PANEL;
    size_t columns = GROUP_PANEL / p->k / 16 * 16;
    if (columns > GROUP_COLUMNS) {
        columns = GROUP_COLUMNS;
    }
    size_t rows = PANEL / p->k;
    if (rows > 64) {
        rows = 64;
    }
    /* Routing is uneven. A lane claims its next expert after finishing the last. */
    for (;;) {
        if (cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        size_t expert = atomic_fetch_add_explicit(&task->next_expert, 1, memory_order_relaxed);
        if (expert >= p->experts) {
            break;
        }
        expert = task->order[expert];
        size_t end = task->offsets[expert + 1];
        for (size_t first = task->offsets[expert]; first < end; first += rows) {
            size_t m = end - first < rows ? end - first : rows;
            if (cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            if (m <= 4) {
                /* For very few rows, dot the packed weights directly. */
                Task dot = {
                    .p = p, .context = task->context, .x = task->x, .weight = task->weight,
                    .scales = task->scales, .biases = task->biases, .indices = task->indices,
                    .output = task->output, .columns = p->n, .tiles = 1, .packed = (Activation *)weights
                };
                for (size_t i = 0; i < m; ++i) {
                    size_t slot = task->slots[first + i];
                    size_t mult = p->routes / p->x_routes;
                    dot.first_row = slot / mult;
                    RedwoodStatus status = prepare(&dot, 0, worker);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                    status = project_packed(&dot, slot % mult, worker);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                }
                continue;
            }
            for (size_t i = 0; i < m; ++i) {
                size_t row = task->slots[first + i] / (p->routes / p->x_routes);
                memcpy(x + i * p->k, task->x + row * p->k, p->k * sizeof(float));
            }
            for (size_t col = 0; col < p->n; col += columns) {
                size_t n = p->n - col < columns ? p->n - col : columns;
                if (cancelled(task)) {
                    return REDWOOD_CANCELLED;
                }
                expand_weights(task, weights, expert * p->n + col, n, 0, p->k);
                blas->sgemm(101, 111, 112, (int)m, (int)n, (int)p->k, 1.0f,
                            x, (int)p->k, weights, (int)p->k, 0.0f, out, (int)n);
                for (size_t i = 0; i < m; ++i) {
                    memcpy(task->output + task->slots[first + i] * p->n + col, out + i * n, n * sizeof(float));
                }
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus multiply(void *data, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    float *panel = task->panel + lane * PANEL;
    size_t chunk = PANEL / task->columns / BLOCK * BLOCK;
    for (size_t first = lane * task->columns; first < p->n; first += LANES * task->columns) {
        size_t n = p->n - first < task->columns ? p->n - first : task->columns;
        for (size_t k = 0; k < p->k; k += chunk) {
            if (cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            size_t depth = p->k - k < chunk ? p->k - k : chunk;
            expand_weights(task, panel, first, n, k, depth);
            for (size_t row = 0; row < p->tokens; row += 512) {
                if (cancelled(task)) {
                    return REDWOOD_CANCELLED;
                }
                size_t rows = p->tokens - row < 512 ? p->tokens - row : 512;
                blas->sgemm(101, 111, 112, (int)rows, (int)n, (int)depth, 1.0f,
                    task->x + row * p->x_stride + k, (int)p->x_stride, panel, (int)depth,
                    k ? 1.0f : 0.0f, task->output + row * p->n + first, (int)p->n);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_affine_q4(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    const RedwoodThreadPool *pool = context->thread_pool;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t sizes[5], output, temporary;
    RedwoodStatus status = requirements(p, sizes, &output, &temporary);
    if (status != REDWOOD_OK || !output) {
        return status;
    }
    if (!pool->worker_count) {
        return REDWOOD_ERROR;
    }
    Task task = {
        .p = p, .context = context, .x = inputs[0], .weight = inputs[1],
        .scales = inputs[2], .biases = inputs[3], .indices = inputs[4],
        .output = outputs[0], .panel = scratch
    };
    if (use_groups(p)) {
        atomic_init(&task.next_expert, 0);
        task.offsets = (size_t *)(task.panel + GROUP_LANES * GROUP_WORK);
        task.slots = task.offsets + p->experts + 1;
        task.order = task.slots + p->tokens * p->routes;
        status = group_routes(&task);
        if (status != REDWOOD_OK) {
            return status;
        }
        size_t lanes = p->experts < GROUP_LANES ? p->experts : GROUP_LANES;
        return redwood_run_blas(context, lanes, grouped, &task);
    }
    if (!p->experts && p->tokens >= 16 && p->x_stride >= p->k && p->x_stride <= INT_MAX && p->n <= INT_MAX) {
        size_t workers = pool->worker_count < LANES ? pool->worker_count : LANES;
        size_t columns = p->n / workers + (p->n % workers != 0);
        task.columns = columns < 512 ? (columns + 15) / 16 * 16 : 512;
        size_t lanes = (p->n + task.columns - 1) / task.columns;
        return redwood_run_blas(context, lanes < LANES ? lanes : LANES, multiply, &task);
    }
    size_t slots = p->tokens * p->routes;
    /* Keep the number of tasks proportional to workers when routes already supply parallelism. */
    size_t workers = pool->worker_count;
    /* Two waves reduce idle time when routes do not divide the pool evenly. */
    if (p->tokens == 1 && p->experts && slots < workers && workers % slots && workers <= SIZE_MAX / 2) {
        workers *= 2;
    }
    size_t tiles = workers / slots + (workers % slots != 0);
    size_t columns = p->n / tiles + (p->n % tiles != 0);
    task.columns = (columns + 15) / 16 * 16;
    task.tiles = (p->n + task.columns - 1) / task.columns;
    size_t jobs = p->tokens * p->routes * task.tiles;
    size_t rows = p->tokens * p->x_routes;
    size_t capacity = temporary / sizeof(Activation) / (p->k / BLOCK);
    if (p->n < 16 || capacity == 0) {
        return jobs == 1 ? project(&task, 0, 0) : pool->run(pool->context, jobs, project, &task);
    }
    task.packed = scratch;
    while (task.first_row < rows) {
        size_t count = rows - task.first_row;
        if (count > capacity) {
            count = capacity;
        }
        status = count == 1 ? prepare(&task, 0, 0) : pool->run(pool->context, count, prepare, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        jobs = count * (p->routes / p->x_routes) * task.tiles;
        status = pool->run(pool->context, jobs, project_packed, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        task.first_row += count;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_neon_affine_q4_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def unpack(weight, scales, biases):\n"
           "    powers = Stack(tuple(Constant(16**i) for i in range(8)), rank=0)\n"
           "    codes = Mod(FloorDiv(Reshape(Cast(weight, 'int64'), (-1, 1)), powers), 16)\n"
           "    groups = Reshape(Cast(codes, 'fp32'), (-1, 64))\n"
           "    return Add(Mul(groups, Reshape(Cast(scales, 'fp32'), (-1, 1))),\n"
           "               Reshape(Cast(biases, 'fp32'), (-1, 1)))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    matrix = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Mul(Dim(weight, 1), 8)))\n"
           "    return (Matmul(x, Permute(matrix, (1, 0))),)\n"
           "\n"
           "def routed(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    bank = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Dim(weight, 1), Mul(Dim(weight, 2), 8)))\n"
           "    selected = Gather(bank, indices=indices)\n"
           "    a = Reshape(x, (Dim(x, 0), Dim(x, 1), 1, Dim(x, 2)))\n"
           "    product = Matmul(a, Permute(selected, (0, 1, 3, 2)))\n"
           "    return (Reshape(product, (Dim(indices, 0), Dim(indices, 1), Dim(weight, 1))),)\n"
           "\n"
           "operands = ('x', 'weight', 'scales', 'biases')\n"
           "physical_inputs = (*operands, 'x')\n"
           "pattern_variants = {routed: (*operands, 'indices')}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in operands)\n"
           "    y, = c.outputs\n"
           "    ids = c.inputs.get('indices')\n"
           "    rank = 2 if ids is None else 3\n"
           "    if len(x.shape) != rank or len(w.shape) != rank or len(s.shape) != rank:\n"
           "        raise ValueError('requires matrices or routed matrices')\n"
           "    if w.dtype != 'uint32' or s.dtype != 'bf16' or b.dtype != 'bf16' or x.dtype != 'fp32' or y.dtype != 'fp32':\n"
           "        raise ValueError('requires uint32 weights, BF16 scales and biases, FP32 activations')\n"
           "    k, n = x.shape[-1], w.shape[-2]\n"
           "    if not k.value or k.value % 64 or not n.value or w.shape[-1].value != k.value // 8:\n"
           "        raise ValueError('requires 64-value groups and fixed feature sizes')\n"
           "    if b.shape != s.shape or s.shape[:-1] != w.shape[:-1] or s.shape[-1].value != k.value // 64:\n"
           "        raise ValueError('invalid affine parameters')\n"
           "    stride = x.strides or _contiguous_strides(x.shape)\n"
           "    if stride[-1].value != 1 or y.shape[0] != x.shape[0] or y.shape[-1] != n:\n"
           "        raise ValueError('requires contiguous activation rows and matching output shape')\n"
           "    for v in (w, s, b, y) if ids is None else (w, s, b, y, x, ids):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    routes, experts, x_routes = 1, 0, 1\n"
           "    if ids is not None:\n"
           "        if ids.dtype != 'int64' or len(ids.shape) != 3 or ids.shape[-1].value != 1 or y.shape[:2] != ids.shape[:2]:\n"
           "            raise ValueError('requires one int64 index per route')\n"
           "        routes, experts, x_routes = ids.shape[1], w.shape[0], x.shape[1]\n"
           "        if not experts.value or not routes.value or x_routes.value not in (1, routes.value):\n"
           "            raise ValueError('requires static expert and route counts')\n"
           "    return dict(tokens=x.shape[0], routes=routes, experts=experts, n=n, k=k, x_routes=x_routes, x_stride=stride[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_affine_q4_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_routes", "size_t", offsetof(Parameters, x_routes), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 5, 1,
        requirements, NULL, inputs, outputs, 8
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_affine_q4_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_DOTPROD | REDWOOD_CAP_PLATFORM_BLAS
    };
    return &caps;
}
