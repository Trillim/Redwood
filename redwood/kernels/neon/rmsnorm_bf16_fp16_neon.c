#include "common.h"
#include <arm_neon.h>
#include <math.h>

#if defined(__APPLE__) && defined(__aarch64__)
/* AArch64 NEON is baseline; the macOS catalog does not read CPU feature flags. */
#define REDWOOD_NEON_REQUIRED UINT64_C(0)
#else
#define REDWOOD_NEON_REQUIRED REDWOOD_CAP_NEON
#endif

typedef struct {
    size_t rows, width;
    float eps, weight_offset;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    const void *weight;
    const Parameters *parameters;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *opaque, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = opaque;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (p->rows == 0 || p->width == 0) {
        return REDWOOD_OK;
    }
    if (p->rows > SIZE_MAX / sizeof(uint16_t) / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->rows * p->width * sizeof(uint16_t);
    inputs[1] = p->width * sizeof(uint16_t);
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

static inline float32x4_t load4(const void *data, size_t index) {
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline float32x4_t load_weight4(const void *data, size_t index) {
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    return vcvt_f32_f16(vreinterpret_f16_u16(bits));
}

static inline void store4(void *data, size_t index, float32x4_t value) {
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
    uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
    uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    rounded = vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded);
    vst1_u16((uint16_t *)data + index, vmovn_u32(rounded));
}

static RedwoodStatus normalize(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->parameters;
    size_t start = row * p->width;
    float sum = 0.0f;
    size_t column = 0;
    for (; p->width - column >= 4; column += 4) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float lanes[4];
        vst1q_f32(lanes, load4(task->input, start + column));
        for (size_t lane = 0; lane < 4; ++lane) {
            sum += lanes[lane] * lanes[lane];
        }
    }
    for (; column < p->width; ++column) {
        float value = redwood_load(task->input, start + column, REDWOOD_BF16).f;
        sum += value * value;
    }
    float denominator = sqrtf(sum / (float)p->width + p->eps);
    float32x4_t divisor = vdupq_n_f32(denominator);
    float32x4_t offset = vdupq_n_f32(p->weight_offset);
    column = 0;
    for (; p->width - column >= 4; column += 4) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t value = vdivq_f32(load4(task->input, start + column), divisor);
        float32x4_t weight = load_weight4(task->weight, column);
        value = vmulq_f32(value, vaddq_f32(weight, offset));
        store4(task->output, start + column, value);
    }
    for (; column < p->width; ++column) {
        float weight = redwood_load(task->weight, column, REDWOOD_FP16).f;
        float input = redwood_load(task->input, start + column, REDWOOD_BF16).f;
        RedwoodValue value = {.f = (input / denominator) * (weight + p->weight_offset)};
        redwood_store(task->output, start + column, REDWOOD_BF16, value);
    }
    return REDWOOD_OK;
}

static inline uint16x4x4_t columns4(const uint16_t *x, size_t width) {
    uint16x4x2_t a = vtrn_u16(vld1_u16(x), vld1_u16(x + width));
    uint16x4x2_t b = vtrn_u16(vld1_u16(x + 2 * width), vld1_u16(x + 3 * width));
    uint32x2x2_t even = vtrn_u32(vreinterpret_u32_u16(a.val[0]), vreinterpret_u32_u16(b.val[0]));
    uint32x2x2_t odd = vtrn_u32(vreinterpret_u32_u16(a.val[1]), vreinterpret_u32_u16(b.val[1]));
    return (uint16x4x4_t){{vreinterpret_u16_u32(even.val[0]), vreinterpret_u16_u32(odd.val[0]),
                           vreinterpret_u16_u32(even.val[1]), vreinterpret_u16_u32(odd.val[1])}};
}

static RedwoodStatus normalize_group(void *opaque, size_t group, size_t worker) {
    const Task *task = opaque;
    const Parameters *p = task->parameters;
    size_t groups = p->rows / 4;
    if (group >= groups) return normalize(opaque, groups * 4 + (group - groups), worker);
    size_t row = 4 * group;
    size_t width = p->width;
    const uint16_t *input = (const uint16_t *)task->input + row * width;
    uint16_t *output = (uint16_t *)task->output + row * width;
    /* Each lane accumulates one row in scalar column order. */
    float32x4_t sum = vdupq_n_f32(0);
    for (size_t i = 0; i < width; i += 4) {
        if ((i & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        uint16x4x4_t columns = columns4(input + i, width);
        for (size_t j = 0; j < 4; ++j) {
            float32x4_t v = vreinterpretq_f32_u32(vshll_n_u16(columns.val[j], 16));
            sum += v * v;
        }
    }
    float32x4_t denominator = vsqrtq_f32(vaddq_f32(vdivq_f32(sum, vdupq_n_f32((float)width)), vdupq_n_f32(p->eps)));
    if (!isfinite(vmaxvq_f32(denominator)) || vminvq_f32(denominator) == 0.0f) {
        for (size_t r = row; r < row + 4; ++r) {
            RedwoodStatus status = normalize(opaque, r, worker);
            if (status != REDWOOD_OK) return status;
        }
        return REDWOOD_OK;
    }
    float32x4_t offset = vdupq_n_f32(p->weight_offset);
    for (size_t i = 0; i < width; i += 4) {
        if ((i & 511) == 0 && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        float32x4_t weight = vaddq_f32(load_weight4(task->weight, i), offset);
        for (size_t r = 0; r < 4; ++r) {
            size_t index = r * width + i;
            float32x4_t v = vdivq_f32(load4(input, index), vdupq_n_f32(denominator[r]));
            store4(output, index, vmulq_f32(v, weight));
        }
    }
    return REDWOOD_OK;
}

typedef struct {
    Task *task;
    size_t grain;
} GroupBatch;

static RedwoodStatus normalize_group_batch(void *opaque, size_t tile, size_t worker) {
    const GroupBatch *batch = opaque;
    size_t rows = batch->task->parameters->rows;
    size_t groups = rows / 4 + rows % 4;
    size_t first = tile * batch->grain;
    size_t count = groups - first < batch->grain ? groups - first : batch->grain;
    for (size_t group = first; group < first + count; ++group) {
        RedwoodStatus status = normalize_group(batch->task, group, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_bf16_rmsnorm_fp16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *opaque, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = opaque;
    Task task = {outputs[0], inputs[0], inputs[1], p, context};
    if (p->rows == 0 || p->width == 0) {
        return REDWOOD_OK;
    }
    RedwoodTask worker = normalize;
    size_t tasks = p->rows;
    if (p->width % 4 == 0 && p->rows >= 4 && isfinite(p->weight_offset) &&
        (p->rows <= 2048 / p->width || p->rows / 4 >= context->thread_pool->worker_count)) {
        worker = normalize_group;
        tasks = p->rows / 4 + p->rows % 4;
    }
    if (p->rows == 1 || p->rows <= 2048 / p->width) {
        for (size_t tile = 0; tile < tasks; ++tile) {
            RedwoodStatus status = worker(&task, tile, 0);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return REDWOOD_OK;
    }
    size_t workers = context->thread_pool->worker_count;
    if (worker == normalize_group && workers != 0) {
        size_t grain = tasks / workers / 2;
        if (grain > 1) {
            GroupBatch batch = {&task, grain};
            size_t tiles = tasks / grain + (tasks % grain != 0);
            return context->thread_pool->run(context->thread_pool->context, tiles, normalize_group_batch, &batch);
        }
    }
    return context->thread_pool->run(context->thread_pool->context, tasks, worker, &task);
}

REDWOOD_KERNEL const char *redwood_neon_bf16_rmsnorm_fp16_rdl(void) {
    return "from redwood.rdl import DType, RMSNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def bind(c):\n"
           "    x, weight, output = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    if not x.shape or output.shape != x.shape or weight.shape != x.shape[-1:]:\n"
           "        raise ValueError('BF16 RMSNorm requires matching channels')\n"
           "    if x.dtype != 'bf16' or weight.dtype != 'fp16' or output.dtype != 'bf16':\n"
           "        raise ValueError('RMSNorm requires BF16 activations and FP16 weights')\n"
           "    for value in (x, weight, output):\n"
           "        if value.strides and value.strides != _contiguous_strides(value.shape):\n"
           "            raise ValueError('RMSNorm requires contiguous tensors')\n"
           "    eps, offset = c.attrs.get('eps', 1e-6), c.attrs.get('weight_offset', 0.0)\n"
           "    if not isinstance(eps, (int, float)) or not isinstance(offset, (int, float)):\n"
           "        raise TypeError('RMSNorm parameters must be numeric')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], eps=float(eps), weight_offset=float(offset))\n"
           "def pattern(x: Tensor, weight: Tensor, *, eps: float = 1e-6, weight_offset: float = 0.0, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_bf16_rmsnorm_fp16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_bf16_rmsnorm_fp16_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_NEON_REQUIRED | REDWOOD_CAP_LIBM};
    return &capabilities;
}
