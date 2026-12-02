#include "common.h"
#include <math.h>
#include <arm_neon.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#define TRANSPOSE_COLUMNS 256

typedef struct {
    size_t count, rank;
    const size_t *shape, *strides;
    float alpha;
} Parameters;

typedef struct {
    float *output;
    const float *input;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    size_t count = 1, span;
    for (size_t axis = 0; axis < p->rank; ++axis) {
        if (p->shape[axis] && count > SIZE_MAX / p->shape[axis]) {
            return REDWOOD_ERROR;
        }
        count *= p->shape[axis];
    }
    if (count != p->count || !isfinite(p->alpha) ||
        !redwood_span(p->rank, p->shape, p->strides, &span) ||
        span > SIZE_MAX / sizeof(float) || count > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = count ? span * sizeof(float) : 0;
    outputs[0] = count * sizeof(float);
    return REDWOOD_OK;
}

static float activate(float value, float alpha) {
    return value >= 0.0f ? value : (expf(value) - 1.0f) * alpha;
}

static float32x4_t exp4(float32x4_t x) {
    if (vminvq_u32(vandq_u32(vcgeq_f32(x, vdupq_n_f32(-87.0f)),
                              vcleq_f32(x, vdupq_n_f32(0.0f)))) != UINT32_MAX) {
        float lanes[4];
        vst1q_f32(lanes, x);
        for (size_t lane = 0; lane < 4; ++lane) {
            lanes[lane] = expf(lanes[lane]);
        }
        return vld1q_f32(lanes);
    }
    /* Cody-Waite reduction leaves |r| <= log(2)/2 for the degree-seven series. */
    int32x4_t power = vcvtnq_s32_f32(vmulq_n_f32(x, 1.4426950408889634f));
    float32x4_t integer = vcvtq_f32_s32(power);
    float32x4_t r = vfmaq_n_f32(x, integer, -0.693145751953125f);
    r = vfmaq_n_f32(r, integer, -1.428606765330187e-6f);
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t exponent = vshlq_n_s32(vaddq_s32(power, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(exponent));
}

static float32x4_t activate4(float32x4_t x, float alpha) {
    float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t negative = vmulq_n_f32(vsubq_f32(exp4(vminq_f32(x, zero)), vdupq_n_f32(1.0f)), alpha);
    return vbslq_f32(vcgeq_f32(x, zero), x, negative);
}

static RedwoodStatus apply_transposed(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t rows = p->shape[0], columns = p->shape[1];
    size_t tiles = columns / TRANSPOSE_COLUMNS + (columns % TRANSPOSE_COLUMNS != 0);
    size_t row = tile / tiles * 4, first = tile % tiles * TRANSPOSE_COLUMNS;
    size_t row_count = rows - row < 4 ? rows - row : 4;
    size_t end = columns - first < TRANSPOSE_COLUMNS ? columns : first + TRANSPOSE_COLUMNS;
    size_t col = first;
    if (row_count == 4) {
        for (; end - col >= 4; col += 4) {
            const float *x = task->input + col * rows + row;
            float32x4x2_t a = vtrnq_f32(vld1q_f32(x), vld1q_f32(x + rows));
            float32x4x2_t b = vtrnq_f32(vld1q_f32(x + 2 * rows), vld1q_f32(x + 3 * rows));
            float *y = task->output + row * columns + col;
            vst1q_f32(y, activate4(vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0])), p->alpha));
            vst1q_f32(y + columns, activate4(vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1])), p->alpha));
            vst1q_f32(y + 2 * columns, activate4(vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0])), p->alpha));
            vst1q_f32(y + 3 * columns, activate4(vcombine_f32(vget_high_f32(a.val[1]), vget_high_f32(b.val[1])), p->alpha));
        }
    }
    for (; col < end; ++col) {
        for (size_t r = row; r < row + row_count; ++r) {
            task->output[r * columns + col] = activate(task->input[col * rows + r], p->alpha);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus apply(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t first = tile * 1024, end = p->count - first < 1024 ? p->count : first + 1024;
    size_t i = first;
    bool contiguous = redwood_contiguous(p->rank, p->shape, p->strides);
    for (; end - i >= 4; i += 4) {
        float32x4_t x;
        if (contiguous) {
            x = vld1q_f32(task->input + i);
        } else {
            float values[4];
            for (size_t lane = 0; lane < 4; ++lane) {
                values[lane] = task->input[redwood_offset(i + lane, p->rank, p->shape, p->strides)];
            }
            x = vld1q_f32(values);
        }
        vst1q_f32(task->output + i, activate4(x, p->alpha));
    }
    for (; i < end; ++i) {
        size_t source = contiguous ? i : redwood_offset(i, p->rank, p->shape, p->strides);
        task->output[i] = activate(task->input[source], p->alpha);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_elu(void *const *outputs, const void *const *inputs,
                                void *scratch, const void *parameters,
                                const RedwoodKernelContext *context) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs[0], inputs[0], p, context};
    if (p->rank == 2 && p->shape[0] >= 4 && p->shape[1] >= 4 &&
        p->strides[0] == 1 && p->strides[1] == p->shape[0]) {
        size_t rows = p->shape[0] / 4 + (p->shape[0] % 4 != 0);
        size_t cols = p->shape[1] / TRANSPOSE_COLUMNS + (p->shape[1] % TRANSPOSE_COLUMNS != 0);
        return context->thread_pool->run(context->thread_pool->context, rows * cols, apply_transposed, &task);
    }
    size_t count = p->count / 1024 + (p->count % 1024 != 0);
    return count == 1 ? apply(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, count, apply, &task);
}

REDWOOD_KERNEL const char *redwood_neon_elu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "import math\n"
           "\n"
           "def pattern(x: Tensor, *, alpha: float=1.0) -> tuple[Tensor, ...]:\n"
           "    return (Elu(x,alpha=alpha),)\n"
           "\n"
           "def bind(c):\n"
           "    x,o=c.inputs['x'],c.outputs[0]\n"
           "    if x.dtype!='fp32' or o.dtype!='fp32' or x.shape!=o.shape or (o.strides or _contiguous_strides(o.shape))!=_contiguous_strides(o.shape):\n"
           "        raise ValueError('ELU requires FP32 input and contiguous output')\n"
           "    alpha=c.attrs.get('alpha',1.0)\n"
           "    if not isinstance(alpha,(int,float)) or not math.isfinite(alpha):\n"
           "        raise ValueError('ELU requires a finite alpha')\n"
           "    if alpha!=1.0:\n"
           "        raise ValueError('vector ELU requires alpha one')\n"
           "    return dict(count=_product(x.shape),rank=len(x.shape),shape=x.shape,strides=x.strides or _contiguous_strides(x.shape),alpha=float(alpha))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_elu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"shape", "size_t", offsetof(Parameters, shape), "rank"},
        {"strides", "size_t", offsetof(Parameters, strides), "rank"},
        {"alpha", "float", offsetof(Parameters, alpha), NULL},
    };
    static const size_t alignments[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, alignments, alignments, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_elu_capabilities(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
#else
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM | REDWOOD_CAP_NEON};
#endif
    return &caps;
}
