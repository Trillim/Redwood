#include "common.h"
#include <arm_neon.h>

typedef struct {
    size_t rows, width;
} Parameters;

typedef struct {
    const float *input;
    float *output;
    size_t count, width;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (p->width && p->rows > SIZE_MAX / (4 * sizeof(float)) / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    outputs[0] = inputs[0] * 4;
    return REDWOOD_OK;
}

enum { TILE = 1024 };

static RedwoodStatus upsample(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t width = task->width;
    size_t first = tile * TILE;
    size_t end = task->count - first < TILE ? task->count : first + TILE;
    size_t column = first % width;
    for (size_t i = first; i < end; column = 0) {
        size_t count = width - column < end - i ? width - column : end - i;
        const float *src = task->input + i;
        float *dst = task->output + 4 * i - 2 * column;
        size_t j = 0;
        for (; j + 4 <= count; j += 4) {
            float32x4_t pixels = vld1q_f32(src + j);
            float32x4x2_t pair = vzipq_f32(pixels, pixels);
            vst1q_f32_x2(dst + 2 * j, pair);
            vst1q_f32_x2(dst + 2 * (width + j), pair);
        }
        for (; j < count; ++j) {
            dst[2 * j] = dst[2 * j + 1] = src[j];
            dst[2 * (width + j)] = dst[2 * (width + j) + 1] = src[j];
        }
        i += count;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_upsample2x(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->width || !p->rows) {
        return REDWOOD_OK;
    }
    Task task = {inputs[0], outputs[0], p->rows * p->width, p->width, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, (task.count + TILE - 1) / TILE, upsample, &task);
}

REDWOOD_KERNEL const char *redwood_neon_upsample2x_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    if len(x.shape) != 3 or x.dtype != 'fp32' or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('2x upsampling requires channel-first FP32 images')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('2x upsampling requires contiguous images')\n"
           "    return dict(rows=_product(x.shape[:2]), width=x.shape[2])\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Resize(x, sizes=(Mul(Dim(x, 1), 2), Mul(Dim(x, 2), 2))),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_upsample2x_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_upsample2x_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &capabilities;
}
