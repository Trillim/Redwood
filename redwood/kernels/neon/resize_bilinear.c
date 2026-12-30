#include "common.h"

typedef struct {
    size_t c, h, w, oh, ow, align;
} Parameters;

typedef struct {
    uint32_t left, right;
    float fraction;
} Sample;

typedef struct {
    const Parameters *p;
    const Sample *columns;
    const float *input;
    float *output;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!p->c || !p->h || !p->w || !p->oh || !p->ow || p->align > 1 ||
        p->h > 65535 || p->w > 65535 || p->oh > 65535 || p->ow > 65535 ||
        p->c > UINT32_MAX / p->h / p->w || p->c > UINT32_MAX / p->oh / p->ow) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->c * p->h * p->w * sizeof(float);
    outputs[0] = p->c * p->oh * p->ow * sizeof(float);
    *scratch = p->ow * sizeof(Sample);
    return REDWOOD_OK;
}

static Sample sample(size_t i, size_t src, size_t dst, bool align) {
    float pos = align ? (float)(i * (src - 1)) / (float)(dst > 1 ? dst - 1 : 1)
                      : ((float)i + 0.5f) * (float)src / (float)dst - 0.5f;
    if (pos <= 0) return (Sample){0, 0, 0};
    if (pos >= src - 1) return (Sample){src - 1, src - 1, 0};
    uint32_t left = (uint32_t)pos;
    return (Sample){left, left + 1, pos - left};
}

static RedwoodStatus resize_rows(void *opaque, size_t task, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t rows = p->c * p->oh;
    for (size_t row = task * 8; row < rows && row < task * 8 + 8; ++row) {
        Sample y = sample(row % p->oh, p->h, p->oh, p->align);
        const float *plane = t->input + (row / p->oh) * p->h * p->w;
        const float *top = plane + y.left * p->w;
        const float *bottom = plane + y.right * p->w;
        float *out = t->output + row * p->ow;
        for (size_t start = 0; start < p->ow; start += 1024) {
            if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t end = p->ow - start < 1024 ? p->ow : start + 1024;
            for (size_t i = start; i < end; ++i) {
                Sample x = t->columns[i];
                float a = top[x.left] + (bottom[x.left] - top[x.left]) * y.fraction;
                float b = top[x.right] + (bottom[x.right] - top[x.right]) * y.fraction;
                out[i] = a + (b - a) * x.fraction;
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_resize_bilinear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    Sample *columns = scratch;
    for (size_t i = 0; i < p->ow; ++i) {
        if (i && (i & 1023) == 0 && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        columns[i] = sample(i, p->w, p->ow, p->align);
    }
    Task task = {p, columns, inputs[0], outputs[0], context};
    return context->thread_pool->run(context->thread_pool->context, (p->c * p->oh + 7) / 8, resize_rows, &task);
}

REDWOOD_KERNEL const char *redwood_neon_resize_bilinear_rdl(void) {
    return "from redwood.rdl import Resize, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, *, sizes: tuple[int, ...], align_corners: bool = False) -> tuple[Tensor, ...]:\n"
           "    return (Resize(x, sizes=sizes, mode='linear', align_corners=align_corners),)\n"
           "\n"
           "def bind(ctx):\n"
           "    x, y = ctx.inputs['x'], ctx.outputs[0]\n"
           "    if len(ctx.attrs['sizes']) != 2 or x.shape[:1] != y.shape[:1]:\n"
           "        raise ValueError('expected two spatial sizes and unchanged channels')\n"
           "    for t in (x, y):\n"
           "        if len(t.shape) != 3 or t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 CHW images')\n"
           "    c, h, w = (d.value for d in x.shape)\n"
           "    oh, ow = (d.value for d in y.shape[1:])\n"
           "    if not all((c, h, w, oh, ow)) or max(h, w, oh, ow) > 65535 or c * max(h*w, oh*ow) > 4294967295:\n"
           "        raise ValueError('requires fixed nonempty images with 32-bit indexing')\n"
           "    return dict(c=c, h=h, w=w, oh=oh, ow=ow, align=int(ctx.attrs.get('align_corners', False)))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_resize_bilinear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"c", "size_t", offsetof(Parameters, c), NULL},
        {"h", "size_t", offsetof(Parameters, h), NULL},
        {"w", "size_t", offsetof(Parameters, w), NULL},
        {"oh", "size_t", offsetof(Parameters, oh), NULL},
        {"ow", "size_t", offsetof(Parameters, ow), NULL},
        {"align", "size_t", offsetof(Parameters, align), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 1, 1, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_resize_bilinear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
