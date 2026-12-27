#include "common.h"

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 256 || p->width > UINT32_MAX ||
        p->outputs > UINT32_MAX / 32 || p->tokens > UINT32_MAX ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width / 2, REDWOOD_UINT8, inputs + 1) ||
        !redwood_packed_payload_size(p->outputs, p->width / 256, REDWOOD_FP16, inputs + 2) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, REDWOOD_BF16, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = inputs[2];
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const uint16_t *x;
    const uint8_t *packed;
    const uint16_t *scales, *offsets;
    uint16_t *out;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus project(void *data, size_t index, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t row = index / p->outputs, column = index % p->outputs;
    const uint16_t *x = t->x + row * p->width;
    const uint8_t *packed = t->packed + column * (p->width / 2);
    float sum = 0.0f;
    for (size_t k = 0; k < p->width; k += 256) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
        size_t g = column * (p->width / 256) + k / 256;
        float offset = redwood_fp16(t->offsets[g]), scale = redwood_fp16(t->scales[g]);
        float table[16];
        for (size_t code = 0; code < 16; ++code) {
            table[code] = redwood_bf16(redwood_to_bf16((code + offset) * scale));
        }
        for (size_t j = k; j < k + 256; j += 2) {
            uint8_t pair = packed[j / 2];
            sum += redwood_bf16(x[j]) * table[pair & 15];
            sum += redwood_bf16(x[j + 1]) * table[pair >> 4];
        }
    }
    t->out[index] = redwood_to_bf16(sum);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_affine_q4_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->tokens * p->outputs, project, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_affine_q4_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor) -> tuple[Tensor, ...]:\n"
           "    codes = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(codes, (-1, 256)), 'fp32')\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), 'fp32'))\n"
           "    values = Mul(shifted, Cast(Reshape(scale, (-1, 1)), 'fp32'))\n"
           "    weight = Cast(Reshape(values, (Dim(packed, 0), -1)), 'bf16')\n"
           "    return (Linear(x, weight),)\n"
           "def bind(c):\n"
           "    x, packed, scale, offset = (c.inputs[k] for k in ('x', 'packed', 'scale', 'offset'))\n"
           "    out = c.outputs[0]\n"
           "    if (x.dtype, packed.dtype, scale.dtype, offset.dtype) != ('bf16', 'uint8', 'fp16', 'fp16') or out.dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 input and U8 codes with FP16 scales and offsets')\n"
           "    for t in (x, packed, scale, offset, out):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous matrices')\n"
           "    width, rows = x.shape[1].value, packed.shape[0]\n"
           "    if not width or width % 256 or packed.shape[1].value != width // 2 or out.shape != (x.shape[0], rows):\n"
           "        raise ValueError('requires complete groups of 256 weights per row')\n"
           "    if offset.shape != scale.shape or scale.shape[0] != rows or scale.shape[1].value != width // 256:\n"
           "        raise ValueError('requires matching group parameters')\n"
           "    return dict(tokens=x.shape[0], outputs=rows, width=width)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_affine_q4_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
    };
    static const size_t inputs[] = {2, 1, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_affine_q4_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
