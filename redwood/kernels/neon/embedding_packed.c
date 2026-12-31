#include "common.h"
#include <arm_neon.h>

typedef struct {
    size_t rows, width, tokens;
    uint32_t input_dtype, output_dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    uint32_t type = p->input_dtype;
    if ((type != REDWOOD_GRP_INT4 && type != REDWOOD_GRP_INT5 && type != REDWOOD_DUBGRP_INT6 &&
         type != REDWOOD_GRP_INT8 && type != REDWOOD_ROW_INT8) ||
        !redwood_float(p->output_dtype) || !p->width || !p->rows ||
        p->tokens > SIZE_MAX / sizeof(int64_t) ||
        !redwood_packed_payload_size(p->rows, p->width, type, &inputs[0]) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->output_dtype, &outputs[0])) {
        return REDWOOD_ERROR;
    }
    inputs[1] = p->tokens * sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    void *output;
    const uint8_t *table;
    const int64_t *indices;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus compute(void *opaque, size_t token, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    int64_t row = task->indices[token];
    if (row < 0 || (uint64_t)row >= p->rows) {
        return REDWOOD_ERROR;
    }
    size_t dest = token * p->width;
    size_t col = 0;
    if (p->input_dtype == REDWOOD_GRP_INT4) {
        size_t groups = (p->width - 1) / 32 + 1;
        const uint8_t *scales = task->table + p->rows * groups * 16;
        for (; p->width - col >= 32; col += 32) {
            if (col % 1024 == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t block = row * groups + col / 32;
            uint16_t bits;
            memcpy(&bits, scales + block * 2, sizeof(bits));
            float scale = redwood_bf16(bits);
            uint8x16_t packed = vld1q_u8(task->table + block * 16);
            uint8x16_t low = vandq_u8(packed, vdupq_n_u8(15));
            uint8x16_t high = vshrq_n_u8(packed, 4);
            int8_t codes[32];
            vst1q_s8(codes, vreinterpretq_s8_u8(vsubq_u8(low, vdupq_n_u8(8))));
            vst1q_s8(codes + 16, vreinterpretq_s8_u8(vsubq_u8(high, vdupq_n_u8(8))));
            for (size_t i = 0; i < 32; ++i) {
                RedwoodValue value = {.f = (float)codes[i] * scale};
                redwood_store(task->output, dest + col + i, p->output_dtype, value);
            }
        }
    }
    for (; col < p->width; ++col) {
        if (col % 1024 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        RedwoodValue value = {.f = redwood_packed_read_float(
            task->table, row * p->width + col, p->input_dtype, p->rows, p->width
        )};
        redwood_store(task->output, dest + col, p->output_dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_embedding_packed(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs[0], inputs[0], inputs[1], parameters, context};
    if (!task.p->tokens) {
        return REDWOOD_OK;
    }
    if (task.p->tokens == 1) {
        return compute(&task, 0, 0);
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, task.p->tokens, compute, &task);
}

REDWOOD_KERNEL const char *redwood_neon_embedding_packed_rdl(void) {
    return "from redwood.rdl import Cast, DType, Gather, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape, _product\n"
           "def pattern(x: Tensor, indices: Tensor, *, dtype: DType, fill=0) -> tuple[Tensor, ...]:\n"
           "    return (Gather(Cast(x, dtype), indices=indices, fill=fill),)\n"
           "def bind(c):\n"
           "    x, indices = c.inputs['x'], c.inputs['indices']\n"
           "    out = c.outputs[0]\n"
           "    if x.dtype not in ('grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_int8', 'row_int8'):\n"
           "        raise ValueError('expected packed integer weights')\n"
           "    if (out.dtype not in ('bf16', 'fp16', 'fp32') or len(x.shape) != 2 or _storage_shape(x) != x.shape\n"
           "        or indices.dtype != 'int64' or not indices.shape or indices.shape[-1].value != 1\n"
           "        or out.shape != (*indices.shape[:-1], x.shape[1])):\n"
           "        raise ValueError('expected complete rows and floating output')\n"
           "    for t in (x, indices, out):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous tensors')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], tokens=_product(indices.shape[:-1]),\n"
           "                input_dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[out.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_embedding_packed_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1, 8}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_embedding_packed_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &capabilities;
}
