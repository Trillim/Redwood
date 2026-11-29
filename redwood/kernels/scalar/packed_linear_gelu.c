#include "common.h"
#include <math.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

enum { TILE_SIZE = 16 };

typedef struct {
    size_t tokens, width, outputs;
    uint32_t input_dtype, output_dtype;
    uint32_t weight_dtype, bias_dtype, use_tanh;
} Parameters;

typedef struct {
    void *output;
    const void *const *inputs;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static bool packed(uint32_t dtype) {
    return dtype >= REDWOOD_ROW_INT8 && dtype <= REDWOOD_MXFP4;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    *scratch = outputs[0] = 0;
    memset(inputs, 0, 3 * sizeof(*inputs));
    if (!redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype) ||
        !packed(p->weight_dtype) ||
        !redwood_float(p->bias_dtype) ||
        p->use_tanh > 1) {
        return REDWOOD_ERROR;
    }
    if (p->tokens == 0 || p->outputs == 0) {
        return REDWOOD_OK;
    }
    if (!redwood_packed_payload_size(p->tokens, p->outputs, p->output_dtype, outputs) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->input_dtype, inputs)) {
        return REDWOOD_ERROR;
    }
    if (p->width != 0 && p->outputs != 0 &&
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, inputs + 1)) {
        return REDWOOD_ERROR;
    }
    if (!redwood_packed_payload_size(1, p->outputs, p->bias_dtype, inputs + 2)) {
        return REDWOOD_ERROR;
    }
    return REDWOOD_OK;
}

static RedwoodStatus dot(
    const void *input, uint32_t input_dtype, size_t row,
    const void *weight, uint32_t weight_dtype, size_t column,
    size_t width, size_t outputs, const RedwoodKernelContext *context, float *result
) {
    size_t x_start = row * width;
    size_t w_start = column * width;
    size_t k = 0;
    float sum = 0.0f;
    for (; k < width; ++k) {
        if (k % 256 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float x = redwood_load(input, x_start + k, input_dtype).f;
        float w = redwood_packed_read_float(weight, w_start + k, weight_dtype, outputs, width);
        sum += x * w;
    }
    *result = sum;
    return REDWOOD_OK;
}

static float gelu(float x, bool use_tanh) {
    float cdf;
    if (use_tanh) {
        float cube = (x * x) * x;
        float value = (x + cube * 0.044715f) * 0.7978845608028654f;
        float e = expf(-fabsf(value * 2.0f));
        float sigmoid = value >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
        cdf = sigmoid * 2.0f - 1.0f;
    } else {
        cdf = erff(x * 0.7071067811865476f);
    }
    return (x * 0.5f) * (cdf + 1.0f);
}

static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t total = p->tokens * p->outputs;
    size_t first = tile * TILE_SIZE;
    size_t end = total - first < TILE_SIZE ? total : first + TILE_SIZE;
    for (size_t index = first; index < end; ++index) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t row = index / p->outputs, column = index % p->outputs;
        float value;
        RedwoodStatus status = dot(
            task->inputs[0], p->input_dtype, row, task->inputs[1], p->weight_dtype,
            column, p->width, p->outputs, task->context, &value
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        value += redwood_load(task->inputs[2], column, p->bias_dtype).f;
        value = gelu(value, p->use_tanh != 0);
        redwood_store(task->output, index, p->output_dtype, (RedwoodValue){.f = value});
    }
    return task->context->is_cancelled(task->context->cancellation_context)
        ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_packed_linear_gelu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_sizes[3], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, input_sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || output_size == 0) {
        return status;
    }
    const Parameters *p = parameters;
    (void)scratch;
    Task task = {outputs[0], inputs, p, context};
    size_t count = p->tokens * p->outputs;
    size_t tiles = count / TILE_SIZE + (count % TILE_SIZE != 0);
    return tiles == 1 ? project(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_packed_linear_gelu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product, _storage_shape\n"
           "physical_inputs = ('x', 'weight', 'bias')\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, bias = (context.inputs[name] for name in physical_inputs)\n"
           "    output = context.outputs[0]\n"
           "    floating = {'fp16', 'bf16', 'fp32'}\n"
           "    packed = {'row_int8', 'mat_ternary', 'grp_int8', 'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_binary', 'grp_ternary', 'mxfp4'}\n"
           "    if not x.shape or x.dtype not in floating or output.dtype not in floating:\n"
           "        raise ValueError('packed fusion requires floating activations and output')\n"
           "    for tensor in (*context.inputs.values(), output):\n"
           "        strides = _contiguous_strides(tensor.shape)\n"
           "        if (tensor.strides or strides) != strides:\n"
           "            raise ValueError('packed fusion requires contiguous tensors')\n"
           "    matrices = weight, \n"
           "    for matrix in matrices:\n"
           "        if len(matrix.shape) != 2 or _storage_shape(matrix) != matrix.shape:\n"
           "            raise ValueError('packed fusion requires complete canonical matrices')\n"
           "    if weight.dtype not in packed or x.shape[-1] != weight.shape[1]:\n"
           "        raise ValueError('packed fusion requires compatible compressed base weights')\n"
           "    if bias.dtype not in floating or bias.shape != weight.shape[:1]:\n"
           "        raise ValueError('packed projection requires a floating channel bias')\n"
           "    approximate = context.attrs.get('approximate', 'none')\n"
           "    if approximate not in ('none', 'tanh'):\n"
           "        raise ValueError('invalid GELU approximation')\n"
           "    if output.shape != (*x.shape[:-1], weight.shape[0]):\n"
           "        raise ValueError('incompatible packed fusion output dimensions')\n"
           "    return dict(\n"
           "        tokens=_product(x.shape[:-1]), width=x.shape[-1],\n"
           "        outputs=weight.shape[0],\n"
           "        input_dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[output.dtype],\n"
           "        weight_dtype=_DTYPE_IDS[weight.dtype],\n"
           "        bias_dtype=_DTYPE_IDS[bias.dtype],\n"
           "        use_tanh=int(approximate == 'tanh'),\n"
           "    )\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, approximate: str = 'none', dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    result = Gelu(Linear(x, weight, bias=bias), approximate=approximate)\n"
           "    return (result if dtype == 'fp32' else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_packed_linear_gelu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"use_tanh", "uint32_t", offsetof(Parameters, use_tanh), NULL},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_packed_linear_gelu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
