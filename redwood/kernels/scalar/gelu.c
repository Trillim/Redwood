#include "common.h"
#include <math.h>
typedef struct {
    size_t count;
    uint32_t input_dtype;
    uint32_t output_dtype;
} Parameters;
typedef struct {
    void *output;
    const void *input;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static float round_native(float value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    return value;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype))
        return REDWOOD_ERROR;
    if (p->count > SIZE_MAX / 4) return REDWOOD_ERROR;
    inputs[0] = p->count * redwood_itemsize(p->input_dtype);
    outputs[0] = p->count * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
}
static RedwoodStatus apply(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
    size_t begin = tile * 1024, end = p->count - begin < 1024 ? p->count : begin + 1024;
    for (size_t i = begin; i < end; ++i) {
        float x = redwood_load(t->input, i, p->input_dtype).f;
        RedwoodValue value;
        if (p->input_dtype == REDWOOD_FP16) {
            float argument = round_native(x * round_native(0.7071067811865476f, REDWOOD_FP16), REDWOOD_FP16);
            float cdf = round_native(erff(argument), REDWOOD_FP16);
            float half = round_native(x * 0.5f, REDWOOD_FP16);
            float shifted = round_native(cdf + 1.0f, REDWOOD_FP16);
            value.f = round_native(half * shifted, REDWOOD_FP16);
        } else {
            value.f = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
            if (p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_FP16) {
                value.f = round_native(value.f, REDWOOD_BF16);
            }
        }
        redwood_store(t->output, i, p->output_dtype, value);
    }
    return REDWOOD_OK;
}
static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (!parameters) return false;
    const Parameters *p = parameters;
    return output == 0 && input == 0 && p->input_dtype == p->output_dtype;
}
REDWOOD_KERNEL RedwoodStatus redwood_scalar_gelu(void *const *outputs, const void *const *inputs, void *scratch,
                                                 const void *parameters, const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    (void)scratch;
    const Parameters *p = parameters;
    Task task = {outputs[0], inputs[0], p, context};
    size_t tiles = p->count / 1024 + (p->count % 1024 != 0);
    return tiles == 1 ? apply(&task, 0, 0)
                      : context->thread_pool->run(context->thread_pool->context, tiles, apply, &task);
}
REDWOOD_KERNEL const char *redwood_scalar_gelu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _DTYPE_IDS, _rmsnorm\n"
           "def bind(c):\n"
           "    x, output = c.inputs['x'], c.outputs[0]\n"
           "    if c.attrs.get('approximate', 'none') != 'none' or x.shape != output.shape:\n"
           "        raise ValueError('fused GELU requires the erf definition and matching shapes')\n"
           "    for value in (*c.inputs.values(), *c.outputs):\n"
           "        if value.dtype not in {'fp16', 'bf16', 'fp32'} or (value.strides or _contiguous_strides(value.shape)) != _contiguous_strides(value.shape):\n"
           "            raise ValueError('kernel requires contiguous floating tensors')\n"
           "    return {'count': _product(x.shape), 'input_dtype': _DTYPE_IDS[x.dtype], 'output_dtype': _DTYPE_IDS[output.dtype]}\n"
           "def pattern(x: Tensor, *, approximate: str = 'none', dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (Gelu(x, approximate=approximate) if dtype is None else Cast(Gelu(x, approximate=approximate), dtype),)\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_gelu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 1, requirements, can_alias, inputs, outputs, 1};
    return &schema;
}
REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_gelu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
