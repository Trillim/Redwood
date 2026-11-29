#include "common.h"

enum { CHUNK = 256 };

typedef struct {
    size_t width;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->width > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_cumsum(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const float *input = inputs[0];
    float *output = outputs[0];
    float value = 0.0f;
    for (size_t first = 0; first < p->width;) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = p->width - first < CHUNK ? p->width : first + CHUNK;
        for (size_t i = first; i < end; ++i) {
            value += input[i];
            output[i] = value;
        }
        first = end;
    }
    return context->is_cancelled(context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_scalar_cumsum_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x',)\n"
           "\n"
           "def pattern(x: Tensor, *, rank: int) -> tuple[Tensor, ...]:\n"
           "    if rank != 1:\n"
           "        raise ValueError('CumSum requires rank one')\n"
           "    return (CumSum(x, rank=rank),)\n"
           "\n"
           "def bind(context):\n"
           "    x = context.inputs['x']\n"
           "    output, = context.outputs\n"
           "    if (x.dtype != 'fp32' or len(x.shape) != 1 or x.strides != _contiguous_strides(x.shape) or\n"
           "            output.dtype != x.dtype or len(output.shape) != 1):\n"
           "        raise ValueError('CumSum requires matching contiguous FP32 vectors')\n"
           "    return {'width': x.shape[0]}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_cumsum_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t alignments[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 1, fields, 1, 1,
        requirements, NULL, alignments, alignments, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_cumsum_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
