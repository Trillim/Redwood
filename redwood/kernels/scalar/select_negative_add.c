#include "common.h"

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    (void)parameters;
    inputs[0] = inputs[1] = outputs[0] = sizeof(uint64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_select_negative_add(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    (void)parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    RedwoodValue value = redwood_load(inputs[0], 0, REDWOOD_INT64);
    if (value.i < 0) {
        value.u += redwood_load(inputs[1], 0, REDWOOD_INT64).u;
    }
    redwood_store(outputs[0], 0, REDWOOD_INT64, value);
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_scalar_select_negative_add_rdl(void) {
    return "from redwood.rdl import Add, Compare, Select, Tensor\n"
           "physical_inputs = ('when_false', 'when_true')\n"
           "def pattern(when_false: Tensor, when_true: Tensor) -> tuple[Tensor, ...]:\n"
           "    x, offset = when_false, when_true\n"
           "    return (Select(Compare(x, 0, predicate='lt'), Add(x, offset), x),)\n"
           "def bind(c):\n"
           "    if any(value.dtype != 'int64' or value.shape != () for value in (*c.inputs.values(), *c.outputs)):\n"
           "        raise ValueError('expected int64 scalars')\n"
           "    return {}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_select_negative_add_parameters(void) {
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        0, 1, 0, NULL, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_select_negative_add_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
