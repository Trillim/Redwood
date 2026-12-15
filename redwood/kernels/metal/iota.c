#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void iota32(
    device uint *output [[buffer(0)]],
    constant ulong &start [[buffer(1)]],
    constant ulong &step [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    output[i] = uint(start) + i * uint(step);
}

kernel void iota64(
    device ulong *output [[buffer(0)]],
    constant ulong &start [[buffer(1)]],
    constant ulong &step [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    output[i] = start + i * step;
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_iota);

typedef struct {
    size_t count;
    int64_t start;
    int64_t step;
    uint32_t dtype;
} RedwoodIotaParameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    (void)inputs;
    const RedwoodIotaParameters *p = (const RedwoodIotaParameters *)parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    outputs[0] = 0;
    *scratch = 0;
    if ((p->dtype != REDWOOD_INT32 && p->dtype != REDWOOD_INT64) || p->step == 0 || p->count > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->count * bytes;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_iota(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)inputs;
    (void)scratch;
    const RedwoodIotaParameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {outputs[0], 0}, {&p->start, sizeof(p->start)}, {&p->step, sizeof(p->step)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    const char *entry = p->dtype == REDWOOD_INT32 ? "iota32" : "iota64";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_iota, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_iota_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _iota as bind\n"
           "physical_inputs = ()\n"
           "def pattern(stop: Tensor, *, start = 0, step: int = 1, dtype = \"int64\") -> tuple[Tensor, ...]:\n"
           "    return (Iota(stop, start=start, step=step, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_iota_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodIotaParameters, count), NULL},
        {"start", "int64_t", offsetof(RedwoodIotaParameters, start), NULL},
        {"step", "int64_t", offsetof(RedwoodIotaParameters, step), NULL},
        {"dtype", "uint32_t", offsetof(RedwoodIotaParameters, dtype), NULL},
    };
    static const size_t outputs[] = {8};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodIotaParameters), REDWOOD_ALIGNOF(RedwoodIotaParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 0, 1, requirements, NULL, NULL, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_iota_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
