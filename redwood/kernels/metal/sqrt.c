typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int strides[8];
} SqrtLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

struct BFloat { ushort bits; };

inline float decode(BFloat value) {
    return as_type<float>(uint(value.bits) << 16);
}

inline BFloat encode(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffff) > 0x7f800000) return {ushort((bits >> 16) | 64)};
    return {ushort((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)};
}

inline float apply(float x) {
    uint bits = as_type<uint>(x), magnitude = bits & 0x7fffffff;
    if (magnitude && magnitude < 0x800000) {
        if (bits >> 31) return NAN;
        return precise::sqrt(float(magnitude) * 0x1p-125f) * 0x1p-12f;
    }
    return precise::sqrt(x);
}

inline half apply(half x) {
    return half(apply(float(x)));
}

inline BFloat apply(BFloat x) {
    return encode(apply(decode(x)));
}

template <typename T>
kernel void sqrt_kernel(
    device const T *x [[buffer(0)]],
    device T *output [[buffer(1)]],
    constant SqrtLayout &layout [[buffer(2)]],
    uint index [[thread_position_in_grid]]
) {
    uint x_index = index;
    if (layout.rank) {
        uint remaining = index;
        x_index = 0;
        for (uint i = layout.rank; i > 1; --i) {
            uint axis = i - 1;
            uint position = remaining % layout.shape[axis];
            remaining /= layout.shape[axis];
            x_index += position * layout.strides[axis];
        }
        x_index += remaining * layout.strides[0];
    }
    output[index] = apply(x[x_index]);
}

#define REGISTER(T) \
    template [[host_name("sqrt_" #T)]] kernel void sqrt_kernel<T>( \
        device const T *, device T *, \
        constant SqrtLayout &, uint)
REGISTER(half);
REGISTER(BFloat);
REGISTER(float);

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_sqrt);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *strides;
    uint32_t dtype;
} SqrtParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const SqrtParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), count = 1, x_span;
    if (p->rank > 8 || !bytes || !redwood_float(p->dtype)
        || !redwood_span(p->rank, p->shape, p->strides, &x_span) || x_span > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || count * p->shape[i] > UINT32_MAX
            || p->strides[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        count *= p->shape[i];
    }
    if (count != p->count) return REDWOOD_ERROR;
    inputs[0] = x_span * bytes;
    outputs[0] = count * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_sqrt(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const SqrtParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    static const char *const entries[] = {
        [REDWOOD_FP16] = "sqrt_half",
        [REDWOOD_BF16] = "sqrt_BFloat",
        [REDWOOD_FP32] = "sqrt_float",
    };
    SqrtLayout layout = {0};
    if (!redwood_contiguous(p->rank, p->shape, p->strides)) {
        layout.rank = (uint32_t)p->rank;
        for (size_t i = 0; i < p->rank; ++i) {
            layout.shape[i] = (uint32_t)p->shape[i];
            layout.strides[i] = (uint32_t)p->strides[i];
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0},
        {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_sqrt, entries[p->dtype], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_sqrt_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _unary\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Sqrt(x),)\n"
           "def bind(context):\n"
           "    parameters = _unary(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Sqrt supports rank up to eight')\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_sqrt_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(SqrtParameters, count), NULL},
        {"rank", "size_t", offsetof(SqrtParameters, rank), NULL},
        {"shape", "size_t", offsetof(SqrtParameters, shape), "rank"},
        {"strides", "size_t", offsetof(SqrtParameters, strides), "rank"},
        {"dtype", "uint32_t", offsetof(SqrtParameters, dtype), NULL},
    };
    static const size_t inputs[] = {1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(SqrtParameters), REDWOOD_ALIGNOF(SqrtParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_sqrt_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
