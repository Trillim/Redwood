typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int a_strides[8];
    unsigned int b_strides[8];
} DivLayout;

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

inline float apply(float a, float b) {
    // Lift subnormal inputs by 2^24 before the GPU can flush them to zero.
    uint ax = as_type<uint>(a) & 0x7fffffff, bx = as_type<uint>(b) & 0x7fffffff;
    bool small_a = ax && ax < 0x800000, small_b = bx && bx < 0x800000;
    if (small_a && !bx) {
        uint sign = (as_type<uint>(a) ^ as_type<uint>(b)) & 0x80000000;
        return as_type<float>(sign | 0x7f800000);
    }
    if (small_a) a = copysign(float(ax) * 0x1p-125f, a);
    if (small_b) b = copysign(float(bx) * 0x1p-125f, b);
    float ratio = precise::divide(a, b);
    return small_a == small_b ? ratio : ratio * (small_a ? 0x1p-24f : 0x1p24f);
}

inline half apply(half a, half b) {
    return half(precise::divide(float(a), float(b)));
}

inline BFloat apply(BFloat a, BFloat b) {
    return encode(apply(decode(a), decode(b)));
}

template <typename T>
kernel void div_kernel(
    device const T *a [[buffer(0)]],
    device const T *b [[buffer(1)]],
    device T *output [[buffer(2)]],
    constant DivLayout &layout [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    uint a_index = index, b_index = index;
    if (layout.rank) {
        uint remaining = index;
        a_index = b_index = 0;
        for (uint i = layout.rank; i > 1; --i) {
            uint axis = i - 1;
            uint position = remaining % layout.shape[axis];
            remaining /= layout.shape[axis];
            a_index += position * layout.a_strides[axis];
            b_index += position * layout.b_strides[axis];
        }
        a_index += remaining * layout.a_strides[0];
        b_index += remaining * layout.b_strides[0];
    }
    output[index] = apply(a[a_index], b[b_index]);
}

#define REGISTER(T) \
    template [[host_name("div_" #T)]] kernel void div_kernel<T>( \
        device const T *, device const T *, device T *, \
        constant DivLayout &, uint)
REGISTER(half);
REGISTER(BFloat);
REGISTER(float);

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_div);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
} DivParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const DivParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), count = 1, a_span, b_span;
    if (p->rank > 8 || !bytes || !redwood_float(p->dtype)
        || !redwood_span(p->rank, p->shape, p->a_strides, &a_span) || a_span > UINT32_MAX
        || !redwood_span(p->rank, p->shape, p->b_strides, &b_span) || b_span > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || count * p->shape[i] > UINT32_MAX
            || p->a_strides[i] > UINT32_MAX || p->b_strides[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        count *= p->shape[i];
    }
    if (count != p->count) return REDWOOD_ERROR;
    inputs[0] = a_span * bytes;
    inputs[1] = b_span * bytes;
    outputs[0] = count * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (output || input > 1) return false;
    if (!parameters) return true;
    const DivParameters *p = parameters;
    return redwood_contiguous(p->rank, p->shape, input ? p->b_strides : p->a_strides);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_div(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const DivParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    static const char *const entries[] = {
        [REDWOOD_FP16] = "div_half",
        [REDWOOD_BF16] = "div_BFloat",
        [REDWOOD_FP32] = "div_float",
    };
    DivLayout layout = {0};
    if (!redwood_contiguous(p->rank, p->shape, p->a_strides)
        || !redwood_contiguous(p->rank, p->shape, p->b_strides)) {
        layout.rank = (uint32_t)p->rank;
        for (size_t i = 0; i < p->rank; ++i) {
            layout.shape[i] = (uint32_t)p->shape[i];
            layout.a_strides[i] = (uint32_t)p->a_strides[i];
            layout.b_strides[i] = (uint32_t)p->b_strides[i];
        }
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0},
        {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_div, entries[p->dtype], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_div_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _binary\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Div(a, b),)\n"
           "def bind(context):\n"
           "    parameters = _binary(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Div supports rank up to eight')\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_div_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(DivParameters, count), NULL},
        {"rank", "size_t", offsetof(DivParameters, rank), NULL},
        {"shape", "size_t", offsetof(DivParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(DivParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(DivParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(DivParameters, dtype), NULL},
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(DivParameters), REDWOOD_ALIGNOF(DivParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_div_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
