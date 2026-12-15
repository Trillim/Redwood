typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int a_strides[8];
    unsigned int b_strides[8];
} AddLayout;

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

template <typename T>
inline T apply(T a, T b) {
    return T(ulong(a) + ulong(b));
}

inline float apply(float a, float b) {
    return a + b;
}

inline half apply(half a, half b) {
    return half(float(a) + float(b));
}

inline BFloat apply(BFloat a, BFloat b) {
    return encode(decode(a) + decode(b));
}

template <typename T>
kernel void add_kernel(
    device const T *a [[buffer(0)]],
    device const T *b [[buffer(1)]],
    device T *output [[buffer(2)]],
    constant AddLayout &layout [[buffer(3)]],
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
    template [[host_name("add_" #T)]] kernel void add_kernel<T>( \
        device const T *, device const T *, device T *, \
        constant AddLayout &, uint)
REGISTER(uchar);
REGISTER(ushort);
REGISTER(uint);
REGISTER(ulong);
REGISTER(half);
REGISTER(BFloat);
REGISTER(float);

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_add);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
} AddParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const AddParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), count = 1, a_span, b_span;
    if (p->rank > 8 || !bytes || p->dtype == REDWOOD_BOOL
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
    const AddParameters *p = parameters;
    return redwood_contiguous(p->rank, p->shape, input ? p->b_strides : p->a_strides);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_add(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const AddParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    static const char *const entries[] = {
        [REDWOOD_INT8] = "add_uchar",
        [REDWOOD_UINT8] = "add_uchar",
        [REDWOOD_INT16] = "add_ushort",
        [REDWOOD_UINT16] = "add_ushort",
        [REDWOOD_INT32] = "add_uint",
        [REDWOOD_UINT32] = "add_uint",
        [REDWOOD_INT64] = "add_ulong",
        [REDWOOD_UINT64] = "add_ulong",
        [REDWOOD_FP16] = "add_half",
        [REDWOOD_BF16] = "add_BFloat",
        [REDWOOD_FP32] = "add_float",
    };
    AddLayout layout = {0};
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
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_add, entries[p->dtype], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_add_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _binary\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(a, b),)\n"
           "def bind(context):\n"
           "    parameters = _binary(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Add supports rank up to eight')\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_add_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(AddParameters, count), NULL},
        {"rank", "size_t", offsetof(AddParameters, rank), NULL},
        {"shape", "size_t", offsetof(AddParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(AddParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(AddParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(AddParameters, dtype), NULL},
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(AddParameters), REDWOOD_ALIGNOF(AddParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_add_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
