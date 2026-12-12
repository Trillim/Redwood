typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int a_strides[8];
    unsigned int b_strides[8];
} ModLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

template <typename T>
inline T apply(T a, T b) {
    if (T(-1) > T(0)) return T(ulong(a) % ulong(b));
    if (b == T(-1)) return 0;
    long remainder = long(a) % long(b);
    bool adjust = remainder != 0 && (remainder < 0) != (b < 0);
    return T(adjust ? remainder + long(b) : remainder);
}

template <typename T>
kernel void mod_kernel(
    device const T *a [[buffer(0)]],
    device const T *b [[buffer(1)]],
    device T *output [[buffer(2)]],
    constant ModLayout &layout [[buffer(3)]],
    device atomic_uint *error [[buffer(4)]],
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
    T divisor = b[b_index];
    if (!divisor) {
        atomic_store_explicit(error, 1, memory_order_relaxed);
        return;
    }
    output[index] = apply(a[a_index], divisor);
}

#define REGISTER(T) \
    template [[host_name("mod_" #T)]] kernel void mod_kernel<T>( \
        device const T *, device const T *, device T *, \
        constant ModLayout &, device atomic_uint *, uint)
REGISTER(uchar);
REGISTER(char);
REGISTER(short);
REGISTER(ushort);
REGISTER(int);
REGISTER(uint);
REGISTER(long);
REGISTER(ulong);

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_mod);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
} ModParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const ModParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), count = 1, a_span, b_span;
    if (p->rank > 8 || !bytes || redwood_float(p->dtype)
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
    const ModParameters *p = parameters;
    return redwood_contiguous(p->rank, p->shape, input ? p->b_strides : p->a_strides);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_mod(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const ModParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    static const char *const entries[] = {
        [REDWOOD_BOOL] = "mod_uchar",
        [REDWOOD_INT8] = "mod_char",
        [REDWOOD_UINT8] = "mod_uchar",
        [REDWOOD_INT16] = "mod_short",
        [REDWOOD_UINT16] = "mod_ushort",
        [REDWOOD_INT32] = "mod_int",
        [REDWOOD_UINT32] = "mod_uint",
        [REDWOOD_INT64] = "mod_long",
        [REDWOOD_UINT64] = "mod_ulong",
    };
    ModLayout layout = {0};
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
        {&layout, sizeof(layout)}, {NULL, 0}
    };
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_mod, entries[p->dtype], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_mod_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _binary\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mod(a, b),)\n"
           "def bind(context):\n"
           "    parameters = _binary(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Mod supports rank up to eight')\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_mod_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(ModParameters, count), NULL},
        {"rank", "size_t", offsetof(ModParameters, rank), NULL},
        {"shape", "size_t", offsetof(ModParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(ModParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(ModParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(ModParameters, dtype), NULL},
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(ModParameters), REDWOOD_ALIGNOF(ModParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_mod_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
