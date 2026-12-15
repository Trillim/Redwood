typedef struct {
    unsigned int rank;
    unsigned int shape[8];
    unsigned int a_strides[8];
    unsigned int b_strides[8];
    unsigned int predicate;
} CompareLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

struct BFloat { ushort bits; };

inline float decode(BFloat value) {
    return as_type<float>(uint(value.bits) << 16);
}

template <typename T>
inline bool compare(T a, T b, uint predicate) {
    switch (predicate) {
    case 0: return a == b;
    case 1: return a != b;
    case 2: return a < b;
    case 3: return a <= b;
    case 4: return a > b;
    default: return a >= b;
    }
}

// Preserve the ordering of subnormals that Metal flushes to zero in float comparisons.
inline bool compare(float a, float b, uint predicate) {
    uint x = as_type<uint>(a), y = as_type<uint>(b);
    int ax = x & 0x7fffffff, ay = y & 0x7fffffff;
    if (ax > 0x7f800000 || ay > 0x7f800000) return predicate == 1;
    return compare(x >> 31 ? -ax : ax, y >> 31 ? -ay : ay, predicate);
}

inline bool compare(BFloat a, BFloat b, uint predicate) {
    return compare(decode(a), decode(b), predicate);
}

template <typename T>
kernel void compare_kernel(
    device const T *a [[buffer(0)]],
    device const T *b [[buffer(1)]],
    device uchar *output [[buffer(2)]],
    constant CompareLayout &layout [[buffer(3)]],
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
    output[index] = compare(a[a_index], b[b_index], layout.predicate);
}

#define REGISTER(T) \
    template [[host_name("compare_" #T)]] kernel void compare_kernel<T>( \
        device const T *, device const T *, device uchar *, \
        constant CompareLayout &, uint)
REGISTER(uchar);
REGISTER(char);
REGISTER(short);
REGISTER(ushort);
REGISTER(int);
REGISTER(uint);
REGISTER(long);
REGISTER(ulong);
REGISTER(half);
REGISTER(BFloat);
REGISTER(float);

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_compare);

typedef struct {
    size_t count;
    size_t rank;
    const size_t *shape;
    const size_t *a_strides;
    const size_t *b_strides;
    uint32_t dtype;
    uint32_t predicate;
} CompareParameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const CompareParameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype), count = 1, a_span, b_span;
    if (p->rank > 8 || !bytes || p->predicate >= 6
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
    outputs[0] = count;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_compare(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const CompareParameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    static const char *const entries[] = {
        [REDWOOD_BOOL] = "compare_uchar",
        [REDWOOD_INT8] = "compare_char",
        [REDWOOD_UINT8] = "compare_uchar",
        [REDWOOD_INT16] = "compare_short",
        [REDWOOD_UINT16] = "compare_ushort",
        [REDWOOD_INT32] = "compare_int",
        [REDWOOD_UINT32] = "compare_uint",
        [REDWOOD_INT64] = "compare_long",
        [REDWOOD_UINT64] = "compare_ulong",
        [REDWOOD_FP16] = "compare_half",
        [REDWOOD_BF16] = "compare_BFloat",
        [REDWOOD_FP32] = "compare_float",
    };
    CompareLayout layout = {0};
    layout.predicate = (uint32_t)p->predicate;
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
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_compare, entries[p->dtype], bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_compare_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _compare\n"
           "def pattern(a: Tensor, b: Tensor, *, predicate: str) -> tuple[Tensor, ...]:\n"
           "    return (Compare(a, b, predicate=predicate),)\n"
           "def bind(context):\n"
           "    parameters = _compare(context)\n"
           "    if parameters['rank'] > 8:\n"
           "        raise ValueError('Metal Compare supports rank up to eight')\n"
           "    return parameters\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_compare_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(CompareParameters, count), NULL},
        {"rank", "size_t", offsetof(CompareParameters, rank), NULL},
        {"shape", "size_t", offsetof(CompareParameters, shape), "rank"},
        {"a_strides", "size_t", offsetof(CompareParameters, a_strides), "rank"},
        {"b_strides", "size_t", offsetof(CompareParameters, b_strides), "rank"},
        {"dtype", "uint32_t", offsetof(CompareParameters, dtype), NULL},
        {"predicate", "uint32_t", offsetof(CompareParameters, predicate), NULL},
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(CompareParameters), REDWOOD_ALIGNOF(CompareParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_compare_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
