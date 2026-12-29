typedef struct {
    unsigned int rank;
    unsigned int shape[8], strides[8];
} Domain;

typedef struct {
    Domain outer, inner;
    unsigned int count, input_dtype, output_dtype, lanes;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { BF16 = 10, FP32 = 11 };

static float load_value(device const uchar *input, ulong index, uint dtype) {
    // All dtypes share the two-byte alignment of FP16 views.
    if (dtype == FP32) return as_type<float>(ushort2(((device const packed_ushort2 *)input)[index]));
    if (dtype == BF16) return as_type<float>(uint(((device const ushort *)input)[index]) << 16);
    return float(((device const half *)input)[index]);
}

static ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static void store_value(device uchar *output, ulong index, uint dtype, float value) {
    if (dtype == FP32) ((device packed_ushort2 *)output)[index] = as_type<ushort2>(value);
    else if (dtype == BF16) ((device ushort *)output)[index] = bf16(value);
    else ((device half *)output)[index] = half(value);
}

static uint offset(uint index, constant Domain &d) {
    if (d.rank == 1) return index * d.strides[0];
    uint result = 0;
    for (uint i = d.rank; i > 0; --i) {
        result += (index % d.shape[i - 1]) * d.strides[i - 1];
        index /= d.shape[i - 1];
    }
    return result;
}

kernel void reduce_sum(
    device const uchar *input [[buffer(0)]], device uchar *output [[buffer(1)]],
    constant Layout &p [[buffer(2)]], uint index [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = index / p.lanes;
    uint base = offset(row, p.outer);
    uint first = p.lanes == 1 ? 0 : lane;
    float result = 0;
    for (uint i = first; i < p.count; i += p.lanes) {
        result += load_value(input, base + offset(i, p.inner), p.input_dtype);
    }
    if (p.lanes == 32) result = simd_sum(result);
    if (!first) store_value(output, row, p.output_dtype, result);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_sum);

typedef struct {
    size_t outputs, output_rank, reduce_rank, reduce_count;
    const size_t *output_shape, *output_strides, *reduce_shape, *reduce_strides;
    uint32_t input_dtype, output_dtype;
} Parameters;

static bool domain(size_t rank, const size_t *shape, const size_t *strides,
                   size_t count, size_t *span) {
    if (rank > 8 || !redwood_span(rank, shape, strides, span) || *span > UINT32_MAX) return false;
    size_t product = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] > UINT32_MAX || strides[i] > UINT32_MAX || product * shape[i] > UINT32_MAX) {
            return false;
        }
        product *= shape[i];
    }
    return product == count;
}

static uint32_t lanes(const Parameters *p) {
    bool columns = p->output_rank && p->output_strides[p->output_rank - 1] == 1;
    return p->reduce_count < 16 || (columns && p->outputs >= 128) ? 1 : 32;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t outer, inner;
    if (!redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        p->reduce_count > UINT32_MAX - 32 ||
        !domain(p->output_rank, p->output_shape, p->output_strides, p->outputs, &outer) ||
        !domain(p->reduce_rank, p->reduce_shape, p->reduce_strides, p->reduce_count, &inner) ||
        outer + inner > (size_t)UINT32_MAX + 1 || p->outputs > UINT32_MAX / lanes(p)) return REDWOOD_ERROR;
    inputs[0] = outer && inner ? (outer + inner - 1) * redwood_itemsize(p->input_dtype) : 0;
    outputs[0] = p->outputs * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_sum(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Layout layout = {
        .outer.rank = p->output_rank, .inner.rank = p->reduce_rank,
        .count = p->reduce_count, .input_dtype = p->input_dtype, .output_dtype = p->output_dtype,
        .lanes = lanes(p)
    };
    for (size_t i = 0; i < p->output_rank; ++i) {
        layout.outer.shape[i] = p->output_shape[i];
        layout.outer.strides[i] = p->output_strides[i];
    }
    for (size_t i = 0; i < p->reduce_rank; ++i) {
        layout.inner.shape[i] = p->reduce_shape[i];
        layout.inner.strides[i] = p->reduce_strides[i];
    }
    const RedwoodMetalBinding bindings[] = {
        {p->reduce_count ? inputs[0] : outputs[0], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->outputs * layout.lanes, 1, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_sum, "reduce_sum", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_sum_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _bind_reduction, _contiguous_strides\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    if len(x.shape) > 8 or x.dtype not in ('fp16', 'bf16', 'fp32') or output.dtype not in ('fp16', 'bf16', 'fp32'):\n"
           "        raise ValueError('Metal reduction requires native floats and rank at most eight')\n"
           "    if output.strides and output.strides != _contiguous_strides(output.shape):\n"
           "        raise ValueError('Metal reduction requires contiguous output')\n"
           "    p = _bind_reduction(context)\n"
           "    del p['storage_rows'], p['storage_columns']\n"
           "    return p\n"
           "def pattern(x: Tensor, *, axes: tuple[int, ...], keepdims: bool = False) -> tuple[Tensor, ...]:\n"
           "    return (Sum(x, axes=axes, keepdims=keepdims),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_sum_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"output_rank", "size_t", offsetof(Parameters, output_rank), NULL},
        {"reduce_rank", "size_t", offsetof(Parameters, reduce_rank), NULL},
        {"reduce_count", "size_t", offsetof(Parameters, reduce_count), NULL},
        {"output_shape", "size_t", offsetof(Parameters, output_shape), "output_rank"},
        {"output_strides", "size_t", offsetof(Parameters, output_strides), "output_rank"},
        {"reduce_shape", "size_t", offsetof(Parameters, reduce_shape), "reduce_rank"},
        {"reduce_strides", "size_t", offsetof(Parameters, reduce_strides), "reduce_rank"},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {2};
    static const size_t outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters),
        sizeof(fields) / sizeof(fields[0]), fields, 1, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_sum_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
