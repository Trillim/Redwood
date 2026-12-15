typedef struct {
    unsigned int width, k, dtype;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { BF16 = 10, FP32 = 11 };

static float load_value(device const uchar *input, ulong index, uint dtype) {
    if (dtype == FP32) return ((device const float *)input)[index];
    if (dtype == BF16) return as_type<float>(uint(((device const ushort *)input)[index]) << 16);
    return float(((device const half *)input)[index]);
}

static ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static void store_value(device uchar *output, ulong index, uint dtype, float value) {
    if (dtype == FP32) ((device float *)output)[index] = value;
    else if (dtype == BF16) ((device ushort *)output)[index] = bf16(value);
    else ((device half *)output)[index] = half(value);
}

kernel void select_rows(
    device const uchar *input [[buffer(0)]], device uchar *scores [[buffer(1)]],
    device long *indices [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    ulong base = ulong(row) * p.width;
    uint taken = 0;
    // Each lane owns every 32nd score and tracks its previously selected entries.
    for (uint k = 0; k < p.k; ++k) {
        uint selected = UINT_MAX, nan_end = 0;
        float best = -INFINITY;
        for (uint i = lane; i < p.width; i += 32) {
            if (taken & (1u << (i / 32))) continue;
            float value = load_value(input, base + i, p.dtype);
            if ((as_type<uint>(value) & 0x7fffffffu) > 0x7f800000u) nan_end = i + 1;
            if (value > best || selected == UINT_MAX) {
                best = value;
                selected = i;
            }
        }
        nan_end = simd_max(nan_end);
        if (nan_end) {
            selected = UINT_MAX;
            best = -INFINITY;
            for (uint i = lane; i < p.width; i += 32) {
                if (i < nan_end || (taken & (1u << (i / 32)))) continue;
                float value = load_value(input, base + i, p.dtype);
                if (value > best || selected == UINT_MAX) {
                    best = value;
                    selected = i;
                }
            }
            if (simd_all(selected == UINT_MAX)) selected = nan_end - 1;
        }
        float maximum = simd_max(best);
        uint winner = simd_min(best == maximum ? selected : UINT_MAX);
        if (lane == winner % 32) {
            taken |= 1u << (winner / 32);
            ulong target = ulong(row) * p.k + k;
            indices[target] = long(winner);
            store_value(scores, target, p.dtype, load_value(input, base + winner, p.dtype));
        }
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_topk);

typedef struct {
    size_t rows, width, k;
    uint32_t dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!redwood_float(p->dtype) || p->width > 1024 || p->k > p->width ||
        p->rows > UINT32_MAX / 32) return REDWOOD_ERROR;
    inputs[0] = p->rows * p->width * redwood_itemsize(p->dtype);
    outputs[0] = p->rows * p->k * redwood_itemsize(p->dtype);
    outputs[1] = p->rows * p->k * sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_topk(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->k) return REDWOOD_OK;
    const Layout layout = {p->width, p->k, p->dtype};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {outputs[1], 0}, {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->rows * 32, 1, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_topk, "select_rows", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_topk_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _native_dtype\n"
           "def pattern(x: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    return TopK(x, k=k, rank=rank)\n"
           "def bind(context):\n"
           "    x, scores, indices = context.inputs['x'], *context.outputs\n"
           "    if not x.shape or x.maximum_shape[-1] is None or x.maximum_shape[-1] > 1024:\n"
           "        raise ValueError('TopK requires rows of at most 1024 elements')\n"
           "    if x.dtype not in ('fp16', 'bf16', 'fp32') or scores.dtype != x.dtype or indices.dtype != 'int64':\n"
           "        raise ValueError('TopK requires floating scores and int64 indices')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('TopK requires contiguous rows')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], k=scores.shape[-1], dtype=_native_dtype(x.dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_topk_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}
    };
    static const size_t inputs[] = {2}, outputs[] = {2, 8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields,
        1, 2, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_topk_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
