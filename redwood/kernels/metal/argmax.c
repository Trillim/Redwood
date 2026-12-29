typedef struct {
    unsigned int width, blocks, input_dtype, output_dtype;
} ArgmaxLayout;

enum { BLOCK = 512 };

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { INT32 = 5, INT64 = 7, BF16 = 10, FP32 = 11 };

static float score(device const uchar *input, ulong index, uint dtype) {
    if (dtype == FP32) return ((device const float *)input)[index];
    if (dtype == BF16) return as_type<float>(uint(((device const ushort *)input)[index]) << 16);
    return float(((device const half *)input)[index]);
}

static uint2 best_block(device const uchar *input, uint row, uint block, uint lane,
                        constant ArgmaxLayout &p) {
    uint begin = block * BLOCK, end = min(begin + BLOCK, p.width);
    ulong base = ulong(row) * p.width;
    float best = -INFINITY;
    uint selected = UINT_MAX, unordered = 0;
    for (uint i = begin + lane; i < end; i += 32) {
        float value = score(input, base + i, p.input_dtype);
        if ((as_type<uint>(value) & 0x7fffffffu) > 0x7f800000u) unordered = i + 1;
        if (value > best || selected == UINT_MAX) {
            best = value;
            selected = i;
        }
    }
    // A NaN resets the serial comparison. Only the suffix after the last NaN can win.
    unordered = simd_max(unordered);
    if (unordered) {
        selected = UINT_MAX;
        best = -INFINITY;
        for (uint i = unordered + lane; i < end; i += 32) {
            float value = score(input, base + i, p.input_dtype);
            if (value > best || selected == UINT_MAX) {
                best = value;
                selected = i;
            }
        }
    }
    float maximum = simd_max(best);
    uint winner = simd_min(best == maximum ? selected : UINT_MAX);
    if (unordered == end && unordered != 0) return uint2(UINT_MAX, (end - 1) | 0x80000000u);
    return uint2(as_type<uint>(maximum), winner | (unordered ? 0x80000000u : 0u));
}

kernel void block_maxima(
    device const uchar *input [[buffer(0)]], device uint2 *partials [[buffer(1)]],
    constant ArgmaxLayout &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint2 result = best_block(input, group.y, group.x, lane, p);
    if (!lane) partials[ulong(group.y) * p.blocks + group.x] = result;
}

kernel void select_maximum(
    device const uchar *source [[buffer(0)]], device uchar *output [[buffer(1)]],
    constant ArgmaxLayout &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint selected;
    if (p.input_dtype == INT32 || p.input_dtype == INT64) {
        ulong base = ulong(row) * p.width;
        long best = LONG_MIN;
        selected = UINT_MAX;
        for (uint i = lane; i < p.width; i += 32) {
            long value = p.input_dtype == INT32 ? ((device const int *)source)[base + i]
                                                 : ((device const long *)source)[base + i];
            if (value > best || selected == UINT_MAX) {
                best = value;
                selected = i;
            }
        }
        // Metal SIMD reductions operate on 32-bit values. Compare the signed high word first.
        int high = int(best >> 32);
        bool leading = high == simd_max(high);
        uint low = simd_max(leading ? uint(best) : 0u);
        selected = simd_min(leading && uint(best) == low ? selected : UINT_MAX);
    } else if (p.blocks <= 1) {
        selected = best_block(source, row, 0, lane, p).y & 0x7fffffffu;
    } else {
        device const uint2 *partials = ((device const uint2 *)source) + ulong(row) * p.blocks;
        uint start = 0;
        for (uint b = lane; b < p.blocks; b += 32) {
            if (partials[b].y >> 31) start = b;
        }
        start = simd_max(start);
        float best = -INFINITY;
        selected = UINT_MAX;
        for (uint b = start + lane; b < p.blocks; b += 32) {
            uint2 partial = partials[b];
            float value = as_type<float>(partial.x);
            uint index = partial.y & 0x7fffffffu;
            if (partial.x == UINT_MAX) {
                if (b + 1 < p.blocks) continue;
                value = -INFINITY;
            }
            if (value > best || selected == UINT_MAX) {
                best = value;
                selected = index;
            }
        }
        float maximum = simd_max(best);
        selected = simd_min(best == maximum ? selected : UINT_MAX);
    }
    if (!lane) {
        long index = p.width ? long(selected) : LONG_MAX;
        if (p.output_dtype == INT32) ((device int *)output)[row] = int(index);
        else ((device long *)output)[row] = index;
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_argmax);

typedef struct {
    size_t rows, width;
    uint32_t input_dtype, output_dtype;
} Parameters;

static size_t blocks(const Parameters *p) {
    return redwood_float(p->input_dtype) ? (p->width + BLOCK - 1) / BLOCK : 1;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((!redwood_float(p->input_dtype) && p->input_dtype != REDWOOD_INT32 &&
         p->input_dtype != REDWOOD_INT64) || (p->output_dtype != REDWOOD_INT32 &&
        p->output_dtype != REDWOOD_INT64) || p->width > INT32_MAX ||
        p->rows > UINT32_MAX / 32 ||
        (p->width && p->rows > SIZE_MAX / p->width / redwood_itemsize(p->input_dtype))) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * redwood_itemsize(p->input_dtype);
    outputs[0] = p->rows * redwood_itemsize(p->output_dtype);
    *scratch = blocks(p) > 1 ? p->rows * blocks(p) * 8 : 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_argmax(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    const ArgmaxLayout layout = {
        p->width, blocks(p), p->input_dtype, p->output_dtype
    };
    const void *source = p->width ? inputs[0] : outputs[0];
    if (layout.blocks > 1) {
        const RedwoodMetalBinding blocks[] = {
            {source, 0}, {scratch, 0}, {&layout, sizeof(layout)}
        };
        const RedwoodMetalGrid grid = {{layout.blocks * 32, p->rows, 1}, {32, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_argmax, "block_maxima", blocks, grid);
        if (status != REDWOOD_OK) return status;
        source = scratch;
    }
    const RedwoodMetalBinding bindings[] = {
        {source, 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->rows * 32, 1, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_argmax, "select_maximum", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_argmax_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def pattern(x: Tensor, *, axis: int = -1, rank: int, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    result = Argmax(x, axis=axis, rank=rank)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "def bind(context):\n"
           "    x, out = context.inputs['x'], context.outputs[0]\n"
           "    if not x.shape or context.attrs.get('axis', -1) not in (-1, len(x.shape) - 1):\n"
           "        raise ValueError('Argmax requires the final axis')\n"
           "    if x.dtype not in ('fp16','bf16','fp32','int32','int64') or out.dtype not in ('int32','int64'):\n"
           "        raise ValueError('Argmax requires floating or signed INT32/INT64 scores and integer indices')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, out)):\n"
           "        raise ValueError('Argmax requires contiguous rows')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1],\n"
           "                input_dtype=_native_dtype(x.dtype), output_dtype=_native_dtype(out.dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_argmax_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {8}, outputs[] = {8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 1, 1,
        requirements, NULL, inputs, outputs, 8
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_argmax_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
