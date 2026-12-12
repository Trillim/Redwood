typedef struct {
    unsigned int width, rank, shape[8], mask_strides[8], input_dtype, output_dtype;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { INT32 = 5, INT64 = 7, BF16 = 10, FP32 = 11 };

static float load_value(device const uchar *input, ulong index, uint dtype) {
    if (dtype == FP32) return ((device const float *)input)[index];
    if (dtype == BF16) return as_type<float>(uint(((device const ushort *)input)[index]) << 16);
    return float(((device const half *)input)[index]);
}

kernel void masked_maximum(
    device const uchar *input [[buffer(0)]], device const uchar *mask [[buffer(1)]],
    device uchar *output [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint mask_base = 0, coordinate = row;
    for (uint i = p.rank - 1; i > 0; --i) {
        mask_base += (coordinate % p.shape[i - 1]) * p.mask_strides[i - 1];
        coordinate /= p.shape[i - 1];
    }
    uint stride = p.mask_strides[p.rank - 1];
    ulong base = ulong(row) * p.width;
    uint selected = UINT_MAX;
    if (p.input_dtype == INT64) {
        long best = LONG_MIN;
        for (uint i = lane; i < p.width; i += 32) {
            if (!mask[mask_base + i * stride]) continue;
            long value = ((device const long *)input)[base + i];
            if (value > best || selected == UINT_MAX) {
                best = value;
                selected = i;
            }
        }
        int high = int(best >> 32);
        int max_high = simd_max(high);
        uint max_low = simd_max(high == max_high ? uint(best) : 0u);
        if (high != max_high || uint(best) != max_low) selected = UINT_MAX;
    } else {
        float best = -INFINITY;
        uint nan_end = 0;
        for (uint i = lane; i < p.width; i += 32) {
            if (!mask[mask_base + i * stride]) continue;
            float value = load_value(input, base + i, p.input_dtype);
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
            for (uint i = nan_end + lane; i < p.width; i += 32) {
                if (!mask[mask_base + i * stride]) continue;
                float value = load_value(input, base + i, p.input_dtype);
                if (value > best || selected == UINT_MAX) {
                    best = value;
                    selected = i;
                }
            }
            if (simd_all(selected == UINT_MAX)) selected = nan_end - 1;
        }
        if (best != simd_max(best)) selected = UINT_MAX;
    }
    selected = simd_min(selected);
    if (!lane) {
        long index = selected == UINT_MAX ? LONG_MAX : long(selected);
        if (p.output_dtype == INT32) ((device int *)output)[row] = int(index);
        else ((device long *)output)[row] = index;
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_argmax_masked);

typedef struct {
    size_t rows, width, rank;
    const size_t *shape, *mask_strides;
    uint32_t input_dtype, output_dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!p->rank || p->rank > 8 || p->rows > UINT32_MAX / 32 || !p->shape || !p->mask_strides || (!redwood_float(p->input_dtype) && p->input_dtype != REDWOOD_INT64) ||
        (p->output_dtype != REDWOOD_INT32 && p->output_dtype != REDWOOD_INT64) ||
        p->shape[p->rank - 1] != p->width || p->width > INT32_MAX) return REDWOOD_ERROR;
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->shape[i] > UINT32_MAX || p->mask_strides[i] > UINT32_MAX) return REDWOOD_ERROR;
    }
    size_t rows = 1;
    bool empty = false;
    for (size_t axis = 0; axis + 1 < p->rank; ++axis) empty |= p->shape[axis] == 0;
    if (empty) rows = 0;
    else for (size_t axis = 0; axis + 1 < p->rank; ++axis) {
        if (rows > SIZE_MAX / p->shape[axis]) return REDWOOD_ERROR;
        rows *= p->shape[axis];
    }
    size_t output_bytes = redwood_itemsize(p->output_dtype);
    size_t input_bytes = redwood_itemsize(p->input_dtype);
    if (rows != p->rows || rows > SIZE_MAX / output_bytes ||
        (p->width && rows > SIZE_MAX / input_bytes / p->width)) return REDWOOD_ERROR;
    outputs[0] = rows * output_bytes;
    inputs[0] = rows * p->width * input_bytes;
    if (rows && p->width && !redwood_span(p->rank,p->shape,p->mask_strides,&inputs[1])) return REDWOOD_ERROR;
    if (inputs[1] > UINT32_MAX) return REDWOOD_ERROR;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_argmax_masked(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Layout layout = {
        .rank = p->rank, .width = p->width,
        .input_dtype = p->input_dtype, .output_dtype = p->output_dtype
    };
    for (size_t i = 0; i < p->rank; ++i) {
        layout.shape[i] = p->shape[i];
        layout.mask_strides[i] = p->mask_strides[i];
    }
    const RedwoodMetalBinding bindings[] = {
        {p->width ? inputs[0] : outputs[0], 0}, {p->width ? inputs[1] : outputs[0], 0},
        {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->rows * 32, 1, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_argmax_masked, "masked_maximum", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_argmax_masked_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _product, _DTYPE_IDS\n"
           "physical_inputs = ('x','mask')\n"
           "def bind(c):\n"
           "    x, mask, o = c.inputs['x'], c.inputs['mask'], c.outputs[0]\n"
           "    rank = c.attrs['rank']\n"
           "    axis = c.attrs.get('axis',-1)\n"
           "    if not isinstance(rank,int) or rank != len(x.shape) or not 1 <= rank <= 8 or not isinstance(axis,int) or axis not in (-1,rank-1):\n"
           "        raise ValueError('masked Argmax requires the final axis')\n"
           "    if x.dtype not in ('fp16','bf16','fp32','int64') or mask.dtype != 'bool' or o.dtype not in ('int32','int64'):\n"
           "        raise ValueError('masked Argmax requires floating or INT64 scores, a boolean mask and integer indices')\n"
           "    if (x.strides or _contiguous_strides(x.shape)) != _contiguous_strides(x.shape) or o.shape != x.shape[:-1]:\n"
           "        raise ValueError('masked Argmax requires contiguous score rows and an axis-reduced output')\n"
           "    return dict(rows=_product(x.shape[:-1]),width=x.shape[-1],rank=rank,shape=x.shape,\n"
           "                mask_strides=_broadcast_strides(mask.shape,x.shape,mask.strides),\n"
           "                input_dtype=_DTYPE_IDS[x.dtype],output_dtype=_DTYPE_IDS[o.dtype])\n"
           "def pattern(x: Tensor,mask: Tensor,*,axis: int = -1,rank: int,dtype: DType | None = None) -> tuple[Tensor,...]:\n"
           "    result=Argmax(x,axis=axis,rank=rank,mask=mask)\n"
           "    return (result if dtype is None else Cast(result,dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_argmax_masked_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows","size_t",offsetof(Parameters,rows),NULL},
        {"width","size_t",offsetof(Parameters,width),NULL},
        {"rank","size_t",offsetof(Parameters,rank),NULL},
        {"shape","size_t",offsetof(Parameters,shape),"rank"},
        {"mask_strides","size_t",offsetof(Parameters,mask_strides),"rank"},
        {"input_dtype","uint32_t",offsetof(Parameters,input_dtype),NULL},
        {"output_dtype","uint32_t",offsetof(Parameters,output_dtype),NULL}
    };
    static const size_t inputs[] = {2,1}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),REDWOOD_ALIGNOF(Parameters),7,fields,
        2,1,requirements,NULL,inputs,outputs,1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_argmax_masked_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
