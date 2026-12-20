#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, width;
} Parameters;

#if defined(__METAL_VERSION__)

#pragma clang fp reassociate(off)
static inline float total(float v, uint tid, threadgroup float *buf) {
    float part = simd_sum(v);
    if (!(tid % 32)) {
        buf[tid / 32] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tid % 32 < 8 ? buf[tid % 32] : 0.f);
}

kernel void adaptive(device const bfloat *x [[buffer(0)]], device const bfloat *shift [[buffer(1)]],
                     device const bfloat *scale [[buffer(2)]], device char *codes [[buffer(3)]],
                     device float *scales [[buffer(4)]], device atomic_uint *error [[buffer(5)]],
                     constant Parameters &p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[8], squares[8], peaks[8];
    float tile[32], sum = 0;
    uint base = row * p.width + tid;
    for (uint i = 0; i < p.width / 256; ++i) {
        tile[i] = float(x[base + i * 256]);
        sum += tile[i];
    }
    float mean = float(bfloat(total(sum, tid, sums))) / float(p.width);
    float variance = 0;
    for (uint i = 0; i < p.width / 256; ++i) {
        tile[i] -= mean;
        variance += tile[i] * tile[i];
    }
    float denom = sqrt(total(variance, tid, squares) / float(p.width) + 1e-6f);
    float peak = 1e-5f;
    for (uint i = 0; i < p.width / 256; ++i) {
        uint j = tid + i * 256;
        float factor = float(bfloat(1.f + float(scale[j])));
        tile[i] = (tile[i] / denom) * factor + float(shift[j]);
        if ((as_type<uint>(tile[i]) & 0x7f800000u) == 0x7f800000u) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
        }
        peak = max(peak, abs(tile[i]));
    }
    float high = simd_max(peak);
    if (!(tid % 32)) {
        peaks[tid / 32] = high;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mult = precise::divide(127.f, simd_max(peaks[tid % 8]));
    if (!tid) {
        scales[row] = mult;
    }
    for (uint i = 0; i < p.width / 256; ++i) {
        codes[base + i * 256] = char(rint(clamp(tile[i] * mult, -127.f, 127.f)));
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_adaptive_layernorm_quantize);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 256 || p->width > 8192 || p->rows > UINT32_MAX / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * 2;
    inputs[1] = inputs[2] = p->width * 2;
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_adaptive_layernorm_quantize(void *const *outputs,
                                                                       const void *const *inputs, void *scratch,
                                                                       const void *parameters,
                                                                       const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0},  {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0},
                                            {outputs[1], 0}, {NULL, 0},      {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->rows * 256, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_adaptive_layernorm_quantize, "adaptive", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_adaptive_layernorm_quantize_rdl(void) {
    return "from redwood.rdl import Tensor, QuantizeInt8, AdaptiveLayerNorm\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, shift: Tensor, scale: Tensor) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(AdaptiveLayerNorm(x, shift=shift, scale=scale, eps=1e-6))\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    if len(x.shape) != 2 or not x.shape[1].value or x.shape[1].value % 256 or x.shape[1].value > 8192:\n"
           "        raise ValueError('requires aligned channels')\n"
           "    for n in ('x', 'shift', 'scale'):\n"
           "        v = c.inputs[n]\n"
           "        if (\n"
           "            v.dtype != 'bf16'\n"
           "            or v.strides\n"
           "            and v.strides != _contiguous_strides(v.shape)\n"
           "            or n != 'x'\n"
           "            and v.shape != x.shape[1:]\n"
           "        ):\n"
           "            raise ValueError('requires BF16 rows and affine vectors')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_adaptive_layernorm_quantize_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {2, 2, 2}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  2,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_adaptive_layernorm_quantize_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
