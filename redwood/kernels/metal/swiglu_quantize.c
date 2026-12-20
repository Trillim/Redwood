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

#pragma clang fp contract(off) reassociate(off)
static inline float4 gate(bfloat4 a, bfloat4 b) {
    float4 x = float4(a);
    float4 e = float4(bfloat4(exp(-abs(x))));
    float4 d = float4(bfloat4(1.f + e));
    float4 sig = select(float4(bfloat4(precise::divide(e, d))), precise::divide(float4(1), d), x >= 0.f);
    return (x * sig) * float4(b);
}

kernel void combine(device const bfloat4 *mlp [[buffer(0)]], device char4 *out [[buffer(1)]],
                    device float *scales [[buffer(2)]], device atomic_uint *error [[buffer(3)]],
                    constant Parameters &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                    ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[8];
    float4 tile[16];
    float4 peak = 1e-5f;
    uint width = p.width / 4;
    for (uint col = tid; col < width; col += 256) {
        uint index = row * 2 * width + col;
        float4 v = gate(mlp[index], mlp[index + width]);
        tile[col / 256] = v;
        if (any((as_type<uint4>(v) & 0x7f800000u) == 0x7f800000u)) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
        }
        peak = max(peak, abs(v));
    }
    float high = simd_max(max(max(peak.x, peak.y), max(peak.z, peak.w)));
    if (!lane) {
        peaks[tid / 32] = high;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = precise::divide(127.f, simd_max(peaks[lane % 8]));
    if (!tid) {
        scales[row] = scale;
    }
    for (uint col = tid; col < width; col += 256) {
        out[row * width + col] = char4(rint(clamp(tile[col / 256] * scale, -127.f, 127.f)));
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_swiglu_quantize);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width > 16384 || p->rows > 65536 || p->width % 16) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * 4;
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_swiglu_quantize(void *const *outputs, const void *const *inputs,
                                                           void *scratch, const void *parameters,
                                                           const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {outputs[1], 0}, {NULL, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->rows * 256, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_swiglu_quantize, "combine", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_swiglu_quantize_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(SwiGLU(x))\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    if (\n"
           "        len(x.shape) != 2\n"
           "        or not x.shape[1].value\n"
           "        or x.shape[1].value % 32\n"
           "        or x.shape[1].value > 32768\n"
           "        or x.maximum_shape[0] > 65536\n"
           "        or x.dtype != 'bf16'\n"
           "        or x.strides\n"
           "        and x.strides != _contiguous_strides(x.shape)\n"
           "    ):\n"
           "        raise ValueError('requires aligned BF16 gated input')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1].value // 2)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_swiglu_quantize_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {8}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  1,
                                                  2,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_swiglu_quantize_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
