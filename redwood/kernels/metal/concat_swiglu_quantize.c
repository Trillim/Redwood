#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, width, prefix;
} Parameters;

#if defined(__METAL_VERSION__)

#pragma clang fp contract(off) reassociate(off)
static inline bfloat4 gate(bfloat4 a, bfloat4 b) {
    float4 x = float4(a);
    float4 e = float4(bfloat4(exp(-abs(x))));
    float4 d = float4(bfloat4(1.f + e));
    float4 sig = select(float4(bfloat4(precise::divide(e, d))), precise::divide(float4(1), d), x >= 0.f);
    return bfloat4((x * sig) * float4(b));
}

kernel void combine(device const bfloat4 *attention [[buffer(0)]], device const bfloat4 *qkv_mlp [[buffer(1)]],
                    device char4 *out [[buffer(2)]], device float *scales [[buffer(3)]],
                    device atomic_uint *error [[buffer(4)]], constant Parameters &p [[buffer(5)]],
                    uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[8];
    float4 tile[16];
    float4 peak = 1e-5f;
    uint width = p.width / 4, prefix = p.prefix / 4;
    for (uint col = tid; col < width; col += 256) {
        float4 v;
        if (col < prefix) {
            v = float4(attention[row * prefix + col]);
        } else {
            uint index = row * (2 * width + prefix) + 2 * prefix + col;
            v = float4(gate(qkv_mlp[index], qkv_mlp[index + width - prefix]));
        }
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

REDWOOD_METAL_LIBRARY(redwood_metal_concat_swiglu_quantize);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width > 16384 || p->prefix >= p->width || p->rows > 65536 || p->width % 16 ||
        p->prefix % 16 || !p->prefix) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->prefix * 2;
    inputs[1] = p->rows * (2 * p->width + p->prefix) * 2;
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_concat_swiglu_quantize(void *const *outputs, const void *const *inputs,
                                                                  void *scratch, const void *parameters,
                                                                  const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0},  {inputs[1], 0}, {outputs[0], 0},
                                            {outputs[1], 0}, {NULL, 0},      {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->rows * 256, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_concat_swiglu_quantize, "combine", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_concat_swiglu_quantize_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(attention: Tensor, projected: Tensor) -> tuple[Tensor, ...]:\n"
           "    mlp = Cast(SwiGLU(Slice(projected, axis=1, start=Mul(Dim(attention, 1), 3), rank=2)), 'bf16')\n"
           "    joined = Concat((attention, mlp), axis=1, rank=2)\n"
           "    return QuantizeInt8(Reshape(Reshape(joined, (-1,)), (Dim(projected, 0), -1)))\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    a, p = c.inputs['attention'], c.inputs['projected']\n"
           "    for v in (a, p):\n"
           "        if (\n"
           "            len(v.shape) != 2\n"
           "            or not v.shape[1].value\n"
           "            or v.shape[0] != p.shape[0]\n"
           "            or v.dtype != 'bf16'\n"
           "            or v.strides\n"
           "            and v.strides != _contiguous_strides(v.shape)\n"
           "        ):\n"
           "            raise ValueError('requires matching contiguous BF16 rows')\n"
           "    prefix = a.shape[1].value\n"
           "    tail = p.shape[1].value - 3 * prefix\n"
           "    if tail <= 0 or tail % 32 or prefix % 16 or prefix + tail // 2 > 16384 or p.maximum_shape[0] > 65536:\n"
           "        raise ValueError('expected aligned QKV and gated projection')\n"
           "    return dict(rows=p.shape[0], width=prefix + tail // 2, prefix=prefix)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_concat_swiglu_quantize_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
    };
    static const size_t inputs[] = {8, 8}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  2,
                                                  2,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_concat_swiglu_quantize_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
