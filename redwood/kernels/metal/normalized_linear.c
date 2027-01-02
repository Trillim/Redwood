typedef struct {
    unsigned int rows;
    unsigned int width;
    unsigned int cols;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

#include <metal_simdgroup_matrix>

kernel void single(
    device const packed_float4 *x [[buffer(0)]], device const packed_float4 *w [[buffer(1)]],
    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float2 parts[16];
    uint k = p.width / 4;
    float2 sum = 0;
    for (uint i = tid; i < k; i += 512) {
        float4 a = x[group.y * k + i];
        float4 b = w[group.x * k + i];
        sum += float2(dot(a, b), dot(a, a));
    }
    sum = simd_sum(sum);
    if (!lane) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    sum = simd_sum(lane < 16 ? parts[lane] : float2(0));
    if (!lane) out[group.y * p.cols + group.x] = sum.x * rsqrt(sum.y / float(p.width) + p.eps);
}

// Multiple independent SIMD groups split a long reduction. Each computes
// the row norm alongside its matrix products, sharing the activation reads.
kernel void project(
    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[8][32][9];
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint r = group.y * 8 + row;
    x += min(r, p.rows - 1) * p.width;
    float norm = 0;
    simdgroup_float8x8 sum[4];
    for (uint i = 0; i < 4; ++i) sum[i] = simdgroup_float8x8(0);
    for (uint k = sg * 8; k < p.width; k += 64) {
        simdgroup_float8x8 a;
        float2 v = *reinterpret_cast<device const packed_float2 *>(x + k + col);
        norm += dot(v,v);
        a.thread_elements()[0] = v.x;
        a.thread_elements()[1] = v.y;
        for (uint j = 0; j < 4; ++j) {
            if (j * 8 >= p.cols) break;
            simdgroup_float8x8 b;
            simdgroup_load(b, w + j * 8 * p.width + k, p.width, ulong2(0), true);
            simdgroup_multiply_accumulate(sum[j], a, b, sum[j]);
        }
    }
    for (uint j = 0; j < 4; ++j) {
        partial[sg][lane][2*j] = sum[j].thread_elements()[0];
        partial[sg][lane][2*j+1] = sum[j].thread_elements()[1];
    }
    partial[sg][lane][8] = norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg || r >= p.rows) return;
    float squares = 0;
    for (uint i = 0; i < 8; ++i) squares += partial[i][lane][8];
    squares += simd_shuffle_xor(squares, ushort(1));
    squares += simd_shuffle_xor(squares, ushort(8));
    float inv = rsqrt(squares / float(p.width) + p.eps);
    for (uint j = 0; j < p.cols / 8; ++j) {
        for (uint t = 0; t < 2; ++t) {
            float value = 0;
            for (uint i = 0; i < 8; ++i) value += partial[i][lane][2*j+t];
            out[r * p.cols + j * 8 + col + t] = value * inv;
        }
    }
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_normalized_linear);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 64 || !p->cols || p->cols > 32 || p->cols % 8 ||
        !isfinite(p->eps) || p->eps < 0 || p->width > UINT32_MAX / p->cols ||
        p->rows > UINT32_MAX / p->width) return REDWOOD_ERROR;
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->cols * p->width * sizeof(float);
    outputs[0] = p->rows * p->cols * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_normalized_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    if (p->rows <= 8) {
        const RedwoodMetalGrid vec = {{512 * p->cols, p->rows, 1}, {512, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_normalized_linear, "single", bindings, vec);
    }
    const RedwoodMetalGrid grid = {{256, (p->rows + 7) / 8, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_normalized_linear, "project", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_normalized_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def NormalizedLinear(x: Tensor, w: Tensor, *, eps: float):\n"
           "    return Linear(RMSNorm(x, eps=eps), w)\n"
           "\n"
           "def pattern(x: Tensor, w: Tensor, *, eps: float):\n"
           "    return (NormalizedLinear(x, w, eps=eps),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    x, w = c.inputs['x'], c.inputs['w']\n"
           "    rows, width = x.shape\n"
           "    cols, inner = w.shape\n"
           "    if (inner != width or not width.value or width.value % 64 or not cols.value or\n"
           "        cols.value > 32 or cols.value % 8 or c.outputs[0].shape != (rows, cols)):\n"
           "        raise ValueError('expected a narrow projection with aligned dimensions')\n"
           "    return dict(rows=rows, width=width, cols=cols, eps=c.attrs['eps'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_normalized_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"cols", "uint32_t", offsetof(Parameters, cols), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_normalized_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
