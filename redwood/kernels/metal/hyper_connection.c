typedef struct {
    unsigned int rows, width;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void coefficients(
    device const packed_float4 *mix [[buffer(0)]],
    device const float *scale [[buffer(1)]],
    device const packed_float4 *base [[buffer(2)]],
    device packed_float4 *post [[buffer(3)]],
    device packed_float4 *weights [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    mix += row * 6;
    weights += row * 5;
    float4 pre = float4(mix[0]) * scale[0] + float4(base[0]);
    float4 out = float4(mix[1]) * scale[1] + float4(base[1]);
    weights[0] = 1.0f / (1.0f + precise::exp(-pre)) + 1e-6f;
    post[row] = 2.0f / (1.0f + precise::exp(-out));
    float4 a[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        float4 x = float4(mix[2 + i]) * scale[2] + float4(base[2 + i]);
        a[i] = precise::exp(x - max(max(x.x, x.y), max(x.z, x.w)));
    }
    for (uint step = 0; step < 20; ++step) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            float4 x = a[i];
            a[i] = x / (x.x + x.y + x.z + x.w + 1e-6f);
            if (!step) a[i] += 1e-6f;
        }
        float4 sum = a[0] + a[1] + a[2] + a[3] + 1e-6f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) a[i] /= sum;
    }
    for (uint i = 0; i < 4; ++i) weights[1 + i] = a[i];
}

kernel void combine(
    device const packed_float4 *h [[buffer(0)]],
    device const packed_float4 *weights [[buffer(1)]],
    device const packed_float4 *norm [[buffer(2)]],
    device packed_float4 *x [[buffer(3)]],
    device packed_float4 *residual [[buffer(4)]],
    constant Parameters &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sums[8];
    uint width = p.width / 4;
    h += row * p.width;
    residual += row * p.width;
    x += row * width;
    weights += row * 5;
    float4 pre = weights[0];
    float4x4 m(weights[1], weights[2], weights[3], weights[4]);
    float sum = 0;
    for (uint i = tid; i < width; i += 256) {
        float4x4 values(h[i], h[width + i], h[2 * width + i], h[3 * width + i]);
        float4 v = values * pre;
        sum += dot(v, v);
        x[i] = v;
        float4x4 y = values * transpose(m);
        for (uint j = 0; j < 4; ++j) residual[j * width + i] = y[j];
    }
    sum = simd_sum(sum);
    if (!lane) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.0f) / float(p.width) + 1e-5f);
    for (uint i = tid; i < width; i += 256) x[i] = float4(x[i]) * inv * float4(norm[i]);
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_hyper_connection);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 4 || p->rows > UINT32_MAX / p->width || p->rows > UINT32_MAX / 24)
        return REDWOOD_ERROR;
    size_t row = p->width * sizeof(float);
    inputs[0] = outputs[2] = p->rows * 4 * row;
    inputs[1] = p->rows * 24 * sizeof(float);
    inputs[2] = 3 * sizeof(float);
    inputs[3] = 24 * sizeof(float);
    inputs[4] = row;
    outputs[0] = p->rows * row;
    outputs[1] = p->rows * 4 * sizeof(float);
    *scratch = p->rows * 20 * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_hyper_connection(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding a[] = {
        {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {outputs[1], 0}, {scratch, 0}
    };
    const RedwoodMetalGrid first = {{p->rows, 1, 1}, {64, 1, 1}};
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_hyper_connection, "coefficients", a, first);
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding b[] = {
        {inputs[0], 0}, {scratch, 0}, {inputs[4], 0}, {outputs[0], 0}, {outputs[2], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid second = {{256 * (size_t)p->rows, 1, 1}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_hyper_connection, "combine", b, second);
}

REDWOOD_KERNEL const char *redwood_metal_hyper_connection_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def balance(z: Tensor):\n"
           "    def divide(a, axis):\n"
           "        return Div(a, Add(Sum(a, axes=(axis,), keepdims=True), 1e-6))\n"
           "\n"
           "    p = Exp(Sub(z, Max(z, axes=(2,), keepdims=True)))\n"
           "    p = divide(Add(divide(p, 2), 1e-6), 1)\n"
           "    for _ in range(19):\n"
           "        p = divide(divide(p, 2), 1)\n"
           "    return p\n"
           "\n"
           "\n"
           "def pattern(h: Tensor, mix: Tensor, scale: Tensor, base: Tensor, norm: Tensor):\n"
           "    def part(i, a, b):\n"
           "        s = Take(scale, Constant(i), rank=1, index_rank=0)\n"
           "        return Add(\n"
           "            Mul(Slice(mix, axis=1, start=a, stop=b, rank=2), s),\n"
           "            Slice(base, axis=0, start=a, stop=b, rank=1),\n"
           "        )\n"
           "\n"
           "    pre = Add(Sigmoid(part(0, 0, 4)), 1e-6)\n"
           "    post = Mul(Sigmoid(part(1, 4, 8)), 2.0)\n"
           "    residual = balance(Reshape(part(2, 8, 24), (-1, 4, 4)))\n"
           "    x = Sum(Mul(Reshape(pre, (-1, 4, 1)), h), axes=(1,))\n"
           "    x = RMSNorm(x, weight=norm, eps=1e-5)\n"
           "    return x, Reshape(post, (-1, 4, 1)), Matmul(Permute(residual, (0, 2, 1)), h)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    h, mix, scale, base, norm = (ctx.inputs[key] for key in ('h','mix','scale','base','norm'))\n"
           "    x, post, residual = ctx.outputs\n"
           "    rows, streams, width = h.shape\n"
           "    if streams.value != 4 or not width.value or width.value % 4:\n"
           "        raise ValueError('expected four streams and a multiple of four channels')\n"
           "    if (len(mix.shape) != 2 or mix.shape[0] != rows or mix.shape[1].value != 24 or\n"
           "        [d.value for d in scale.shape] != [3] or [d.value for d in base.shape] != [24] or\n"
           "        norm.shape != (width,) or x.shape != (rows,width) or residual.shape != h.shape or\n"
           "        post.shape[:2] != (rows,streams) or len(post.shape) != 3 or post.shape[2].value != 1):\n"
           "        raise ValueError('incompatible hyper-connection shapes')\n"
           "    for t in (h, mix, scale, base, norm, x, post, residual):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    return dict(rows=rows, width=width)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_hyper_connection_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 2, fields, 5, 3, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_hyper_connection_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
