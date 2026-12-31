#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, n, k, x_stride;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void direct(
    device const float *x [[buffer(0)]], device const uint *bits [[buffer(1)]],
    device const ushort *scales [[buffer(2)]], device const ushort *biases [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant Parameters &p [[buffer(5)]], device atomic_uint *error [[buffer(6)]],
    uint2 id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    size_t col = id.x / 128;
    size_t base = col * (p.k / 64);
    threadgroup float partial[4];
    float sum = 0;
    // Eight adjacent lanes share the scale of one 64-value activation group.
    for (size_t i = tid; i < p.k / 8; i += 128) {
        auto v = reinterpret_cast<device const packed_float4 *>(x + id.y * p.x_stride + i * 8);
        float4 a = v[0], b = v[1];
        if (any((as_type<uint4>(a) & 0x7fffffffu) >= 0x7f800000u) ||
            any((as_type<uint4>(b) & 0x7fffffffu) >= 0x7f800000u)) {
            atomic_store_explicit(error, 1, memory_order_relaxed);
        }
        float4 top = max(abs(a),abs(b));
        float maxval = max(max(top.x,top.y),max(top.z,top.w));
        for (uint off = 1; off < 8; off *= 2) {
            maxval = max(maxval, simd_shuffle_xor(maxval, off));
        }
        float factor = precise::divide(127.0f, max(maxval, 1e-5f));
        a = rint(clamp(a * factor, -127.0f, 127.0f));
        b = rint(clamp(b * factor, -127.0f, 127.0f));
        uint w = bits[base * 8 + i];
        constexpr uint4 mask(15, 240, 3840, 61440);
        constexpr float4 shifts(1, 0x1p-4f, 0x1p-8f, 0x1p-12f);
        float prod = dot(a * shifts, float4(w & mask)) + dot(b * shifts, float4((w >> 16) & mask));
        float scale = as_type<float>(uint(scales[base + i / 8]) << 16);
        float bias = as_type<float>(uint(biases[base + i / 8]) << 16);
        sum += precise::divide(prod * scale + dot(a + b, float4(1)) * bias, factor);
    }
    sum = simd_sum(sum);
    if (!lane) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd) {
        sum = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (!lane) out[id.y * p.n + col] = sum;
    }
}

#else
REDWOOD_METAL_LIBRARY(redwood_metal_affine_q4_group_i8);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->tokens, p->k};
    const size_t strides[] = {p->x_stride, 1};
    size_t span;
    if (!p->k || p->k % 64 || !p->n || p->n > 1024 || p->tokens > UINT32_MAX ||
        !redwood_span(2, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        p->n > SIZE_MAX / (p->k / 2) || p->tokens > SIZE_MAX / p->n / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[1] = p->n * (p->k / 2);
    inputs[2] = inputs[3] = p->n * (p->k / 64) * sizeof(uint16_t);
    outputs[0] = p->tokens * p->n * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_affine_q4_group_i8(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {p, sizeof(*p)}, {NULL, 0}
    };
    RedwoodMetalGrid grid = {{p->n * 128, p->tokens, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4_group_i8, "direct", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_affine_q4_group_i8_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def unpack(weight, scales, biases):\n"
           "    powers = Stack(tuple(Constant(16**i) for i in range(8)), rank=0)\n"
           "    codes = Mod(FloorDiv(Reshape(Cast(weight, 'int64'), (-1, 1)), powers), 16)\n"
           "    groups = Reshape(Cast(codes, 'fp32'), (-1, 64))\n"
           "    return Add(Mul(groups, Reshape(Cast(scales, 'fp32'), (-1, 1))),\n"
           "               Reshape(Cast(biases, 'fp32'), (-1, 1)))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    values, factor = QuantizeInt8(Reshape(x, (-1, 64)))\n"
           "    x = Reshape(Div(Cast(values, \"fp32\"), factor), (Dim(x, 0), -1))\n"
           "    matrix = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Mul(Dim(weight, 1), 8)))\n"
           "    return (Matmul(x, Permute(matrix, (1, 0))),)\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in ('x', 'weight', 'scales', 'biases'))\n"
           "    y, = c.outputs\n"
           "    if any(len(v.shape) != 2 for v in (x, w, s, b, y)):\n"
           "        raise ValueError('requires matrices')\n"
           "    if w.dtype != 'uint32' or s.dtype != 'bf16' or b.dtype != 'bf16' or x.dtype != 'fp32' or y.dtype != 'fp32':\n"
           "        raise ValueError('requires uint32 weights, BF16 scales and biases, FP32 activations')\n"
           "    k, n = x.shape[1], w.shape[0]\n"
           "    if not k.value or k.value % 64 or not n.value or n.value > 1024 or w.shape[1].value != k.value // 8:\n"
           "        raise ValueError('requires 64-value groups and a narrow output')\n"
           "    if b.shape != s.shape or s.shape[0] != n or s.shape[1].value != k.value // 64:\n"
           "        raise ValueError('invalid affine parameters')\n"
           "    stride = x.strides or _contiguous_strides(x.shape)\n"
           "    if stride[1].value != 1 or y.shape != (x.shape[0], n):\n"
           "        raise ValueError('requires contiguous activation rows and matching output shape')\n"
           "    for v in (w, s, b, y):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    return dict(tokens=x.shape[0], n=n, k=k, x_stride=stride[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_affine_q4_group_i8_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 4, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_affine_q4_group_i8_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &caps;
}

#endif
