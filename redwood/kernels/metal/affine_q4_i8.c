#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void prepare_groups(
    device const ushort4 *x [[buffer(0)]], device half4 *values [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], device atomic_uint *error [[buffer(3)]],
    uint2 id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    size_t i = id.y * (p.width / 4) + (id.x / 32) * 64 + lane;
    float4 a = as_type<float4>(uint4(x[i]) << 16);
    float4 b = as_type<float4>(uint4(x[i + 32]) << 16);
    float4 magnitude = max(abs(a), abs(b));
    if (any((as_type<uint4>(a) & 0x7fffffffu) >= 0x7f800000u) ||
        any((as_type<uint4>(b) & 0x7fffffffu) >= 0x7f800000u)) {
        atomic_store_explicit(error, 1, memory_order_relaxed);
    }
    float2 peak = max(magnitude.xy, magnitude.zw);
    float multiplier = precise::divide(127.0f, max(1e-5f, simd_max(max(peak.x, peak.y))));
    a = rint(a * multiplier);
    b = rint(b * multiplier);
    // A signed 8-bit code times a nibble is at most 1905, exact in half.
    // Fold the shifts into the codes once. Accumulate and rescale in FP32.
    constexpr float4 adjust(1, 0x1p-4f, 0x1p-8f, 0x1p-12f);
    values[i] = half4(a * adjust);
    values[i + 32] = half4(b * adjust);
    float sum = simd_sum(dot(a + b, float4(1)));
    if (!lane) {
        auto stats = reinterpret_cast<device float2 *>(values + p.tokens * (p.width / 4));
        // Eight lanes consume each group, sharing its offset correction.
        stats[i / 64] = float2(precise::divide(1.0f, multiplier), sum * (1.0f / 8));
    }
}

kernel void project(
    device const half4 *x [[buffer(0)]], device const ushort *packed [[buffer(1)]],
    device const half *scales [[buffer(2)]], device const half *offsets [[buffer(3)]],
    device bfloat *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint2 id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint words = 8;
    uint col = id.x / 32, groups = uint(p.width / 256);
    size_t base = size_t(col) * groups;
    constexpr ushort4 mask(15, 240, 3840, 61440);
    auto stats = reinterpret_cast<device const float2 *>(x + p.tokens * (p.width / 4)) + size_t(id.y) * groups;
    x += id.y * (p.width / 4);
    packed += base * 64;
    float value = 0;
    for (uint i = lane * words; i < groups * 64; i += 32 * words) {
        uint g = i / 64;
        float4 products = 0;
        #pragma unroll
        for (uint b = 0; b < words; b += 4) {
            ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(packed + i + b);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                products += float4(x[i + b + j] * half4(ushort4(bits[j]) & mask));
            }
        }
        float z = offsets[base + g], scale = scales[base + g];
        float2 factors = stats[g];
        value += (dot(products, float4(1)) + factors.y * z) * (scale * factors.x);
    }
    value = simd_sum(value);
    if (!lane) out[id.y * p.outputs + col] = bfloat(value);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_affine_q4_i8);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 256 || p->width > UINT32_MAX ||
        p->outputs > UINT32_MAX / 32 || p->tokens > UINT32_MAX ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width / 2, REDWOOD_UINT8, inputs + 1) ||
        !redwood_packed_payload_size(p->outputs, p->width / 256, REDWOOD_FP16, inputs + 2) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, REDWOOD_BF16, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = inputs[2];
    // Half codes followed by one float2 per group.
    if (!redwood_packed_payload_size(p->tokens, p->width / 256 * 260, REDWOOD_FP16, scratch)) {
        return REDWOOD_ERROR;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_affine_q4_i8(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    const RedwoodMetalBinding prepare[] = {{inputs[0], 0}, {scratch, 0}, {p, sizeof(*p)}, {NULL, 0}};
    const RedwoodMetalGrid groups = {{p->width / 8, p->tokens, 1}, {128, 1, 1}};
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(
        context, redwood_metal_affine_q4_i8, "prepare_groups", prepare, groups
    );
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding inputs_and_output[] = {
        {scratch, 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->outputs * 32, p->tokens, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine_q4_i8, "project", inputs_and_output, grid);
}

REDWOOD_KERNEL const char *redwood_metal_affine_q4_i8_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor):\n"
           "    codes, multiplier = QuantizeInt8(Reshape(x, (-1, 256)))\n"
           "    values = Div(Cast(codes, \"fp32\"), multiplier)\n"
           "    pairs = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(pairs, (-1, 256)), \"fp32\")\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), \"fp32\"))\n"
           "    weights = Mul(shifted, Cast(Reshape(scale, (-1, 1)), \"fp32\"))\n"
           "    matrix = Reshape(weights, (Dim(packed, 0), -1))\n"
           "    return (Cast(Linear(Reshape(values, (Dim(x, 0), -1)), matrix), \"bf16\"),)\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[k] for k in (\"x\", \"packed\", \"scale\", \"offset\"))\n"
           "    y, = c.outputs\n"
           "    if (x.dtype, w.dtype, s.dtype, b.dtype, y.dtype) != (\"bf16\", \"uint8\", \"fp16\", \"fp16\", \"bf16\"):\n"
           "        raise ValueError(\"requires BF16 inputs, packed U8 weights and FP16 affine parameters\")\n"
           "    for t in (x, w, s, b, y):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError(\"requires contiguous matrices\")\n"
           "    n, k = w.shape[0], x.shape[1].value\n"
           "    if not k or k % 256 or w.shape[1].value != k // 2 or y.shape != (x.shape[0], n):\n"
           "        raise ValueError(\"requires complete 256-element groups\")\n"
           "    if s.shape != b.shape or s.shape[0] != n or s.shape[1].value != k // 256:\n"
           "        raise ValueError(\"one scale and offset per group required\")\n"
           "    return dict(tokens=x.shape[0], outputs=n, width=x.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_affine_q4_i8_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
    };
    static const size_t inputs[] = {8, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        4, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_affine_q4_i8_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
