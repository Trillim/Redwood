#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    unsigned int tokens, width, a, b;
} Parameters;

#if defined(__METAL_VERSION__)

static inline bfloat4 unpack4(ushort bits, float offset, float scale) {
    // Multiplying by exact powers of two undoes the nibble shifts while adding the offset.
    ushort4 codes = ushort4(bits) & ushort4(0x000f, 0x00f0, 0x0f00, 0xf000);
    float4 factors(1, 1.0f / 16, 1.0f / 256, 1.0f / 4096);
    return bfloat4((float4(codes) * factors + offset) * scale);
}

template <uint Fragments>
static inline void update_q4(
    thread simdgroup_float8x8 (&sum)[4][4], threadgroup bfloat *a, threadgroup bfloat *b
) {
    #pragma unroll
    for (uint d = 0; d < 32; d += 8) {
        simdgroup_matrix<bfloat, 8, 8> l[4], h[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            if (i < Fragments) simdgroup_load(l[i], a + i * 256 + d, 32);
            simdgroup_load(h[i], b + i * 256 + d, 32, ulong2(0), true);
        }
        #pragma unroll
        for (uint i = 0; i < Fragments; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(sum[i][j], l[i], h[j], sum[i][j]);
            }
        }
    }
}

template <bool Vector, bool Aligned>
kernel void project(
    device const bfloat4 *x [[buffer(0)]],
    device const ushort *ap [[buffer(1)]], device const half *ascale [[buffer(2)]], device const half *az [[buffer(3)]],
    device const ushort *bp [[buffer(4)]], device const half *bscale [[buffer(5)]], device const half *bz [[buffer(6)]],
    device bfloat *aout [[buffer(7)]], device bfloat *bout [[buffer(8)]],
    constant Parameters &p [[buffer(9)]], uint2 id [[thread_position_in_grid]],
    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    // Each output range ends on a tile boundary, so an entire group uses the same matrix.
    uint col = Vector ? id.x / 32 : tile.x * 64;
    bool first = col < p.a;
    if (!first) col -= p.a;
    size_t outputs = first ? p.a : p.b;
    auto packed = first ? ap : bp;
    auto scale = first ? ascale : bscale;
    auto offset = first ? az : bz;
    auto out = first ? aout : bout;
    if (Vector) {
        uint groups = uint(p.width / 256);
        size_t base = size_t(col) * groups;
        packed += base * 64 + lane;
        x += id.y * (p.width / 4) + lane;
        float sum = 0;
        uint g = 0;
        #pragma unroll 2
        for (; g + 2 <= groups; g += 2) {
            half2 scales = *reinterpret_cast<device const packed_half2 *>(scale + base + g);
            half2 offsets = *reinterpret_cast<device const packed_half2 *>(offset + base + g);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                uint i = (g + j) * 64;
                float s = scales[j], z = offsets[j];
                sum += dot(float4(x[i]), float4(unpack4(packed[i], z, s)));
                sum += dot(float4(x[i + 32]), float4(unpack4(packed[i + 32], z, s)));
            }
        }
        if (g < groups) {
            float s = scale[base + g], z = offset[base + g];
            float4 w0 = float4(unpack4(packed[g * 64], z, s));
            float4 w1 = float4(unpack4(packed[g * 64 + 32], z, s));
            sum += dot(float4(x[g * 64]), w0);
            sum += dot(float4(x[g * 64 + 32]), w1);
        }
        sum = simd_sum(sum);
        if (!lane) out[id.y * outputs + col] = bfloat(sum);
        return;
    }
    uint row = tile.y * 64;
    threadgroup bfloat4 left[2][512], right[2][512];
    simdgroup_float8x8 sum[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    uint t = tid * 4;
    size_t r = min(row + tid / 2, uint(p.tokens) - 1);
    size_t c = col + tid / 2;
    size_t x0 = r * (p.width / 4) + t % 8;
    size_t w0 = c * (p.width / 4) + t % 8;
    size_t g0 = c * (p.width / 256);
    for (uint k = 0; k < p.width; k += 32) {
        uint bank = k / 32 % 2;
        float z = offset[g0 + k / 256], s = scale[g0 + k / 256];
        ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(packed + w0 + k / 4);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            left[bank][t + i] = x[x0 + k / 4 + i];
            right[bank][t + i] = unpack4(bits[i], z, s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto left_half = (threadgroup bfloat *)left[bank] + sg / 2 * 1024;
        auto right_half = (threadgroup bfloat *)right[bank] + sg % 2 * 1024;
        // Even inactive SIMD groups must stage the next tile and reach its barrier.
        uint start = row + sg / 2 * 32;
        if (!Aligned && start >= p.tokens) continue;
        if (Aligned || p.tokens - start > 16) update_q4<4>(sum, left_half, right_half);
        else if (p.tokens - start > 8) update_q4<2>(sum, left_half, right_half);
        else update_q4<1>(sum, left_half, right_half);
    }
    row += sg / 2 * 32 + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += sg % 2 * 32 + ((lane & 8) >> 1) + ((lane & 1) << 1);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        if (row + i * 8 >= p.tokens) continue;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint c = col + j * 8;
            auto values = sum[i][j].thread_elements();
            size_t base = (row + i * 8) * outputs + c;
            out[base] = bfloat(values[0]);
            out[base + 1] = bfloat(values[1]);
        }
    }
}

template [[host_name("vector_q4")]] kernel decltype(project<true, true>) project<true, true>;
template [[host_name("matrix_q4")]] kernel decltype(project<false, true>) project<false, true>;
template [[host_name("matrix_q4_tail")]] kernel decltype(project<false, false>) project<false, false>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_parallel_affine_q4_linear);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t columns[] = {p->a, p->b};
    if (!p->width || p->width % 256 ||
        columns[0] + columns[1] > UINT32_MAX / 32 ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs)) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < 2; ++i) {
        size_t n = columns[i];
        if (!n || n % 64 ||
            !redwood_packed_payload_size(n, p->width / 2, REDWOOD_UINT8, inputs + 3 * i + 1) ||
            !redwood_packed_payload_size(n, p->width / 256, REDWOOD_FP16, inputs + 3 * i + 2) ||
            !redwood_packed_payload_size(p->tokens, n, REDWOOD_BF16, outputs + i)) {
            return REDWOOD_ERROR;
        }
        inputs[3 * i + 3] = inputs[3 * i + 2];
    }
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_parallel_affine_q4_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->tokens) return REDWOOD_OK;
    size_t columns = (size_t)p->a + p->b;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {inputs[4], 0}, {inputs[5], 0}, {inputs[6], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    bool vector = p->tokens <= 4;
    RedwoodMetalGrid grid = vector
        ? (RedwoodMetalGrid){{columns * 32, p->tokens, 1}, {128, 1, 1}}
        : (RedwoodMetalGrid){{columns / 64 * 128, ((size_t)p->tokens + 63) / 64, 1}, {128, 1, 1}};
    const char *matrix = p->tokens % 64 ? "matrix_q4_tail" : "matrix_q4";
    return REDWOOD_METAL_DISPATCH(
        context, redwood_metal_parallel_affine_q4_linear, vector ? "vector_q4" : matrix, bindings, grid
    );
}

REDWOOD_KERNEL const char *redwood_metal_parallel_affine_q4_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def linear(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor) -> Tensor:\n"
           "    codes = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(codes, (-1, 256)), 'fp32')\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), 'fp32'))\n"
           "    values = Mul(shifted, Cast(Reshape(scale, (-1, 1)), 'fp32'))\n"
           "    weight = Cast(Reshape(values, (Dim(packed, 0), -1)), 'bf16')\n"
           "    return Linear(x, weight)\n"
           "def pattern(x: Tensor, ap: Tensor, ascale: Tensor, az: Tensor,\n"
           "            bp: Tensor, bscale: Tensor, bz: Tensor) -> tuple[Tensor, ...]:\n"
           "    return linear(x, ap, ascale, az), linear(x, bp, bscale, bz)\n"
           "def bind(c):\n"
           "    for v in (*c.inputs.values(), *c.outputs):\n"
           "        if len(v.shape) != 2 or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('requires contiguous matrices')\n"
           "    x = c.inputs['x']\n"
           "    width = x.shape[1].value\n"
           "    if x.dtype != 'bf16' or not width or width % 256:\n"
           "        raise ValueError('requires complete groups of 256 BF16 activations')\n"
           "    params = dict(tokens=x.shape[0], width=width)\n"
           "    for prefix, out in zip('ab', c.outputs):\n"
           "        packed, scale, offset = (c.inputs[prefix + k] for k in ('p', 'scale', 'z'))\n"
           "        if (packed.dtype, scale.dtype, offset.dtype, out.dtype) != ('uint8', 'fp16', 'fp16', 'bf16'):\n"
           "            raise ValueError('requires U8 codes, FP16 scales and offsets, and BF16 output')\n"
           "        rows = packed.shape[0]\n"
           "        if not rows.value or rows.value % 64 or packed.shape[1].value != width // 2:\n"
           "            raise ValueError('requires multiples of 64 output channels')\n"
           "        if scale.shape != offset.shape or scale.shape[0] != rows or scale.shape[1].value != width // 256:\n"
           "            raise ValueError('requires matching affine parameters')\n"
           "        if out.shape != (x.shape[0], rows):\n"
           "            raise ValueError('requires a projected row for each input')\n"
           "        params[prefix] = rows\n"
           "    return params\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_parallel_affine_q4_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "uint32_t", offsetof(Parameters, tokens), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"a", "uint32_t", offsetof(Parameters, a), NULL},
        {"b", "uint32_t", offsetof(Parameters, b), NULL},
    };
    static const size_t inputs[] = {8, 2, 2, 2, 2, 2, 2}, outputs[] = {2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields,
        7, 2, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_parallel_affine_q4_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
