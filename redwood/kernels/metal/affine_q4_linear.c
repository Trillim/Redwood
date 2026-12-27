#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

#if defined(__METAL_VERSION__)

static inline bfloat4 unpack4(ushort bits, float offset, float scale) {
    // Multiplying by exact powers of two undoes the nibble shifts while adding the offset.
    ushort4 codes = ushort4(bits) & ushort4(0x000f, 0x00f0, 0x0f00, 0xf000);
    float4 factors(1, 1.0f / 16, 1.0f / 256, 1.0f / 4096);
    return bfloat4((float4(codes) * factors + offset) * scale);
}

kernel void vector_q4(
    device const bfloat4 *x [[buffer(0)]], device const ushort *packed [[buffer(1)]],
    device const half *scale [[buffer(2)]], device const half *offset [[buffer(3)]],
    device bfloat *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint2 id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint col = id.x / 32;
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
    if (!lane) out[id.y * p.outputs + col] = bfloat(sum);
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

template <bool Aligned>
kernel void matrix_q4(
    device const bfloat4 *x [[buffer(0)]], device const ushort *packed [[buffer(1)]],
    device const half *scale [[buffer(2)]], device const half *offset [[buffer(3)]],
    device bfloat *out [[buffer(4)]], constant Parameters &p [[buffer(5)]],
    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tile.y * 64, col = tile.x * 64;
    threadgroup bfloat4 left[2][512], right[2][512];
    simdgroup_float8x8 sum[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    uint t = tid * 4;
    size_t r = min(row + tid / 2, uint(p.tokens) - 1);
    size_t c = min(col + tid / 2, uint(p.outputs) - 1);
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
        auto a = (threadgroup bfloat *)left[bank] + sg / 2 * 1024;
        auto b = (threadgroup bfloat *)right[bank] + sg % 2 * 1024;
        // Even inactive SIMD groups must stage the next tile and reach its barrier.
        uint start = row + sg / 2 * 32;
        if (!Aligned && start >= p.tokens) continue;
        if (Aligned || p.tokens - start > 16) update_q4<4>(sum, a, b);
        else if (p.tokens - start > 8) update_q4<2>(sum, a, b);
        else update_q4<1>(sum, a, b);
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
            size_t base = (row + i * 8) * p.outputs + c;
            if (c < p.outputs) out[base] = bfloat(values[0]);
            if (c + 1 < p.outputs) out[base + 1] = bfloat(values[1]);
        }
    }
}

template [[host_name("matrix_q4")]] kernel decltype(matrix_q4<true>) matrix_q4<true>;
template [[host_name("matrix_q4_tail")]] kernel decltype(matrix_q4<false>) matrix_q4<false>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_affine_q4_linear);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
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
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_affine_q4_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {p, sizeof(*p)}
    };
    bool vector = p->tokens <= 4;
    RedwoodMetalGrid grid = vector
        ? (RedwoodMetalGrid){{p->outputs * 32, p->tokens, 1}, {128, 1, 1}}
        : (RedwoodMetalGrid){{(p->outputs + 63) / 64 * 128, (p->tokens + 63) / 64, 1}, {128, 1, 1}};
    const char *matrix = p->tokens % 64 ? "matrix_q4_tail" : "matrix_q4";
    return REDWOOD_METAL_DISPATCH(
        context, redwood_metal_affine_q4_linear, vector ? "vector_q4" : matrix, bindings, grid
    );
}

REDWOOD_KERNEL const char *redwood_metal_affine_q4_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor) -> tuple[Tensor, ...]:\n"
           "    codes = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(codes, (-1, 256)), 'fp32')\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), 'fp32'))\n"
           "    values = Mul(shifted, Cast(Reshape(scale, (-1, 1)), 'fp32'))\n"
           "    weight = Cast(Reshape(values, (Dim(packed, 0), -1)), 'bf16')\n"
           "    return (Linear(x, weight),)\n"
           "def bind(c):\n"
           "    x, packed, scale, offset = (c.inputs[k] for k in ('x', 'packed', 'scale', 'offset'))\n"
           "    out = c.outputs[0]\n"
           "    if (x.dtype, packed.dtype, scale.dtype, offset.dtype) != ('bf16', 'uint8', 'fp16', 'fp16') or out.dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 input and U8 codes with FP16 scales and offsets')\n"
           "    for t in (x, packed, scale, offset, out):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous matrices')\n"
           "    width, rows = x.shape[1].value, packed.shape[0]\n"
           "    if not width or width % 256 or packed.shape[1].value != width // 2 or out.shape != (x.shape[0], rows):\n"
           "        raise ValueError('requires complete groups of 256 weights per row')\n"
           "    if offset.shape != scale.shape or scale.shape[0] != rows or scale.shape[1].value != width // 256:\n"
           "        raise ValueError('requires matching group parameters')\n"
           "    return dict(tokens=x.shape[0], outputs=rows, width=width)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_affine_q4_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
    };
    static const size_t inputs[] = {8, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_affine_q4_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
