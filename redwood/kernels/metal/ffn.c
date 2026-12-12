typedef struct {
    unsigned int rows, width, columns;
    unsigned int bf16, gated, gelu, output_bf16;
} Projection;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline ushort pack_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

template<bool bf16>
static inline float rounded(float x) {
    if (!bf16) return x;
    return as_type<float>(uint(pack_bf16(x)) << 16);
}

template<bool bf16>
static inline float activate(float up, float gate, uint gelu) {
    // The activation rounds in the projection dtype up to the mixed-precision sigmoid.
    up = rounded<bf16>(up);
    gate = rounded<bf16>(gate);
    float t = gate;
    if (gelu) {
        float cube = rounded<bf16>(rounded<bf16>(gate * gate) * gate);
        float sum = rounded<bf16>(gate + rounded<bf16>(cube * rounded<bf16>(0.044715f)));
        t = rounded<bf16>(sum * rounded<bf16>(0.7978845608028654f)) * 2;
    }
    float e = rounded<bf16>(exp(-abs(t)));
    float denom = rounded<bf16>(1 + e);
    float sigmoid = t >= 0 ? 1 / denom : rounded<bf16>(e / denom);
    float value = gelu ? rounded<bf16>(gate * 0.5f) * ((sigmoid * 2 - 1) + 1) : gate * sigmoid;
    return up * value;
}

template<bool bf16>
static inline float4 read4(device const uchar *data, size_t i) {
    if (!bf16) return float4(reinterpret_cast<device const packed_float4 *>(data)[i]);
    auto bits = reinterpret_cast<device const packed_ushort4 *>(data)[i];
    return as_type<float4>(uint4(bits) << 16);
}

static inline void write_value(device uchar *out, size_t i, float value, uint output_bf16) {
    if (output_bf16) reinterpret_cast<device ushort *>(out)[i] = pack_bf16(value);
    else reinterpret_cast<device float *>(out)[i] = value;
}

template<bool bf16, bool gated>
static inline void vector_projection(
    device const uchar *x, device const uchar *weight, device const uchar *gate,
    device uchar *out, constant Projection &p, uint2 pos, uint tid,
    uint threads, threadgroup float2 *partial
) {
    uint col = pos.x, vectors = p.width / 4;
    size_t a = size_t(pos.y) * vectors, b = size_t(col) * vectors;
    float u = 0, g = 0;
    for (uint i = tid; i < vectors; i += threads) {
        float4 v = read4<bf16 && gated>(x, a + i);
        u += dot(v, read4<bf16>(weight, b + i));
        if (gated) g += dot(v, read4<bf16>(gate, b + i));
    }
    u = simd_sum(u);
    if (gated) g = simd_sum(g);
    if ((tid & 31) == 0) partial[tid / 32] = float2(u, g);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32) return;
    float2 sub = tid < threads / 32 ? partial[tid] : 0;
    u = simd_sum(sub.x);
    if (gated) g = simd_sum(sub.y);
    if (tid == 0) {
        float value = gated ? activate<bf16>(u, g, p.gelu) : u;
        write_value(out, size_t(pos.y) * p.columns + col, value, p.output_bf16);
    }
}

kernel void ffn_vector(
    device const uchar *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device const uchar *gate [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant Projection &p [[buffer(4)]], uint2 pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 threads [[threads_per_threadgroup]]
) {
    threadgroup float2 partial[8];
    if (p.bf16) {
        if (p.gated) vector_projection<true, true>(x, weight, gate, out, p, pos, tid, threads.x, partial);
        else vector_projection<true, false>(x, weight, gate, out, p, pos, tid, threads.x, partial);
    } else {
        if (p.gated) vector_projection<false, true>(x, weight, gate, out, p, pos, tid, threads.x, partial);
        else vector_projection<false, false>(x, weight, gate, out, p, pos, tid, threads.x, partial);
    }
}

template<bool bf16, bool gated>
static inline void matrix_projection(
    device const uchar *x, device const uchar *weight, device const uchar *gate,
    device uchar *out, constant Projection &p, uint2 group, uint tid, uint simd,
    threadgroup float *memory
) {
    // Both projections reuse the activation tile. Each SIMD group multiplies 32 x 32.
    constexpr uint columns = gated ? 32 : 64;
    constexpr uint depth = 16, stride = 20;
    uint m = group.y * 64, n = group.x * columns;
    uint row = simd / 2 * 32, col = simd % 2 * 32;
    uint r = tid / 2, offset = tid % 2 * 8;
    uint a_row = min(m + r, p.rows - 1), b_row = min(n + r % columns, p.columns - 1);
    auto b = gated && r >= columns ? gate : weight;
    auto left = memory;
    auto right = memory + 64 * stride;
    simdgroup_float8x8 sum[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.width; k += depth) {
        #pragma clang loop unroll(full)
        for (uint d = offset; d < offset + 8; d += 4) {
            size_t a_index = (size_t(a_row) * p.width + k + d) / 4;
            size_t b_index = (size_t(b_row) * p.width + k + d) / 4;
            *reinterpret_cast<threadgroup float4 *>(left + r * stride + d) =
                k + d < p.width ? read4<bf16 && gated>(x, a_index) : 0;
            *reinterpret_cast<threadgroup float4 *>(right + r * stride + d) =
                k + d < p.width ? read4<bf16>(b, b_index) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            simdgroup_float8x8 weights[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(weights[j], right + (col + j * 8) * stride + d, stride, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 input;
                simdgroup_load(input, left + (row + i * 8) * stride + d, stride);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], input, weights[j], sum[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(sum[i][j], memory + (row + i * 8) * 64 + col + j * 8, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 64 * columns; i += 128) {
        uint y = m + i / columns, z = n + i % columns;
        if (y >= p.rows || z >= p.columns) continue;
        uint index = i / columns * 64 + i % columns;
        float value = memory[index];
        if (gated) value = activate<bf16>(value, memory[index + 32], p.gelu);
        write_value(out, size_t(y) * p.columns + z, value, p.output_bf16);
    }
}

kernel void ffn_matrix(
    device const uchar *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device const uchar *gate [[buffer(2)]], device uchar *out [[buffer(3)]],
    constant Projection &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float memory[64 * 64];
    if (p.bf16) {
        if (p.gated) matrix_projection<true, true>(x, weight, gate, out, p, group, tid, simd, memory);
        else matrix_projection<true, false>(x, weight, gate, out, p, group, tid, simd, memory);
    } else {
        if (p.gated) matrix_projection<false, true>(x, weight, gate, out, p, group, tid, simd, memory);
        else matrix_projection<false, false>(x, weight, gate, out, p, group, tid, simd, memory);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_ffn);

typedef struct {
    size_t rows, width, hidden, columns;
    uint32_t dtype, output_dtype, gelu;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if ((p->dtype != REDWOOD_BF16 && p->dtype != REDWOOD_FP32) ||
        (p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP32) ||
        !p->width || !p->hidden || !p->columns || p->width % 4 || p->hidden % 4 ||
        p->width > UINT32_MAX - 15 || p->hidden > UINT32_MAX / 256 ||
        p->columns > UINT32_MAX / 256 || p->rows > UINT32_MAX ||
        !redwood_packed_payload_size(p->rows, p->width, p->dtype, inputs) ||
        !redwood_packed_payload_size(p->hidden, p->width, p->dtype, inputs + 1) ||
        !redwood_packed_payload_size(p->columns, p->hidden, p->dtype, inputs + 3) ||
        !redwood_packed_payload_size(p->rows, p->hidden, REDWOOD_FP32, scratch) ||
        !redwood_packed_payload_size(p->rows, p->columns, p->output_dtype, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = inputs[1];
    return REDWOOD_OK;
}

static RedwoodStatus project(
    const RedwoodKernelContext *context, const void *x, const void *weight,
    const void *gate, void *out, Projection p
) {
    const RedwoodMetalBinding bindings[] = {
        {x, 0}, {weight, 0}, {gate ? gate : weight, 0}, {out, 0}, {&p, sizeof(p)}
    };
    if (p.rows <= 4) {
        size_t threads = p.width < 2048 ? 64 : p.width < 4096 ? 128 : 256;
        const RedwoodMetalGrid grid = {{p.columns * threads, p.rows, 1}, {threads, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_ffn, "ffn_vector", bindings, grid);
    }
    size_t tile = p.gated ? 32 : 64;
    const RedwoodMetalGrid grid = {
        {(p.columns + tile - 1) / tile * 128, ((size_t)p.rows + 63) / 64, 1}, {128, 1, 1}
    };
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_ffn, "ffn_matrix", bindings, grid);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_ffn(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    Projection up = {p->rows, p->width, p->hidden, p->dtype == REDWOOD_BF16, 1, p->gelu, 0};
    RedwoodStatus status = project(context, inputs[0], inputs[1], inputs[2], scratch, up);
    if (status != REDWOOD_OK) return status;
    Projection down = {p->rows, p->hidden, p->columns, up.bf16, 0, 0, p->output_dtype == REDWOOD_BF16};
    return project(context, scratch, inputs[3], NULL, outputs[0], down);
}

REDWOOD_KERNEL const char *redwood_metal_ffn_rdl(void) {
    return "from redwood.rdl import Cast, FFN, Gelu, Silu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _DTYPE_IDS\n"
           "physical_inputs = ('x', 'up', 'gate', 'down')\n"
           "def pattern(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, *, activation,\n"
           "            gate_bias=None, up_bias=None, down_bias=None, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if gate is None or any(b is not None for b in (gate_bias, up_bias, down_bias)):\n"
           "        raise ValueError('requires an unbiased gated FFN')\n"
           "    act = Silu if activation is Silu else lambda v: Gelu(v, approximate='tanh')\n"
           "    y = FFN(x, up=up, gate=gate, down=down, activation=act)\n"
           "    return (Cast(y, dtype) if dtype else y,)\n"
           "def bind(c):\n"
           "    x, up, gate, down = (c.inputs[name] for name in physical_inputs)\n"
           "    y = c.outputs[0]\n"
           "    if x.dtype not in ('bf16', 'fp32') or y.dtype not in ('bf16', 'fp32'):\n"
           "        raise ValueError('requires BF16 or FP32 activations')\n"
           "    if any(w.dtype != x.dtype or len(w.shape) != 2 for w in (up, gate, down)):\n"
           "        raise ValueError('requires matching dense weights')\n"
           "    if any((v.strides or _contiguous_strides(v.shape)) != _contiguous_strides(v.shape)\n"
           "           for v in (x, up, gate, down, y)):\n"
           "        raise ValueError('requires contiguous inputs and output')\n"
           "    hidden, width = up.shape\n"
           "    if not x.shape or gate.shape != up.shape or down.shape[1] != hidden or x.shape[-1] != width:\n"
           "        raise ValueError('incompatible FFN dimensions')\n"
           "    if any(not d.value or d.value % 4 for d in (width, hidden)):\n"
           "        raise ValueError('requires vector-aligned projection widths')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=width, hidden=hidden, columns=down.shape[0],\n"
           "                dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[y.dtype], gelu=int(c.attrs['activation'] is not Silu))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_ffn_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"hidden", "size_t", offsetof(Parameters, hidden), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"gelu", "uint32_t", offsetof(Parameters, gelu), NULL}
    };
    static const size_t inputs[] = {2, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_ffn_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
