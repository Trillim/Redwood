typedef struct {
    unsigned int rows, width, columns;
    unsigned int bf16, gated, gelu, output_bf16, residual, biased;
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
static inline float activate(float up, float gate, uint gelu, uint biased) {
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
    // Match the separate SiLU kernel when folding the biased projection.
    if (biased) {
        float quotient = precise::divide(t >= 0 ? 1.0f : e, denom);
        return (gate * (t >= 0 ? quotient : rounded<bf16>(quotient))) * up;
    }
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

static inline void write_value(
    device uchar *out, size_t i, uint col, float value, device const uchar *gate,
    device const uchar *bias, constant Projection &p
) {
    if (p.biased && !p.gated) {
        value += p.bf16 ? float(reinterpret_cast<device const bfloat *>(bias)[col])
                        : reinterpret_cast<device const float *>(bias)[col];
    }
    if (p.residual) {
        // The down projection reuses the gate binding and rounds before the residual add.
        float residual = p.output_bf16
            ? as_type<float>(uint(reinterpret_cast<device const ushort *>(gate)[i]) << 16)
            : reinterpret_cast<device const float *>(gate)[i];
        value = residual + rounded<true>(value);
    }
    if (p.output_bf16) reinterpret_cast<device ushort *>(out)[i] = pack_bf16(value);
    else reinterpret_cast<device float *>(out)[i] = value;
}

template<uint rows, bool bf16, bool gated>
static inline void vector_projection(
    device const uchar *x, device const uchar *weight, device const uchar *gate,
    device const uchar *bias, device uchar *out, constant Projection &p, uint col, uint tid,
    uint threads, threadgroup float2 *partial
) {
    uint vectors = p.width / 4;
    size_t b = size_t(col) * vectors;
    float2 sums[rows] = {};
    #pragma clang loop unroll(disable)
    for (uint i = tid; i < vectors; i += threads) {
        float4 up_weight = read4<bf16>(weight, b + i);
        float4 gate_weight = gated ? read4<bf16>(gate, b + i) : 0;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < rows; ++r) {
            float4 v = read4<bf16 && gated>(x, size_t(r) * vectors + i);
            sums[r].x += dot(v, up_weight);
            if (gated) sums[r].y += dot(v, gate_weight);
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < rows; ++r) {
        float2 sum = simd_sum(sums[r]);
        if ((tid & 31) == 0) partial[r * 32 + tid / 32] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32) return;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < rows; ++r) {
        float2 sub = tid < threads / 32 ? partial[r * 32 + tid] : 0;
        float up = simd_sum(sub.x);
        float gate_sum = gated ? simd_sum(sub.y) : 0;
        if (tid == 0) {
            float value = gated ? activate<bf16>(up, gate_sum, p.gelu, p.biased) : up;
            write_value(out, size_t(r) * p.columns + col, col, value, gate, bias, p);
        }
    }
}

template<uint rows>
kernel void ffn_vector(
    device const uchar *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device const uchar *gate [[buffer(2)]], device uchar *out [[buffer(3)]],
    device const uchar *bias [[buffer(4)]], constant Projection &p [[buffer(5)]], uint col [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]
) {
    threadgroup float2 partial[32 * rows];
    if (p.bf16) {
        if (p.gated) vector_projection<rows, true, true>(x, weight, gate, bias, out, p, col, tid, threads, partial);
        else vector_projection<rows, true, false>(x, weight, gate, bias, out, p, col, tid, threads, partial);
    } else {
        if (p.gated) vector_projection<rows, false, true>(x, weight, gate, bias, out, p, col, tid, threads, partial);
        else vector_projection<rows, false, false>(x, weight, gate, bias, out, p, col, tid, threads, partial);
    }
}

template [[host_name("ffn_v1")]] kernel decltype(ffn_vector<1>) ffn_vector<1>;
template [[host_name("ffn_v2")]] kernel decltype(ffn_vector<2>) ffn_vector<2>;
template [[host_name("ffn_v3")]] kernel decltype(ffn_vector<3>) ffn_vector<3>;
template [[host_name("ffn_v4")]] kernel decltype(ffn_vector<4>) ffn_vector<4>;

template<bool bf16, typename T>
static inline void stage8(threadgroup T *tile, device const uchar *data, size_t index, uint remaining) {
    if (sizeof(T) == 2) {
        // Combine two BF16 loads without requiring wider alignment on device buffers.
        auto values = reinterpret_cast<device const packed_ushort4 *>(data);
        ushort4 lo = remaining ? ushort4(values[index]) : 0;
        ushort4 hi = remaining > 4 ? ushort4(values[index + 1]) : 0;
        *reinterpret_cast<threadgroup uint4 *>(tile) = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
    } else {
        auto values = reinterpret_cast<threadgroup float4 *>(tile);
        values[0] = remaining ? read4<bf16>(data, index) : 0;
        values[1] = remaining > 4 ? read4<bf16>(data, index + 1) : 0;
    }
}

template<bool bf16, bool gated, bool full = false, uint tile = 64>
kernel void ffn_matrix(
    device const uchar *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device const uchar *gate [[buffer(2)]], device uchar *out [[buffer(3)]],
    device const uchar *bias [[buffer(4)]], constant Projection &p [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using B = conditional_t<bf16, bfloat, float>;
    // The down projection reads FP32 activations even with BF16 weights.
    using A = conditional_t<gated, B, float>;
    constexpr uint columns = gated ? tile / 2 : tile;
    constexpr uint depth = full && !gated && tile == 64 ? 16 : 32;
    constexpr uint buffers = full ? 2 : 1;
    // Four SIMD groups each cover a square of (tile / 2) x (tile / 2).
    constexpr uint fragments = tile / 16;
    constexpr uint threads_per_row = 128 / tile;
    uint m = group.y * tile, n = group.x * columns;
    uint row = simd / 2 * (tile / 2), col = simd % 2 * (columns / 2);
    uint r = tid / threads_per_row, offset = tid % threads_per_row * (depth / threads_per_row);
    uint a_row = min(m + r, p.rows - 1), b_row = min(n + r % columns, p.columns - 1);
    auto b = gated && r >= columns ? gate : weight;
    alignas(16) threadgroup A a_tiles[buffers][tile * depth];
    alignas(16) threadgroup B b_tiles[buffers][tile * depth];
    simdgroup_float8x8 sum[fragments][fragments];
    for (uint i = 0; i < fragments; ++i) {
        for (uint j = 0; j < fragments; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.width; k += depth) {
        // Alternate tiles so the next load can overlap the previous multiply.
        auto left = a_tiles[k / depth % buffers];
        auto right = b_tiles[k / depth % buffers];
        #pragma clang loop unroll(full)
        for (uint d = offset; d < offset + depth / threads_per_row; d += 8) {
            size_t a_index = (size_t(a_row) * p.width + k + d) / 4;
            size_t b_index = (size_t(b_row) * p.width + k + d) / 4;
            uint remaining = full ? 8 : p.width - min(k + d, p.width);
            stage8<bf16 && gated>(left + r * depth + d, x, a_index, remaining);
            stage8<bf16>(right + r * depth + d, b, b_index, remaining);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            simdgroup_matrix<B, 8, 8> weights[fragments];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < fragments; ++j) {
                // Place matching up and gate fragments in the same SIMD group.
                uint channel = col + j * 8 + (gated && j >= fragments / 2 ? tile / 4 : 0);
                simdgroup_load(weights[j], right + channel * depth + d, depth, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < fragments; ++i) {
                simdgroup_matrix<A, 8, 8> input;
                simdgroup_load(input, left + (row + i * 8) * depth + d, depth);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < fragments; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], input, weights[j], sum[i][j]);
                }
            }
        }
        if (!full) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Each SIMD lane owns two adjacent output columns per 8 x 8 fragment.
    row += m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += n + ((lane & 8) >> 1) + ((lane & 1) << 1);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < (gated ? fragments / 2 : fragments); ++j) {
            uint y = row + i * 8, z = col + j * 8;
            #pragma clang loop unroll(full)
            for (uint l = 0; l < 2; ++l) {
                if (y >= p.rows || z + l >= p.columns) continue;
                float value = sum[i][j].thread_elements()[l];
                size_t index = size_t(y) * p.columns + z + l;
                if (gated) {
                    reinterpret_cast<device float *>(out)[index] =
                        activate<bf16>(value, sum[i][j + fragments / 2].thread_elements()[l], p.gelu, p.biased);
                } else {
                    write_value(out, index, z + l, value, gate, bias, p);
                }
            }
        }
    }
}

template [[host_name("ffn_up")]] kernel decltype(ffn_matrix<false, true>) ffn_matrix<false, true>;
template [[host_name("ffn_down")]] kernel decltype(ffn_matrix<false, false>) ffn_matrix<false, false>;
template [[host_name("bf16_up")]] kernel decltype(ffn_matrix<true, true>) ffn_matrix<true, true>;
template [[host_name("bf16_down")]] kernel decltype(ffn_matrix<true, false>) ffn_matrix<true, false>;

template [[host_name("up_small")]] kernel decltype(ffn_matrix<true, true, true, 32>) ffn_matrix<true, true, true, 32>;
template [[host_name("down_small")]] kernel decltype(ffn_matrix<true, false, true, 32>) ffn_matrix<true, false, true, 32>;
template [[host_name("up_full")]] kernel decltype(ffn_matrix<true, true, true>) ffn_matrix<true, true, true>;
template [[host_name("down_full")]] kernel decltype(ffn_matrix<true, false, true>) ffn_matrix<true, false, true>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_ffn_bf16);

typedef struct {
    size_t rows, width, hidden, columns;
    uint32_t dtype, output_dtype, gelu, residual, biased;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if ((p->dtype != REDWOOD_BF16 && p->dtype != REDWOOD_FP32) ||
        (p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP32) ||
        !p->width || !p->hidden || !p->columns || p->width % 4 || p->hidden % 4 ||
        p->width > UINT32_MAX - 31 || p->hidden > UINT32_MAX / 256 ||
        p->columns > UINT32_MAX / 256 || p->rows > UINT32_MAX ||
        !redwood_packed_payload_size(p->rows, p->width, p->dtype, inputs) ||
        !redwood_packed_payload_size(p->hidden, p->width, p->dtype, inputs + 1) ||
        !redwood_packed_payload_size(p->columns, p->hidden, p->dtype, inputs + 3) ||
        !redwood_packed_payload_size(p->rows, p->hidden, REDWOOD_FP32, scratch) ||
        !redwood_packed_payload_size(p->rows, p->columns, p->output_dtype, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = inputs[1];
    inputs[4] = p->residual ? outputs[0] : inputs[0];
    inputs[5] = inputs[0];
    if (p->biased && !redwood_packed_payload_size(1, p->columns, p->dtype, inputs + 5)) return REDWOOD_ERROR;
    return REDWOOD_OK;
}

static RedwoodStatus project(
    const RedwoodKernelContext *context, const void *x, const void *weight,
    const void *gate, const void *bias, void *out, Projection p
) {
    const RedwoodMetalBinding bindings[] = {
        {x, 0}, {weight, 0}, {gate, 0}, {out, 0}, {bias, 0}, {&p, sizeof(p)}
    };
    if (p.rows <= 4) {
        size_t threads = p.width < 2048 ? 64 : p.width < 4096 ? 128 : 256;
        if (p.bf16 && p.width >= (p.gated ? 3072u : 8192u) && p.columns <= UINT32_MAX / 512) {
            threads = p.rows == 1 && p.width >= 4096 && p.columns <= UINT32_MAX / 1024 ? 1024 : 512;
        }
        const RedwoodMetalGrid grid = {{p.columns * threads, 1, 1}, {threads, 1, 1}};
        const char *entries[] = {"ffn_v1", "ffn_v2", "ffn_v3", "ffn_v4"};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_ffn_bf16, entries[p.rows - 1], bindings, grid);
    }
    // Use smaller tiles to expose more parallel work on small projections.
    bool small = p.bf16 && p.width % 32 == 0 && (size_t)p.rows * p.columns <= 2 * 1024 * 1024;
    size_t tile = small ? 32 : 64;
    size_t cols = p.gated ? tile / 2 : tile;
    const RedwoodMetalGrid grid = {
        {(p.columns + cols - 1) / cols * 128, ((size_t)p.rows + tile - 1) / tile, 1}, {128, 1, 1}
    };
    const char *name = p.gated ? "ffn_up" : "ffn_down";
    if (p.bf16) {
        if (small) name = p.gated ? "up_small" : "down_small";
        else if (p.width % (p.gated ? 32 : 16) == 0) name = p.gated ? "up_full" : "down_full";
        else name = p.gated ? "bf16_up" : "bf16_down";
    }
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_ffn_bf16, name, bindings, grid);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_ffn_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    Projection up = {p->rows, p->width, p->hidden, p->dtype == REDWOOD_BF16, 1, p->gelu, 0, 0, p->biased};
    RedwoodStatus status = project(context, inputs[0], inputs[1], inputs[2], inputs[0], scratch, up);
    if (status != REDWOOD_OK) return status;
    Projection down = {
        p->rows, p->hidden, p->columns, up.bf16, 0, 0, p->output_dtype == REDWOOD_BF16, p->residual, p->biased
    };
    return project(context, scratch, inputs[3], inputs[4], inputs[5], outputs[0], down);
}

REDWOOD_KERNEL const char *redwood_metal_ffn_bf16_rdl(void) {
    return "from redwood.rdl import Add, Cast, FFN, Gelu, Silu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _DTYPE_IDS\n"
           "operands = ('x', 'up', 'gate', 'down')\n"
           "physical_inputs = (*operands, 'x', 'x')\n"
           "def pattern(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, *, activation,\n"
           "            gate_bias=None, up_bias=None, down_bias=None, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if gate is None or any(b is not None for b in (gate_bias, up_bias, down_bias)):\n"
           "        raise ValueError('requires an unbiased gated FFN')\n"
           "    act = Silu if activation is Silu else lambda v: Gelu(v, approximate='tanh')\n"
           "    y = FFN(x, up=up, gate=gate, down=down, activation=act)\n"
           "    return (Cast(y, dtype) if dtype else y,)\n"
           "def with_residual(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, residual: Tensor,\n"
           "                  *, activation) -> tuple[Tensor, ...]:\n"
           "    y, = pattern(x, up, gate, down, activation=activation, dtype='bf16')\n"
           "    return (Add(residual, y),)\n"
           "def biased(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, down_bias: Tensor, *, dtype=None):\n"
           "    y = FFN(x, up=up, gate=gate, down=down, down_bias=down_bias)\n"
           "    return (Cast(y, dtype) if dtype else y,)\n"
           "def biased_residual(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, down_bias: Tensor, residual: Tensor):\n"
           "    return (Add(residual, biased(x, up, gate, down, down_bias, dtype='bf16')[0]),)\n"
           "pattern_variants = {with_residual: (*operands, 'residual', 'x'),\n"
           "                    biased: (*operands, 'x', 'down_bias'),\n"
           "                    biased_residual: (*operands, 'residual', 'down_bias')}\n"
           "def bind(c):\n"
           "    x, up, gate, down = (c.inputs[name] for name in operands)\n"
           "    bias = c.inputs.get('down_bias')\n"
           "    if bias is not None and (bias.dtype != x.dtype or bias.shape != down.shape[:1]):\n"
           "        raise ValueError('requires a dense channel bias')\n"
           "    residual = c.inputs.get('residual')\n"
           "    y = c.outputs[0]\n"
           "    if residual is not None and (residual.dtype != y.dtype or residual.shape != x.shape[:-1] + down.shape[:1]):\n"
           "        raise ValueError('requires an unbroadcast residual in the output dtype')\n"
           "    if x.dtype not in ('bf16', 'fp32') or y.dtype not in ('bf16', 'fp32'):\n"
           "        raise ValueError('requires BF16 or FP32 activations')\n"
           "    if any(w.dtype != x.dtype or len(w.shape) != 2 for w in (up, gate, down)):\n"
           "        raise ValueError('requires matching dense weights')\n"
           "    if any((v.strides or _contiguous_strides(v.shape)) != _contiguous_strides(v.shape)\n"
           "           for v in (*c.inputs.values(), y)):\n"
           "        raise ValueError('requires contiguous inputs and output')\n"
           "    hidden, width = up.shape\n"
           "    if not x.shape or gate.shape != up.shape or down.shape[1] != hidden or x.shape[-1] != width:\n"
           "        raise ValueError('incompatible FFN dimensions')\n"
           "    if any(not d.value or d.value % 4 for d in (width, hidden)):\n"
           "        raise ValueError('requires vector-aligned projection widths')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=width, hidden=hidden, columns=down.shape[0],\n"
           "                dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[y.dtype],\n"
           "                gelu=int(c.attrs.get('activation', Silu) is not Silu),\n"
           "                residual=int(residual is not None), biased=int(bias is not None))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_ffn_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"hidden", "size_t", offsetof(Parameters, hidden), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"gelu", "uint32_t", offsetof(Parameters, gelu), NULL},
        {"residual", "uint32_t", offsetof(Parameters, residual), NULL},
        {"biased", "uint32_t", offsetof(Parameters, biased), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_ffn_bf16_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &capabilities;
}

#endif
