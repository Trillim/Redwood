typedef struct {
    unsigned int tokens, width, columns[3];
} Projection;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp reassociate(off)

static inline ushort round_bf16(float value) {
    uint bits = as_type<uint>(value);
    uint rounded = (bits & 0x7fffffffu) > 0x7f800000u ?
        bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
    return ushort(rounded >> 16);
}

static inline float group_scale(device const uchar *weight, uint width, uint columns, size_t block) {
    auto scales = reinterpret_cast<device const ushort *>(weight + size_t(width) * columns);
    return as_type<float>(uint(scales[block]) << 16);
}

template <typename T>
static inline T activations(device const char *x) {
    return T(*reinterpret_cast<device const packed_char4 *>(x));
}

static inline float matrix_scale(device const uchar *w, uint pitch, uint columns) {
    return *reinterpret_cast<device const float *>(w + size_t(pitch) * columns);
}

template<uint columns_per_simd, bool grouped_int8>
kernel void project_vector(
    device const char *x [[buffer(0)]],
    device const uchar *a [[buffer(1)]],
    device const uchar *b [[buffer(2)]],
    device const uchar *c [[buffer(3)]],
    device const float *scales [[buffer(4)]],
    device ushort *y [[buffer(5)]],
    device ushort *z [[buffer(6)]],
    device ushort *t [[buffer(7)]],
    constant Projection &p [[buffer(8)]],
    device atomic_uint *error [[buffer(9)]],
    uint2 id [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint first = id.x / 32 * columns_per_simd;
    if (first >= max(p.columns[0], max(p.columns[1], p.columns[2]))) return;
    uint pitch = p.width / 4;
    x += size_t(id.y) * p.width;
    device const uchar *weights[3] = {a, b, c};
    device ushort *outputs[3] = {y, z, t};
    float group_sums[3][columns_per_simd] = {};
    short4 sums[3][columns_per_simd] = {};
    if (grouped_int8) {
        for (uint grp = lane; grp < p.width / 32; grp += 32) {
            float4 values[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) values[i] = activations<float4>(x + grp * 32 + i * 4);
            #pragma unroll
            for (uint j = 0; j < 3; ++j) {
                #pragma unroll
                for (uint col = 0; col < columns_per_simd; ++col) {
                    if (first + col >= p.columns[j]) continue;
                    size_t block = size_t(first + col) * (p.width / 32) + grp;
                    auto w = reinterpret_cast<device const char *>(weights[j]) + block * 32;
                    float4 value = 0;
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) value += values[i] * activations<float4>(w + i * 4);
                    float dot = value.x + value.y + value.z + value.w;
                    group_sums[j][col] += dot * group_scale(weights[j], p.width, p.columns[j], block);
                }
            }
        }
    } else {
        uint invalid = 0;
        for (uint block = lane; block < pitch / 4; block += 32) {
            uint channel = block / 8 * 128 + block % 8 * 4;
            short4 values[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) values[i] = activations<short4>(x + channel + i * 32);
            #pragma unroll
            for (uint j = 0; j < 3; ++j) {
                #pragma unroll
                for (uint col = 0; col < columns_per_simd; ++col) {
                    if (first + col >= p.columns[j]) continue;
                    size_t offset = size_t(first + col) * pitch + block * 4;
                    uint bits = as_type<uint>(*reinterpret_cast<device const packed_uchar4 *>(weights[j] + offset));
                    invalid |= bits & (bits >> 1) & 0x55555555u;
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        uchar4 codes = as_type<uchar4>((bits >> (6 - 2 * i)) & 0x03030303u);
                        sums[j][col] += values[i] * (short4(codes) - 1);
                    }
                }
            }
        }
        if (invalid) atomic_store_explicit(error, 1, memory_order_relaxed);
    }
    #pragma unroll
    for (uint j = 0; j < 3; ++j) {
        if (first >= p.columns[j]) continue;
        float scale = grouped_int8 ? precise::divide(1.0f, scales[id.y]) : matrix_scale(weights[j], pitch, p.columns[j]);
        #pragma unroll
        for (uint col = 0; col < columns_per_simd; ++col) {
            if (first + col >= p.columns[j]) continue;
            short4 s = sums[j][col];
            int total = simd_sum(int(s.x) + int(s.y) + int(s.z) + int(s.w));
            float result = grouped_int8 ? simd_sum(group_sums[j][col]) * scale :
                                      precise::divide(float(total) * scale, scales[id.y]);
            if (!lane) {
                outputs[j][size_t(id.y) * p.columns[j] + first + col] = round_bf16(result);
            }
        }
    }
}

template [[host_name("project_vector_1")]] kernel decltype(project_vector<1, false>) project_vector<1, false>;

template [[host_name("project_vector_int8_1")]] kernel decltype(project_vector<1, true>) project_vector<1, true>;
template [[host_name("project_vector_int8_2")]] kernel decltype(project_vector<2, true>) project_vector<2, true>;

template<bool grouped_int8>
kernel void project_matrix(
    device const char *x [[buffer(0)]],
    device const uchar *a [[buffer(1)]],
    device const uchar *b [[buffer(2)]],
    device const uchar *c [[buffer(3)]],
    device const float *scales [[buffer(4)]],
    device ushort *y [[buffer(5)]],
    device ushort *z [[buffer(6)]],
    device ushort *t [[buffer(7)]],
    constant Projection &p [[buffer(8)]],
    device atomic_uint *error [[buffer(9)]],
    uint3 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr uint rows = 32, cols = 32, depth = 32, pitch = depth + 4;
    uint n = p.columns[tile.z], row = tile.y * rows, column = tile.x * cols;
    if (column >= n) return;
    device const uchar *weights = tile.z == 0 ? a : (tile.z == 1 ? b : c);
    device ushort *output = tile.z == 0 ? y : (tile.z == 1 ? z : t);
    uint packed = p.width / 4;
    alignas(8) threadgroup half left[rows * pitch], right[cols * pitch];
    uint sy = simd / 2 * (rows / 2), sx = simd % 2 * (cols / 2);
    simdgroup_float8x8 sums[rows / 16][cols / 16];
    #pragma unroll
    for (uint i = 0; i < rows / 16; ++i) {
        #pragma unroll
        for (uint j = 0; j < cols / 16; ++j) sums[i][j] = simdgroup_float8x8(0);
    }
    // Each lane owns a pair of horizontally adjacent output elements.
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint k = ((lane & 8) >> 1) + ((lane & 1) << 1);
    float2 total[rows / 16][cols / 16] = {};
    for (uint base = 0; base < p.width; base += depth) {
        if (grouped_int8) {
            #pragma unroll
            for (uint i = 0; i < rows / 16; ++i) {
                #pragma unroll
                for (uint j = 0; j < cols / 16; ++j) sums[i][j] = simdgroup_float8x8(0);
            }
        }
        for (uint pos = tid * 4; pos < rows * depth; pos += 128 * 4) {
            uint r = pos / depth, k = pos % depth;
            half4 input = 0;
            if (row + r < p.tokens) input = activations<half4>(x + size_t(row + r) * p.width + base + k);
            *reinterpret_cast<threadgroup half4 *>(left + r * pitch + k) = input;
        }
        for (uint pos = tid * 4; pos < cols * depth; pos += 128 * 4) {
            uint r = pos / depth, k = pos % depth;
            half4 weight = 0;
            if (column + r < n) {
                if (grouped_int8) {
                    auto ptr = reinterpret_cast<device const char *>(weights) + size_t(column + r) * p.width;
                    weight = activations<half4>(ptr + base + k);
                } else {
                    auto ptr = weights + size_t(column + r) * packed + base / 128 * 32 + k;
                    uchar4 bits = *reinterpret_cast<device const packed_uchar4 *>(ptr);
                    uchar4 codes = (bits >> (6 - (base % 128) / 32 * 2)) & 3;
                    if (any(codes == 3)) atomic_store_explicit(error, 1, memory_order_relaxed);
                    weight = half4(codes) - 1.0h;
                }
            }
            *reinterpret_cast<threadgroup half4 *>(right + r * pitch + k) = weight;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < depth; k += 8) {
            simdgroup_half8x8 bx[cols / 16];
            #pragma unroll
            for (uint j = 0; j < cols / 16; ++j) {
                simdgroup_load(bx[j], right + (sx + j * 8) * pitch + k, pitch, ulong2(0), true);
            }
            #pragma unroll
            for (uint i = 0; i < rows / 16; ++i) {
                simdgroup_half8x8 ax;
                simdgroup_load(ax, left + (sy + i * 8) * pitch + k, pitch);
                #pragma unroll
                for (uint j = 0; j < cols / 16; ++j) simdgroup_multiply_accumulate(sums[i][j], ax, bx[j], sums[i][j]);
            }
        }
        if (grouped_int8) {
            #pragma unroll
            for (uint j = 0; j < cols / 16; ++j) {
                uint col = column + sx + j * 8 + k;
                size_t block = size_t(col) * (p.width / 32) + base / 32;
                float2 scale = 0;
                if (col < n) scale.x = group_scale(weights, p.width, n, block);
                if (col + 1 < n) scale.y = group_scale(weights, p.width, n, block + p.width / 32);
                #pragma unroll
                for (uint i = 0; i < rows / 16; ++i) {
                    auto v = sums[i][j].thread_elements();
                    total[i][j] += float2(v[0], v[1]) * scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = grouped_int8 ? 0 : matrix_scale(weights, packed, n);
    #pragma unroll
    for (uint i = 0; i < rows / 16; ++i) {
        uint m = row + sy + i * 8 + r;
        if (m >= p.tokens) continue;
        #pragma unroll
        for (uint j = 0; j < cols / 16; ++j) {
            uint col = column + sx + j * 8 + k;
            if (grouped_int8) {
                float2 v = total[i][j] * precise::divide(1.0f, scales[m]);
                if (col < n) output[size_t(m) * n + col] = round_bf16(v.x);
                if (col + 1 < n) output[size_t(m) * n + col + 1] = round_bf16(v.y);
                continue;
            }
            auto v = sums[i][j].thread_elements();
            if (col < n) output[size_t(m) * n + col] = round_bf16(precise::divide(v[0] * scale, scales[m]));
            if (col + 1 < n) output[size_t(m) * n + col + 1] = round_bf16(precise::divide(v[1] * scale, scales[m]));
        }
    }
}

template [[host_name("project_matrix")]] kernel decltype(project_matrix<false>) project_matrix<false>;
template [[host_name("project_matrix_int8")]] kernel decltype(project_matrix<true>) project_matrix<true>;

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_parallel_quantized_linear);

typedef struct {
    size_t tokens, width, columns[3];
    uint32_t weight_dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    bool grouped_int8 = p->weight_dtype == REDWOOD_GRP_INT8;
    if ((!grouped_int8 && p->weight_dtype != REDWOOD_MAT_TERNARY) ||
        !p->width || p->width > 8192 || p->width % (grouped_int8 ? 32 : 128) || p->tokens > UINT32_MAX - 31) return REDWOOD_ERROR;
    for (size_t i = 0; i < 3; ++i) {
        if (!p->columns[i] || p->columns[i] > UINT32_MAX / 32 - 4 ||
            !redwood_packed_payload_size(p->columns[i], p->width, p->weight_dtype, &inputs[i + 1]))
            return REDWOOD_ERROR;
        outputs[i] = p->tokens * p->columns[i] * sizeof(uint16_t);
    }
    inputs[0] = p->tokens * p->width;
    inputs[4] = p->tokens * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_parallel_quantized_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens) return REDWOOD_OK;
    Projection layout = {p->tokens, p->width, {p->columns[0], p->columns[1], p->columns[2]}};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0}, {&layout, sizeof(layout)}, {NULL, 0},
    };
    size_t columns = p->columns[0];
    for (size_t i = 1; i < 3; ++i) {
        if (p->columns[i] > columns) columns = p->columns[i];
    }
    bool grouped_int8 = p->weight_dtype == REDWOOD_GRP_INT8;
    if (p->tokens >= 8) {
        const RedwoodMetalGrid grid = {{(columns + 31) / 32 * 128, (p->tokens + 31) / 32, 3}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_quantized_linear, grouped_int8 ? "project_matrix_int8" : "project_matrix", bindings, grid);
    }
    size_t paired = grouped_int8 && columns >= 1024 ? 2 : 1;
    const RedwoodMetalGrid grid = {{(columns + 4 * paired - 1) / (4 * paired) * 128, p->tokens, 1}, {128, 1, 1}};
    const char *name = "project_vector_1";
    if (grouped_int8) name = paired == 2 ? "project_vector_int8_2" : "project_vector_int8_1";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_quantized_linear, name, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_parallel_quantized_linear_rdl(void) {
    return "from redwood.rdl import QuantizedLinear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _quantized_linear, _storage_shape, _DTYPE_IDS\n"
           "from redwood.compiler.kernels.kernel_dataclasses import _KernelBindingContext\n"
           "def pattern(x: Tensor, a: Tensor, b: Tensor, c: Tensor, scale: Tensor) -> tuple[Tensor, Tensor, Tensor]:\n"
           "    return (QuantizedLinear(x, a, scale, dtype='bf16'), QuantizedLinear(x, b, scale, dtype='bf16'),\n"
           "            QuantizedLinear(x, c, scale, dtype='bf16'))\n"
           "def bind(context):\n"
           "    x, scale = (context.inputs[s] for s in ('x', 'scale'))\n"
           "    weight_dtype = context.inputs['a'].dtype\n"
           "    if weight_dtype not in {'mat_ternary', 'grp_int8'}:\n"
           "        raise ValueError('parallel projection requires ternary or group INT8 weights')\n"
           "    alignment = 32 if weight_dtype == 'grp_int8' else 128\n"
           "    columns = []\n"
           "    for name, output in zip(('a', 'b', 'c'), context.outputs, strict=True):\n"
           "        weight = context.inputs[name]\n"
           "        if _storage_shape(weight) != weight.shape or output.dtype != 'bf16':\n"
           "            raise ValueError('parallel projection requires whole matrices and BF16 output')\n"
           "        p = _quantized_linear(_KernelBindingContext({'x': x, 'weight': weight, 'scale': scale}, (output,), {}), weight_dtype=weight_dtype)\n"
           "        width = weight.shape[-1].value\n"
           "        if not width or width > 8192 or width % alignment:\n"
           "            raise ValueError('parallel projection requires aligned weights')\n"
           "        outputs = weight.shape[0]\n"
           "        if not outputs.value:\n"
           "            raise ValueError('parallel projection requires fixed positive output widths')\n"
           "        columns.append(outputs)\n"
           "    # Large projections run faster independently.\n"
           "    limit = 16 if weight_dtype == 'grp_int8' else 32\n"
           "    if width * sum(column.value for column in columns) > limit * 1024 * 1024:\n"
           "        raise ValueError('parallel projection exceeds its weight budget')\n"
           "    return dict(tokens=p['tokens'], width=p['width'], columns_a=columns[0], columns_b=columns[1], columns_c=columns[2],\n"
           "                weight_dtype=_DTYPE_IDS[weight_dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_parallel_quantized_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"columns_a", "size_t", offsetof(Parameters, columns[0]), NULL},
        {"columns_b", "size_t", offsetof(Parameters, columns[1]), NULL},
        {"columns_c", "size_t", offsetof(Parameters, columns[2]), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
    };
    static const size_t input_alignments[] = {1, 4, 4, 4, 4}, output_alignments[] = {4, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 5, 3,
        requirements, NULL, input_alignments, output_alignments, 1,
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_parallel_quantized_linear_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
