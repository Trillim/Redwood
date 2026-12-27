typedef struct {
    unsigned int rows, width, outputs, padded;
    unsigned int input_dtype, weight_dtype, output_dtype;
    unsigned int groups, group_width, group_bytes, quantize;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { BF16 = 10, FP32, ROW_INT8, GRP_INT8 = 14, GRP_INT4, GRP_INT5, DUBGRP_INT6, MXFP4 = 20 };

static inline float load_value(device const uchar *data, size_t i, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[i];
    if (dtype == BF16) return as_type<float>(uint(reinterpret_cast<device const ushort *>(data)[i]) << 16);
    return float(reinterpret_cast<device const half *>(data)[i]);
}

static inline void store_value(device uchar *output, size_t i, uint dtype, float value) {
    if (dtype == FP32) {
        reinterpret_cast<device float *>(output)[i] = value;
    } else if (dtype == BF16) {
        uint bits = as_type<uint>(value);
        uint rounded = (bits & 0x7fffffffu) > 0x7f800000u ?
            bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
        reinterpret_cast<device ushort *>(output)[i] = ushort(rounded >> 16);
    } else {
        reinterpret_cast<device half *>(output)[i] = half(value);
    }
}

static inline float refined_divide(float a, float b) {
    float q = precise::divide(a, b);
    return fma(fma(-b, q, a), precise::divide(1.0f, b), q);
}

// One SIMD group rounds the activation codes shared by all output channels.
kernel void prepare(
    device const uchar *input [[buffer(0)]], device float *x [[buffer(1)]],
    constant Layout &p [[buffer(2)]], uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    size_t base = size_t(pos.y) * p.width;
    x += size_t(pos.y) * p.padded;
    if (!p.quantize) {
        x[pos.x] = pos.x < p.width ? load_value(input, base + pos.x, p.input_dtype) : 0;
        return;
    }
    if (p.group_width == 32) {
        float value = load_value(input, base + pos.x, p.input_dtype);
        float step = refined_divide(simd_max(abs(value)), 127.0f);
        float scale = float(half(step));
        if (scale != 0 && step <= 65504.0f) {
            value = rint(value * refined_divide(1.0f, step)) * scale;
        }
        x[pos.x] = value;
        return;
    }

    // Q6 uses one signed peak for each 256 elements, with lowest-index ties.
    uint first = pos.x / 32 * 256 + lane;
    float values[8], peak = 0;
    for (uint j = 0; j < 8; ++j) {
        values[j] = load_value(input, base + first + j * 32, p.input_dtype);
        peak = max(peak, abs(values[j]));
    }
    peak = simd_max(peak);
    uint index = 256;
    for (uint j = 0; j < 8; ++j) {
        if (abs(values[j]) == peak) index = min(index, j * 32 + lane);
    }
    index = simd_min(index);
    float inverse = 0, scale = 0;
    if (peak > 0 && peak <= 0x1p40f && index < 256) {
        float signed_peak = load_value(input, base + first - lane + index, p.input_dtype);
        inverse = refined_divide(-127.0f, signed_peak);
        scale = refined_divide(1.0f, inverse);
    }
    for (uint j = 0; j < 8; ++j) {
        x[first + j * 32] = inverse == 0 ? values[j] : rint(values[j] * inverse) * scale;
    }
}

template<uint format>
static inline float4 load_weight(
    device const uchar *weight, constant Layout &p, uint row, uint k
) {
    uint type = format ? format : p.weight_dtype;
    size_t total = size_t(p.outputs) * p.groups;
    // Keep fixed-width group addressing independent of the variable-width formats.
    if (type == GRP_INT4 || type == GRP_INT8) {
        size_t group = size_t(row) * p.groups + k / 32;
        size_t bytes = type == GRP_INT4 ? 16 : 32;
        device const uchar *scales = weight + total * bytes;
        ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + 2 * group));
        float scale = as_type<float>(uint(bits) << 16);
        if (type == GRP_INT8) {
            auto codes = reinterpret_cast<device const packed_char4 *>(weight + group * 32 + k % 32);
            return float4(*codes) * scale;
        }
        auto packed = reinterpret_cast<device const packed_uchar4 *>(weight + group * 16 + k % 16);
        uint4 codes = (uint4(*packed) >> (k % 32 / 16 * 4)) & 15;
        return (float4(codes) - 8) * scale;
    }
    uint offset = k % p.group_width;
    size_t block = size_t(row) * p.groups + k / p.group_width;
    device const uchar *data = weight + block * p.group_bytes;
    device const uchar *scales = weight + total * p.group_bytes;
    if (type == MXFP4) {
        ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(data + offset / 2));
        uint4 code = uint4(bits) >> uint4(0, 4, 8, 12);
        uint4 magnitude = (uint4(0xc8643210u) >> ((code & 7u) * 4)) & 15;
        uint exponent = scales[block];
        if (exponent == 255) return float4(NAN);
        float scale = as_type<float>(exponent ? exponent << 23 : 0x00400000u);
        return select(float4(magnitude), -float4(magnitude), (code & 8u) != 0u) * (0.5f * scale);
    }
    ushort bits = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + 2 * block));
    float scale = as_type<float>(uint(bits) << 16);
    if (type == ROW_INT8) {
        auto codes = reinterpret_cast<device const char *>(data);
        if (offset + 4 <= p.group_width) {
            return float4(*reinterpret_cast<device const packed_char4 *>(codes + offset)) * scale;
        }
        float4 tail = 0;
        for (uint j = 0; j < 4; ++j) {
            if (offset + j < p.group_width) tail[j] = codes[offset + j];
        }
        return tail * scale;
    }
    device const uchar *high = scales + 2 * total;
    if (type == DUBGRP_INT6) {
        uint part = offset / 128, lane = offset % 128 / 32;
        auto lo = data + part * 64 + lane / 2 * 32 + offset % 32;
        auto hi = high + block * 64 + part * 32 + offset % 32;
        auto factors = reinterpret_cast<device const char *>(high + total * 64);
        uint4 lower = uint4(*reinterpret_cast<device const packed_uchar4 *>(lo));
        uint4 upper = uint4(*reinterpret_cast<device const packed_uchar4 *>(hi));
        uint4 codes = ((lower >> (lane % 2 * 4)) & 15) | (((upper >> (lane * 2)) & 3) << 4);
        return (float4(codes) - 32) * (float(factors[block * 16 + offset / 16]) * scale);
    }
    uint4 packed = uint4(*reinterpret_cast<device const packed_uchar4 *>(data + offset % 16));
    uint4 codes = (packed >> (offset / 16 * 4)) & 15;
    uint upper = high[block * 4 + offset / 8] >> (offset % 8);
    codes |= ((uint4(upper) >> uint4(0, 1, 2, 3)) & 1) << 4;
    return (float4(codes) - 16) * scale;
}

template<uint format>
kernel void project_vector(
    device const float *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device uchar *output [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint column = pos.x / 32;
    x += size_t(pos.y) * p.padded;
    float sum = 0;
    #pragma clang loop unroll_count(4)
    for (uint k = lane * 4; k < p.width; k += 128) {
        float4 values = *reinterpret_cast<device const float4 *>(x + k);
        sum += dot(values, load_weight<format>(weight, p, column, k));
    }
    sum = simd_sum(sum);
    if (!lane) store_value(output, size_t(pos.y) * p.outputs + column, p.output_dtype, sum);
}

template<uint tile, uint format>
kernel void project_matrix(
    device const float *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
    device uchar *output [[buffer(2)]], constant Layout &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    // Narrower depth panels leave space for a second tile while the first is consumed.
    constexpr uint depth = format ? 16 : 32, stride = format ? 16 : 36, fragments = tile / 16;
    constexpr uint buffers = format ? 2 : 1;
    uint row = group.y * tile, column = group.x * tile;
    uint m = simd / 2 * (tile / 2), n = simd % 2 * (tile / 2);
    alignas(16) threadgroup float left_tiles[buffers][tile * stride], right_tiles[buffers][tile * stride];
    simdgroup_float8x8 sum[fragments][fragments];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < fragments; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.width; k += depth) {
        auto a = left_tiles[k / depth % buffers];
        auto b = right_tiles[k / depth % buffers];
        #pragma clang loop unroll(full)
        for (uint t = tid; t < tile * (depth / 4); t += 128) {
            uint i = t / (depth / 4), j = t % (depth / 4) * 4;
            float4 left = 0, right = 0;
            if (row + i < p.rows) {
                left = *reinterpret_cast<device const float4 *>(x + size_t(row + i) * p.padded + k + j);
            }
            if (column + i < p.outputs && k + j < p.width) {
                right = load_weight<format>(weight, p, column + i, k + j);
            }
            *reinterpret_cast<threadgroup float4 *>(a + i * stride + j) = left;
            *reinterpret_cast<threadgroup float4 *>(b + i * stride + j) = right;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            simdgroup_float8x8 left[fragments], right[fragments];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < fragments; ++i) {
                simdgroup_load(left[i], a + (m + i * 8) * stride + d, stride);
                simdgroup_load(right[i], b + (n + i * 8) * stride + d, stride, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < fragments; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < fragments; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], left[i], right[j], sum[i][j]);
                }
            }
        }
        if (buffers == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    row += m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    column += n + ((lane & 8) >> 1) + ((lane & 1) << 1);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        if (row + i * 8 >= p.rows) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < fragments; ++j) {
            auto values = sum[i][j].thread_elements();
            uint c = column + j * 8;
            size_t start = size_t(row + i * 8) * p.outputs + c;
            if (c < p.outputs) store_value(output, start, p.output_dtype, values[0]);
            if (c + 1 < p.outputs) store_value(output, start + 1, p.output_dtype, values[1]);
        }
    }
}

template [[host_name("project_vector")]] kernel decltype(project_vector<0>) project_vector<0>;
template [[host_name("project_matrix")]] kernel decltype(project_matrix<32, 0>) project_matrix<32, 0>;
template [[host_name("project_vector_q4")]] kernel decltype(project_vector<GRP_INT4>) project_vector<GRP_INT4>;
template [[host_name("project_matrix_q4")]] kernel decltype(project_matrix<64, GRP_INT4>) project_matrix<64, GRP_INT4>;
template [[host_name("project_vector_q8")]] kernel decltype(project_vector<GRP_INT8>) project_vector<GRP_INT8>;
template [[host_name("project_matrix_q8")]] kernel decltype(project_matrix<64, GRP_INT8>) project_matrix<64, GRP_INT8>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_packed_grouped_linear);

typedef struct {
    size_t tokens, width, outputs;
    uint32_t input_dtype, weight_dtype, output_dtype;
} Parameters;

enum { PANEL_ROWS = 4096 };

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX - 255 || p->outputs > UINT32_MAX / 32 ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) ||
        (p->weight_dtype != REDWOOD_GRP_INT4 && p->weight_dtype != REDWOOD_GRP_INT5 &&
         p->weight_dtype != REDWOOD_DUBGRP_INT6 && p->weight_dtype != REDWOOD_GRP_INT8 &&
         p->weight_dtype != REDWOOD_ROW_INT8 && p->weight_dtype != REDWOOD_MXFP4) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->input_dtype, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, inputs + 1) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, p->output_dtype, outputs)) {
        return REDWOOD_ERROR;
    }
    size_t rows = p->tokens < PANEL_ROWS ? p->tokens : PANEL_ROWS;
    *scratch = rows * ((p->width + 31) / 32 * 32) * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_packed_grouped_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    uint32_t type = p->weight_dtype;
    uint32_t group = type == REDWOOD_ROW_INT8 ? p->width : type == REDWOOD_DUBGRP_INT6 ? 256 : 32;
    uint32_t bytes = type == REDWOOD_ROW_INT8 ? p->width : type == REDWOOD_DUBGRP_INT6 ? 128 :
                     type == REDWOOD_GRP_INT8 ? 32 : 16;
    // The BF16 scalar kernels use unrounded activations for an incomplete four-row tile.
    bool partial = p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 &&
                   type != REDWOOD_GRP_INT5 && p->tokens > 1 && p->tokens < 4;
    bool quantize = !partial && type != REDWOOD_MXFP4 && type != REDWOOD_ROW_INT8 &&
                    p->outputs >= 16 && p->width <= 65536 && p->width % group == 0;
    Layout layout = {
        0, p->width, p->outputs, (p->width + 31) / 32 * 32,
        p->input_dtype, type, p->output_dtype, (p->width + group - 1) / group, group, bytes, quantize
    };
    for (size_t first = 0; first < p->tokens; first += PANEL_ROWS) {
        layout.rows = p->tokens - first < PANEL_ROWS ? p->tokens - first : PANEL_ROWS;
        const RedwoodMetalBinding activation[] = {
            {(const uint8_t *)inputs[0] + first * p->width * redwood_itemsize(p->input_dtype), 0},
            {scratch, 0}, {&layout, sizeof(layout)}
        };
        size_t lanes = quantize ? layout.groups * 32 : layout.padded;
        RedwoodMetalGrid grid = {{lanes, layout.rows, 1}, {256, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_packed_grouped_linear, "prepare", activation, grid
        );
        if (status != REDWOOD_OK) return status;
        const RedwoodMetalBinding projection[] = {
            {scratch, 0}, {inputs[1], 0},
            {(uint8_t *)outputs[0] + first * p->outputs * redwood_itemsize(p->output_dtype), 0},
            {&layout, sizeof(layout)}
        };
        bool vector = layout.rows < 8;
        size_t tile = 32;
        const char *entry = vector ? "project_vector" : "project_matrix";
        if ((vector || layout.rows >= 64) && (type == REDWOOD_GRP_INT4 || type == REDWOOD_GRP_INT8)) {
            tile = 64;
            if (vector) entry = type == REDWOOD_GRP_INT4 ? "project_vector_q4" : "project_vector_q8";
            else entry = type == REDWOOD_GRP_INT4 ? "project_matrix_q4" : "project_matrix_q8";
        }
        grid = vector
            ? (RedwoodMetalGrid){{p->outputs * 32, layout.rows, 1}, {128, 1, 1}}
            : (RedwoodMetalGrid){{(p->outputs + tile - 1) / tile * 128, (layout.rows + tile - 1) / tile, 1}, {128, 1, 1}};
        status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_packed_grouped_linear, entry,
            projection, grid
        );
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_metal_packed_grouped_linear_rdl(void) {
    return "from redwood.rdl import Linear, Cast, Tensor\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias=None, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "def bind(c):\n"
           "    x, weight = c.inputs['x'], c.inputs['weight']\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or c.outputs[0].dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires floating activations and output')\n"
           "    if weight.dtype not in {'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_int8', 'row_int8', 'mxfp4'}:\n"
           "        raise ValueError('requires packed projection weights')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (x, weight)):\n"
           "        raise ValueError('requires contiguous inputs')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    p = _linear(c)\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'], input_dtype=p['a_dtype'],\n"
           "                weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_packed_grouped_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {2, 1}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields,
        2, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_packed_grouped_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
