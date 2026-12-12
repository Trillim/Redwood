typedef struct {
    unsigned int tokens, width, outputs;
    unsigned int row_stride, column_stride;
    unsigned int input_dtype, output_dtype;
} FP8Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { FP16 = 9, BF16, FP32 };

template<bool aligned>
static inline float4 load_input(
    device const uchar *input, constant FP8Layout &p, uint row, uint k
) {
    size_t first = size_t(row) * p.row_stride + size_t(k) * p.column_stride;
    if (aligned || (p.column_stride == 1 && k + 4 <= p.width)) {
        if (p.input_dtype == FP32) {
            return *reinterpret_cast<device const packed_float4 *>(input + first * 4);
        }
        if (p.input_dtype == BF16) {
            ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(input + first * 2);
            return as_type<float4>(uint4(bits) << 16);
        }
        return float4(*reinterpret_cast<device const packed_half4 *>(input + first * 2));
    }
    float4 values = 0;
    for (uint i = 0; i < 4 && k + i < p.width; ++i) {
        size_t index = first + size_t(i) * p.column_stride;
        if (p.input_dtype == FP32) values[i] = reinterpret_cast<device const float *>(input)[index];
        else if (p.input_dtype == BF16) {
            values[i] = as_type<float>(uint(reinterpret_cast<device const ushort *>(input)[index]) << 16);
        } else values[i] = float(reinterpret_cast<device const half *>(input)[index]);
    }
    return values;
}

static inline float block_scale(device const uchar *weight, constant FP8Layout &p, uint column, uint k) {
    size_t index = size_t(column / 128) * ((p.width + 127) / 128) + k / 128;
    auto address = weight + size_t(p.outputs) * p.width + index * 4;
    return as_type<float>(*reinterpret_cast<device const packed_uchar4 *>(address));
}

template<bool aligned>
static inline float4 load_weight(device const uchar *weight, constant FP8Layout &p, uint column, uint k) {
    auto row = weight + size_t(column) * p.width;
    uchar4 codes = 0;
    if (aligned || k + 4 <= p.width) {
        codes = *reinterpret_cast<device const packed_uchar4 *>(row + k);
    } else {
        for (uint i = 0; i < 4 && k + i < p.width; ++i) codes[i] = row[k + i];
    }
    // E4M3 fits the low four exponent bits and high three significand bits of half.
    ushort4 bits = ushort4(codes);
    ushort4 magnitude = bits & 127;
    half4 biased = as_type<half4>(((bits & 128) << 8) | (magnitude << 7));
    return select(float4(biased) * 256.0f, float4(NAN), uint4(magnitude) == 127);
}

static inline void store_value(device uchar *out, size_t index, uint dtype, float x) {
    if (dtype == FP32) {
        reinterpret_cast<device float *>(out)[index] = x;
    } else if (dtype == BF16) {
        uint bits = as_type<uint>(x);
        uint rounded = (bits & 0x7fffffffu) > 0x7f800000u ? bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
        reinterpret_cast<device ushort *>(out)[index] = ushort(rounded >> 16);
    } else {
        reinterpret_cast<device half *>(out)[index] = half(x);
    }
}

template<bool aligned>
kernel void fp8_vector(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant FP8Layout &p [[buffer(3)]],
    uint2 id [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    uint first = id.x / 32 * 4;
    float4 sum = 0;
    for (uint k = lane * 4; k < p.width; k += 128) {
        float4 x = load_input<aligned>(input, p, id.y, k);
        float scale = block_scale(weight, p, first, k);
        for (uint j = 0; j < 4; ++j) {
            if (aligned || first + j < p.outputs) {
                sum[j] += dot(x, load_weight<aligned>(weight, p, first + j, k) * scale);
            }
        }
    }
    sum = simd_sum(sum);
    if (!lane) {
        for (uint j = 0; j < 4 && first + j < p.outputs; ++j) {
            store_value(out, size_t(id.y) * p.outputs + first + j, p.output_dtype, sum[j]);
        }
    }
}

template<bool aligned>
kernel void fp8_matrix(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant FP8Layout &p [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr uint pitch = 36;
    threadgroup float a[64 * pitch], b[64 * pitch];
    uint row = tile.y * 64;
    uint column = tile.x * 64;
    uint y = (simd / 2) * 32;
    uint z = (simd % 2) * 32;
    simdgroup_float8x8 sums[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) sums[i][j] = simdgroup_float8x8(0);
    }
    for (uint base = 0; base < p.width; base += 32) {
        float scale = block_scale(weight, p, column, base);
        uint k = base + tid % 8 * 4;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            uint line = tid / 8 + i * 16;
            float4 av = 0, bv = 0;
            if (row + line < p.tokens) av = load_input<aligned>(input, p, row + line, k);
            if (aligned || column + line < p.outputs) {
                bv = load_weight<aligned>(weight, p, column + line, k) * scale;
            }
            *reinterpret_cast<threadgroup packed_float4 *>(a + line * pitch + tid % 8 * 4) = av;
            *reinterpret_cast<threadgroup packed_float4 *>(b + line * pitch + tid % 8 * 4) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 32; d += 8) {
            simdgroup_float8x8 bx[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(bx[j], b + (z + j * 8) * pitch + d, pitch, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_float8x8 ax;
                simdgroup_load(ax, a + (y + i * 8) * pitch + d, pitch);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(sums[i][j], ax, bx[j], sums[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Each lane owns a pair of adjacent columns in a SIMD matrix fragment.
    uint r = row + y + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = column + z + ((lane & 8) >> 1) + ((lane & 1) << 1);
    for (uint i = 0; i < 4; ++i) {
        uint m = r + i * 8;
        if (m >= p.tokens) continue;
        for (uint j = 0; j < 4; ++j) {
            uint n = c + j * 8;
            auto pair = sums[i][j].thread_elements();
            if (n < p.outputs) store_value(out, size_t(m) * p.outputs + n, p.output_dtype, pair[0]);
            if (n + 1 < p.outputs) store_value(out, size_t(m) * p.outputs + n + 1, p.output_dtype, pair[1]);
        }
    }
}

template [[host_name("fp8_vector")]] kernel decltype(fp8_vector<false>) fp8_vector<false>;
template [[host_name("fp8_vector_aligned")]] kernel decltype(fp8_vector<true>) fp8_vector<true>;
template [[host_name("fp8_matrix")]] kernel decltype(fp8_matrix<false>) fp8_matrix<false>;
template [[host_name("fp8_matrix_aligned")]] kernel decltype(fp8_matrix<true>) fp8_matrix<true>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_fp8_linear);

typedef struct {
    size_t tokens, width, outputs;
    size_t input_row_stride, input_column_stride;
    uint32_t input_dtype, output_dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->tokens, p->width};
    const size_t strides[] = {p->input_row_stride, p->input_column_stride};
    size_t span;
    if (!redwood_float(p->input_dtype) || !redwood_float(p->output_dtype)
        || p->width > UINT32_MAX - 127 || p->outputs > UINT32_MAX / 8 || p->tokens > UINT32_MAX - 63
        || p->input_row_stride > UINT32_MAX || p->input_column_stride > UINT32_MAX
        || !redwood_span(2, shape, strides, &span) || span > SIZE_MAX / redwood_itemsize(p->input_dtype)
        || !redwood_packed_payload_size(p->outputs, p->width, REDWOOD_FP8_E4M3, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    outputs[0] = p->tokens * p->outputs * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_fp8_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const FP8Layout layout = {
        (uint32_t)p->tokens, (uint32_t)p->width, (uint32_t)p->outputs,
        (uint32_t)p->input_row_stride, (uint32_t)p->input_column_stride, p->input_dtype, p->output_dtype
    };
    const RedwoodMetalBinding bindings[] = {
        {p->width ? inputs[0] : outputs[0], 0}, {p->width ? inputs[1] : outputs[0], 0},
        {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    bool aligned = p->input_column_stride == 1 && !(p->width % 128);
    if (p->tokens >= 8) {
        const RedwoodMetalGrid grid = {
            {((p->outputs + 63) / 64) * 128, (p->tokens + 63) / 64, 1}, {128, 1, 1}
        };
        const char *entry = aligned && !(p->outputs % 64) ? "fp8_matrix_aligned" : "fp8_matrix";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_fp8_linear, entry, bindings, grid);
    }
    const RedwoodMetalGrid grid = {{((p->outputs + 3) / 4) * 32, p->tokens, 1}, {128, 1, 1}};
    const char *entry = aligned && !(p->outputs % 4) ? "fp8_vector_aligned" : "fp8_vector";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_fp8_linear, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_fp8_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "def bind(context):\n"
           "    x, weight, output = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or weight.dtype != 'fp8_e4m3' or output.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('FP8 linear requires floating activations and output')\n"
           "    if len(weight.shape) != 2 or _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('FP8 linear requires a complete weight matrix')\n"
           "    if (weight.strides or _contiguous_strides(weight.shape)) != _contiguous_strides(weight.shape):\n"
           "        raise ValueError('FP8 linear requires contiguous weights')\n"
           "    values = _linear(context)\n"
           "    outputs, width = weight.shape\n"
           "    row_stride, column_stride = values['a_row_stride'], values['a_col_stride']\n"
           "    if row_stride == values['k'] and column_stride.value == 1:\n"
           "        row_stride = width\n"
           "    return dict(tokens=values['m'], width=width, outputs=outputs, input_row_stride=row_stride, input_column_stride=column_stride, input_dtype=values['a_dtype'], output_dtype=values['out_dtype'])\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased FP8 linear projection')\n"
           "    output = Linear(x, weight)\n"
           "    return (output if dtype is None else Cast(output, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_fp8_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"input_row_stride", "size_t", offsetof(Parameters, input_row_stride), NULL},
        {"input_column_stride", "size_t", offsetof(Parameters, input_column_stride), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {4, 1}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_fp8_linear_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
