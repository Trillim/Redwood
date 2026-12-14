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

template<uint type>
static inline float4 load_input(
    device const uchar *input, constant FP8Layout &p, uint row, uint k
) {
    uint dtype = type ? type : p.input_dtype;
    size_t first = size_t(row) * p.row_stride + size_t(k) * (type ? 1 : p.column_stride);
    if (type || (p.column_stride == 1 && k + 4 <= p.width)) {
        if (dtype == FP32) {
            return *reinterpret_cast<device const packed_float4 *>(input + first * 4);
        }
        if (dtype == BF16) {
            ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(input + first * 2);
            return as_type<float4>(uint4(bits) << 16);
        }
        return float4(*reinterpret_cast<device const packed_half4 *>(input + first * 2));
    }
    float4 values = 0;
    for (uint i = 0; i < 4 && k + i < p.width; ++i) {
        size_t index = first + size_t(i) * p.column_stride;
        if (dtype == FP32) values[i] = reinterpret_cast<device const float *>(input)[index];
        else if (dtype == BF16) {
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

static inline float silu_mul(float gate, float up) {
    #pragma clang fp reassociate(off) contract(off)
    float e = exp(-abs(gate));
    return gate * precise::divide(gate >= 0 ? 1.0f : e, 1.0f + e) * up;
}

template<uint type, bool gated>
kernel void fp8_vector(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant FP8Layout &p [[buffer(3)]],
    device const uchar *up [[buffer(4)]],
    uint2 id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 threads [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr bool aligned = type != 0;
    threadgroup float4 partial[gated ? 16 : 8];
    uint first = id.x * 4;
    float4 sum = 0, value = 0;
    for (uint k = tid * 4; k < p.width; k += threads.x * 4) {
        float4 x = load_input<type>(input, p, id.y, k);
        float scale = block_scale(weight, p, first, k);
        float up_scale = gated ? block_scale(up, p, first, k) : 0;
        for (uint j = 0; j < 4; ++j) {
            if (aligned || first + j < p.outputs) {
                sum[j] += dot(x, load_weight<aligned>(weight, p, first + j, k) * scale);
                if (gated) value[j] += dot(x, load_weight<aligned>(up, p, first + j, k) * up_scale);
            }
        }
    }
    sum = simd_sum(sum);
    if (gated) value = simd_sum(value);
    if (!lane) {
        partial[tid / 32] = sum;
        if (gated) partial[tid / 32 + 8] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32) return;
    sum = simd_sum(lane < threads.x / 32 ? partial[lane] : 0);
    if (gated) value = simd_sum(lane < threads.x / 32 ? partial[lane + 8] : 0);
    if (!lane) {
        for (uint j = 0; j < 4 && first + j < p.outputs; ++j) {
            float result = gated ? silu_mul(sum[j], value[j]) : sum[j];
            store_value(out, size_t(id.y) * p.outputs + first + j, p.output_dtype, result);
        }
    }
}

template<uint type, typename A, bool gated>
kernel void fp8_matrix(
    device const uchar *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],
    device uchar *out [[buffer(2)]],
    constant FP8Layout &p [[buffer(3)]],
    device const uchar *up [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    constexpr bool aligned = type != 0;
    constexpr uint depth = 16;
    threadgroup A a[64 * depth];
    threadgroup float b[64 * depth];
    uint row = tile.y * 64;
    constexpr uint columns = gated ? 32 : 64;
    uint column = tile.x * columns;
    uint y = (simd / 2) * 32;
    uint z = (simd % 2) * (columns / 2);
    simdgroup_float8x8 sums[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) sums[i][j] = simdgroup_float8x8(0);
    }
    uint line = tid / 2;
    uint src_row = min(row + line, p.tokens - 1);
    // Stage gate and up in opposite halves, then pair their fragments in each SIMD group.
    uint src_column = column + line % columns;
    auto matrix = gated && line >= columns ? up : weight;
    for (uint base = 0; base < p.width; base += depth) {
        float scale = block_scale(matrix, p, column, base);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint offset = tid % 2 * 8 + i * 4;
            uint k = base + offset;
            uint dst = line * depth + offset;
            if (sizeof(A) == 2) {
                size_t index = size_t(src_row) * p.row_stride + k;
                auto bits = *reinterpret_cast<device const packed_ushort4 *>(input + index * 2);
                *reinterpret_cast<threadgroup packed_ushort4 *>(a + dst) = bits;
            } else {
                float4 values = load_input<type>(input, p, src_row, k);
                *reinterpret_cast<threadgroup packed_float4 *>(a + dst) = values;
            }
            float4 values = 0;
            if (aligned || src_column < p.outputs) {
                values = load_weight<aligned>(matrix, p, src_column, k) * scale;
            }
            *reinterpret_cast<threadgroup packed_float4 *>(b + dst) = values;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            simdgroup_float8x8 bx[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                uint offset = gated ? (j % 2) * 32 + (j / 2) * 8 : j * 8;
                simdgroup_load(bx[j], b + (z + offset) * depth + d, depth, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_matrix<A, 8, 8> ax;
                simdgroup_load(ax, a + (y + i * 8) * depth + d, depth);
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
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        uint m = r + i * 8;
        if (m >= p.tokens) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < (gated ? 2 : 4); ++j) {
            uint n = c + j * 8;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                float value = sums[i][gated ? 2 * j : j].thread_elements()[h];
                if (gated) value = silu_mul(value, sums[i][2 * j + 1].thread_elements()[h]);
                if (n + h < p.outputs) store_value(out, size_t(m) * p.outputs + n + h, p.output_dtype, value);
            }
        }
    }
}

#define FP8_KERNEL(name, fn, ...) \
    template [[host_name("fp8_" #name)]] kernel decltype(fn<__VA_ARGS__, false>) fn<__VA_ARGS__, false>; \
    template [[host_name("fp8_gate_" #name)]] kernel decltype(fn<__VA_ARGS__, true>) fn<__VA_ARGS__, true>;

#if __METAL_VERSION__ >= 310
FP8_KERNEL(matrix_bf16, fp8_matrix, BF16, bfloat)
#else
FP8_KERNEL(vector, fp8_vector, 0)
FP8_KERNEL(vector_bf16, fp8_vector, BF16)
FP8_KERNEL(vector_fp32, fp8_vector, FP32)
FP8_KERNEL(matrix, fp8_matrix, 0, float)
FP8_KERNEL(matrix_bf16, fp8_matrix, BF16, float)
FP8_KERNEL(matrix_fp32, fp8_matrix, FP32, float)
#endif

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_fp8_linear);
REDWOOD_METAL_LIBRARY(redwood_metal_fp8_linear_v31);

typedef struct {
    size_t tokens, width, outputs, down_outputs;
    size_t input_row_stride, input_column_stride;
    uint32_t input_dtype, output_dtype, gated;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->tokens, p->width};
    const size_t strides[] = {p->input_row_stride, p->input_column_stride};
    size_t span;
    if (p->gated > 1 || !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype)
        || p->width > UINT32_MAX - 1023 || p->outputs > UINT32_MAX / 64 || p->tokens > UINT32_MAX - 63
        || p->input_row_stride > UINT32_MAX || p->input_column_stride > UINT32_MAX
        || !redwood_span(2, shape, strides, &span) || span > SIZE_MAX / redwood_itemsize(p->input_dtype)
        || !redwood_packed_payload_size(p->outputs, p->width, REDWOOD_FP8_E4M3, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[2] = inputs[1];
    inputs[3] = inputs[1];
    size_t columns = p->down_outputs ? p->down_outputs : p->outputs;
    if (p->down_outputs && (!p->gated || !p->outputs || p->down_outputs > UINT32_MAX / 64
        || !redwood_packed_payload_size(p->down_outputs, p->outputs, REDWOOD_FP8_E4M3, &inputs[3]))) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->tokens * columns * redwood_itemsize(p->output_dtype);
    *scratch = p->down_outputs ? p->tokens * p->outputs * sizeof(float) : 0;
    return REDWOOD_OK;
}

static RedwoodStatus project(
    void *output, const void *input, const void *weight, const void *up,
    const Parameters *p, const RedwoodKernelContext *context
) {
    const FP8Layout layout = {
        (uint32_t)p->tokens, (uint32_t)p->width, (uint32_t)p->outputs,
        (uint32_t)p->input_row_stride, (uint32_t)p->input_column_stride, p->input_dtype, p->output_dtype
    };
    const RedwoodMetalBinding bindings[] = {
        {p->width ? input : output, 0}, {p->width ? weight : output, 0},
        {output, 0}, {&layout, sizeof(layout)}, {p->width ? up : output, 0}
    };
    bool aligned = p->input_column_stride == 1 && !(p->width % 128);
    if (p->tokens >= 8) {
        size_t columns = p->gated ? 32 : 64;
        const RedwoodMetalGrid grid = {
            {((p->outputs + columns - 1) / columns) * 128, (p->tokens + 63) / 64, 1}, {128, 1, 1}
        };
        const char *entry = p->gated ? "fp8_gate_matrix" : "fp8_matrix";
        if (aligned && p->outputs % columns == 0) {
            if (p->input_dtype == REDWOOD_BF16) {
                entry = p->gated ? "fp8_gate_matrix_bf16" : "fp8_matrix_bf16";
                if (__builtin_available(macOS 14.0, *)) {
                    return REDWOOD_METAL_DISPATCH(context, redwood_metal_fp8_linear_v31, entry, bindings, grid);
                }
            } else if (p->input_dtype == REDWOOD_FP32) {
                entry = p->gated ? "fp8_gate_matrix_fp32" : "fp8_matrix_fp32";
            }
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_fp8_linear, entry, bindings, grid);
    }
    size_t threads = p->width < 1024 ? 64 : p->width < 2048 ? 128 : 256;
    const RedwoodMetalGrid grid = {{((p->outputs + 3) / 4) * threads, p->tokens, 1}, {threads, 1, 1}};
    const char *entry = p->gated ? "fp8_gate_vector" : "fp8_vector";
    if (aligned && p->outputs % 4 == 0) {
        if (p->input_dtype == REDWOOD_BF16) entry = p->gated ? "fp8_gate_vector_bf16" : "fp8_vector_bf16";
        if (p->input_dtype == REDWOOD_FP32) entry = p->gated ? "fp8_gate_vector_fp32" : "fp8_vector_fp32";
    }
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_fp8_linear, entry, bindings, grid);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_fp8_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (!p->down_outputs) {
        return project(outputs[0], inputs[0], inputs[1], inputs[2], p, context);
    }
    Parameters hidden = *p;
    hidden.output_dtype = REDWOOD_FP32;
    RedwoodStatus status = project(scratch, inputs[0], inputs[1], inputs[2], &hidden, context);
    if (status != REDWOOD_OK) return status;
    const Parameters down = {
        .tokens = p->tokens, .width = p->outputs, .outputs = p->down_outputs,
        .input_row_stride = p->outputs, .input_column_stride = 1,
        .input_dtype = REDWOOD_FP32, .output_dtype = p->output_dtype
    };
    return project(outputs[0], scratch, inputs[3], inputs[3], &down, context);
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
           "    up = context.inputs.get('up')\n"
           "    if up is not None and (up.dtype != weight.dtype or up.shape != weight.shape\n"
           "            or _storage_shape(up) != up.shape or up.strides != weight.strides):\n"
           "        raise ValueError('gated FP8 projection requires matching contiguous FP8 weights')\n"
           "    down = context.inputs.get('down')\n"
           "    if down is not None and (down.dtype != weight.dtype or len(down.shape) != 2\n"
           "            or not down.shape[0].value or not down.shape[1].value or down.shape[1] != weight.shape[0]\n"
           "            or _storage_shape(down) != down.shape or (down.strides and down.strides != _contiguous_strides(down.shape))):\n"
           "        raise ValueError('FP8 FFN requires a complete, matching down projection')\n"
           "    values = _linear(context)\n"
           "    outputs, width = weight.shape\n"
           "    row_stride, column_stride = values['a_row_stride'], values['a_col_stride']\n"
           "    if row_stride == values['k'] and column_stride.value == 1:\n"
           "        row_stride = width\n"
           "    return dict(tokens=values['m'], width=width, outputs=outputs, down_outputs=0 if down is None else down.shape[0],\n"
           "                input_row_stride=row_stride, input_column_stride=column_stride, input_dtype=values['a_dtype'],\n"
           "                output_dtype=values['out_dtype'], gated=int(up is not None))\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias=None, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased FP8 linear projection')\n"
           "    output = Linear(x, weight)\n"
           "    return (output if dtype is None else Cast(output, dtype),)\n"
           "physical_inputs = ('x', 'weight', 'weight', 'weight')\n"
           "def gated(x: Tensor, weight: Tensor, up: Tensor, *, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    output = Mul(Silu(Linear(x, weight)), Linear(x, up))\n"
           "    return (output if dtype is None else Cast(output, dtype),)\n"
           "def ffn(x: Tensor, weight: Tensor, up: Tensor, down: Tensor, *, dtype: DType) -> tuple[Tensor, ...]:\n"
           "    return (Cast(FFN(x, gate=weight, up=up, down=down), dtype),)\n"
           "pattern_variants = {gated: ('x', 'weight', 'up', 'weight'), ffn: ('x', 'weight', 'up', 'down')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_fp8_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"down_outputs", "size_t", offsetof(Parameters, down_outputs), NULL},
        {"input_row_stride", "size_t", offsetof(Parameters, input_row_stride), NULL},
        {"input_column_stride", "size_t", offsetof(Parameters, input_column_stride), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"gated", "uint32_t", offsetof(Parameters, gated), NULL},
    };
    static const size_t inputs[] = {4, 1, 1, 1}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        4, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_fp8_linear_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
