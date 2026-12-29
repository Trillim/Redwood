typedef struct {
    unsigned int width, columns, residual, input_bf16, output_bf16;
} Projection;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

static inline float refined_divide(float a, float b) {
    float q = precise::divide(a, b);
    return fma(fma(-b, q, a), precise::divide(1.0f, b), q);
}

static inline float read_activation(device const uchar *x, uint i, uint bf) {
    if (bf) return as_type<float>(uint(reinterpret_cast<device const ushort *>(x)[i]) << 16);
    return reinterpret_cast<device const float *>(x)[i];
}

// One invalid group disables activation rounding for the entire row.
template<bool q6>
kernel void prepare(
    device const uchar *input [[buffer(0)]], device float *output [[buffer(1)]],
    constant Projection &p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint threads [[threads_per_threadgroup]]
) {
    constexpr uint count = q6 ? 8 : 1;
    bool invalid = false;
    for (uint i = tid; i < p.width / count; i += threads) {
        uint start = i / 32 * (32 * count) + lane;
        float values[count], peak = 0;
        for (uint j = 0; j < count; ++j) {
            float x = read_activation(input, start + j * 32, p.input_bf16);
            invalid |= (as_type<uint>(x) & 0x7fffffffu) >= 0x7f800000u;
            values[j] = x;
            peak = max(peak, abs(x));
        }
        peak = simd_max(peak);
        float scale = 0, inv = 0;
        if (peak) {
            if (q6) {
                // Flipping the sign of both codes and scale preserves the product.
                inv = refined_divide(-127.0f, peak);
                invalid |= peak > 0x1p40f || !inv || (as_type<uint>(inv) & 0x7fffffffu) >= 0x7f800000u;
                scale = refined_divide(1.0f, inv);
            } else {
                float step = refined_divide(peak, 127.0f);
                scale = float(half(step));
                invalid |= !scale || step > 65504.0f;
                inv = refined_divide(1.0f, step);
            }
        }
        for (uint j = 0; j < count; ++j) output[start + j * 32] = rint(values[j] * inv) * scale;
    }
    threadgroup bool failed[32];
    bool bad = simd_any(invalid);
    if (!lane) failed[tid / 32] = bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_any(lane < threads / 32 && failed[lane])) {
        for (uint i = tid; i < p.width / count; i += threads) {
            uint start = i / 32 * (32 * count) + lane;
            for (uint j = 0; j < count; ++j) {
                uint index = start + j * 32;
                output[index] = read_activation(input, index, p.input_bf16);
            }
        }
    }
}

template [[host_name("prepare32")]] kernel decltype(prepare<false>) prepare<false>;
template [[host_name("prepare256")]] kernel decltype(prepare<true>) prepare<true>;

// A lane consumes all the values encoded by its low and high bytes.
template<uint bits, typename Index>
static inline float group_dot(
    device const uchar *data, Index group, size_t count, uint k, thread const float4 *x
) {
    device const uchar *scales = data + count * (bits == 6 ? 128 : bits == 8 ? 32 : 16);
    float scale = as_type<float>(uint(reinterpret_cast<device const ushort *>(scales)[group]) << 16);
    device const uchar *high = scales + count * 2;
    if (bits == 6) {
        auto factors = reinterpret_cast<device const char *>(high + count * 64);
        auto l = data + group * 128 + ((k & 128) >> 1) + (k & 31);
        auto h = high + group * 64 + ((k & 128) >> 2) + (k & 31);
        uint4 upper = uint4(*reinterpret_cast<device const packed_uchar4 *>(h));
        float value = 0;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            uint4 low = uint4(*reinterpret_cast<device const packed_uchar4 *>(l + (j / 2) * 32));
            uint4 codes = ((low >> ((j & 1) * 4)) & 15) | (((upper >> (j * 2)) & 3) << 4);
            float sub = float(factors[group * 16 + ((k & 255) >> 4) + j * 2]);
            value += dot(x[j], (float4(codes) - 32) * (sub * scale));
        }
        return value;
    }
    float4 a, b;
    if (bits == 8) {
        auto codes = reinterpret_cast<device const packed_char4 *>(data + group * 32 + (k & 15));
        a = float4(codes[0]);
        b = float4(codes[4]);
    } else {
        auto low = reinterpret_cast<device const packed_uchar4 *>(data + group * 16 + (k & 15));
        uint4 first = uint4(*low) & 15, second = uint4(*low) >> 4;
        if (bits == 5) {
            uint mask = as_type<uint>(*reinterpret_cast<device const packed_uchar4 *>(high + group * 4)) >> (k & 15);
            first |= ((uint4(mask) >> uint4(0, 1, 2, 3)) & 1) << 4;
            second |= ((uint4(mask) >> uint4(16, 17, 18, 19)) & 1) << 4;
        }
        a = float4(first) - float(1 << (bits - 1));
        b = float4(second) - float(1 << (bits - 1));
    }
    return (dot(x[0], a) + dot(x[1], b)) * scale;
}

static inline ushort bf16(float value) {
    uint raw = as_type<uint>(value);
    raw = (raw & 0x7fffffffu) > 0x7f800000u ? raw | 0x400000u : raw + 0x7fffu + ((raw >> 16) & 1u);
    return ushort(raw >> 16);
}

template<uint bits, bool gated, uint parts = 1>
kernel void project(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device const uchar *gate_or_skip [[buffer(2)]], device uchar *output [[buffer(3)]],
    constant Projection &p [[buffer(4)]], uint pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint column = pos / (32 * parts);
    uint first = lane + (parts > 1 ? simd * 32 : 0);
    size_t groups = p.width / (bits == 6 ? 256 : 32), count = groups * p.columns;
    float value = 0, g = 0;
    constexpr uint chunks = bits == 6 ? 4 : 2, stride = bits == 6 ? 8 : 4;
    #pragma clang loop unroll_count(1)
    for (uint t = first; t < p.width / (chunks * 4); t += 32 * parts) {
        // Both gate dimensions are bounded by 65536. The down projection may have more rows.
        conditional_t<gated, uint, size_t> group = column * groups + t / (bits == 6 ? 16 : 4);
        uint start = (t / stride) * (stride * chunks) + t % stride;
        float4 v[chunks];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < chunks; ++j) {
            uint i = start + j * stride;
            if (gated && p.input_bf16) {
                ushort4 codes = reinterpret_cast<device const packed_ushort4 *>(x)[i];
                v[j] = as_type<float4>(uint4(codes) << 16);
            } else {
                v[j] = reinterpret_cast<device const packed_float4 *>(x)[i];
            }
        }
        value += group_dot<bits>(w, group, count, start * 4, v);
        if (gated) g += group_dot<bits>(gate_or_skip, group, count, start * 4, v);
    }
    value = simd_sum(value);
    if (gated) g = simd_sum(g);
    if (parts > 1) {
        threadgroup float partials[parts];
        if (!lane) partials[simd] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd) return;
        value = simd_sum(lane < parts ? partials[lane] : 0.0f);
    }
    if (lane) return;
    if (gated) {
        float e = exp(-abs(g));
        value *= g * precise::divide(g >= 0 ? 1.0f : e, e + 1.0f);
    }
    if (!gated && p.output_bf16) {
        ushort rounded = bf16(value);
        if (p.residual) {
            ushort skip = reinterpret_cast<device const ushort *>(gate_or_skip)[column];
            rounded = bf16(as_type<float>(uint(rounded) << 16) + as_type<float>(uint(skip) << 16));
        }
        reinterpret_cast<device ushort *>(output)[column] = rounded;
    } else {
        reinterpret_cast<device float *>(output)[column] = value;
    }
}

template [[host_name("gate4")]] kernel decltype(project<4, true>) project<4, true>;
template [[host_name("gate5")]] kernel decltype(project<5, true>) project<5, true>;
template [[host_name("gate6")]] kernel decltype(project<6, true>) project<6, true>;
template [[host_name("gate8")]] kernel decltype(project<8, true>) project<8, true>;
template [[host_name("down4")]] kernel decltype(project<4, false>) project<4, false>;
template [[host_name("down5")]] kernel decltype(project<5, false>) project<5, false>;
template [[host_name("down6")]] kernel decltype(project<6, false>) project<6, false>;
template [[host_name("down8")]] kernel decltype(project<8, false>) project<8, false>;
template [[host_name("split4")]] kernel decltype(project<4, false, 4>) project<4, false, 4>;
template [[host_name("split5")]] kernel decltype(project<5, false, 4>) project<5, false, 4>;
template [[host_name("split6")]] kernel decltype(project<6, false, 4>) project<6, false, 4>;
template [[host_name("split8")]] kernel decltype(project<8, false, 4>) project<8, false, 4>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_ffn_packed);

typedef struct {
    size_t width, hidden, columns;
    uint32_t input_dtype, weight_dtype, down_dtype, output_dtype, residual;
} Parameters;

static bool valid_matrix(uint32_t type, size_t width) {
    if (type == REDWOOD_DUBGRP_INT6) return width % 256 == 0;
    return (type == REDWOOD_GRP_INT4 || type == REDWOOD_GRP_INT5 || type == REDWOOD_GRP_INT8) && width % 32 == 0;
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if ((p->input_dtype != REDWOOD_BF16 && p->input_dtype != REDWOOD_FP32) ||
        (p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP32) ||
        !p->width || !p->hidden || !valid_matrix(p->weight_dtype, p->width) ||
        !valid_matrix(p->down_dtype, p->hidden) ||
        p->width > 65536 || p->hidden > 65536 || p->columns < 16 || p->columns > UINT32_MAX / 32 ||
        !redwood_packed_payload_size(1, p->width, p->input_dtype, inputs) ||
        !redwood_packed_payload_size(p->hidden, p->width, p->weight_dtype, inputs + 1) ||
        !redwood_packed_payload_size(p->columns, p->hidden, p->down_dtype, inputs + 3) ||
        !redwood_packed_payload_size(1, p->columns, p->output_dtype, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = inputs[1];
    if (p->residual && p->output_dtype != REDWOOD_BF16) return REDWOOD_ERROR;
    inputs[4] = p->residual ? outputs[0] : inputs[0];
    *scratch = (p->hidden + (p->hidden > p->width ? p->hidden : p->width)) * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_ffn_packed(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    float *x = (float *)scratch + p->hidden;
    // The BF16 scalar path rounds activation groups only for symmetric Q4/Q6/Q8 FFNs.
    bool quantize = p->output_dtype == REDWOOD_FP32 ||
                    (p->input_dtype == REDWOOD_BF16 && p->width == p->columns &&
                     p->weight_dtype == p->down_dtype && p->weight_dtype != REDWOOD_GRP_INT5);
    for (size_t i = 0; i < 2; ++i) {
        uint32_t type = i ? p->down_dtype : p->weight_dtype;
        uint32_t width = i ? p->hidden : p->width, columns = i ? p->columns : p->hidden;
        Projection layout = {
            width, columns, p->residual, !i && p->input_dtype == REDWOOD_BF16, p->output_dtype == REDWOOD_BF16
        };
        const void *source = i ? scratch : inputs[0];
        if (quantize) {
            const RedwoodMetalBinding activation[] = {
                {source, 0}, {x, 0}, {&layout, sizeof(layout)}
            };
            bool q6 = type == REDWOOD_DUBGRP_INT6;
            size_t threads = q6 ? width / 8 : width;
            if (threads > 1024) threads = 1024;
            RedwoodMetalGrid grid = {{threads, 1, 1}, {threads, 1, 1}};
            RedwoodStatus status = REDWOOD_METAL_DISPATCH(
                context, redwood_metal_ffn_packed, q6 ? "prepare256" : "prepare32", activation, grid
            );
            if (status != REDWOOD_OK) return status;
            layout.input_bf16 = 0;
            source = x;
        }
        const RedwoodMetalBinding projection[] = {
            {source, 0}, {i ? inputs[3] : inputs[1], 0}, {i ? inputs[4] : inputs[2], 0},
            {i ? outputs[0] : scratch, 0}, {&layout, sizeof(layout)}
        };
        // Long reductions with few outputs need more SIMD groups to fill the GPU.
        bool split = i && width >= 1024 && columns <= 4096;
        const char *entry = type == REDWOOD_GRP_INT4 ? (split ? "split4" : i ? "down4" : "gate4") :
                            type == REDWOOD_GRP_INT5 ? (split ? "split5" : i ? "down5" : "gate5") :
                            type == REDWOOD_DUBGRP_INT6 ? (split ? "split6" : i ? "down6" : "gate6") :
                            (split ? "split8" : i ? "down8" : "gate8");
        RedwoodMetalGrid grid = {{columns * (split ? 128 : 32), 1, 1}, {128, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_ffn_packed, entry, projection, grid);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_metal_ffn_packed_rdl(void) {
    return "from redwood.rdl import Add, Cast, FFN, Silu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _storage_shape, _DTYPE_IDS\n"
           "def pattern(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, *, activation=Silu,\n"
           "            gate_bias=None, up_bias=None, down_bias=None, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if gate is None or activation is not Silu or any(b is not None for b in (gate_bias, up_bias, down_bias)):\n"
           "        raise ValueError('requires an unbiased SiLU gated FFN')\n"
           "    y = FFN(x, up=up, gate=gate, down=down)\n"
           "    return (Cast(y, dtype) if dtype else y,)\n"
           "def residual(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, skip: Tensor) -> tuple[Tensor, ...]:\n"
           "    y = FFN(x, up=up, gate=gate, down=down)\n"
           "    return (Add(skip, Cast(y, 'bf16')),)\n"
           "operands = ('x', 'up', 'gate', 'down')\n"
           "physical_inputs = (*operands, 'x')\n"
           "pattern_variants = {residual: (*operands, 'skip')}\n"
           "def bind(c):\n"
           "    x, up, gate, down = (c.inputs[k] for k in ('x', 'up', 'gate', 'down'))\n"
           "    y = c.outputs[0]\n"
           "    skip = c.inputs.get('skip')\n"
           "    if skip is not None and (skip.dtype != 'bf16' or skip.shape != y.shape or y.dtype != 'bf16'):\n"
           "        raise ValueError('requires a BF16 residual with the output shape')\n"
           "    if x.dtype not in ('bf16', 'fp32') or y.dtype not in ('bf16', 'fp32'):\n"
           "        raise ValueError('requires BF16 or FP32 activations')\n"
           "    if not x.shape or _product(x.shape[:-1]).value != 1:\n"
           "        raise ValueError('requires a single token')\n"
           "    packed = {'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_int8'}\n"
           "    if gate.dtype != up.dtype or any(w.dtype not in packed or len(w.shape) != 2 or\n"
           "            _storage_shape(w) != w.shape for w in (up, gate, down)):\n"
           "        raise ValueError('requires whole grouped matrices and matching gate and up formats')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*c.inputs.values(), y)):\n"
           "        raise ValueError('requires contiguous FFN operands')\n"
           "    hidden, width = up.shape\n"
           "    if (gate.shape != up.shape or down.shape[1] != hidden or x.shape[-1] != width or\n"
           "        y.shape != x.shape[:-1] + down.shape[:1]):\n"
           "        raise ValueError('incompatible FFN dimensions')\n"
           "    for w, d in ((up, width), (down, hidden)):\n"
           "        group = 256 if w.dtype == 'dubgrp_int6' else 32\n"
           "        if not d.value or d.value % group or d.value > 65536 or (down.shape[0].value or 0) < 16:\n"
           "            raise ValueError('requires aligned activation groups')\n"
           "    return dict(width=width, hidden=hidden, columns=down.shape[0], input_dtype=_DTYPE_IDS[x.dtype],\n"
           "                weight_dtype=_DTYPE_IDS[up.dtype], down_dtype=_DTYPE_IDS[down.dtype],\n"
           "                output_dtype=_DTYPE_IDS[y.dtype], residual=int(skip is not None))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_ffn_packed_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"hidden", "size_t", offsetof(Parameters, hidden), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"down_dtype", "uint32_t", offsetof(Parameters, down_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"residual", "uint32_t", offsetof(Parameters, residual), NULL}
    };
    static const size_t inputs[] = {4, 2, 2, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 8, fields,
        5, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_ffn_packed_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
