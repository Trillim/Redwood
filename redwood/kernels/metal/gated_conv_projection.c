typedef struct {
    unsigned int width, channels, taps, format, norm;
    float eps, offset;
} Projection;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { FP32 = 11 };

static inline ushort pack_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline float refined_divide(float a, float b) {
    float q = precise::divide(a, b);
    return fma(fma(-b, q, a), precise::divide(1.0f, b), q);
}

static inline float4 load4(device const ushort *x) {
    ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(x);
    return as_type<float4>(uint4(bits) << 16);
}

// A Q6 block spans all 32 lanes. Flipping the signed peak flips both the
// integer codes and the scale, leaving their products unchanged.
static inline bool quantize_q6(thread float4 &a, thread float4 &b) {
    float4 m = max(abs(a), abs(b));
    float peak = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    if (peak > 0x1p40f || any((as_type<uint4>(a) & 0x7fffffffu) >= 0x7f800000u) ||
        any((as_type<uint4>(b) & 0x7fffffffu) >= 0x7f800000u)) return false;
    if (!peak) return true;
    float inv = refined_divide(-127.0f, peak);
    if (!inv || (as_type<uint>(inv) & 0x7fffffffu) >= 0x7f800000u) return false;
    float scale = refined_divide(1.0f, inv);
    a = rint(a * inv) * scale;
    b = rint(b * inv) * scale;
    return true;
}

// Match scalar rounding. Fall back to the original row if any group has an invalid scale.
static inline bool fallback(bool invalid, threadgroup bool *failed, uint tid, uint lane, uint threads) {
    bool bad = simd_any(invalid);
    if (!lane) failed[tid / 32] = bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_any(lane < threads / 32 && failed[lane]);
}

// Each lane handles four RMS-normalized features. Eight lanes share one
// activation scale and one threadgroup covers the full row.
kernel void normalize(
    device const ushort *x [[buffer(0)]], device float *prepared [[buffer(1)]],
    device const ushort *weight [[buffer(2)]], constant Projection &p [[buffer(3)]],
    uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint threads [[threads_per_threadgroup]]
) {
    threadgroup float partial[32];
    float4 v = 0, w = 0;
    if (i < p.width / 4) {
        v = load4(x + i * 4);
        w = p.norm == FP32 ? float4(reinterpret_cast<device const packed_float4 *>(weight)[i])
                         : load4(weight + i * 4);
    }
    float sum = simd_sum(dot(v, v));
    if (!lane) partial[i / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < threads / 32 ? partial[lane] : 0.0f);
    v = v / sqrt(sum / float(p.width) + p.eps) * (w + p.offset);
    uint4 raw = as_type<uint4>(v);
    uint4 bits = raw + 0x7fffu + ((raw >> 16) & 1u);
    v = as_type<float4>(select(bits, raw | 0x400000u, (raw & 0x7fffffffu) > 0x7f800000u) & 0xffff0000u);
    float4 m = abs(v);
    float peak = max(max(m.x, m.y), max(m.z, m.w));
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 2));
    peak = max(peak, simd_shuffle_xor(peak, 4));
    float step = refined_divide(peak, 127.0f);
    float scale = float(half(step));
    threadgroup bool failed[32];
    bool invalid = i < p.width / 4 && (any((as_type<uint4>(v) & 0x7fffffffu) >= 0x7f800000u) ||
                                       (peak != 0 && !scale) || step > 65504.0f);
    if (!fallback(invalid, failed, i, lane, threads) && scale) v = rint(v * refined_divide(1.0f, step)) * scale;
    if (i < p.width / 4) reinterpret_cast<device packed_float4 *>(prepared)[i] = v;
}

// Materialize one INT8-rounded row so the output channels can share it.
template<bool q6>
kernel void prepare(
    device const ushort *x [[buffer(0)]], device float *prepared [[buffer(1)]],
    constant Projection &p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint threads [[threads_per_threadgroup]]
) {
    threadgroup bool failed[32];
    bool invalid = false;
    uint count = q6 ? p.width / 8 : p.width;
    for (uint i = tid; i < count; i += threads) {
        if (q6) {
            uint start = i / 32 * 256 + lane * 4;
            float4 a = load4(x + start), b = load4(x + start + 128);
            invalid |= !quantize_q6(a, b);
            *reinterpret_cast<device packed_float4 *>(prepared + start) = a;
            *reinterpret_cast<device packed_float4 *>(prepared + start + 128) = b;
        } else {
            float v = as_type<float>(uint(x[i]) << 16);
            float peak = simd_max(abs(v));
            float step = refined_divide(peak, 127.0f);
            float scale = float(half(step));
            invalid |= (x[i] & 0x7fffu) >= 0x7f80u || (peak != 0 && !scale) || step > 65504.0f;
            prepared[i] = scale ? rint(v * refined_divide(1.0f, step)) * scale : v;
        }
    }
    if (fallback(invalid, failed, tid, lane, threads)) {
        for (uint i = tid; i < count; i += threads) {
            if (q6) {
                uint start = i / 32 * 256 + lane * 4;
                *reinterpret_cast<device packed_float4 *>(prepared + start) = load4(x + start);
                *reinterpret_cast<device packed_float4 *>(prepared + start + 128) = load4(x + start + 128);
            } else prepared[i] = as_type<float>(uint(x[i]) << 16);
        }
    }
}

template [[host_name("prepare32")]] kernel decltype(prepare<false>) prepare<false>;
template [[host_name("prepare256")]] kernel decltype(prepare<true>) prepare<true>;

template<uint bits>
static inline float4 weight(
    device const uchar *w, size_t total, size_t block, uint offset
) {
    if (bits == 16) return load4(reinterpret_cast<device const ushort *>(w) + block * 32 + offset);
    device const uchar *scales = w + total * 32;
    ushort s = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + block * 2));
    auto data = reinterpret_cast<device const packed_char4 *>(w + block * 32 + offset);
    return float4(*data) * as_type<float>(uint(s) << 16);
}

static inline float rounded(float x) {
    return as_type<float>(uint(pack_bf16(x)) << 16);
}

// Both halves of a Q4/Q5 group share the same bytes and scale.
template<uint bits>
static inline float dot_pair(
    device const uchar *w, size_t total, size_t block, uint offset, float4 a, float4 b
) {
    device const uchar *scales = w + total * 16;
    ushort word = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + block * 2));
    float scale = as_type<float>(uint(word) << 16);
    uint4 packed = uint4(*reinterpret_cast<device const packed_uchar4 *>(w + block * 16 + offset));
    uint4 lo = packed & 15, hi = packed >> 4;
    if (bits == 5) {
        auto upper = scales + total * 2 + block * 4 + offset / 8;
        uint4 shift = uint4(0, 1, 2, 3) + offset % 8;
        lo |= ((uint4(upper[0]) >> shift) & 1) << 4;
        hi |= ((uint4(upper[2]) >> shift) & 1) << 4;
    }
    return dot(a, (float4(lo) - (bits == 4 ? 8 : 16)) * scale)
         + dot(b, (float4(hi) - (bits == 4 ? 8 : 16)) * scale);
}

// A byte of the upper bit plane covers four values spaced 32 channels apart.
static inline float dot_quad(
    device const uchar *w, size_t total, size_t block, uint offset, thread const float4 *v
) {
    device const uchar *scales = w + total * 128, *high = scales + total * 2;
    auto factors = reinterpret_cast<device const char *>(high + total * 64);
    ushort word = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + block * 2));
    float scale = as_type<float>(uint(word) << 16);
    auto lo = w + block * 128 + (offset / 128 * 64) + offset % 32;
    auto hi = high + block * 64 + (offset / 128 * 32) + offset % 32;
    uint4 plane = uint4(*reinterpret_cast<device const packed_uchar4 *>(hi));
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint4 raw = uint4(*reinterpret_cast<device const packed_uchar4 *>(lo + (j / 2) * 32));
        uint4 codes = ((raw >> (j % 2 * 4)) & 15) | (((plane >> (j * 2)) & 3) << 4);
        float factor = factors[block * 16 + offset / 16 + j * 2];
        sum += dot(v[j], (float4(codes) - 32) * (factor * scale));
    }
    return sum;
}

template<uint bits>
kernel void apply(
    device const uchar *x [[buffer(0)]], device const uchar *projection [[buffer(1)]],
    device const ushort *filter [[buffer(2)]], device const ushort *history [[buffer(3)]],
    device ushort *result [[buffer(4)]], device ushort *next [[buffer(5)]],
    constant Projection &p [[buffer(6)]], uint pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    // Split larger per-channel reductions to hide packed weight decoding latency.
    constexpr uint parts = bits == 16 ? 1 : bits == 8 ? 4 : 2;
    uint first_lane = parts == 1 ? lane : lane + simd * 32;
    uint c = pos / (32 * parts);
    size_t groups = p.width / (bits == 6 ? 256 : 32), stride = groups * p.channels, total = 3 * stride;
    float gate = 0, out = 0, value = 0;
    if (bits == 4 || bits == 5) {
        auto prepared = reinterpret_cast<device const packed_float4 *>(x);
        #pragma clang loop unroll_count(4)
        for (uint t = first_lane; t < p.width / 8; t += 32 * parts) {
            uint i = t / 4 * 8 + t % 4, k = t % 4 * 4;
            float4 a = prepared[i], b = prepared[i + 4];
            size_t index = c * groups + t / 4;
            gate += dot_pair<bits>(projection, total, index, k, a, b);
            out += dot_pair<bits>(projection, total, index + stride, k, a, b);
            value += dot_pair<bits>(projection, total, index + 2 * stride, k, a, b);
        }
    } else if (bits == 6) {
        auto prepared = reinterpret_cast<device const packed_float4 *>(x);
        for (uint t = first_lane; t < p.width / 16; t += 32 * parts) {
            uint i = t / 8 * 32 + t % 8, k = i * 4 % 256;
            float4 v[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) v[j] = prepared[i + j * 8];
            size_t index = c * groups + t / 16;
            gate += dot_quad(projection, total, index, k, v);
            out += dot_quad(projection, total, index + stride, k, v);
            value += dot_quad(projection, total, index + 2 * stride, k, v);
        }
    } else {
        #pragma clang loop unroll_count(4)
        for (uint k = first_lane * 4; k < p.width; k += 128 * parts) {
            uint offset = k % 32;
            float4 v = bits == 16 ? load4(reinterpret_cast<device const ushort *>(x) + k)
                                  : float4(reinterpret_cast<device const packed_float4 *>(x)[k / 4]);
            size_t index = c * groups + k / 32;
            gate += dot(v, weight<bits>(projection, total, index, offset));
            out += dot(v, weight<bits>(projection, total, index + stride, offset));
            value += dot(v, weight<bits>(projection, total, index + 2 * stride, offset));
        }
    }
    float3 v = float3(simd_sum(gate), simd_sum(out), simd_sum(value));
    if (parts > 1) {
        threadgroup float3 partial[parts];
        if (!lane) partial[simd] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd) return;
        v = lane < parts ? partial[lane] : float3(0);
        v = float3(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z));
    }
    if (lane) return;
    gate = rounded(v.x);
    out = rounded(v.y);
    value = rounded(v.z);

    uint last = p.taps - 1, start = c * last;
    float sum = 0;
    for (uint i = 0; i < last; ++i) {
        ushort v = history[start + i];
        sum += as_type<float>(uint(v) << 16) * as_type<float>(uint(filter[c * p.taps + i]) << 16);
        if (i) next[start + i - 1] = v;
    }
    ushort sample = pack_bf16(gate * value);
    sum += as_type<float>(uint(sample) << 16) * as_type<float>(uint(filter[c * p.taps + last]) << 16);
    next[start + last - 1] = sample;
    result[c] = pack_bf16(out * rounded(sum));
}

template [[host_name("q4")]] kernel decltype(apply<4>) apply<4>;
template [[host_name("q5")]] kernel decltype(apply<5>) apply<5>;
template [[host_name("q6")]] kernel decltype(apply<6>) apply<6>;
template [[host_name("q8")]] kernel decltype(apply<8>) apply<8>;
template [[host_name("bf16")]] kernel decltype(apply<16>) apply<16>;

#else

#include "common.h"
#include <math.h>

REDWOOD_METAL_LIBRARY(redwood_metal_gated_conv_projection);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Projection *p = parameters;
    if ((p->format != REDWOOD_GRP_INT4 && p->format != REDWOOD_GRP_INT5 &&
         p->format != REDWOOD_DUBGRP_INT6 && p->format != REDWOOD_GRP_INT8 && p->format != REDWOOD_BF16) ||
        p->width < 256 || p->width > 65536 || p->width % (p->format == REDWOOD_DUBGRP_INT6 ? 256 : 32) ||
        p->channels < 16 || p->channels > UINT32_MAX / 128 || p->taps < 2 || p->taps > 32 ||
        !redwood_packed_payload_size(3 * p->channels, p->width, p->format, inputs + 1)) {
        return REDWOOD_ERROR;
    }
    if (p->norm && (p->width > 4096 || p->format == REDWOOD_DUBGRP_INT6 || p->format == REDWOOD_BF16 ||
                    (p->norm != REDWOOD_BF16 && p->norm != REDWOOD_FP32) ||
                    !isfinite(p->eps) || p->eps < 0 || !isfinite(p->offset))) return REDWOOD_ERROR;
    inputs[4] = p->width * (p->norm == REDWOOD_FP32 ? 4 : 2);
    inputs[0] = p->width * 2;
    inputs[2] = (size_t)p->channels * p->taps * 2;
    inputs[3] = outputs[1] = (size_t)p->channels * (p->taps - 1) * 2;
    outputs[0] = p->channels * 2;
    *scratch = p->format == REDWOOD_BF16 ? 0 : p->width * sizeof(float);
    return REDWOOD_OK;
}

// The same lane consumes each channel's history in order, shifting toward index zero.
static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 3;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_conv_projection(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Projection *p = parameters;
    if (p->norm) {
        const RedwoodMetalBinding convert[] = {
            {inputs[0], 0}, {scratch, 0}, {inputs[4], 0}, {p, sizeof(*p)}
        };
        size_t threads = (p->width + 127) / 128 * 32;
        const RedwoodMetalGrid grid = {{threads, 1, 1}, {threads, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_gated_conv_projection, "normalize", convert, grid
        );
        if (status != REDWOOD_OK) return status;
    } else if (p->format != REDWOOD_BF16) {
        bool q6 = p->format == REDWOOD_DUBGRP_INT6;
        const RedwoodMetalBinding convert[] = {{inputs[0], 0}, {scratch, 0}, {p, sizeof(*p)}};
        size_t threads = q6 ? p->width / 8 : p->width;
        if (threads > 1024) threads = 1024;
        const RedwoodMetalGrid preload = {{threads, 1, 1}, {threads, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_gated_conv_projection, q6 ? "prepare256" : "prepare32", convert, preload
        );
        if (status != REDWOOD_OK) return status;
    }
    const RedwoodMetalBinding bindings[] = {
        {p->format == REDWOOD_BF16 ? inputs[0] : scratch, 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    size_t lanes = p->format == REDWOOD_BF16 ? 32 : p->format == REDWOOD_GRP_INT8 ? 128 : 64;
    const RedwoodMetalGrid grid = {{p->channels * lanes, 1, 1}, {lanes == 64 ? 64 : 128, 1, 1}};
    const char *entry = p->format == REDWOOD_GRP_INT4 ? "q4" : p->format == REDWOOD_GRP_INT5 ? "q5"
                       : p->format == REDWOOD_DUBGRP_INT6 ? "q6" : p->format == REDWOOD_GRP_INT8 ? "q8" : "bf16";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_conv_projection, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gated_conv_projection_rdl(void) {
    return "from redwood.rdl import Cast, Concat, Conv, DType, Linear, Mul, Permute, RMSNorm, Slice, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape\n"
           "def pattern(x: Tensor, projection: Tensor, weight: Tensor, previous: Tensor, *, groups: int,\n"
           "            kernel: tuple = (3,)) -> tuple[Tensor, Tensor]:\n"
           "    if len(kernel) != 1 or not 2 <= kernel[0] <= 32:\n"
           "        raise ValueError('expected a short causal filter')\n"
           "    mixed = Cast(Linear(x, projection), 'bf16')\n"
           "    b = Slice(mixed, axis=1, stop=groups, rank=2)\n"
           "    c = Slice(mixed, axis=1, start=groups, stop=2*groups, rank=2)\n"
           "    v = Slice(mixed, axis=1, start=2*groups, rank=2)\n"
           "    sequence = Concat((previous, Permute(Mul(b, v), (1, 0))), axis=1, rank=2)\n"
           "    value = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    tail = Slice(sequence, axis=1, start=1-kernel[0], rank=2)\n"
           "    return Mul(c, Cast(Permute(value, (1, 0)), 'bf16')), tail\n"
           "def normalized(x: Tensor, projection: Tensor, weight: Tensor, previous: Tensor, norm: Tensor, *,\n"
           "               groups: int, eps: float, kernel: tuple = (3,), weight_offset: float = 0.0,\n"
           "               dtype: DType = 'bf16') -> tuple[Tensor, Tensor]:\n"
           "    if dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 RMSNorm')\n"
           "    h = RMSNorm(x, weight=norm, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "    return pattern(h, projection, weight, previous, groups=groups, kernel=kernel)\n"
           "args = ('x','projection','weight','previous')\n"
           "physical_inputs = (*args, 'x')\n"
           "pattern_variants = {normalized: (*args, 'norm')}\n"
           "def bind(c):\n"
           "    x, w, f, history = (c.inputs[k] for k in ('x', 'projection', 'weight', 'previous'))\n"
           "    channels, taps = c.attrs['groups'], c.attrs.get('kernel', (3,))[0]\n"
           "    if len(x.shape) != 2 or x.shape[0].value != 1 or not 16 <= channels <= (2**32-1)//128:\n"
           "        raise ValueError('expected one input row and channel-aligned gates')\n"
           "    width = x.shape[1].value or 0\n"
           "    if not 256 <= width <= 65536 or width % (256 if w.dtype == 'dubgrp_int6' else 32):\n"
           "        raise ValueError('requires a complete-group feature width')\n"
           "    if (tuple(d.value for d in w.shape) != (3 * channels, width) or _storage_shape(w) != w.shape or\n"
           "        tuple(d.value for d in f.shape) != (channels, 1, taps) or\n"
           "        tuple(d.value for d in history.shape) != (channels, taps-1)):\n"
           "        raise ValueError('expected three input projections, depthwise filters and matching history')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*c.inputs.values(), *c.outputs)):\n"
           "        raise ValueError('requires contiguous tensors')\n"
           "    if (tuple(d.value for d in c.outputs[0].shape) != (1, channels) or\n"
           "        c.outputs[1].shape != history.shape):\n"
           "        raise ValueError('expected one output row and updated history')\n"
           "    if (w.dtype not in ('bf16', 'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_int8') or\n"
           "        any(v.dtype != 'bf16' for v in (x, f, history, *c.outputs))):\n"
           "        raise ValueError('requires grouped or BF16 projection and BF16 gates and state')\n"
           "    norm = c.inputs.get('norm')\n"
           "    if norm is not None and (width > 4096 or w.dtype in ('bf16', 'dubgrp_int6') or\n"
           "                             norm.dtype not in ('bf16', 'fp32') or norm.shape != x.shape[-1:]):\n"
           "        raise ValueError('requires aligned group-32 projection and RMS vector')\n"
           "    return dict(width=width, channels=channels, taps=taps, format=_DTYPE_IDS[w.dtype],\n"
           "                norm=_DTYPE_IDS[norm.dtype] if norm is not None else 0,\n"
           "                eps=c.attrs.get('eps', 1e-6), offset=c.attrs.get('weight_offset', 0.0))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_conv_projection_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"width", "uint32_t", offsetof(Projection, width), NULL},
        {"channels", "uint32_t", offsetof(Projection, channels), NULL},
        {"taps", "uint32_t", offsetof(Projection, taps), NULL},
        {"format", "uint32_t", offsetof(Projection, format), NULL},
        {"norm", "uint32_t", offsetof(Projection, norm), NULL},
        {"eps", "float", offsetof(Projection, eps), NULL},
        {"offset", "float", offsetof(Projection, offset), NULL}
    };
    static const size_t inputs[] = {2, 2, 2, 2, 4}, outputs[] = {2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Projection), REDWOOD_ALIGNOF(Projection), 7, fields,
        5, 2, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_conv_projection_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
