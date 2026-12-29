typedef struct {
    unsigned int width, a, b, c, format, biases, fp16, norm;
    float eps, offset;
} Projections;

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

static inline float4 load4(device const ushort *x, bool fp16 = false) {
    ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(x);
    return fp16 ? float4(as_type<half4>(bits)) : as_type<float4>(uint4(bits) << 16);
}

// A Q6 block spans all 32 lanes. Flipping the signed peak flips both the
// integer codes and the scale, leaving their products unchanged.
static inline void quantize_q6(thread float4 &a, thread float4 &b) {
    float4 m = max(abs(a), abs(b));
    float peak = simd_max(max(max(m.x, m.y), max(m.z, m.w)));
    if (!peak || peak > 0x1p40f) return;
    float inv = refined_divide(-127.0f, peak);
    if ((as_type<uint>(inv) & 0x7f800000u) == 0x7f800000u || !inv) return;
    float scale = refined_divide(1.0f, inv);
    a = rint(a * inv) * scale;
    b = rint(b * inv) * scale;
}

// Materialize one INT8-rounded row so the output channels can share it.
template<bool q6>
kernel void prepare(
    device const ushort *x [[buffer(0)]], device float *prepared [[buffer(1)]],
    constant Projections &p [[buffer(3)]], uint i [[thread_position_in_grid]]
) {
    if (q6) {
        uint start = i / 32 * 256 + (i % 32) * 4;
        float4 a = load4(x + start, p.fp16), b = load4(x + start + 128, p.fp16);
        quantize_q6(a, b);
        *reinterpret_cast<device packed_float4 *>(prepared + start) = a;
        *reinterpret_cast<device packed_float4 *>(prepared + start + 128) = b;
    } else {
        float v = p.fp16 ? float(as_type<half>(x[i])) : as_type<float>(uint(x[i]) << 16);
        float step = refined_divide(simd_max(abs(v)), 127.0f);
        float scale = float(half(step));
        if (scale && step <= 65504.0f) v = rint(v * refined_divide(1.0f, step)) * scale;
        prepared[i] = v;
    }
}

// Each lane handles four RMS-normalized features. Eight lanes share one
// activation scale and one threadgroup covers the full row.
kernel void normalize(
    device const ushort *x [[buffer(0)]], device float *prepared [[buffer(1)]],
    device const ushort *weight [[buffer(2)]], constant Projections &p [[buffer(3)]],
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
    if (scale && step <= 65504.0f) v = rint(v * refined_divide(1.0f, step)) * scale;
    if (i < p.width / 4) reinterpret_cast<device packed_float4 *>(prepared)[i] = v;
}

template [[host_name("prepare32")]] kernel decltype(prepare<false>) prepare<false>;
template [[host_name("prepare256")]] kernel decltype(prepare<true>) prepare<true>;

static inline float4 weight8(
    device const uchar *w, size_t total, size_t block, uint offset
) {
    device const uchar *scales = w + total * 32;
    ushort s = as_type<ushort>(*reinterpret_cast<device const packed_uchar2 *>(scales + block * 2));
    auto data = reinterpret_cast<device const packed_char4 *>(w + block * 32 + offset);
    return float4(*data) * as_type<float>(uint(s) << 16);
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
kernel void project(
    device const packed_float4 *x [[buffer(0)]],
    device const uchar *a [[buffer(1)]], device const uchar *b [[buffer(2)]],
    device const uchar *c [[buffer(3)]], device const float *ba [[buffer(4)]],
    device const float *bb [[buffer(5)]], device const float *bc [[buffer(6)]],
    device ushort *ya [[buffer(7)]], device ushort *yb [[buffer(8)]],
    device ushort *yc [[buffer(9)]], constant Projections &p [[buffer(10)]],
    uint pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint col = pos / 32;
    bool first = col < p.a, last = col >= p.a + p.b;
    auto w = first ? a : last ? c : b;
    auto y = first ? ya : last ? yc : yb;
    auto bias = first ? ba : last ? bc : bb;
    uint n = first ? p.a : last ? p.c : p.b;
    col -= first ? 0 : last ? p.a + p.b : p.a;
    uint groups = p.width / (bits == 6 ? 256 : 32);
    size_t total = size_t(n) * groups;
    float sum = 0;
    if (bits == 4 || bits == 5) {
        #pragma clang loop unroll_count(4)
        for (uint t = lane; t < p.width / 8; t += 32) {
            uint i = t / 4 * 8 + t % 4, k = t % 4 * 4;
            float4 va = x[i], vb = x[i + 4];
            size_t index = size_t(col) * groups + t / 4;
            sum += dot_pair<bits>(w, total, index, k, va, vb);
        }
    } else if (bits == 6) {
        for (uint t = lane; t < p.width / 16; t += 32) {
            uint i = t / 8 * 32 + t % 8, k = i * 4 % 256;
            float4 v[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) v[j] = x[i + j * 8];
            size_t index = size_t(col) * groups + t / 16;
            sum += dot_quad(w, total, index, k, v);
        }
    } else {
        #pragma clang loop unroll_count(4)
        for (uint k = lane * 4; k < p.width; k += 128) {
            uint offset = k % 32;
            size_t block = size_t(col) * groups + k / 32;
            sum += dot(float4(x[k / 4]), weight8(w, total, block, offset));
        }
    }
    sum = simd_sum(sum);
    if (!lane) {
        uint projection = first ? 0 : last ? 2 : 1;
        if (projection < p.biases) sum += bias[col];
        y[col] = p.fp16 ? as_type<ushort>(half(sum)) : pack_bf16(sum);
    }
}

template [[host_name("q4")]] kernel decltype(project<4>) project<4>;
template [[host_name("q5")]] kernel decltype(project<5>) project<5>;
template [[host_name("q6")]] kernel decltype(project<6>) project<6>;
template [[host_name("q8")]] kernel decltype(project<8>) project<8>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_parallel_packed_linear);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Projections *p = parameters;
    const size_t columns[] = {p->a, p->b, p->c};
    if ((p->format != REDWOOD_GRP_INT4 && p->format != REDWOOD_GRP_INT5 &&
         p->format != REDWOOD_GRP_INT8 && p->format != REDWOOD_DUBGRP_INT6) ||
        p->biases > 3 || p->fp16 > 1 || p->width < 256 || p->width > 65536 ||
        p->width % (p->format == REDWOOD_DUBGRP_INT6 ? 256 : 32) ||
        columns[0] + columns[1] + columns[2] > UINT32_MAX / 32) return REDWOOD_ERROR;
    if (p->norm && (p->fp16 || p->width > 4096 || p->format == REDWOOD_DUBGRP_INT6)) return REDWOOD_ERROR;
    if (p->norm && (!isfinite(p->eps) || p->eps < 0 || !isfinite(p->offset))) return REDWOOD_ERROR;
    if (p->norm && p->norm != REDWOOD_BF16 && p->norm != REDWOOD_FP32) return REDWOOD_ERROR;
    inputs[0] = p->width * 2;
    inputs[7] = p->width * (p->norm == REDWOOD_FP32 ? 4 : 2);
    for (size_t i = 0; i < 3; ++i) {
        if (columns[i] < 16 ||
            !redwood_packed_payload_size(columns[i], p->width, p->format, inputs + 1 + i)) {
            return REDWOOD_ERROR;
        }
        inputs[i + 4] = i < p->biases ? columns[i] * sizeof(float) : inputs[0];
        outputs[i] = columns[i] * 2;
    }
    *scratch = p->width * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_parallel_packed_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Projections *p = parameters;
    bool q6 = p->format == REDWOOD_DUBGRP_INT6;
    const RedwoodMetalBinding convert[] = {
        {inputs[0], 0}, {scratch, 0}, {inputs[7], 0}, {p, sizeof(*p)}
    };
    size_t threads = (p->width + 127) / 128 * 32;
    size_t grid_size = p->norm ? threads : q6 ? p->width / 8 : p->width;
    const RedwoodMetalGrid preload = {{grid_size, 1, 1}, {p->norm ? threads : 256, 1, 1}};
    const char *prepare = p->norm ? "normalize" : q6 ? "prepare256" : "prepare32";
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(
        context, redwood_metal_parallel_packed_linear, prepare, convert, preload
    );
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding bindings[] = {
        {scratch, 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {inputs[4], 0}, {inputs[5], 0}, {inputs[6], 0},
        {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{(p->a + p->b + p->c) * 32, 1, 1}, {128, 1, 1}};
    const char *entry = p->format == REDWOOD_GRP_INT4 ? "q4" : p->format == REDWOOD_GRP_INT5 ? "q5"
                       : p->format == REDWOOD_DUBGRP_INT6 ? "q6" : "q8";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_packed_linear, entry, bindings, grid);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_parallel_packed_linear_rdl(void) {
    return "from redwood.rdl import Cast, DType, Linear, RMSNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape\n"
           "def pattern(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor, bc: Tensor, *, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return (Cast(Linear(x, a, bias=ba), dtype), Cast(Linear(x, b, bias=bb), dtype),\n"
           "            Cast(Linear(x, c, bias=bc), dtype))\n"
           "def two_biases(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor, *, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return (Cast(Linear(x, a, bias=ba), dtype), Cast(Linear(x, b, bias=bb), dtype),\n"
           "            Cast(Linear(x, c), dtype))\n"
           "def one_bias(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, *, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return (Cast(Linear(x, a, bias=ba), dtype), Cast(Linear(x, b), dtype),\n"
           "            Cast(Linear(x, c), dtype))\n"
           "def unbiased(x: Tensor, a: Tensor, b: Tensor, c: Tensor, *, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return (Cast(Linear(x, a), dtype), Cast(Linear(x, b), dtype),\n"
           "            Cast(Linear(x, c), dtype))\n"
           "def rms(x, norm, eps, weight_offset, dtype):\n"
           "    if dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 RMSNorm')\n"
           "    return RMSNorm(x, weight=norm, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "def normalized(x: Tensor, a: Tensor, b: Tensor, c: Tensor, norm: Tensor, *, eps: float,\n"
           "               weight_offset: float = 0.0, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return unbiased(rms(x, norm, eps, weight_offset, dtype), a, b, c)\n"
           "def normalized_bias(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor, bc: Tensor,\n"
           "                    norm: Tensor, *, eps: float, weight_offset: float = 0.0,\n"
           "                    dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    return pattern(rms(x, norm, eps, weight_offset, dtype), a, b, c, ba, bb, bc)\n"
           "projections = ('x', 'a', 'b', 'c')\n"
           "physical_inputs = (*projections, 'ba', 'bb', 'bc', 'x')\n"
           "pattern_variants = {unbiased: (*projections, 'x', 'x', 'x', 'x'),\n"
           "                    one_bias: (*projections, 'ba', 'x', 'x', 'x'),\n"
           "                    two_biases: (*projections, 'ba', 'bb', 'x', 'x'),\n"
           "                    normalized: (*projections, 'x', 'x', 'x', 'norm'),\n"
           "                    normalized_bias: (*projections, 'ba', 'bb', 'bc', 'norm')}\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if x.dtype not in ('fp16', 'bf16') or not x.shape or any(d.value != 1 for d in x.shape[:-1]):\n"
           "        raise ValueError('requires one FP16 or BF16 vector')\n"
           "    group = 256 if ctx.inputs['a'].dtype == 'dubgrp_int6' else 32\n"
           "    if not 256 <= (x.shape[-1].value or 0) <= 65536 or x.shape[-1].value % group:\n"
           "        raise ValueError('requires complete groups')\n"
           "    for v in (*ctx.inputs.values(), *ctx.outputs):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous inputs')\n"
           "    dtype = ctx.inputs['a'].dtype\n"
           "    if dtype not in ('grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_int8'):\n"
           "        raise ValueError('requires grouped integer weights')\n"
           "    norm = ctx.inputs.get('norm')\n"
           "    if norm is not None and (x.dtype != 'bf16' or group == 256 or x.shape[-1].value > 4096):\n"
           "        raise ValueError('requires a group-32 projection on a short row')\n"
           "    if norm is not None and (norm.dtype not in ('bf16', 'fp32') or norm.shape != x.shape[-1:]):\n"
           "        raise ValueError('requires a contiguous BF16 or FP32 normalization vector')\n"
           "    params = dict(width=x.shape[-1], format=_DTYPE_IDS[dtype], biases=sum(k in ctx.inputs for k in ('ba','bb','bc')), fp16=int(x.dtype == 'fp16'),\n"
           "                  norm=_DTYPE_IDS[norm.dtype] if norm is not None else 0,\n"
           "                  eps=ctx.attrs.get('eps', 1e-6), offset=ctx.attrs.get('weight_offset', 0.0))\n"
           "    for name, out in zip(('a', 'b', 'c'), ctx.outputs, strict=True):\n"
           "        w, bias = ctx.inputs[name], ctx.inputs.get('b' + name)\n"
           "        if (w.dtype != dtype or len(w.shape) != 2 or w.shape != _storage_shape(w)\n"
           "            or w.shape[1] != x.shape[-1] or not w.shape[0].value or w.shape[0].value < 16):\n"
           "            raise ValueError('requires aligned packed matrices of a shared format')\n"
           "        if bias is not None and (bias.dtype != 'fp32' or bias.shape != w.shape[:1]):\n"
           "            raise ValueError('requires FP32 channel biases')\n"
           "        if out.dtype != x.dtype or out.shape != x.shape[:-1] + w.shape[:1]:\n"
           "            raise ValueError('invalid output projection')\n"
           "        params[name] = w.shape[0]\n"
           "    return params\n";
}

#pragma clang diagnostic pop

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_parallel_packed_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"width", "uint32_t", offsetof(Projections, width), NULL},
        {"a", "uint32_t", offsetof(Projections, a), NULL},
        {"b", "uint32_t", offsetof(Projections, b), NULL},
        {"c", "uint32_t", offsetof(Projections, c), NULL},
        {"format", "uint32_t", offsetof(Projections, format), NULL},
        {"biases", "uint32_t", offsetof(Projections, biases), NULL},
        {"fp16", "uint32_t", offsetof(Projections, fp16), NULL},
        {"norm", "uint32_t", offsetof(Projections, norm), NULL},
        {"eps", "float", offsetof(Projections, eps), NULL},
        {"offset", "float", offsetof(Projections, offset), NULL}
    };
    static const size_t inputs[] = {2, 1, 1, 1, 4, 4, 4, 4}, outputs[] = {2, 2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Projections), REDWOOD_ALIGNOF(Projections), sizeof(fields) / sizeof(fields[0]),
        fields, 8, 3, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_parallel_packed_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
