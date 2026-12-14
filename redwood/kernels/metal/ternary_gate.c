typedef struct {
    unsigned int tokens, width, outputs, groups;
    unsigned int bf16, cast_input;
} Gate;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

template <bool BF>
static float rounded(float x) {
    if (!BF) return float(half(x));
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffff) > 0x7f800000) bits |= 0x400000;
    else bits += 0x7fff + ((bits >> 16) & 1);
    return as_type<float>(bits & 0xffff0000);
}

template <bool BF>
static float gated(float g, float u) {
    #pragma clang fp reassociate(off) contract(off)
    // Match the intermediate casts in Linear and the mixed-precision sigmoid.
    float gate = rounded<BF>(g);
    float up = rounded<BF>(u);
    float e = rounded<BF>(exp(-abs(gate)));
    float denominator = rounded<BF>(1.0f + e);
    float sigmoid = precise::divide(gate >= 0 ? 1.0f : e, denominator);
    if (gate < 0) sigmoid = rounded<BF>(sigmoid);
    return (gate * sigmoid) * up;
}

template <bool BF, bool Cast>
static float4 load4(device const ushort *input, size_t index) {
    if (Cast) return float4(half4(reinterpret_cast<device const packed_float4 *>(input)[index]));
    ushort4 bits = reinterpret_cast<device const packed_ushort4 *>(input)[index];
    return BF ? as_type<float4>(uint4(bits) << 16) : float4(as_type<half4>(bits));
}

// Flipping the low bit maps 00/01/10 to the high bits of half values +2, 0 and -2.
template <bool BF>
static float4 unpack(uint word, uint shift) {
    uint bits = word ^ 0x55555555;
    uint even = (bits << (14 - shift)) & 0xc000c000;
    uint odd = (bits << (6 - shift)) & 0xc000c000;
    half4 values = half4(as_type<half2>(even), as_type<half2>(odd)).xzyw;
    return float4(BF ? values * -0.5h : values);
}

template <bool BF, bool Cast>
static void vector_gate(
    device const ushort *input, device const uint *gate, device const uint *up,
    device float *out, constant Gate &p, uint2 pos, uint tid, threadgroup float4 *partial
) {
    // Each projection uses two SIMD groups. Each lane loads its activations once for four rows.
    uint first = pos.x * 4;
    auto w = tid < 64 ? gate : up;
    auto scales = reinterpret_cast<device const ushort *>(w + size_t(p.outputs) * p.groups * 8);
    size_t offset = size_t(first) * p.groups;
    w += offset * 8;
    scales += offset;
    float4 sums(0);
    uint4 invalid(0);
    for (uint part = tid % 64; part < p.width / 16; part += 64) {
        size_t src = size_t(pos.y) * (p.width / 4) + (part / 8) * 32 + part % 8;
        float4 a = load4<BF, Cast>(input, src);
        float4 b = load4<BF, Cast>(input, src + 8);
        float4 c = load4<BF, Cast>(input, src + 16);
        float4 d = load4<BF, Cast>(input, src + 24);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            uint base = min(i, p.outputs - first - 1) * p.groups;
            uint word = w[base * 8 + part];
            invalid[i] |= word & (word >> 1);
            ushort scale = scales[base + part / 8];
            float sum = dot(a, unpack<BF>(word, 6)) + dot(b, unpack<BF>(word, 4))
                      + dot(c, unpack<BF>(word, 2)) + dot(d, unpack<BF>(word, 0));
            sums[i] += (BF ? sum : sum * -0.5f) * as_type<float>(uint(scale) << 16);
        }
    }
    float4 reduced = simd_sum(select(sums, float4(NAN), (invalid & 0x55555555) != 0));
    if (tid % 32 == 0) partial[tid / 32] = reduced;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4 && first + tid < p.outputs) {
        float g = partial[0][tid] + partial[1][tid];
        float u = partial[2][tid] + partial[3][tid];
        out[size_t(pos.y) * p.outputs + first + tid] = gated<BF>(g, u);
    }
}

kernel void project_vector(
    device const ushort *x [[buffer(0)]], device const uint *gate [[buffer(1)]],
    device const uint *up [[buffer(2)]], device float *out [[buffer(3)]],
    constant Gate &p [[buffer(4)]], uint2 pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float4 partial[4];
    if (p.bf16) vector_gate<true, false>(x, gate, up, out, p, pos, tid, partial);
    else if (p.cast_input) vector_gate<false, true>(x, gate, up, out, p, pos, tid, partial);
    else vector_gate<false, false>(x, gate, up, out, p, pos, tid, partial);
}

template <bool BF, bool Cast, typename A, typename B>
static void matrix_gate(
    device const ushort *input, device const uchar4 *gate, device const uchar4 *up,
    device float *out, constant Gate &p, uint2 pos, uint tid, uint sg, uint lane,
    threadgroup A *left, threadgroup B *right
) {
    // A shared 64 x 32 activation panel feeds 32 gate and 32 up columns.
    constexpr uint depth = 32;
    uint m0 = pos.y * 64, n0 = pos.x * 32;
    uint line = tid / 2, offset = tid % 2 * 16;
    uint m = min(m0 + line, p.tokens - 1), n = min(n0 + line % 32, p.outputs - 1);
    auto weight = line < 32 ? gate : up;
    auto scales = reinterpret_cast<device const ushort *>(weight + size_t(p.outputs) * p.groups * 8);
    uint tm = sg / 2 * 32, tn = sg % 2 * 16;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.width; k += depth) {
        size_t block = size_t(n) * p.groups + k / 128;
        #pragma clang loop unroll(full)
        for (uint d = offset; d < offset + 16; d += 4) {
            size_t index = (size_t(m) * p.width + k + d) / 4;
            uint dst = line * depth + d;
            if (sizeof(A) == 2) {
                ushort4 x = Cast
                    ? as_type<ushort4>(half4(reinterpret_cast<device const packed_float4 *>(input)[index]))
                    : ushort4(reinterpret_cast<device const packed_ushort4 *>(input)[index]);
                *reinterpret_cast<threadgroup ushort4 *>(left + dst) = x;
            } else {
                *reinterpret_cast<threadgroup float4 *>(left + dst) = load4<BF, Cast>(input, index);
            }
            uchar4 bits = weight[block * 8 + d / 4];
            ushort4 codes = ushort4((bits >> (6 - (k / 32 % 4) * 2)) & 3);
            ushort4 scale(scales[block]);
            ushort4 w = select(scale, scale ^ 0x8000, codes == 0);
            w = select(w, ushort4(0), codes == 1);
            w = select(w, ushort4(0x7fc0), codes == 3);
            if (sizeof(B) == 2) *reinterpret_cast<threadgroup ushort4 *>(right + dst) = w;
            else *reinterpret_cast<threadgroup float4 *>(right + dst) = as_type<float4>(uint4(w) << 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            simdgroup_matrix<B, 8, 8> y[4];
            for (uint j = 0; j < 4; ++j) {
                uint col = tn + j % 2 * 8 + j / 2 * 32;
                simdgroup_load(y[j], right + col * depth + d, depth, ulong2(0), true);
            }
            for (uint i = 0; i < 4; ++i) {
                simdgroup_matrix<A, 8, 8> x;
                simdgroup_load(x, left + (tm + 8 * i) * depth + d, depth);
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], x, y[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = m0 + tm + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = n0 + tn + ((lane & 8) >> 1) + ((lane & 1) << 1);
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 2; ++j) {
            for (uint l = 0; l < 2; ++l) {
                uint r = row + i * 8, c = col + j * 8 + l;
                if (r < p.tokens && c < p.outputs) {
                    float g = acc[i][j].thread_elements()[l];
                    float u = acc[i][j + 2].thread_elements()[l];
                    out[size_t(r) * p.outputs + c] = gated<BF>(g, u);
                }
            }
        }
    }
}

kernel void project_matrix(
    device const ushort *x [[buffer(0)]], device const uchar4 *gate [[buffer(1)]],
    device const uchar4 *up [[buffer(2)]], device float *out [[buffer(3)]],
    constant Gate &p [[buffer(4)]], uint2 pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
#if __METAL_VERSION__ >= 310
    using H = half;
    using B = bfloat;
#else
    using H = float;
    using B = float;
#endif
    alignas(16) threadgroup B a[64 * 32], b[64 * 32];
    auto h = reinterpret_cast<threadgroup H *>(a);
    if (p.bf16) matrix_gate<true, false>(x, gate, up, out, p, pos, tid, sg, lane, a, b);
    else if (p.cast_input) matrix_gate<false, true>(x, gate, up, out, p, pos, tid, sg, lane, h, b);
    else matrix_gate<false, false>(x, gate, up, out, p, pos, tid, sg, lane, h, b);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_ternary_gate);
REDWOOD_METAL_LIBRARY(redwood_metal_ternary_gate_v31);

typedef struct {
    size_t tokens, width, outputs;
    uint32_t dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!redwood_float(p->dtype) ||
        !p->width || p->width % 128 || p->width > UINT32_MAX || p->tokens > UINT32_MAX - 63 ||
        !p->outputs || p->outputs > UINT32_MAX / 64 ||
        !redwood_packed_payload_size(p->tokens, p->width, p->dtype, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width, REDWOOD_GRP_TERNARY, inputs + 1) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, REDWOOD_FP32, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = inputs[1];
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_ternary_gate(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens) return REDWOOD_OK;
    const Gate layout = {
        p->tokens, p->width, p->outputs, p->width / 128,
        p->dtype == REDWOOD_BF16, p->dtype == REDWOOD_FP32
    };
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    if (p->tokens < 8) {
        const RedwoodMetalGrid grid = {{(p->outputs + 3) / 4 * 128, p->tokens, 1}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_ternary_gate, "project_vector", bindings, grid);
    }
    const RedwoodMetalGrid grid = {
        {(p->outputs + 31) / 32 * 128, (p->tokens + 63) / 64, 1}, {128, 1, 1}
    };
    if (__builtin_available(macOS 14.0, *)) {
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_ternary_gate_v31, "project_matrix", bindings, grid);
    }
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_ternary_gate, "project_matrix", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_ternary_gate_rdl(void) {
    return "from redwood.rdl import Cast, Linear, Mul, Silu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _storage_shape, _DTYPE_IDS\n"
           "def project(x: Tensor, y: Tensor, gate: Tensor, up: Tensor, dtype: str) -> tuple[Tensor, ...]:\n"
           "    g = Cast(Linear(x, gate), dtype)\n"
           "    u = Cast(Linear(y, up), dtype)\n"
           "    return (Mul(Cast(u, 'fp32'), Silu(g)),)\n"
           "def pattern(x: Tensor, gate: Tensor, up: Tensor) -> tuple[Tensor, ...]:\n"
           "    return project(x, x, gate, up, 'bf16')\n"
           "def half_gate(h: Tensor, gate: Tensor, up: Tensor) -> tuple[Tensor, ...]:\n"
           "    return project(h, h, gate, up, 'fp16')\n"
           "def folded(x: Tensor, gate: Tensor, up: Tensor, y: Tensor) -> tuple[Tensor, ...]:\n"
           "    return project(Cast(x, 'fp16'), Cast(y, 'fp16'), gate, up, 'fp16')\n"
           "pattern_variants = {folded: ('x', 'gate', 'up'), half_gate: ('h', 'gate', 'up')}\n"
           "def bind(c):\n"
           "    half = 'h' in c.inputs\n"
           "    x = c.inputs['h' if half else 'x']\n"
           "    gate, up = c.inputs['gate'], c.inputs['up']\n"
           "    output = c.outputs[0]\n"
           "    if 'y' in c.inputs:\n"
           "        a, b = c.attrs['x'], c.attrs['y']\n"
           "        y = c.inputs['y']\n"
           "        if x.dtype != 'fp32' or y.dtype != x.dtype or x.shape != y.shape:\n"
           "            raise ValueError('requires matching FP32 inputs')\n"
           "        # Distinct reshape nodes may alias the same contiguous activation.\n"
           "        if a is not b:\n"
           "            pa, pb = a._producer, b._producer\n"
           "            if not pa or not pb or pa.op != 'reshape' or pb.op != 'reshape' or pa.args.x is not pb.args.x:\n"
           "                raise ValueError('requires the same activation source')\n"
           "    elif x.dtype != ('fp16' if half else 'bf16'):\n"
           "        raise ValueError('requires matching gate activation types')\n"
           "    if output.dtype != 'fp32' or any(\n"
           "        w.dtype != 'grp_ternary' or _storage_shape(w) != w.shape for w in (gate, up)\n"
           "    ):\n"
           "        raise ValueError('requires grouped ternary weights and FP32 output')\n"
           "    if len(gate.shape) != 2 or up.shape != gate.shape or not gate.shape[1].value or gate.shape[1].value % 128:\n"
           "        raise ValueError('requires full groups and matching projections')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (*c.inputs.values(), output)):\n"
           "        raise ValueError('requires contiguous tensors')\n"
           "    if not x.shape or x.shape[-1] != gate.shape[1] or output.shape != x.shape[:-1] + gate.shape[:1]:\n"
           "        raise ValueError('incompatible projection dimensions')\n"
           "    return dict(tokens=_product(x.shape[:-1]), width=gate.shape[1], outputs=gate.shape[0],\n"
           "                dtype=_DTYPE_IDS[x.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_ternary_gate_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_ternary_gate_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
