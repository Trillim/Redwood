#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct { unsigned int rows, width, rank; } Parameters;

#if defined(__METAL_VERSION__)

// The pair and the updated row share scratch. Each occupies four bytes per channel.
static inline float norm(device const float *v, uint width, uint tid, threadgroup float *partial) {
    float sum = 0;
    for (uint i = tid; i < width; i += 256) sum += v[i] * v[i];
    sum = simd_sum(sum);
    if (!(tid % 32)) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(tid % 32 < 8 ? partial[tid % 32] : 0.0f);
    return sqrt(sum / float(width) + 1e-6f);
}

kernel void pairs(
    device const float *x0 [[buffer(0)]], device const float *x1 [[buffer(1)]], device const float *x2 [[buffer(2)]],
    device const float *m0 [[buffer(3)]], device const float *m1 [[buffer(4)]], device const float *m2 [[buffer(5)]],
    device bfloat *memory [[buffer(6)]], constant Parameters &p [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint z = group.z, offset = group.y * p.width;
    auto x = z == 0 ? x0 : z == 1 ? x1 : x2;
    auto m = z == 0 ? m0 : z == 1 ? m1 : m2;
    auto input = (group.x ? m : x) + offset;
    auto out = memory + ((z * p.rows + group.y) * 2 + group.x) * p.width;
    threadgroup float partial[8];
    float d = norm(input, p.width, tid, partial);
    for (uint i = tid; i < p.width; i += 256) out[i] = bfloat(input[i] / d);
}

kernel void finish(
    device const bfloat *s0 [[buffer(0)]], device const bfloat *s1 [[buffer(1)]], device const bfloat *s2 [[buffer(2)]],
    device bfloat *y0 [[buffer(3)]], device bfloat *y1 [[buffer(4)]], device bfloat *y2 [[buffer(5)]],
    device const float *memory [[buffer(6)]], constant Parameters &p [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint z = group.z, offset = group.y * p.width;
    auto weight = z == 0 ? s0 : z == 1 ? s1 : s2;
    auto out = (z == 0 ? y0 : z == 1 ? y1 : y2) + offset;
    auto input = memory + (z * p.rows + group.y) * p.width;
    threadgroup float partial[8];
    float d = norm(input, p.width, tid, partial);
    for (uint i = tid; i < p.width; i += 256) out[i] = bfloat(input[i] / d * float(weight[i]));
}

kernel void down_vector(
    device const bfloat4 *a [[buffer(0)]], device const bfloat4 *b [[buffer(1)]], device const bfloat4 *c [[buffer(2)]],
    device bfloat *memory [[buffer(3)]], constant Parameters &p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    auto weight = group.z == 0 ? a : group.z == 1 ? b : c;
    uint row = group.z * p.rows + group.y, stride = p.width / 2;
    auto x = reinterpret_cast<device bfloat4 *>(memory) + row * stride;
    float sum = 0;
    for (uint i = tid; i < stride; i += 128) sum += dot(float4(x[i]), float4(weight[group.x * stride + i]));
    threadgroup float partial[4];
    sum = simd_sum(sum);
    if (!(tid % 32)) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32) return;
    sum = simd_sum(tid < 4 ? partial[tid] : 0.0f);
    if (!tid) memory[6 * p.rows * p.width + row * p.rank + group.x] = bfloat(sum);
}

kernel void down_matrix(
    device const bfloat4 *a [[buffer(0)]], device const bfloat4 *b [[buffer(1)]], device const bfloat4 *c [[buffer(2)]],
    device bfloat *memory [[buffer(3)]], constant Parameters &p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    auto w = group.z == 0 ? a : group.z == 1 ? b : c;
    auto x = reinterpret_cast<device bfloat4 *>(memory) + group.z * p.rows * p.width / 2;
    auto out = memory + 6 * p.rows * p.width + group.z * p.rows * p.rank;
    uint m = group.y * 16, n = group.x * 32, stride = p.width / 2;
    uint row = simd / 2 * 8, col = simd % 2 * 16;
    alignas(16) threadgroup bfloat left[2][16 * 32], right[2][32 * 32];
    simdgroup_float8x8 sum[2];
    for (uint j = 0; j < 2; ++j) sum[j] = simdgroup_float8x8(0);
    for (uint k = 0; k < stride; k += 8) {
        uint tile = k / 8 % 2;
        auto la = reinterpret_cast<threadgroup bfloat4 *>(left[tile]);
        auto lb = reinterpret_cast<threadgroup bfloat4 *>(right[tile]);
        uint sa = min(m + tid / 8, p.rows - 1) * stride + k + tid % 8;
        uint sb = (n + tid / 4) * stride + k + tid % 4 * 2;
        la[tid] = x[sa];
        for (uint i = 0; i < 2; ++i) lb[tid * 2 + i] = w[sb + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 32; d += 8) {
            simdgroup_matrix<bfloat, 8, 8> weights[2];
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(weights[j], right[tile] + (col + j * 8) * 32 + d, 32, ulong2(0), true);
            simdgroup_matrix<bfloat, 8, 8> input;
            simdgroup_load(input, left[tile] + row * 32 + d, 32);
            for (uint j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(sum[j], input, weights[j], sum[j]);
        }
    }
    uint lane = tid % 32;
    row += m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += n + ((lane & 8) >> 1) + ((lane & 1) << 1);
    if (row >= p.rows) return;
    for (uint j = 0; j < 2; ++j) {
        for (uint t = 0; t < 2; ++t)
            out[row * p.rank + col + j * 8 + t] = bfloat(sum[j].thread_elements()[t]);
    }
}

#pragma clang fp reassociate(off) contract(off)
static inline float gate(float v) {
    float e = exp(-abs(2.0f * v));
    return 2.0f * ((v >= 0.0f ? 1.0f : e) / (1.0f + e)) - 1.0f;
}

static inline float update(float x, float message, float forget, float gain) {
    return (1.0f - gate(forget)) * x + gate(gain) * message;
}

kernel void vector_update(
    device const float *x0 [[buffer(0)]], device const float *x1 [[buffer(1)]], device const float *x2 [[buffer(2)]],
    device const float *m0 [[buffer(3)]], device const float *m1 [[buffer(4)]], device const float *m2 [[buffer(5)]],
    device const bfloat4 *f0 [[buffer(6)]], device const bfloat4 *f1 [[buffer(7)]], device const bfloat4 *f2 [[buffer(8)]],
    device const bfloat4 *g0 [[buffer(9)]], device const bfloat4 *g1 [[buffer(10)]], device const bfloat4 *g2 [[buffer(11)]],
    device bfloat *memory [[buffer(12)]], constant Parameters &p [[buffer(13)]], uint3 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint z = pos.z;
    auto x = z == 0 ? x0 : z == 1 ? x1 : x2;
    auto message = z == 0 ? m0 : z == 1 ? m1 : m2;
    auto forget = z == 0 ? f0 : z == 1 ? f1 : f2;
    auto gain = z == 0 ? g0 : z == 1 ? g1 : g2;
    auto hidden = reinterpret_cast<device bfloat4 *>(memory + 6 * p.rows * p.width + z * p.rows * p.rank);
    auto out = reinterpret_cast<device float *>(memory) + z * p.rows * p.width;
    uint col = pos.x / 32, stride = p.rank / 4;
    float f = 0, g = 0;
    for (uint k = lane; k < stride; k += 32) {
        float4 h = float4(hidden[pos.y * stride + k]);
        f += dot(h, float4(forget[col * stride + k]));
        g += dot(h, float4(gain[col * stride + k]));
    }
    f = simd_sum(f);
    g = simd_sum(g);
    uint i = pos.y * p.width + col;
    if (!lane) out[i] = update(x[i], message[i], f, g);
}

kernel void matrix_update(
    device const float *x0 [[buffer(0)]], device const float *x1 [[buffer(1)]], device const float *x2 [[buffer(2)]],
    device const float *m0 [[buffer(3)]], device const float *m1 [[buffer(4)]], device const float *m2 [[buffer(5)]],
    device const bfloat *f0 [[buffer(6)]], device const bfloat *f1 [[buffer(7)]], device const bfloat *f2 [[buffer(8)]],
    device const bfloat *g0 [[buffer(9)]], device const bfloat *g1 [[buffer(10)]], device const bfloat *g2 [[buffer(11)]],
    device bfloat *memory [[buffer(12)]], constant Parameters &p [[buffer(13)]], uint3 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint z = pos.z;
    auto x = z == 0 ? x0 : z == 1 ? x1 : x2;
    auto message = z == 0 ? m0 : z == 1 ? m1 : m2;
    auto forget = z == 0 ? f0 : z == 1 ? f1 : f2;
    auto gain = z == 0 ? g0 : z == 1 ? g1 : g2;
    auto hidden = reinterpret_cast<device bfloat *>(memory + 6 * p.rows * p.width + z * p.rows * p.rank);
    auto out = reinterpret_cast<device float *>(memory) + z * p.rows * p.width;
    // Slide the final fragment back into range and write only its new rows.
    uint start = pos.y * 8, row = min(start, uint(p.rows) - 8);
    uint col = pos.x / 32 * 16;
    simdgroup_float8x8 f[2], g[2];
    for (uint j = 0; j < 2; ++j) {
        f[j] = simdgroup_float8x8(0);
        g[j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.rank; k += 8) {
        simdgroup_matrix<bfloat, 8, 8> h;
        simdgroup_load(h, hidden + row * p.rank + k, p.rank);
        for (uint j = 0; j < 2; ++j) {
            simdgroup_matrix<bfloat, 8, 8> a, b;
            uint offset = (col + j * 8) * p.rank + k;
            simdgroup_load(a, forget + offset, p.rank, ulong2(0), true);
            simdgroup_load(b, gain + offset, p.rank, ulong2(0), true);
            simdgroup_multiply_accumulate(f[j], h, a, f[j]);
            simdgroup_multiply_accumulate(g[j], h, b, g[j]);
        }
    }
    // Each lane owns two adjacent columns of an 8 by 8 fragment.
    row += ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += ((lane & 8) >> 1) + ((lane & 1) << 1);
    if (row < start) return;
    for (uint j = 0; j < 2; ++j) {
        for (uint t = 0; t < 2; ++t) {
            uint i = row * p.width + col + j * 8 + t;
            out[i] = update(x[i], message[i], f[j].thread_elements()[t], g[j].thread_elements()[t]);
        }
    }
}
#else

REDWOOD_METAL_LIBRARY(redwood_metal_parallel_controllers);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    size_t w = p->width, r = p->rank, rows = p->rows;
    if (!w || !r || w % 16 || r % 32 || w > UINT32_MAX / 32 || r > UINT32_MAX / 128 ||
        r > UINT32_MAX / (2 * w) || rows > UINT32_MAX / (6 * w + 3 * r)) return REDWOOD_ERROR;
    for (size_t j = 0; j < 3; ++j) {
        inputs[j] = inputs[3 + j] = rows * w * 4;
        inputs[6 + j] = 2 * w * r * 2;
        inputs[9 + j] = inputs[12 + j] = w * r * 2;
        inputs[15 + j] = w * 2;
        outputs[j] = rows * w * 2;
    }
    *scratch = 3 * rows * (2 * w + r) * 2;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_parallel_controllers(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    size_t w = p->width, r = p->rank, m = p->rows;
    if (!m) return REDWOOD_OK;
    const RedwoodMetalBinding pairs[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0}, {inputs[5], 0},
        {scratch, 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid rows = {{512, m, 3}, {256, 1, 1}};
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_controllers, "pairs", pairs, rows);
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding down[] = {
        {inputs[6], 0}, {inputs[7], 0}, {inputs[8], 0}, {scratch, 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid projected = {{(m <= 4 ? r : r / 32) * 128, m <= 4 ? m : (m + 15) / 16, 3}, {128, 1, 1}};
    const char *entry = m <= 4 ? "down_vector" : "down_matrix";
    status = REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_controllers, entry, down, projected);
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding gates[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0}, {inputs[5], 0},
        {inputs[9], 0}, {inputs[10], 0}, {inputs[11], 0}, {inputs[12], 0}, {inputs[13], 0}, {inputs[14], 0},
        {scratch, 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid updated = {{m < 8 ? w * 32 : w * 2, m < 8 ? m : (m + 7) / 8, 3}, {128, 1, 1}};
    entry = m < 8 ? "vector_update" : "matrix_update";
    status = REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_controllers, entry, gates, updated);
    if (status != REDWOOD_OK) return status;
    const RedwoodMetalBinding finish[] = {
        {inputs[15], 0}, {inputs[16], 0}, {inputs[17], 0}, {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0},
        {scratch, 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid final = {{256, m, 3}, {256, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_controllers, "finish", finish, final);
}

REDWOOD_KERNEL const char *redwood_metal_parallel_controllers_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def RMSNormPair(x: Tensor, message: Tensor) -> Tensor:\n"
           "    pair = Concat((RMSNorm(x), RMSNorm(message)), axis=1, rank=2)\n"
           "    return Cast(pair, \"bf16\")\n"
           "\n"
           "\n"
           "@Construct\n"
           "def GatedMessage(\n"
           "    x: Tensor, message: Tensor, hidden: Tensor, forget_weight: Tensor, gain_weight: Tensor\n"
           ") -> Tensor:\n"
           "    state = Cast(hidden, \"fp32\")\n"
           "    forget = Tanh(Linear(state, forget_weight))\n"
           "    gain = Tanh(Linear(state, gain_weight))\n"
           "    return Add(Mul(Sub(Constant(1.0), forget), x), Mul(gain, message))\n"
           "\n"
           "\n"
           "@Construct\n"
           "def ParallelControllers(\n"
           "    xs: tuple[Tensor, ...], messages: tuple[Tensor, ...],\n"
           "    down: tuple[Tensor, ...], forget: tuple[Tensor, ...], gain: tuple[Tensor, ...], norms: tuple[Tensor, ...],\n"
           ") -> tuple[Tensor, ...]:\n"
           "    results = []\n"
           "    for x, msg, projection, f, g, scale in zip(xs, messages, down, forget, gain, norms):\n"
           "        hidden = Linear(RMSNormPair(x, msg), projection)\n"
           "        updated = GatedMessage(x, msg, hidden, f, g)\n"
           "        results.append(RMSNorm(updated, weight=scale, dtype=\"bf16\"))\n"
           "    return tuple(results)\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    x0: Tensor, x1: Tensor, x2: Tensor,\n"
           "    m0: Tensor, m1: Tensor, m2: Tensor,\n"
           "    d0: Tensor, d1: Tensor, d2: Tensor,\n"
           "    f0: Tensor, f1: Tensor, f2: Tensor,\n"
           "    g0: Tensor, g1: Tensor, g2: Tensor,\n"
           "    n0: Tensor, n1: Tensor, n2: Tensor,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return ParallelControllers((x0, x1, x2), (m0, m1, m2), (d0, d1, d2), (f0, f1, f2), (g0, g1, g2), (n0, n1, n2))\n"
           "\n"
           "def bind(c):\n"
           "    x = c.inputs['x0']\n"
           "    if len(x.shape) != 2 or len(c.inputs['d0'].shape) != 2:\n"
           "        raise ValueError('expected controller rows')\n"
           "    rows, width = x.shape\n"
           "    rank = c.inputs['d0'].shape[0]\n"
           "    if not width.value or width.value % 16 or not rank.value or rank.value % 32:\n"
           "        raise ValueError('unaligned controller matrices')\n"
           "    for name, t in c.inputs.items():\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous controller inputs')\n"
           "        dtype = 'fp32' if name[0] in 'xm' else 'bf16'\n"
           "        if t.dtype != dtype:\n"
           "            raise ValueError('expected FP32 rows with BF16 weights')\n"
           "        if name[0] in 'xm':\n"
           "            valid = t.shape == x.shape\n"
           "        elif name[0] == 'd':\n"
           "            valid = len(t.shape) == 2 and t.shape[0] == rank and t.shape[1].value == width.value * 2\n"
           "        elif name[0] == 'n':\n"
           "            valid = t.shape == (width,)\n"
           "        else:\n"
           "            valid = t.shape == (width, rank)\n"
           "        if not valid:\n"
           "            raise ValueError('controller shape mismatch')\n"
           "    if any(t.dtype != 'bf16' or t.shape != x.shape or\n"
           "           t.strides and t.strides != _contiguous_strides(t.shape) for t in c.outputs):\n"
           "        raise ValueError('expected matching contiguous BF16 outputs')\n"
           "    return dict(rows=rows, width=width, rank=rank)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_parallel_controllers_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"rank", "uint32_t", offsetof(Parameters, rank), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 8, 2, 2, 2}, outputs[] = {2, 2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 18, 3, requirements, NULL, inputs, outputs, 8
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_parallel_controllers_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
