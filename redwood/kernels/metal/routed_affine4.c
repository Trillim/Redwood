#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

#define TM 24u
#define TN 16u
#define TK 32u
#define NG 1u
typedef struct {
    size_t tokens, branches, width, rows, experts, picks;
} Layout;

#if defined(__METAL_VERSION__)
kernel void routed_affine4(device const bfloat4 *input [[buffer(0)]], device const ushort *codes [[buffer(1)]],
                           device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
                           device const long *ids [[buffer(4)]], device bfloat *out [[buffer(5)]],
                           constant Layout &p [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
                           uint2 tid [[thread_position_in_grid]]) {
    long expert = ids[tid.y];
    if (ulong(expert) >= p.experts) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    uint row = tid.x / 32;
    uint lane = tid.x % 32;
    uint stride = p.width / 4;
    uint src = (p.branches == 1 ? tid.y / p.picks : tid.y) * stride;
    uint offset = (uint(expert) * p.rows + row) * stride;
    float accum = 0;
    for (uint i = lane; i < stride; i += 32) {
        uint index = offset + i;
        ushort4 lanes = (ushort4(codes[index]) >> ushort4(0, 4, 8, 12)) & 15;
        float4 w = float4(lanes) * float(scales[index / 16]) + float(biases[index / 16]);
        accum += dot(float4(input[src + i]), float4(bfloat4(w)));
    }
    float value = simd_sum(accum);
    if (!lane)
        out[tid.y * p.rows + row] = bfloat(value);
}

template<uint stride, uint count> kernel void
routed_rows(device const bfloat4 *input [[buffer(0)]], device const ushort *codes [[buffer(1)]],
            device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
            device const long *ids [[buffer(4)]], device bfloat *out [[buffer(5)]], constant Layout &p [[buffer(6)]],
            device atomic_uint *error [[buffer(7)]], uint2 tid [[thread_position_in_grid]]) {
    long expert = ids[tid.y];
    if (ulong(expert) >= p.experts) {
        atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    uint row = tid.x / 32 * count;
    uint lane = tid.x % 32;
    uint src = (p.branches == 1 ? tid.y / p.picks : tid.y) * stride;
    uint start = (uint(expert) * p.rows + row) * stride;
    float sums[count] = {};
#pragma clang loop unroll_count(4)
    for (uint k = 0; k < stride; k += 32) {
        float4 x = float4(input[src + k + lane]);
#pragma unroll
        for (uint j = 0; j < count; ++j) {
            uint index = start + j * stride + k + lane;
            uint4 bits = (uint4(codes[index]) >> uint4(0, 4, 8, 12)) & 15u;
            float4 w = float4(bfloat4(float4(bits) * float(scales[index / 16]) + float(biases[index / 16])));
            sums[j] += dot(x, w);
        }
    }
#pragma unroll
    for (uint j = 0; j < count; ++j) {
        float sum = simd_sum(sums[j]);
        if (!lane)
            out[tid.y * p.rows + row + j] = bfloat(sum);
    }
}

template [[host_name("route_gate")]] kernel decltype(routed_rows<512, 1>) routed_rows<512, 1>;
template [[host_name("route_down")]] kernel decltype(routed_rows<128, 4>) routed_rows<128, 4>;

// The descriptors and compact entry lists live in the first few output rows.
// Exclude those rows from the grouped writes, then finish them in a separate dispatch.
kernel void route_map(device const long *ids [[buffer(0)]], device ushort *map [[buffer(1)]],
                      constant Layout &p [[buffer(2)]], constant uint &skip [[buffer(3)]],
                      device atomic_uint *error [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[256];

    atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = p.tokens * 8;
    uint list = 1 + 3 * ((n + TM - 1) / TM + 255);
    for (uint i = skip + tid; i < n; i += 256) {
        long e = ids[i];
        if (ulong(e) >= 256) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            continue;
        }
        atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count = atomic_load_explicit(counts + tid, memory_order_relaxed);
    uint blocks = (count + TM - 1) / TM;
    uint r = tid / 32, l = tid % 32;
    uint before = simd_prefix_exclusive_sum(count);
    uint prior = simd_prefix_exclusive_sum(blocks);
    threadgroup uint starts[8], bases[8];
    if (l == 31) {
        starts[r] = before + count;
        bases[r] = prior + blocks;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < r; i++) {
        before += starts[i];
        prior += bases[i];
    }
    if (tid == 255)
        map[0] = ushort(prior + blocks);
    atomic_store_explicit(counts + tid, list + before, memory_order_relaxed);
    for (uint j = 0; j < count; j += TM) {
        uint addr = 1 + 3 * (prior + j / TM);
        map[addr] = ushort(tid);
        map[addr + 1] = ushort(list + before + j);
        map[addr + 2] = ushort(min(TM, count - j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = skip + tid; i < n; i += 256) {
        long e = ids[i];
        if (ulong(e) < 256)
            map[atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed)] = ushort(i);
    }
}
kernel void grouped(device const bfloat4 *input [[buffer(0)]], device const ushort *codes [[buffer(1)]],
                    device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
                    device const long *ids [[buffer(4)]], device bfloat *out [[buffer(5)]],
                    constant Layout &p [[buffer(6)]], device atomic_uint *error [[buffer(7)]],
                    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    auto map = reinterpret_cast<device const ushort *>(out);
    if (group.y >= map[0])
        return;
    const uint e = map[1 + 3 * group.y], offset = map[2 + 3 * group.y], count = map[3 + 3 * group.y];
    const uint stride = p.width / 4;
    const uint base = group.x * TN;
    const uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    const uint sub = sg * (TN / NG);
    constexpr uint M = TM / 8, N = TN / (NG * 8), Z = TK / 4;
    uint src[M], dst[M];
    for (uint i = 0; i < M; ++i) {
        uint route = map[offset + min(i * 8 + row, count - 1)];
        src[i] = (p.branches == 1 ? route / 8 : route) * stride;
        dst[i] = route * p.rows + base + sub + col;
    }
    alignas(16) threadgroup bfloat4 weights[2][TN * Z];
    simdgroup_float8x8 sums[M][N];
    for (uint i = 0; i < M; i++)
        for (uint j = 0; j < N; j++)
            sums[i][j] = simdgroup_float8x8(0);
    for (uint k = 0; k < stride; k += Z) {
        auto tile = weights[(k / Z) & 1];
        constexpr uint V = TN * Z / (NG * 32);
        uint start = (e * p.rows + base + tid / (Z / V)) * stride + k + (tid % (Z / V)) * V;
        float scale = float(scales[start / 16]), bias = float(biases[start / 16]);
#pragma unroll
        for (uint t = 0; t < V; ++t) {
            ushort4 q = (ushort4(codes[start + t]) >> ushort4(0, 4, 8, 12)) & 15;
            tile[tid * V + t] = bfloat4(float4(q) * scale + bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint d = 0; d < TK; d += 8) {
            simdgroup_matrix<bfloat, 8, 8> w[N];
            for (uint j = 0; j < N; j++)
                simdgroup_load(w[j], reinterpret_cast<threadgroup bfloat *>(tile) + (sub + j * 8) * TK + d, TK,
                               ulong2(0), true);
            for (uint i = 0; i < M; i++) {
                simdgroup_matrix<bfloat, 8, 8> a;
                auto x = reinterpret_cast<device const bfloat *>(input + src[i] + k);
                a.thread_elements()[0] = x[d + col];
                a.thread_elements()[1] = x[d + col + 1];
                for (uint j = 0; j < N; j++)
                    simdgroup_multiply_accumulate(sums[i][j], a, w[j], sums[i][j]);
            }
        }
    }
    for (uint i = 0; i < M; i++)
        if (row + i * 8 < count)
            for (uint j = 0; j < N; j++) {
                out[dst[i] + j * 8] = bfloat(sums[i][j].thread_elements()[0]);
                out[dst[i] + j * 8 + 1] = bfloat(sums[i][j].thread_elements()[1]);
            }
}
#else
REDWOOD_METAL_LIBRARY(redwood_metal_routed_affine4);

static RedwoodStatus requirements(const void *parameters, size_t *in, size_t *out, size_t *scratch) {
    const Layout *p = parameters;
    if (!p->rows || !p->experts || !p->width || p->width % 64 || !p->picks ||
        (p->branches != 1 && p->branches != p->picks) || p->rows > UINT32_MAX / 32 || p->picks > UINT32_MAX ||
        p->width > UINT32_MAX || p->tokens > UINT32_MAX / p->picks ||
        p->experts > UINT32_MAX / p->rows / (p->width / 4) || p->tokens * p->picks > UINT32_MAX / p->rows ||
        p->tokens * p->branches > UINT32_MAX / (p->width / 4))
        return REDWOOD_ERROR;
    in[0] = p->tokens * p->branches * p->width * 2;
    in[1] = p->experts * p->rows * p->width / 2;
    in[2] = in[3] = p->experts * p->rows * p->width / 32;
    in[4] = p->tokens * p->picks * 8;
    out[0] = p->tokens * p->picks * p->rows * 2;
    *scratch = 0;
    return REDWOOD_OK;
}
REDWOOD_KERNEL RedwoodStatus redwood_metal_routed_affine4(void *const *outputs, const void *const *inputs,
                                                          void *scratch, const void *parameters,
                                                          const RedwoodKernelContext *context) {
    const Layout *p = parameters;
    (void)scratch;
    if (!p->tokens)
        return REDWOOD_OK;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {inputs[1], 0},  {inputs[2], 0},  {inputs[3], 0},
                                     {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}, {NULL, 0}};
    const int gate = p->width == 2048 && p->rows == 512;
    const int down = p->width == 512 && p->rows == 2048;
    const size_t entries = p->tokens * p->picks;
    size_t direct = entries;
    if (p->experts == 256 && p->picks == 8 && p->tokens >= 32 && p->tokens <= 4096 && (gate || down)) {
        // At most one partial tile per expert, with up to 255 extra tiles after rounding.
        const size_t limit = (entries + TM - 1) / TM + 255;
        const uint32_t skip = (1 + 3 * limit + entries + p->rows - 1) / p->rows;
        direct = skip;
        const RedwoodMetalBinding m[] = {
            {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}, {&skip, sizeof(skip)}, {NULL, 0}};
        const RedwoodMetalGrid map = {{256, 1, 1}, {256, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_affine4, "route_map", m, map);
        if (status != REDWOOD_OK)
            return status;
        const RedwoodMetalGrid groups = {{p->rows / TN * (NG * 32), limit, 1}, {NG * 32, 1, 1}};
        status = REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_affine4, "grouped", b, groups);
        if (status != REDWOOD_OK)
            return status;
    }
    if (gate || down) {
        const size_t rows = gate ? 1 : 4;
        const char *shader = gate ? "route_gate" : "route_down";
        const RedwoodMetalGrid g = {{p->rows * 32 / rows, direct, 1}, {32, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_affine4, shader, b, g);
    }

    const RedwoodMetalGrid g = {{p->rows * 32, direct, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_affine4, "routed_affine4", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_routed_affine4_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def routed4(x: Tensor, codes: Tensor, scales: Tensor, biases: Tensor, ids: Tensor) -> Tensor:\n"
           "    byte = Reshape(Cast(codes, \"int32\"), (-1, 1))\n"
           "    parts = Concat((Mod(byte, 16), FloorDiv(byte, 16)), axis=1, rank=2)\n"
           "    q = Cast(Reshape(parts, (-1, 64)), \"fp32\")\n"
           "    s = Cast(Reshape(scales, (-1, 1)), \"fp32\")\n"
           "    b = Cast(Reshape(biases, (-1, 1)), \"fp32\")\n"
           "    bank = Cast(Reshape(Add(Mul(q, s), b), (Dim(codes, 0), Dim(codes, 1), -1)), \"bf16\")\n"
           "    return Matmul(x, Permute(Gather(bank, indices=ids), (0, 1, 3, 2)))\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    x: Tensor, codes: Tensor, scales: Tensor, biases: Tensor, ids: Tensor\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return (routed4(x, codes, scales, biases, ids),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x, c, s, b, ids = (ctx.inputs[n] for n in (\"x\", \"codes\", \"scales\", \"biases\", \"ids\"))\n"
           "    for value, kind, rank in zip(\n"
           "        (x, c, s, b, ids), (\"bf16\", \"uint8\", \"bf16\", \"bf16\", \"int64\"), (4, 3, 3, 3, 3)\n"
           "    ):\n"
           "        if (\n"
           "            len(value.shape) != rank\n"
           "            or value.dtype != kind\n"
           "            or value.strides\n"
           "            and value.strides != _contiguous_strides(value.shape)\n"
           "        ):\n"
           "            raise ValueError(\"requires contiguous affine4 routed inputs\")\n"
           "    experts, rows, half = (d.value for d in c.shape)\n"
           "    picks = ids.shape[1].value\n"
           "    branches = x.shape[1].value\n"
           "    if (\n"
           "        not half\n"
           "        or half % 32\n"
           "        or not rows\n"
           "        or not experts\n"
           "        or not picks\n"
           "        or branches not in (1, picks)\n"
           "    ):\n"
           "        raise ValueError(\"invalid routed layout\")\n"
           "    if s.shape != b.shape or s.shape[:2] != c.shape[:2] or s.shape[2].value != half // 32:\n"
           "        raise ValueError(\"expected one scale and bias per 64 values\")\n"
           "    if (\n"
           "        ids.shape[0] != x.shape[0]\n"
           "        or ids.shape[2].value != 1\n"
           "        or x.shape[2].value != 1\n"
           "        or x.shape[3].value != 2 * half\n"
           "    ):\n"
           "        raise ValueError(\"incompatible expert indices or inputs\")\n"
           "    return dict(\n"
           "        tokens=x.shape[0],\n"
           "        branches=branches,\n"
           "        width=half * 2,\n"
           "        rows=rows,\n"
           "        experts=experts,\n"
           "        picks=picks,\n"
           "    )\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_routed_affine4_parameters(void) {
    static const RedwoodParameter fields[] = {{"tokens", "size_t", offsetof(Layout, tokens), NULL},
                                              {"branches", "size_t", offsetof(Layout, branches), NULL},
                                              {"width", "size_t", offsetof(Layout, width), NULL},
                                              {"rows", "size_t", offsetof(Layout, rows), NULL},
                                              {"experts", "size_t", offsetof(Layout, experts), NULL},
                                              {"picks", "size_t", offsetof(Layout, picks), NULL}};
    static const size_t inputs[] = {8, 2, 2, 2, 8}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Layout), REDWOOD_ALIGNOF(Layout), 6, fields, 5, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}
REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_routed_affine4_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}
#endif
