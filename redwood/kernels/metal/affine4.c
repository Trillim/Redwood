#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

#define TM 16u
#define TN 16u
#define TK 64u
#define NG 1u
typedef struct {
    unsigned int m, n, k, fp32;
} Projection;

#if defined(__METAL_VERSION__)

static inline bfloat4 unpack_four(device const ushort *codes, device const bfloat *scales,
                                  device const bfloat *biases, uint i) {
    const uint4 q = (uint4(codes[i]) >> uint4(0, 4, 8, 12)) & 15u;
    return bfloat4(float4(q) * float(scales[i >> 4]) + float(biases[i >> 4]));
}

template<typename T, bool split> kernel void
affine_vector(device const T *x [[buffer(0)]], device const ushort *codes [[buffer(1)]],
              device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
              device T *out [[buffer(4)]], constant Projection &p [[buffer(5)]],
              uint2 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
              uint2 threads [[threads_per_threadgroup]]) {
    const uint width = split ? threads.x : 32;
    const uint row = gid.x / width, k4 = p.k / 4;
    const uint base = row * k4;
    auto input = reinterpret_cast<device const packed_vec<T, 4> *>(x + gid.y * p.k);
    float sum = 0;
#pragma clang loop unroll_count(4)
    for (uint i = split ? tid : lane; i < k4; i += width) {
        float4 w = float4(unpack_four(codes, scales, biases, base + i));
        sum += dot(float4(input[i]), w);
    }
    sum = simd_sum(sum);
    if (split) {
        threadgroup float partial[8];
        if (!lane)
            partial[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg)
            return;
        sum = simd_sum(lane < width / 32 ? partial[lane] : 0.0f);
    }
    if (!lane)
        out[gid.y * p.n + row] = T(sum);
}

template [[host_name("q4_vector_bf16")]] kernel decltype(affine_vector<bfloat, false>) affine_vector<bfloat, false>;
template [[host_name("q4_split_bf16")]] kernel decltype(affine_vector<bfloat, true>) affine_vector<bfloat, true>;
template [[host_name("q4_vector_fp32")]] kernel decltype(affine_vector<float, false>) affine_vector<float, false>;
template [[host_name("q4_split_fp32")]] kernel decltype(affine_vector<float, true>) affine_vector<float, true>;

template<typename T, uint K, uint W, uint R> kernel void
affine_rows(device const T *x [[buffer(0)]], device const ushort *codes [[buffer(1)]],
            device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
            device T *out [[buffer(4)]], constant Projection &p [[buffer(5)]], uint2 gid [[thread_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]], uint2 threads [[threads_per_threadgroup]]) {

    const uint row = gid.x / W * R;
    auto input = reinterpret_cast<device const packed_vec<T, 4> *>(x + gid.y * K);
    float sum[R] = {};
#pragma clang loop unroll_count(8)
    for (uint i = gid.x % W; i < K / 4; i += W) {
        float4 v = float4(input[i]);
        for (uint j = 0; j < R; ++j) {
            uint idx = (row + j) * (K / 4) + i;
            ushort4 vals = (ushort4(codes[idx]) >> ushort4(0, 4, 8, 12)) & 15;
            float4 w = float4(vals) * float(scales[idx / 16]) + float(biases[idx / 16]);
            sum[j] += dot(v, float4(bfloat4(w)));
        }
    }
    threadgroup float partial[R][W / 32];
    for (uint j = 0; j < R; ++j) {
        float value = simd_sum(sum[j]);
        if (!lane) {
            if (W == 32)
                out[gid.y * p.n + row + j] = T(value);
            else
                partial[j][sg] = value;
        }
    }
    if (W == 32)
        return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg)
        return;
    for (uint j = 0; j < R; ++j) {
        float value = simd_sum(lane < W / 32 ? partial[j][lane] : 0.f);
        if (!lane)
            out[gid.y * p.n + row + j] = T(value);
    }
}
template [[host_name("narrow")]] kernel decltype(affine_rows<bfloat, 8192, 256, 1>) affine_rows<bfloat, 8192, 256, 1>;
template [[host_name("rows_bfloat_2048_128")]] kernel
    decltype(affine_rows<bfloat, 2048, 128, 4>) affine_rows<bfloat, 2048, 128, 4>;
template [[host_name("rows_float_2048_128")]] kernel
    decltype(affine_rows<float, 2048, 128, 4>) affine_rows<float, 2048, 128, 4>;
template [[host_name("rows_bfloat_2048_64")]] kernel
    decltype(affine_rows<bfloat, 2048, 64, 4>) affine_rows<bfloat, 2048, 64, 4>;
template [[host_name("rows_float_2048_64")]] kernel
    decltype(affine_rows<float, 2048, 64, 4>) affine_rows<float, 2048, 64, 4>;
template [[host_name("rows_bfloat_2048_32")]] kernel
    decltype(affine_rows<bfloat, 2048, 32, 4>) affine_rows<bfloat, 2048, 32, 4>;
template [[host_name("rows_float_2048_32")]] kernel
    decltype(affine_rows<float, 2048, 32, 4>) affine_rows<float, 2048, 32, 4>;
template [[host_name("rows_bfloat_4096_128")]] kernel
    decltype(affine_rows<bfloat, 4096, 128, 4>) affine_rows<bfloat, 4096, 128, 4>;
template [[host_name("rows_float_4096_128")]] kernel
    decltype(affine_rows<float, 4096, 128, 4>) affine_rows<float, 4096, 128, 4>;
template [[host_name("rows_bfloat_256_32")]] kernel
    decltype(affine_rows<bfloat, 256, 32, 4>) affine_rows<bfloat, 256, 32, 4>;
template
    [[host_name("rows_float_256_32")]] kernel decltype(affine_rows<float, 256, 32, 4>) affine_rows<float, 256, 32, 4>;
template<typename T> kernel void
affine_tile(device const T *x [[buffer(0)]], device const ushort *codes [[buffer(1)]],
            device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
            device T *out [[buffer(4)]], constant Projection &p [[buffer(5)]],
            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Four SIMD groups each accumulate one 32x16 quadrant. Alternate tiles so loads
    // cannot overwrite operands in use by another SIMD group.
    alignas(16) threadgroup T left[2][64 * 32];
    alignas(16) threadgroup bfloat right[2][32 * 32];
    const uint m = group.y * 64, n = group.x * 32;
    uint row = (sg / 2) * 32, col = (sg % 2) * 16;
    simdgroup_float8x8 sums[4][2];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 2; ++j)
            sums[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < p.k; k += 32) {
        auto a = left[(k / 32) & 1];
        auto b = right[(k / 32) & 1];
        uint ai = min(m + tid / 2, p.m - 1) * p.k + k + (tid % 2) * 16;
        uint bi = min(n + tid / 4, p.n - 1) * (p.k / 4) + k / 4 + (tid % 4) * 2;
        auto src = reinterpret_cast<device const packed_vec<T, 4> *>(x + ai);
        auto adst = reinterpret_cast<threadgroup vec<T, 4> *>(a + tid * 16);
        auto bdst = reinterpret_cast<threadgroup bfloat4 *>(b + tid * 8);
        for (uint i = 0; i < 4; ++i)
            adst[i] = src[i];
        bdst[0] = unpack_four(codes, scales, biases, bi);
        bdst[1] = unpack_four(codes, scales, biases, bi + 1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint d = 0; d < 32; d += 8) {
            simdgroup_matrix<bfloat, 8, 8> w[2];
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(w[j], b + (col + j * 8) * 32 + d, 32, ulong2(0), true);
            for (uint i = 0; i < 4; ++i) {
                simdgroup_matrix<T, 8, 8> v;
                simdgroup_load(v, a + (row + i * 8) * 32 + d, 32);
                for (uint j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(sums[i][j], v, w[j], sums[i][j]);
            }
        }
    }
    row += m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += n + ((lane & 8) >> 1) + ((lane & 1) << 1);
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 2; ++j) {
            uint r = row + i * 8, c = col + j * 8;
            for (uint t = 0; t < 2; ++t)
                if (r < p.m && c + t < p.n)
                    out[r * p.n + c + t] = T(sums[i][j].thread_elements()[t]);
        }
    }
}

template [[host_name("q4_tile_bf16")]] kernel decltype(affine_tile<bfloat>) affine_tile<bfloat>;
template [[host_name("q4_tile_fp32")]] kernel decltype(affine_tile<float>) affine_tile<float>;

template<typename T> kernel void
slim(device const T *x [[buffer(0)]], device const ushort *codes [[buffer(1)]],
     device const bfloat *scales [[buffer(2)]], device const bfloat *biases [[buffer(3)]],
     device T *out [[buffer(4)]], constant Projection &p [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
     uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.y * TM + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = group.x * TN + sg * (TN / NG) + ((lane & 8) >> 1) + ((lane & 1) << 1);
    constexpr uint M = TM / 8, N = TN / (8 * NG), V = TN * TK / (4 * NG * 32);
    uint first = min(group.x * TN + tid / (TK / 4 / V), p.n - 1) * p.k / 4 + (tid % (TK / 4 / V)) * V;
    alignas(16) threadgroup bfloat4 tile[2][TN * TK / 4];
    simdgroup_float8x8 sums[M][N];
    for (uint i = 0; i < M; ++i)
        for (uint j = 0; j < N; ++j)
            sums[i][j] = simdgroup_float8x8(0);
    for (uint k = 0; k < p.k; k += TK) {
        auto b = tile[(k / TK) & 1];
        uint bi = first + k / 4;
        float s = float(scales[bi >> 4]), bias = float(biases[bi >> 4]);
#pragma unroll
        for (uint t = 0; t < V; t++) {
            ushort4 vals = (ushort4(codes[bi + t]) >> ushort4(0, 4, 8, 12)) & 15;
            b[tid * V + t] = bfloat4(float4(vals) * s + bias);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint d = 0; d < TK; d += 8) {
            simdgroup_matrix<bfloat, 8, 8> w[N];
            for (uint j = 0; j < N; j++)
                simdgroup_load(w[j], reinterpret_cast<threadgroup bfloat *>(b) + (sg * (TN / NG) + j * 8) * TK + d,
                               TK, ulong2(0), true);
            for (uint i = 0; i < M; i++) {
                simdgroup_matrix<T, 8, 8> a;
                simdgroup_load(a, x + (group.y * TM + i * 8) * p.k + k + d, p.k);
                for (uint j = 0; j < N; j++)
                    simdgroup_multiply_accumulate(sums[i][j], a, w[j], sums[i][j]);
            }
        }
    }
    for (uint i = 0; i < M; i++)
        for (uint j = 0; j < N; j++)
            for (uint t = 0; t < 2; t++) {
                uint c = col + j * 8 + t;
                if (c < p.n)
                    out[(row + i * 8) * p.n + c] = T(sums[i][j].thread_elements()[t]);
            }
}
template [[host_name("slim_bf")]] kernel decltype(slim<bfloat>) slim<bfloat>;
template [[host_name("slim_fp")]] kernel decltype(slim<float>) slim<float>;

#else
REDWOOD_METAL_LIBRARY(redwood_metal_affine4);

typedef struct {
    size_t m, n, k;
    uint32_t fp32;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->k || p->k % 64 || !p->n || p->fp32 > 1 || p->k > UINT32_MAX || p->n > UINT32_MAX / 256 ||
        p->n > UINT32_MAX / (p->k / 4) || p->m > UINT32_MAX / p->k || p->m > UINT32_MAX / p->n)
        return REDWOOD_ERROR;
    size_t bytes = p->fp32 ? 4 : 2;
    inputs[0] = p->m * p->k * bytes;
    inputs[1] = p->n * (p->k / 2);
    inputs[2] = inputs[3] = p->n * (p->k / 64) * 2;
    outputs[0] = p->m * p->n * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_affine4(void *const *outputs, const void *const *inputs, void *scratch,
                                                   const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->m)
        return REDWOOD_OK;
    const Projection layout = {p->m, p->n, p->k, p->fp32};
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {inputs[1], 0},  {inputs[2], 0},
                                     {inputs[3], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}};
    if (p->m <= 4) {
        size_t width = 32;
        if (p->n < 16384 && p->k >= 2048)
            width = p->k >= 8192 ? 256 : 128;
        if (p->k == 2048 && p->n <= 4096 && p->n != 256)
            width = 64;
        RedwoodMetalGrid grid = {{p->n * width, p->m, 1}, {width == 32 ? 128 : width, 1, 1}};
        const char *entry = width == 32 ? (p->fp32 ? "q4_vector_fp32" : "q4_vector_bf16")
                                        : (p->fp32 ? "q4_split_fp32" : "q4_split_bf16");
        if (p->n <= 320 && p->k == 8192 && !p->fp32)
            entry = "narrow";
        // Reuse one activation load across four output channels.
        if (p->n >= 1024 && p->n % 4 == 0) {
            const char *rows = NULL;
            if (p->k == 2048 && width == 128)
                rows = p->fp32 ? "rows_float_2048_128" : "rows_bfloat_2048_128";
            if (p->k == 2048 && width == 64)
                rows = p->fp32 ? "rows_float_2048_64" : "rows_bfloat_2048_64";
            if (p->k == 2048 && width == 32)
                rows = p->fp32 ? "rows_float_2048_32" : "rows_bfloat_2048_32";
            if (p->k == 4096 && width == 128)
                rows = p->fp32 ? "rows_float_4096_128" : "rows_bfloat_4096_128";
            if (p->k == 256 && width == 32)
                rows = p->fp32 ? "rows_float_256_32" : "rows_bfloat_256_32";
            if (rows) {
                entry = rows;
                grid.threads[0] /= 4;
            }
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine4, entry, b, grid);
    }
    if (p->m % TM == 0 && p->n <= UINT32_MAX / p->k && (p->n <= 320 && p->n >= 16)) {
        const RedwoodMetalGrid shape = {{((p->n + TN - 1) / TN) * (32 * NG), p->m / TM, 1}, {32 * NG, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine4, p->fp32 ? "slim_fp" : "slim_bf", b, shape);
    }
    RedwoodMetalGrid grid = {{((p->n + 31) / 32) * 128, (p->m + 63) / 64, 1}, {128, 1, 1}};
    const char *entry = p->fp32 ? "q4_tile_fp32" : "q4_tile_bf16";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_affine4, entry, b, grid);
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_affine4_parameters(void) {
    static const RedwoodParameter fields[] = {{"m", "size_t", offsetof(Parameters, m), NULL},
                                              {"n", "size_t", offsetof(Parameters, n), NULL},
                                              {"k", "size_t", offsetof(Parameters, k), NULL},
                                              {"fp32", "uint32_t", offsetof(Parameters, fp32), NULL}};
    static const size_t inputs[] = {4, 2, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 4, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_affine4_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

REDWOOD_KERNEL const char *redwood_metal_affine4_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def dense(\n"
           "    x: Tensor, codes: Tensor, scales: Tensor, biases: Tensor, *, fp32: bool = False\n"
           ") -> Tensor:\n"
           "    packed = Reshape(Cast(codes, \"int32\"), (-1, 1))\n"
           "    nibbles = Concat((Mod(packed, 16), FloorDiv(packed, 16)), axis=1, rank=2)\n"
           "    q = Cast(Reshape(nibbles, (-1, 64)), \"fp32\")\n"
           "    s = Cast(Reshape(scales, (-1, 1)), \"fp32\")\n"
           "    b = Cast(Reshape(biases, (-1, 1)), \"fp32\")\n"
           "    w = Cast(Reshape(Add(Mul(q, s), b), (Dim(codes, 0), -1)), \"bf16\")\n"
           "    if fp32:\n"
           "        w = Cast(w, \"fp32\")\n"
           "    return Matmul(x, Permute(w, (1, 0)))\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, codes: Tensor, scales: Tensor, biases: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (dense(x, codes, scales, biases),)\n"
           "\n"
           "\n"
           "def wide(x: Tensor, codes: Tensor, scales: Tensor, biases: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (dense(x, codes, scales, biases, fp32=True),)\n"
           "\n"
           "\n"
           "pattern_variants = {wide: (\"x\", \"codes\", \"scales\", \"biases\")}\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x, codes, scales, biases = (ctx.inputs[a] for a in (\"x\", \"codes\", \"scales\", \"biases\"))\n"
           "    if x.dtype not in (\"bf16\", \"fp32\") or x.dtype != ctx.outputs[0].dtype:\n"
           "        raise ValueError(\"expected bf16 or fp32 projection\")\n"
           "    if (codes.dtype, scales.dtype, biases.dtype) != (\"uint8\", \"bf16\", \"bf16\"):\n"
           "        raise ValueError(\"expected packed bytes with bf16 affine parameters\")\n"
           "    for t in (x, codes, scales, biases):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError(\"expected contiguous matrices\")\n"
           "    n, k = codes.shape[0].value, x.shape[1].value\n"
           "    if n is None or k is None or not n or not k or k % 64:\n"
           "        raise ValueError(\"static width must be divisible by 64\")\n"
           "    if (\n"
           "        codes.shape[1].value != k // 2\n"
           "        or scales.shape[0].value != n\n"
           "        or scales.shape[1].value != k // 64\n"
           "        or scales.shape != biases.shape\n"
           "    ):\n"
           "        raise ValueError(\"incompatible packed matrices\")\n"
           "    return dict(m=x.shape[0], n=n, k=k, fp32=int(x.dtype == \"fp32\"))\n";
}
#endif
