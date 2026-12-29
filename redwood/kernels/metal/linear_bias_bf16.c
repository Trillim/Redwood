typedef enum { Half, BFloat, Float } Precision;

typedef struct {
    unsigned int m, n, k;
    unsigned int a_row, a_col, b_row, b_col;
    unsigned int input, weight, output;
    unsigned int bias, linear, bias_stride, bias_row;
} Projection;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline ushort round_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline float load_one(device const uchar *x, size_t i, uint dtype) {
    if (dtype == Float) return reinterpret_cast<device const float *>(x)[i];
    if (dtype == Half) return float(reinterpret_cast<device const half *>(x)[i]);
    return as_type<float>(uint(reinterpret_cast<device const ushort *>(x)[i]) << 16);
}

static inline float4 load_four(device const uchar *x, size_t i, uint dtype) {
    if (dtype == Float) return float4(*reinterpret_cast<device const packed_float4 *>(x + i * 4));
    if (dtype == Half) return float4(*reinterpret_cast<device const packed_half4 *>(x + i * 2));
    auto bits = *reinterpret_cast<device const packed_ushort4 *>(x + i * 2);
    return as_type<float4>(uint4(bits) << 16);
}

static inline float error_function(float x) {
    // Abramowitz and Stegun 7.1.26.
    float t = 1.0f / (1.0f + 0.3275911f * abs(x));
    float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
               - 0.284496736f) * t + 0.254829592f) * t;
    return copysign(1.0f - p * exp(-x * x), x);
}

static inline void write_result(
    device uchar *output, constant Projection &p, uint row, uint col, float value, device const uchar *bias,
    bool gelu = false
) {
    // Linear rounds the matrix product to its promoted dtype before adding bias.
    if (p.linear == BFloat) value = as_type<float>(uint(round_bf16(value)) << 16);
    if (p.linear == Half) value = float(half(value));
    value += load_one(bias, size_t(row) * p.bias_row + size_t(col) * p.bias_stride, p.bias);
    if (gelu) value = (value * 0.5f) * (1.0f + error_function(value * 0.7071067812f));
    size_t index = size_t(row) * p.n + col;
    if (p.output == Float) reinterpret_cast<device float *>(output)[index] = value;
    else if (p.output == Half) reinterpret_cast<device half *>(output)[index] = half(value);
    else reinterpret_cast<device ushort *>(output)[index] = round_bf16(value);
}

template <bool split, uint rows = 1>
kernel void project_vector(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Projection &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]],
    uint2 thread_id [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 threads [[threads_per_threadgroup]]
) {
    uint width = split ? threads.x : 32;
    uint row = thread_id.y, col = thread_id.x / width;
    size_t a = size_t(row) * p.a_row, b = size_t(col) * p.b_col;
    float sums[rows] = {};
    for (uint i = (split ? tid : lane) * 4; i + 3 < p.k; i += width * 4) {
        float4 v = load_four(w, b + i, p.weight);
        for (uint r = 0; r < rows; ++r) {
            sums[r] += dot(load_four(x, a + size_t(r) * p.a_row + i, p.input), v);
        }
    }
    uint tail = (p.k & ~3u) + (split ? tid : lane);
    for (uint r = 0; r < rows; ++r) {
        if (tail < p.k) {
            float v = load_one(w, b + tail, p.weight);
            sums[r] += load_one(x, a + size_t(r) * p.a_row + tail, p.input) * v;
        }
        sums[r] = simd_sum(sums[r]);
    }
    if (split) {
        threadgroup float partial[rows][8];
        if (lane == 0) {
            for (uint r = 0; r < rows; ++r) partial[r][simd] = sums[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        for (uint r = 0; r < rows; ++r) sums[r] = simd_sum(lane < width / 32 ? partial[r][lane] : 0.0f);
    }
    if (lane == 0) {
        for (uint r = 0; r < rows; ++r) write_result(out, p, row + r, col, sums[r], bias);
    }
}

template [[host_name("project_vector")]] kernel decltype(project_vector<false>) project_vector<false>;
template [[host_name("project_split1")]] kernel decltype(project_vector<true, 1>) project_vector<true, 1>;
template [[host_name("project_split2")]] kernel decltype(project_vector<true, 2>) project_vector<true, 2>;
template [[host_name("project_split3")]] kernel decltype(project_vector<true, 3>) project_vector<true, 3>;
template [[host_name("project_split4")]] kernel decltype(project_vector<true, 4>) project_vector<true, 4>;

static inline float4 load_tile(
    device const uchar *x, uint row, uint col, uint rows, uint width, uint dtype,
    uint row_stride, uint col_stride
) {
    if (row >= rows) return 0;
    size_t index = size_t(row) * row_stride + size_t(col) * col_stride;
    if (col_stride == 1 && col + 3 < width) return load_four(x, index, dtype);
    float4 result = 0;
    for (uint i = 0; i < 4; ++i) {
        if (col + i < width) result[i] = load_one(x, index + size_t(i) * col_stride, dtype);
    }
    return result;
}

// Small output grids benefit from one 8x8 fragment per SIMD group.
kernel void direct(
    device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]], constant Projection &p [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint row = group.y * 8 + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    x += size_t(min(row, p.m - 1)) * p.a_row + col;
    w += size_t(group.x) * 8 * p.b_col;
    simdgroup_float8x8 sum(0);
    #pragma clang loop unroll_count(1)
    for (uint k = 0; k < p.k; k += 8) {
        simdgroup_float8x8 a, b;
        a.thread_elements()[0] = x[k];
        a.thread_elements()[1] = x[k + 1];
        simdgroup_load(b, w + k, p.b_col, ulong2(0), true);
        simdgroup_multiply_accumulate(sum, a, b, sum);
    }
    if (row < p.m) {
        col += group.x * 8;
        size_t index = size_t(row) * p.n + col;
        out[index] = sum.thread_elements()[0] + bias[col];
        out[index + 1] = sum.thread_elements()[1] + bias[col + 1];
    }
}

template <bool aligned_bf16, typename A = float, typename B = float, uint tm = 64, uint tn = 32,
          bool aligned_float = false, bool gelu = false>
kernel void project_matrix(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Projection &p [[buffer(3)]],
    device const uchar *bias [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr bool native = sizeof(B) == 2 || aligned_float;
    constexpr uint depth = sizeof(A) == 2 || tm == 16 ? 32 : 16;
    constexpr uint stride = native ? depth : 20;
    constexpr uint buffers = native ? 2 : 1;
    alignas(16) threadgroup A a_tiles[buffers][tm * stride];
    alignas(16) threadgroup B b_tiles[buffers][tn * stride];
    uint m = group.y * tm, n = group.x * tn;
    uint row = (simd / 2) * (tm / 2), col = (simd % 2) * (tn / 2);
    simdgroup_float8x8 sum[tm / 16][tn / 16];
    for (uint i = 0; i < tm / 16; ++i) {
        for (uint j = 0; j < tn / 16; ++j) sum[i][j] = simdgroup_float8x8(0);
    }

    // Alternate tiles so the next load can overlap the previous multiply.
    for (uint k = 0; k < p.k; k += depth) {
        auto left = a_tiles[k / depth % buffers];
        auto right = b_tiles[k / depth % buffers];
        if (native) {
            constexpr uint aw = depth * tm / 128, bw = depth * tn / 128;
            uint ar = tid / (depth / aw), ac = tid * aw % depth;
            uint br = tid / (depth / bw), bc = tid * bw % depth;
            size_t ai = size_t(min(m + ar, p.m - 1)) * p.a_row + k + ac;
            size_t bi = size_t(min(n + br, p.n - 1)) * p.b_col + k + bc;
            auto a = reinterpret_cast<device const packed_vec<A, 4> *>(x + ai * sizeof(A));
            auto b = reinterpret_cast<device const packed_vec<B, 4> *>(w + bi * sizeof(B));
            auto dst_a = reinterpret_cast<threadgroup vec<A, 4> *>(left + ar * stride + ac);
            auto dst_b = reinterpret_cast<threadgroup vec<B, 4> *>(right + br * stride + bc);
            for (uint i = 0; i < aw / 4; ++i) dst_a[i] = a[i];
            for (uint i = 0; i < bw / 4; ++i) dst_b[i] = b[i];
        } else {
            for (uint pos = tid * 4; pos < tm * depth; pos += 128 * 4) {
                uint r = pos / depth, t = pos % depth;
                *reinterpret_cast<threadgroup float4 *>(left + r * stride + t) =
                    aligned_bf16 ? load_four(x, size_t(min(m + r, p.m - 1)) * p.a_row + k + t, BFloat)
                                 : load_tile(x, m + r, k + t, p.m, p.k, p.input, p.a_row, p.a_col);
            }
            for (uint pos = tid * 4; pos < tn * depth; pos += 128 * 4) {
                uint r = pos / depth, t = pos % depth;
                *reinterpret_cast<threadgroup float4 *>(right + r * stride + t) =
                    aligned_bf16 ? load_four(w, size_t(min(n + r, p.n - 1)) * p.b_col + k + t, BFloat)
                                 : load_tile(w, n + r, k + t, p.n, p.k, p.weight, p.b_col, p.b_row);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < depth; d += 8) {
            simdgroup_matrix<B, 8, 8> b[tn / 16];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < tn / 16; ++j) {
                simdgroup_load(b[j], right + (col + j * 8) * stride + d, stride, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < tm / 16; ++i) {
                simdgroup_matrix<A, 8, 8> a;
                simdgroup_load(a, left + (row + i * 8) * stride + d, stride);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < tn / 16; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], a, b[j], sum[i][j]);
                }
            }
        }
        if (!native) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Each Apple GPU lane owns two adjacent columns in the 8 x 8 fragment.
    uint lane = tid % 32;
    row += m + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += n + ((lane & 8) >> 1) + ((lane & 1) << 1);
    for (uint i = 0; i < tm / 16; ++i) {
        for (uint j = 0; j < tn / 16; ++j) {
            uint r = row + i * 8, c = col + j * 8;
            for (uint l = 0; l < 2; ++l) {
                if (r < p.m && c + l < p.n) write_result(out, p, r, c + l, sum[i][j].thread_elements()[l], bias, gelu);
            }
        }
    }
}

template [[host_name("narrow_gelu")]]
kernel decltype(project_matrix<false, float, float, 16, 16, true, true>) project_matrix<false, float, float, 16, 16, true, true>;
template [[host_name("project_matrix")]] kernel decltype(project_matrix<false>) project_matrix<false>;
template [[host_name("project_aligned")]] kernel decltype(project_matrix<true>) project_matrix<true>;
template [[host_name("project_fp16")]] kernel decltype(project_matrix<false, half, half>) project_matrix<false, half, half>;
template [[host_name("project_fp16_small")]] kernel decltype(project_matrix<false, half, half, 32>) project_matrix<false, half, half, 32>;
template [[host_name("project_bf16")]] kernel decltype(project_matrix<true, bfloat, bfloat>) project_matrix<true, bfloat, bfloat>;
template [[host_name("project_wide")]]
kernel decltype(project_matrix<true, bfloat, bfloat, 64, 64>) project_matrix<true, bfloat, bfloat, 64, 64>;
template [[host_name("project_small")]] kernel decltype(project_matrix<true, bfloat, bfloat, 32>) project_matrix<true, bfloat, bfloat, 32>;
template [[host_name("project_float")]]
kernel decltype(project_matrix<false, float, float, 64, 32, true>) project_matrix<false, float, float, 64, 32, true>;
template [[host_name("project_half_weight")]]
kernel decltype(project_matrix<false, float, half>) project_matrix<false, float, half>;
template [[host_name("project_float_small")]]
kernel decltype(project_matrix<false, float, float, 32, 32, true>) project_matrix<false, float, float, 32, 32, true>;
template [[host_name("project_half_small")]]
kernel decltype(project_matrix<false, float, half, 32>) project_matrix<false, float, half, 32>;
template [[host_name("project_float_gelu")]]
kernel decltype(project_matrix<false, float, float, 64, 32, true, true>) project_matrix<false, float, float, 64, 32, true, true>;
template [[host_name("project_half_gelu")]]
kernel decltype(project_matrix<false, float, half, 64, 32, true, true>) project_matrix<false, float, half, 64, 32, true, true>;
template [[host_name("project_float_gelu_small")]]
kernel decltype(project_matrix<false, float, float, 32, 32, true, true>) project_matrix<false, float, float, 32, 32, true, true>;
template [[host_name("project_half_gelu_small")]]
kernel decltype(project_matrix<false, float, half, 32, 32, true, true>) project_matrix<false, float, half, 32, 32, true, true>;
template [[host_name("mixed_small")]] kernel decltype(project_matrix<true, float, bfloat, 32>) project_matrix<true, float, bfloat, 32>;
template [[host_name("project_mixed")]] kernel decltype(project_matrix<true, float, bfloat>) project_matrix<true, float, bfloat>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_linear_bias_bf16);

typedef struct {
    size_t m, n, k;
    size_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
    size_t bias_stride, bias_row_stride;
    uint32_t a_dtype, b_dtype, out_dtype;
    uint32_t bias_dtype, linear_dtype, gelu;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t a_shape[] = {p->m, p->k}, b_shape[] = {p->k, p->n};
    const size_t a_strides[] = {p->a_row_stride, p->a_col_stride};
    const size_t b_strides[] = {p->b_row_stride, p->b_col_stride};
    size_t a, b;
    size_t bias;
    const size_t bias_shape[] = {p->m, p->n};
    const size_t bias_strides[] = {p->bias_row_stride, p->bias_stride};
    if (p->gelu && (p->gelu > 1 || p->a_dtype != REDWOOD_FP32 || p->b_dtype == REDWOOD_BF16 ||
        p->linear_dtype != REDWOOD_FP32 || p->bias_dtype != REDWOOD_FP32 || p->out_dtype != REDWOOD_FP32 ||
        p->a_col_stride != 1 || p->b_row_stride != 1 || p->k % 16)) {
        return REDWOOD_ERROR;
    }
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) || !redwood_float(p->out_dtype) ||
        !redwood_float(p->bias_dtype) || !redwood_float(p->linear_dtype) ||
        p->bias_stride > UINT32_MAX || p->bias_row_stride > UINT32_MAX ||
        !redwood_span(2, bias_shape, bias_strides, &bias) || bias > SIZE_MAX / 4 ||
        p->m > UINT32_MAX || p->n > UINT32_MAX / 4 - 31 || p->k > UINT32_MAX - 2048 ||
        p->a_row_stride > UINT32_MAX || p->a_col_stride > UINT32_MAX ||
        p->b_row_stride > UINT32_MAX || p->b_col_stride > UINT32_MAX ||
        !redwood_span(2, a_shape, a_strides, &a) || !redwood_span(2, b_shape, b_strides, &b) ||
        a > SIZE_MAX / 4 || b > SIZE_MAX / 4) {
        return REDWOOD_ERROR;
    }
    inputs[0] = a * redwood_itemsize(p->a_dtype);
    inputs[1] = b * redwood_itemsize(p->b_dtype);
    inputs[2] = bias * redwood_itemsize(p->bias_dtype);
    outputs[0] = p->m * p->n * redwood_itemsize(p->out_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static Precision precision(uint32_t dtype) {
    if (dtype == REDWOOD_BF16) return BFloat;
    return dtype == REDWOOD_FP16 ? Half : Float;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_linear_bias_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const Projection projection = {
        .m = p->m, .n = p->n, .k = p->k,
        .a_row = p->a_row_stride, .a_col = p->a_col_stride,
        .b_row = p->b_row_stride, .b_col = p->b_col_stride,
        .bias_stride = p->bias_stride, .bias_row = p->bias_row_stride,
        .input = precision(p->a_dtype), .weight = precision(p->b_dtype),
        .bias = precision(p->bias_dtype), .linear = precision(p->linear_dtype),
        .output = precision(p->out_dtype)
    };
    if (!p->m) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {p->k ? inputs[0] : outputs[0], 0}, {p->k ? inputs[1] : outputs[0], 0},
        {outputs[0], 0}, {&projection, sizeof(projection)},
        {inputs[2], 0}
    };
    bool contiguous_k = p->a_col_stride == 1 && p->b_row_stride == 1;
    if (!p->gelu && contiguous_k && p->m <= 4 && p->n <= UINT32_MAX / 256) {
        // Split long reductions across SIMD groups when output parallelism is limited.
        size_t width = 32;
        if (p->n < 16384 && p->k >= 2048) {
            width = p->k >= 8192 ? 256 : 128;
        }
        const RedwoodMetalGrid grid = {{p->n * width, width == 32 ? p->m : 1, 1}, {width == 32 ? 128 : width, 1, 1}};
        const char *split[] = {"project_split1", "project_split2", "project_split3", "project_split4"};
        const char *name = width == 32 ? "project_vector" : split[p->m - 1];
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bias_bf16, name, bindings, grid);
    }
    RedwoodMetalGrid grid = {
        {((p->n + 31) / 32) * 128, (p->m + 63) / 64, 1}, {128, 1, 1}
    };
    if (contiguous_k && p->a_dtype == REDWOOD_FP32 && p->b_dtype != REDWOOD_BF16 && p->k % 16 == 0) {
        if (p->b_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32 &&
            p->linear_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32 &&
            !p->gelu && !p->bias_row_stride && p->bias_stride == 1 &&
            p->m >= 8 && p->n % 8 == 0 && ((p->m * p->n <= 65536 && p->k <= 1024) ||
             (p->m <= 96 && p->n <= 1024 && p->k <= 3072))) {
            const RedwoodMetalGrid direct = {{p->n * 4, (p->m + 7) / 8, 1}, {32, 1, 1}};
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bias_bf16, "direct", bindings, direct);
        }
        if (p->gelu && p->b_dtype == REDWOOD_FP32 && p->m <= 256 && p->n <= 1024 && p->k % 32 == 0) {
            const RedwoodMetalGrid tile = {{(p->n + 15) / 16 * 128, (p->m + 15) / 16, 1}, {128, 1, 1}};
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bias_bf16, "narrow_gelu", bindings, tile);
        }
        bool small = grid.threads[0] * grid.threads[1] <= 512 * 128;
        if (small) grid.threads[1] = (p->m + 31) / 32;
        const char *entry;
        if (p->b_dtype == REDWOOD_FP32) {
            entry = small ? "project_float_small" : "project_float";
            if (p->gelu) entry = small ? "project_float_gelu_small" : "project_float_gelu";
        } else {
            entry = small ? "project_half_small" : "project_half_weight";
            if (p->gelu) entry = small ? "project_half_gelu_small" : "project_half_gelu";
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bias_bf16, entry, bindings, grid);
    }
    if (contiguous_k && p->a_dtype == REDWOOD_FP16 && p->b_dtype == REDWOOD_FP16 && p->k % 32 == 0) {
        bool small = grid.threads[0] * grid.threads[1] <= 1024 * 128;
        if (small) grid.threads[1] = (p->m + 31) / 32;
        const char *entry = small ? "project_fp16_small" : "project_fp16";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bias_bf16, entry, bindings, grid);
    }
    if (contiguous_k && p->a_dtype != REDWOOD_FP16 && p->b_dtype == REDWOOD_BF16 && p->k % 32 == 0) {
        const char *entry = p->a_dtype == REDWOOD_BF16 ? "project_bf16" : "project_mixed";
        // Smaller row tiles expose more parallelism when there are few threadgroups.
        if (p->a_dtype == REDWOOD_BF16 && grid.threads[0] * grid.threads[1] <= 1024 * 128) {
            entry = "project_small";
            grid.threads[1] = (p->m + 31) / 32;
        } else if (p->a_dtype == REDWOOD_BF16 && p->m >= 16384 && grid.threads[0] * grid.threads[1] >= 32768 * 128) {
            entry = "project_wide";
            grid.threads[0] = (p->n + 63) / 64 * 128;
        } else if (p->a_dtype == REDWOOD_FP32 && p->m <= 32) {
            entry = "mixed_small";
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bias_bf16, entry, bindings, grid);
    }
    bool aligned_bf16 = contiguous_k && p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
        p->k % 16 == 0 && p->n % 32 == 0;
    const char *name = aligned_bf16 ? "project_aligned" : "project_matrix";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bias_bf16, name, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_linear_bias_bf16_rdl(void) {
    return "from redwood.rdl import Add, Cast, Gelu, Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _linear, _DTYPE_IDS, _contiguous_strides\n"
           "from redwood.compiler.passes.infer import _promote\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight, bias=bias),)\n"
           "def with_residual(x: Tensor, weight: Tensor, residual: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(residual, Cast(Linear(x, weight), 'bf16')),)\n"
           "def with_gelu(x: Tensor, weight: Tensor, gelu_bias: Tensor, *, approximate: str = 'none') -> tuple[Tensor, ...]:\n"
           "    if approximate != 'none':\n"
           "        raise ValueError('expected erf GELU')\n"
           "    return (Gelu(Linear(x, weight, bias=gelu_bias)),)\n"
           "pattern_variants = {with_residual: ('x', 'weight', 'residual'), with_gelu: ('x', 'weight', 'gelu_bias')}\n"
           "def bind(context):\n"
           "    for tensor in (*context.inputs.values(), *context.outputs):\n"
           "        if tensor.dtype not in ('bf16', 'fp16', 'fp32'):\n"
           "            raise ValueError('Metal Linear requires floating tensors')\n"
           "    x, weight = context.inputs['x'], context.inputs['weight']\n"
           "    linear_dtype = _promote(x.dtype, weight.dtype)\n"
           "    out = context.outputs[0]\n"
           "    if out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('expected contiguous output rows')\n"
           "    params = _linear(context)\n"
           "    params['gelu'] = int('gelu_bias' in context.inputs)\n"
           "    if 'residual' in context.inputs:\n"
           "        if x.dtype != 'fp32' or weight.dtype != 'bf16':\n"
           "            raise ValueError('expected FP32 activations and BF16 weights')\n"
           "        bias = context.inputs['residual']\n"
           "        linear_dtype = 'bf16'\n"
           "    elif params['gelu']:\n"
           "        bias = context.inputs['gelu_bias']\n"
           "        if context.attrs.get('approximate', 'none') != 'none' or x.dtype != 'fp32' or bias.dtype != 'fp32' or weight.dtype == 'bf16':\n"
           "            raise ValueError('expected FP32 inputs and bias with FP32 or FP16 weights for erf GELU')\n"
           "        if params['a_col_stride'].value != 1 or params['b_row_stride'].value != 1 or params['k'].op != 'const' or params['k'].value % 16:\n"
           "            raise ValueError('expected a contiguous reduction axis divisible by 16')\n"
           "    else:\n"
           "        bias = context.inputs['bias']\n"
           "    strides = bias.strides or _contiguous_strides(bias.shape)\n"
           "    if bias.shape == weight.shape[:1]:\n"
           "        params['bias_row_stride'] = 0\n"
           "    elif len(x.shape) == 2 and bias.shape == (x.shape[0], weight.shape[0]):\n"
           "        params['bias_row_stride'] = strides[0]\n"
           "    else:\n"
           "        raise ValueError('expected a channel vector or residual matrix')\n"
           "    params['bias_dtype'] = _DTYPE_IDS[bias.dtype]\n"
           "    params['linear_dtype'] = _DTYPE_IDS[linear_dtype]\n"
           "    params['bias_stride'] = strides[-1]\n"
           "    return {k: v for k, v in params.items() if k.endswith(('_stride', '_dtype')) or k in ('m', 'n', 'k', 'gelu')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_linear_bias_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"a_row_stride", "size_t", offsetof(Parameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(Parameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(Parameters, b_col_stride), NULL},
        {"bias_stride", "size_t", offsetof(Parameters, bias_stride), NULL},
        {"bias_row_stride", "size_t", offsetof(Parameters, bias_row_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(Parameters, out_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"linear_dtype", "uint32_t", offsetof(Parameters, linear_dtype), NULL},
        {"gelu", "uint32_t", offsetof(Parameters, gelu), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_linear_bias_bf16_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &capabilities;
}

#endif
