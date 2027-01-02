typedef enum { Half, BFloat, Float } Precision;

typedef struct {
    unsigned int m, n, k;
    unsigned int a_row, a_col, b_row, b_col;
    unsigned int input, weight, output;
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

static inline void write_result(
    device uchar *output, constant Projection &p, uint row, uint col, float value
) {
    size_t index = size_t(row) * p.n + col;
    if (p.output == Float) reinterpret_cast<device float *>(output)[index] = value;
    else if (p.output == Half) reinterpret_cast<device half *>(output)[index] = half(value);
    else reinterpret_cast<device ushort *>(output)[index] = round_bf16(value);
}

template <typename T, uint rows = 1>
kernel void project_wide(
    device const T *x [[buffer(0)]], device const bfloat4 *w [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Projection &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint col = tid / 32, k = p.k / 4, offset = col * k;
    float sum[rows] = {};
    #pragma clang loop unroll_count(4)
    for (uint i = lane; i < k; i += 32) {
        float4 v = float4(w[offset + i]);
        for (uint r = 0; r < rows; ++r) sum[r] += dot(float4(x[r * k + i]), v);
    }
    for (uint r = 0; r < rows; ++r) {
        float value = simd_sum(sum[r]);
        if (!lane) write_result(out, p, r, col, value);
    }
}

template [[host_name("wide_bf16")]] kernel decltype(project_wide<bfloat4>) project_wide<bfloat4>;
template [[host_name("wide_bf16_2")]] kernel decltype(project_wide<bfloat4, 2>) project_wide<bfloat4, 2>;
template [[host_name("wide_bf16_3")]] kernel decltype(project_wide<bfloat4, 3>) project_wide<bfloat4, 3>;
template [[host_name("wide_bf16_4")]] kernel decltype(project_wide<bfloat4, 4>) project_wide<bfloat4, 4>;
template [[host_name("wide_fp32")]] kernel decltype(project_wide<float4>) project_wide<float4>;

template <bool split, bool compact = false, bool mixed = false>
kernel void project_vector(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Projection &p [[buffer(3)]],
    uint2 thread_id [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 threads [[threads_per_threadgroup]]
) {
    uint width = split ? threads.x : 32;
    uint row = thread_id.y, col = thread_id.x / width;
    size_t a = size_t(row) * p.a_row, b = size_t(col) * p.b_col;
    float sum = 0;
    if (compact || mixed) {
        uint vectors = p.k / 4;
        device const bfloat4 *vx = reinterpret_cast<device const bfloat4 *>(x);
        device const bfloat4 *vw = reinterpret_cast<device const bfloat4 *>(w) + col * vectors;
        #pragma clang loop unroll_count(4)
        for (uint i = tid; i < vectors; i += width) {
            float4 act = mixed ? reinterpret_cast<device const float4 *>(x)[i] : float4(vx[i]);
            sum += dot(act, float4(vw[i]));
        }
    } else {
        for (uint i = (split ? tid : lane) * 4; i + 3 < p.k; i += width * 4) {
            sum += dot(load_four(x, a + i, p.input), load_four(w, b + i, p.weight));
        }
        uint tail = (p.k & ~3u) + (split ? tid : lane);
        if (tail < p.k) sum += load_one(x, a + tail, p.input) * load_one(w, b + tail, p.weight);
    }
    sum = simd_sum(sum);
    if (split) {
        threadgroup float partial[16];
        if (lane == 0) partial[simd] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        sum = simd_sum(lane < width / 32 ? partial[lane] : 0.0f);
    }
    if (lane == 0) write_result(out, p, row, col, sum);
}

template [[host_name("project_vector")]] kernel decltype(project_vector<false>) project_vector<false>;
template [[host_name("project_split")]] kernel decltype(project_vector<true>) project_vector<true>;
template [[host_name("mixed_split")]] kernel decltype(project_vector<true, false, true>) project_vector<true, false, true>;
template [[host_name("compact_split")]] kernel decltype(project_vector<true, true>) project_vector<true, true>;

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

template <bool aligned_bf16, typename A = float, typename B = float, bool aligned_float = false, uint tm = 64, uint tn = 32>
kernel void project_matrix(
    device const uchar *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Projection &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr bool native = sizeof(B) == 2 || aligned_float;
    constexpr uint depth = sizeof(A) == 2 ? 32 : 16, stride = native ? depth : 20;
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
                if (r < p.m && c + l < p.n) write_result(out, p, r, c + l, sum[i][j].thread_elements()[l]);
            }
        }
    }
}

template [[host_name("project_matrix")]] kernel decltype(project_matrix<false>) project_matrix<false>;
template [[host_name("project_aligned")]] kernel decltype(project_matrix<true>) project_matrix<true>;
template [[host_name("project_bf16")]] kernel decltype(project_matrix<true, bfloat, bfloat>) project_matrix<true, bfloat, bfloat>;
template [[host_name("project_float")]]
kernel decltype(project_matrix<false, float, float, true>) project_matrix<false, float, float, true>;
template [[host_name("project_half_weight")]]
kernel decltype(project_matrix<false, float, half>) project_matrix<false, float, half>;
template [[host_name("project_small")]] kernel decltype(project_matrix<true, bfloat, bfloat, false, 32>) project_matrix<true, bfloat, bfloat, false, 32>;
template [[host_name("project_mixed")]]
kernel decltype(project_matrix<true, float, bfloat, false, 64, 64>) project_matrix<true, float, bfloat, false, 64, 64>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_linear_bf16);

typedef struct {
    size_t m, n, k;
    size_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
    uint32_t a_dtype, b_dtype, out_dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t a_shape[] = {p->m, p->k}, b_shape[] = {p->k, p->n};
    const size_t a_strides[] = {p->a_row_stride, p->a_col_stride};
    const size_t b_strides[] = {p->b_row_stride, p->b_col_stride};
    size_t a, b;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) || !redwood_float(p->out_dtype) ||
        p->m > UINT32_MAX || p->n > UINT32_MAX / 4 - 31 || p->k > UINT32_MAX - 2048 ||
        p->a_row_stride > UINT32_MAX || p->a_col_stride > UINT32_MAX ||
        p->b_row_stride > UINT32_MAX || p->b_col_stride > UINT32_MAX ||
        !redwood_span(2, a_shape, a_strides, &a) || !redwood_span(2, b_shape, b_strides, &b) ||
        a > SIZE_MAX / 4 || b > SIZE_MAX / 4) {
        return REDWOOD_ERROR;
    }
    inputs[0] = a * redwood_itemsize(p->a_dtype);
    inputs[1] = b * redwood_itemsize(p->b_dtype);
    outputs[0] = p->m * p->n * redwood_itemsize(p->out_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static Precision precision(uint32_t dtype) {
    if (dtype == REDWOOD_BF16) return BFloat;
    return dtype == REDWOOD_FP16 ? Half : Float;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_linear_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const Projection projection = {
        .m = p->m, .n = p->n, .k = p->k,
        .a_row = p->a_row_stride, .a_col = p->a_col_stride,
        .b_row = p->b_row_stride, .b_col = p->b_col_stride,
        .input = precision(p->a_dtype), .weight = precision(p->b_dtype),
        .output = precision(p->out_dtype)
    };
    if (!p->m) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {p->k ? inputs[0] : outputs[0], 0}, {p->k ? inputs[1] : outputs[0], 0},
        {outputs[0], 0}, {&projection, sizeof(projection)},
    };
    bool contiguous_k = p->a_col_stride == 1 && p->b_row_stride == 1;
    if (contiguous_k && p->m <= 4 && p->n <= UINT32_MAX / 256) {
        if ((p->m == 1 || (p->a_dtype == REDWOOD_BF16 && p->a_row_stride == p->k)) &&
            (p->n >= 16384 || (p->m == 1 && p->k < 2048)) && p->b_col_stride == p->k && p->k % 4 == 0 &&
            p->n * p->k <= UINT32_MAX && p->b_dtype == REDWOOD_BF16 && p->a_dtype != REDWOOD_FP16 &&
            (((uintptr_t)inputs[0] | (uintptr_t)inputs[1]) & 15) == 0) {
            const RedwoodMetalGrid grid = {{p->n * 32, 1, 1}, {128, 1, 1}};
            const char *bf16[] = {"wide_bf16", "wide_bf16_2", "wide_bf16_3", "wide_bf16_4"};
            const char *entry = p->a_dtype == REDWOOD_BF16 ? bf16[p->m - 1] : "wide_fp32";
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bf16, entry, bindings, grid);
        }
        // Split long reductions across SIMD groups when output parallelism is limited.
        size_t width = 32;
        if (p->n < 16384 && p->k >= 2048) {
            width = p->k >= 8192 ? 256 : 128;
            if (p->m == 1 && p->k >= 4096 && (p->b_dtype == REDWOOD_BF16 || p->n <= 256)) {
                width = p->n >= 2048 ? 128 : 512;
            }
        }
        const RedwoodMetalGrid grid = {{p->n * width, p->m, 1}, {width == 32 ? 128 : width, 1, 1}};
        const char *name = width == 32 ? "project_vector" : "project_split";
        if (width >= 128 && p->m == 1 && (p->a_dtype == REDWOOD_FP32 || p->a_dtype == REDWOOD_BF16) &&
            p->b_dtype == REDWOOD_BF16 && p->b_col_stride == p->k && p->k % 4 == 0 && p->n * p->k <= UINT32_MAX &&
            (((uintptr_t)inputs[0] | (uintptr_t)inputs[1]) & 15) == 0) {
            name = p->a_dtype == REDWOOD_FP32 ? "mixed_split" : "compact_split";
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bf16, name, bindings, grid);
    }
    const RedwoodMetalGrid grid = {
        {((p->n + 31) / 32) * 128, (p->m + 63) / 64, 1}, {128, 1, 1}
    };
    if (contiguous_k && p->a_dtype == REDWOOD_FP32 && p->b_dtype != REDWOOD_BF16 && p->k % 16 == 0) {
        const char *entry = p->b_dtype == REDWOOD_FP32 ? "project_float" : "project_half_weight";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bf16, entry, bindings, grid);
    }
    if (contiguous_k && p->a_dtype != REDWOOD_FP16 && p->b_dtype == REDWOOD_BF16 && p->k % 32 == 0) {
        if (p->a_dtype == REDWOOD_FP32) {
            const RedwoodMetalGrid large = {{((p->n + 63) / 64) * 128, (p->m + 63) / 64, 1}, {128, 1, 1}};
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bf16, "project_mixed", bindings, large);
        }
        const char *entry = p->m <= 32 ? "project_small" : "project_bf16";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bf16, entry, bindings, grid);
    }
    bool aligned_bf16 = contiguous_k && p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
        p->k % 16 == 0 && p->n % 32 == 0;
    const char *name = aligned_bf16 ? "project_aligned" : "project_matrix";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_linear_bf16, name, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_linear_bf16_rdl(void) {
    return "from redwood.rdl import Cast, Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n"
           "def promoted(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(Cast(x, 'fp32'), weight),)\n"
           "def half_output(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Cast(Linear(Cast(x, 'fp32'), weight), 'fp16'),)\n"
           "pattern_variants = {promoted: ('x', 'weight'), half_output: ('x', 'weight')}\n"
           "def bind(context):\n"
           "    for tensor in (*context.inputs.values(), *context.outputs):\n"
           "        if tensor.dtype not in ('bf16', 'fp16', 'fp32'):\n"
           "            raise ValueError('Metal Linear requires floating tensors')\n"
           "    out = context.outputs[0]\n"
           "    if out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('expected contiguous output rows')\n"
           "    params = _linear(context)\n"
           "    return {k: v for k, v in params.items() if k.endswith(('_stride', '_dtype')) or k in ('m', 'n', 'k')}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_linear_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"a_row_stride", "size_t", offsetof(Parameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(Parameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(Parameters, b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(Parameters, out_dtype), NULL},
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_linear_bf16_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &capabilities;
}

#endif
