typedef struct {
    unsigned int m, n, k, rank;
    unsigned int a_row, a_col, b_row, b_col;
    unsigned int shape[8], a_batch[8], b_batch[8];
    unsigned int a_bytes, b_bytes, out_bytes;
    unsigned int a_bf16, b_bf16, out_bf16;
} Matrix;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float read_value(device const uchar *data, size_t index, uint bytes, uint bf16) {
    if (bytes == 4) return reinterpret_cast<device const float *>(data)[index];
    if (bf16) return as_type<float>(uint(reinterpret_cast<device const ushort *>(data)[index]) << 16);
    return float(reinterpret_cast<device const half *>(data)[index]);
}

static inline ushort round_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline void store_value(device uchar *data, size_t index, float value, uint bytes, uint bf16) {
    if (bytes == 4) reinterpret_cast<device float *>(data)[index] = value;
    else if (bf16) reinterpret_cast<device ushort *>(data)[index] = round_bf16(value);
    else reinterpret_cast<device half *>(data)[index] = half(value);
}

kernel void row_product(
    device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]], constant Matrix &p [[buffer(3)]],
    uint col [[thread_position_in_grid]]
) {
    if (col >= p.n) return;
    float sum = 0;
    for (uint k = 0; k < p.k; ++k) {
        sum = fma(a[k], b[k * p.n + col], sum);
    }
    out[col] = sum;
}

kernel void short_product(
    device const ushort *a [[buffer(0)]], device const ushort *b [[buffer(1)]],
    device ushort *out [[buffer(2)]], constant Matrix &p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    // A SIMD group holds an 8 by 32 product entirely in registers.
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint row = pos.y * 8 + r, col = pos.x / 32 * 32 + c;
    simdgroup_float8x8 acc[4];
    for (uint j = 0; j < 4; ++j) acc[j] = simdgroup_float8x8(0);
    for (uint k = 0; k < 16; k += 8) {
        simdgroup_float8x8 left;
        for (uint d = 0; d < 2; ++d)
            left.thread_elements()[d] = as_type<float>(uint(a[row * 16 + k + c + d]) << 16);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 right;
            uint offset = (k + r) * p.n + col + j * 8;
            for (uint d = 0; d < 2; ++d)
                right.thread_elements()[d] = as_type<float>(uint(b[offset + d]) << 16);
            simdgroup_multiply_accumulate(acc[j], left, right, acc[j]);
        }
    }
    for (uint j = 0; j < 4; ++j) {
        for (uint d = 0; d < 2; ++d)
            out[row * p.n + col + j * 8 + d] = round_bf16(acc[j].thread_elements()[d]);
    }
}

struct Offsets {
    size_t a, b;
};

inline Offsets batch_offsets(constant Matrix &p, uint batch) {
    Offsets base = {};
    for (uint i = p.rank; i > 0; --i) {
        uint axis = i - 1, coordinate = batch % p.shape[axis];
        batch /= p.shape[axis];
        base.a += size_t(coordinate) * p.a_batch[axis];
        base.b += size_t(coordinate) * p.b_batch[axis];
    }
    return base;
}

// For a small output, reduce each dot product across a full threadgroup.
kernel void dot_product(
    device const uchar *a [[buffer(0)]], device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Matrix &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    Offsets base = batch_offsets(p, group.z);
    size_t ai = base.a + size_t(group.y) * p.a_row;
    size_t bi = base.b + size_t(group.x) * p.b_col;
    float sum = 0;
    for (uint k = tid; k < p.k; k += 256) {
        float x = read_value(a, ai + size_t(k) * p.a_col, p.a_bytes, p.a_bf16);
        float y = read_value(b, bi + size_t(k) * p.b_row, p.b_bytes, p.b_bf16);
        sum = fma(x, y, sum);
    }
    threadgroup float partial[8];
    sum = simd_sum(sum);
    if (tid % 32 == 0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd) return;
    sum = simd_sum(tid < 8 ? partial[tid] : 0.0f);
    if (tid == 0) {
        size_t index = (size_t(group.z) * p.m + group.y) * p.n + group.x;
        store_value(out, index, sum, p.out_bytes, p.out_bf16);
    }
}

kernel void matmul(
    device const uchar *a [[buffer(0)]], device const uchar *b [[buffer(1)]],
    device uchar *out [[buffer(2)]], constant Matrix &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    Offsets base = batch_offsets(p, group.z);
    constexpr uint tile = 32, stride = 36;
    threadgroup float x[tile * stride], y[tile * stride];
    uint m = group.y * tile, n = group.x * tile;
    uint row = (simd / 2) * 16, col = (simd % 2) * 16;
    simdgroup_float8x8 sum[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) sum[i][j] = simdgroup_float8x8(0);
    }
    // A full contiguous FP32 tile needs neither repacking nor a threadgroup barrier.
    if (p.a_bytes == 4 && p.b_bytes == 4 && p.out_bytes == 4 &&
        p.a_col == 1 && p.b_col == 1 && p.a_row == p.k && p.b_row == p.n &&
        p.m >= 64 && p.n >= 128 && p.k && p.k % 8 == 0 && p.m - m >= tile && p.n - n >= tile) {
        auto lhs = reinterpret_cast<device const float *>(a) + base.a + size_t(m + row) * p.a_row;
        auto rhs = reinterpret_cast<device const float *>(b) + base.b + n + col;
        auto dst = reinterpret_cast<device float *>(out) + (size_t(group.z) * p.m + m + row) * p.n + n + col;
        for (uint k = 0; k < p.k; k += 8) {
            simdgroup_float8x8 right[2];
            for (uint j = 0; j < 2; ++j) simdgroup_load(right[j], rhs + size_t(k) * p.b_row + j * 8, p.b_row);
            for (uint i = 0; i < 2; ++i) {
                simdgroup_float8x8 left;
                simdgroup_load(left, lhs + size_t(i * 8) * p.a_row + k, p.a_row);
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], left, right[j], sum[i][j]);
                }
            }
        }
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 2; ++j) simdgroup_store(sum[i][j], dst + size_t(i * 8) * p.n + j * 8, p.n);
        }
        return;
    }
    for (uint k = 0; k < p.k; k += tile) {
        for (uint i = tid; i < tile * tile; i += 128) {
            uint r = i / tile, c = i % tile;
            size_t ai = base.a + size_t(m + r) * p.a_row + size_t(k + c) * p.a_col;
            size_t bi = base.b + size_t(k + r) * p.b_row + size_t(n + c) * p.b_col;
            x[r * stride + c] = m + r < p.m && k + c < p.k ? read_value(a, ai, p.a_bytes, p.a_bf16) : 0;
            y[r * stride + c] = n + c < p.n && k + r < p.k ? read_value(b, bi, p.b_bytes, p.b_bf16) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 0; d < tile; d += 8) {
            simdgroup_float8x8 right[2];
            for (uint j = 0; j < 2; ++j) simdgroup_load(right[j], y + d * stride + col + j * 8, stride);
            for (uint i = 0; i < 2; ++i) {
                simdgroup_float8x8 left;
                simdgroup_load(left, x + (row + i * 8) * stride + d, stride);
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(sum[i][j], left, right[j], sum[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(sum[i][j], x + (row + i * 8) * stride + col + j * 8, stride);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < tile * tile; i += 128) {
        uint r = i / tile, c = i % tile;
        if (m + r < p.m && n + c < p.n) {
            size_t index = (size_t(group.z) * p.m + m + r) * p.n + n + c;
            store_value(out, index, x[r * stride + c], p.out_bytes, p.out_bf16);
        }
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_matmul);

typedef struct {
    size_t batches, m, n, k, rank;
    const size_t *batch_shape, *a_batch_strides, *b_batch_strides;
    size_t a_row_stride, a_col_stride, b_row_stride, b_col_stride;
    uint32_t a_dtype, b_dtype, out_dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    size_t a, b, batch_a, batch_b, batches = 1;
    const size_t a_shape[] = {p->m, p->k}, b_shape[] = {p->k, p->n};
    const size_t a_strides[] = {p->a_row_stride, p->a_col_stride};
    const size_t b_strides[] = {p->b_row_stride, p->b_col_stride};
    if (p->rank > 8 || p->m > UINT32_MAX || p->n > UINT32_MAX / 4 - 31 || p->k > UINT32_MAX - 31 ||
        !redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) || !redwood_float(p->out_dtype) ||
        p->a_row_stride > UINT32_MAX || p->a_col_stride > UINT32_MAX ||
        p->b_row_stride > UINT32_MAX || p->b_col_stride > UINT32_MAX ||
        !redwood_span(2, a_shape, a_strides, &a) || !redwood_span(2, b_shape, b_strides, &b) ||
        !redwood_span(p->rank, p->batch_shape, p->a_batch_strides, &batch_a) ||
        !redwood_span(p->rank, p->batch_shape, p->b_batch_strides, &batch_b)) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < p->rank; ++i) {
        if (p->batch_shape[i] > UINT32_MAX || p->a_batch_strides[i] > UINT32_MAX ||
            p->b_batch_strides[i] > UINT32_MAX || batches * p->batch_shape[i] > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        batches *= p->batch_shape[i];
    }
    if (batches != p->batches || (batches && p->m * p->n > SIZE_MAX / 4 / batches) ||
        a > SIZE_MAX / 4 || b > SIZE_MAX / 4 ||
        batch_a > SIZE_MAX / 4 - a || batch_b > SIZE_MAX / 4 - b) {
        return REDWOOD_ERROR;
    }
    size_t count = batches * p->m * p->n;
    inputs[0] = count && a ? (a + batch_a - 1) * redwood_itemsize(p->a_dtype) : 0;
    inputs[1] = count && b ? (b + batch_b - 1) * redwood_itemsize(p->b_dtype) : 0;
    outputs[0] = count * redwood_itemsize(p->out_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_matmul(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    Matrix matrix = {
        .m = p->m, .n = p->n, .k = p->k, .rank = p->rank,
        .a_row = p->a_row_stride, .a_col = p->a_col_stride,
        .b_row = p->b_row_stride, .b_col = p->b_col_stride,
        .a_bytes = redwood_itemsize(p->a_dtype), .b_bytes = redwood_itemsize(p->b_dtype),
        .out_bytes = redwood_itemsize(p->out_dtype), .a_bf16 = p->a_dtype == REDWOOD_BF16,
        .b_bf16 = p->b_dtype == REDWOOD_BF16, .out_bf16 = p->out_dtype == REDWOOD_BF16
    };
    for (size_t i = 0; i < p->rank; ++i) {
        matrix.shape[i] = p->batch_shape[i];
        matrix.a_batch[i] = p->a_batch_strides[i];
        matrix.b_batch[i] = p->b_batch_strides[i];
    }
    const RedwoodMetalBinding bindings[] = {
        {p->k ? inputs[0] : outputs[0], 0}, {p->k ? inputs[1] : outputs[0], 0},
        {outputs[0], 0}, {&matrix, sizeof(matrix)}
    };
    // One output row leaves almost all of a square matrix tile unused.
    if (p->rank == 0 && p->m == 1 && p->n >= 65536 && p->k && p->k <= 256 &&
        p->a_col_stride == 1 && p->b_col_stride == 1 && p->b_row_stride == p->n &&
        p->n <= UINT32_MAX / p->k && p->a_dtype == REDWOOD_FP32 &&
        p->b_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32) {
        const RedwoodMetalGrid row = {{p->n, 1, 1}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_matmul, "row_product", bindings, row);
    }
    // Flatten contiguous batches when every row uses the same right matrix.
    size_t rows = p->batches * p->m;
    if (matrix.a_bf16 && matrix.b_bf16 && matrix.out_bf16 && p->k == 16 &&
        p->n && !(p->n % 128) && rows && !(rows % 8) && p->n <= UINT32_MAX / 16 &&
        rows <= UINT32_MAX / p->n && p->a_row_stride == 16 && p->b_row_stride == p->n &&
        p->a_col_stride == 1 && p->b_col_stride == 1 &&
        (!p->rank || (p->rank == 1 && !p->b_batch_strides[0] && p->a_batch_strides[0] == p->m * 16))) {
        const RedwoodMetalGrid short_grid = {{p->n, rows / 8, 1}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_matmul, "short_product", bindings, short_grid);
    }
    // With many outputs, reusing inputs across the tile outweighs its padding.
    if (p->m <= 8 && p->n <= 16 && p->batches * p->m * p->n <= 1024 &&
        p->k >= 256 && p->k <= UINT32_MAX - 255) {
        const RedwoodMetalGrid small = {{p->n * 256, p->m, p->batches}, {256, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_matmul, "dot_product", bindings, small);
    }
    const RedwoodMetalGrid grid = {
        {((p->n + 31) / 32) * 128, (p->m + 31) / 32, p->batches}, {128, 1, 1}
    };
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_matmul, "matmul", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_matmul_rdl(void) {
    return "from redwood.rdl import Matmul, Tensor\n"
           "from redwood.compiler.kernels.bindings import _matmul, _contiguous_strides\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Matmul(a, b),)\n"
           "def bind(context):\n"
           "    if any(x.dtype not in ('bf16', 'fp16', 'fp32') for x in (*context.inputs.values(), *context.outputs)):\n"
           "        raise ValueError('Metal Matmul requires floating matrices')\n"
           "    out = context.outputs[0]\n"
           "    if out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('Metal Matmul requires contiguous output')\n"
           "    params = _matmul(context)\n"
           "    if params['rank'] > 8:\n"
           "        raise ValueError('Metal Matmul supports at most eight batch axes')\n"
           "    return {k: v for k, v in params.items() if '_storage_' not in k}\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_matmul_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(Parameters, batches), NULL},
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"batch_shape", "size_t", offsetof(Parameters, batch_shape), "rank"},
        {"a_batch_strides", "size_t", offsetof(Parameters, a_batch_strides), "rank"},
        {"b_batch_strides", "size_t", offsetof(Parameters, b_batch_strides), "rank"},
        {"a_row_stride", "size_t", offsetof(Parameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(Parameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(Parameters, b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(Parameters, out_dtype), NULL},
    };
    static const size_t inputs[] = {4, 4};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_matmul_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
