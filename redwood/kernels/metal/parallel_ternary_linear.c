typedef struct {
    unsigned int rows, width, a, b, c;
} Projections;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline ushort pack_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline float4 read_four(device const ushort *data) {
    return as_type<float4>(uint4(*reinterpret_cast<device const packed_ushort4 *>(data)) << 16);
}

// Translate the two-bit symbols into half-precision +2, 0, -2 before normalization.
static inline float4 unpack(uint word, uint shift) {
    word ^= 0x55555555;
    uint even = (word << (14 - shift)) & 0xc000c000;
    uint odd = (word << (6 - shift)) & 0xc000c000;
    return float4(half4(as_type<half2>(even), as_type<half2>(odd)).xzyw * -0.5h);
}

static void vector_tile(
    device const ushort *x, device const uchar4 *weight, device const ushort *scales,
    device ushort *y, uint width, uint groups, uint first, uint columns, uint tid,
    threadgroup float4 &lower
) {
    if (width % 128) {
        for (uint n = first + tid / 32; n < min(columns, first + 4); n += 2) {
            float sum = 0;
            for (uint k = tid % 32; k < width; k += 32) {
                size_t block = size_t(n) * groups + k / 128;
                uint bits = reinterpret_cast<device const uchar *>(weight)[block * 32 + k % 32];
                uint code = (bits >> (6 - (k / 32 % 4) * 2)) & 3;
                float scale = as_type<float>(uint(scales[block]) << 16);
                float value = as_type<float>(uint(x[k]) << 16);
                sum += value * (code == 3 ? NAN : float(code) - 1.0f) * scale;
            }
            sum = simd_sum(sum);
            if (tid % 32 == 0) y[n] = pack_bf16(sum);
        }
        return;
    }

    // One byte holds four channels spaced 32 apart. Reuse the inputs for four rows.
    float4 sums(0);
    uint4 invalid(0);
    for (uint part = tid; part < width / 16; part += 64) {
        auto src = x + (part / 8) * 128 + (part % 8) * 4;
        float4 a = read_four(src), b = read_four(src + 32);
        float4 c = read_four(src + 64), d = read_four(src + 96);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            size_t base = size_t(min(first + j, columns - 1)) * groups;
            uint word = as_type<uint>(weight[base * 8 + part]);
            invalid[j] |= word & (word >> 1);
            float sum = dot(a, unpack(word, 6)) + dot(b, unpack(word, 4))
                      + dot(c, unpack(word, 2)) + dot(d, unpack(word, 0));
            sums[j] += sum * as_type<float>(uint(scales[base + part / 8]) << 16);
        }
    }
    sums = simd_sum(select(sums, float4(NAN), (invalid & 0x55555555) != 0));
    if (tid == 0) lower = sums;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 32) {
        sums += lower;
        for (uint j = 0; j < 4 && first + j < columns; ++j) y[first + j] = pack_bf16(sums[j]);
    }
}

#if __METAL_VERSION__ >= 310
using Element = bfloat;
#else
using Element = float;
#endif

static inline void stage(threadgroup Element *dst, ushort4 values) {
#if __METAL_VERSION__ >= 310
    *reinterpret_cast<threadgroup ushort4 *>(dst) = values;
#else
    *reinterpret_cast<threadgroup float4 *>(dst) = as_type<float4>(uint4(values) << 16);
#endif
}

template<bool aligned>
static void matrix_tile(
    device const ushort *x, device const uchar4 *weight, device const ushort *scales,
    device ushort *y, constant Projections &p, uint groups, uint row, uint col,
    uint columns, uint tid, uint sg, uint lane, threadgroup Element *a, threadgroup Element *b
) {
    uint line = tid / 2, offset = (tid % 2) * 16;
    uint src = min(row + line, p.rows - 1), dst = min(col + line, columns - 1);
    uint tm = sg / 2 * 32, tn = sg % 2 * 32;
    simdgroup_float8x8 sums[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) sums[i][j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.width; k += 32) {
        size_t block = size_t(dst) * groups + k / 128;
        ushort4 scale(scales[block]);
        #pragma clang loop unroll(full)
        for (uint d = offset; d < offset + 16; d += 4) {
            ushort4 values(0);
            size_t index = size_t(src) * p.width + k + d;
            if (aligned || k + d + 4 <= p.width) {
                values = *reinterpret_cast<device const packed_ushort4 *>(x + index);
            } else {
                for (uint j = 0; j < 4; ++j) {
                    if (k + d + j < p.width) values[j] = x[index + j];
                }
            }
            uchar4 bits = weight[block * 8 + d / 4];
            ushort4 codes = ushort4((bits >> (6 - (k / 32 % 4) * 2)) & 3);
            ushort4 w = select(scale, scale ^ 0x8000, codes == 0);
            w = select(w, ushort4(0), codes == 1);
            w = select(w, ushort4(0x7fc0), codes == 3);
            if (!aligned && k + d + 4 > p.width) {
                w = select(w, ushort4(0), k + d + uint4(0, 1, 2, 3) >= p.width);
            }
            stage(a + line * 32 + d, values);
            stage(b + line * 32 + d, w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 32; d += 8) {
            simdgroup_matrix<Element, 8, 8> weights[4];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(weights[j], b + (tn + j * 8) * 32 + d, 32, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_matrix<Element, 8, 8> input;
                simdgroup_load(input, a + (tm + i * 8) * 32 + d, 32);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(sums[i][j], input, weights[j], sums[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Each SIMD lane holds two adjacent columns in every 8 x 8 fragment.
    row += tm + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += tn + ((lane & 8) >> 1) + ((lane & 1) << 1);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            uint m = row + i * 8, n = col + j * 8;
            if (m < p.rows && n < columns) {
                thread auto &values = sums[i][j].thread_elements();
                size_t dst = size_t(m) * columns + n;
                y[dst] = pack_bf16(values[0]);
                if (n + 1 < columns) y[dst + 1] = pack_bf16(values[1]);
            }
        }
    }
}

template<bool matrix>
kernel void project(
    device const ushort *x [[buffer(0)]],
    device const uchar4 *a [[buffer(1)]], device const uchar4 *b [[buffer(2)]],
    device const uchar4 *c [[buffer(3)]], device ushort *ya [[buffer(4)]],
    device ushort *yb [[buffer(5)]], device ushort *yc [[buffer(6)]],
    constant Projections &p [[buffer(7)]], uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint width = matrix ? 64 : 4;
    uint end_a = (p.a + width - 1) / width, end_b = end_a + (p.b + width - 1) / width;
    bool first = tile.x < end_a, last = tile.x >= end_b;
    uint columns = first ? p.a : last ? p.c : p.b;
    uint col = (tile.x - (first ? 0 : last ? end_b : end_a)) * width;
    auto weight = first ? a : last ? c : b;
    auto y = first ? ya : last ? yc : yb;
    uint groups = (p.width + 127) / 128;
    auto scales = reinterpret_cast<device const ushort *>(weight + size_t(columns) * groups * 8);
    if (matrix) {
        alignas(16) threadgroup Element left[64 * 32], right[64 * 32];
        if (p.width % 32 == 0) {
            matrix_tile<true>(x, weight, scales, y, p, groups, tile.y * 64, col, columns,
                              tid, sg, lane, left, right);
        } else {
            matrix_tile<false>(x, weight, scales, y, p, groups, tile.y * 64, col, columns,
                               tid, sg, lane, left, right);
        }
    } else {
        threadgroup float4 lower;
        vector_tile(x + size_t(tile.y) * p.width, weight, scales, y + size_t(tile.y) * columns,
                    p.width, groups, col, columns, tid, lower);
    }
}

template [[host_name("vector_proj")]] kernel decltype(project<false>) project<false>;
template [[host_name("matrix_proj")]] kernel decltype(project<true>) project<true>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_parallel_ternary_linear);
REDWOOD_METAL_LIBRARY(redwood_metal_parallel_ternary_linear_v31);

static size_t tiles(const Projections *p, size_t width) {
    return (p->a + width - 1) / width + (p->b + width - 1) / width + (p->c + width - 1) / width;
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Projections *p = parameters;
    const size_t columns[] = {p->a, p->b, p->c};
    if (!p->width || p->width > UINT32_MAX - 127 || p->rows > UINT32_MAX - 63 ||
        tiles(p, 4) > UINT32_MAX / 64 ||
        !redwood_packed_payload_size(p->rows, p->width, REDWOOD_BF16, inputs)) return REDWOOD_ERROR;
    for (size_t i = 0; i < 3; ++i) {
        if (!columns[i] ||
            !redwood_packed_payload_size(columns[i], p->width, REDWOOD_GRP_TERNARY, inputs + i + 1) ||
            !redwood_packed_payload_size(p->rows, columns[i], REDWOOD_BF16, outputs + i)) return REDWOOD_ERROR;
    }
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_parallel_ternary_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Projections *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0}, {p, sizeof(*p)}
    };
    size_t threads = p->rows < 8 ? 64 : 128;
    size_t groups = tiles(p, p->rows < 8 ? 4 : 64);
    const RedwoodMetalGrid grid = {
        {groups * threads, p->rows < 8 ? p->rows : (p->rows + 63) / 64, 1}, {threads, 1, 1}
    };
    if (p->rows >= 8) {
        if (__builtin_available(macOS 14.0, *)) {
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_ternary_linear_v31,
                                          "matrix_proj", bindings, grid);
        }
    }
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_ternary_linear,
                                  p->rows < 8 ? "vector_proj" : "matrix_proj", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_parallel_ternary_linear_rdl(void) {
    return "from redwood.rdl import Cast, Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _storage_shape\n"
           "def pattern(x: Tensor, a: Tensor, b: Tensor, c: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Cast(Linear(x, a), 'bf16'), Cast(Linear(x, b), 'bf16'), Cast(Linear(x, c), 'bf16')\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if not x.shape or x.dtype != 'bf16' or not x.shape[-1].value:\n"
           "        raise ValueError('requires BF16 activations with fixed positive width')\n"
           "    for v in (*ctx.inputs.values(), *ctx.outputs):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous tensors')\n"
           "    params = dict(rows=_product(x.shape[:-1]), width=x.shape[-1])\n"
           "    for name, out in zip(('a', 'b', 'c'), ctx.outputs, strict=True):\n"
           "        w = ctx.inputs[name]\n"
           "        if w.dtype != 'grp_ternary' or len(w.shape) != 2 or _storage_shape(w) != w.shape:\n"
           "            raise ValueError('requires complete grouped ternary weights')\n"
           "        if not w.shape[0].value or w.shape[1] != x.shape[-1] or out.dtype != 'bf16' or out.shape != x.shape[:-1] + w.shape[:1]:\n"
           "            raise ValueError('invalid projection dimensions or dtype')\n"
           "        params[name] = w.shape[0]\n"
           "    return params\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_parallel_ternary_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Projections, rows), NULL},
        {"width", "uint32_t", offsetof(Projections, width), NULL},
        {"a", "uint32_t", offsetof(Projections, a), NULL},
        {"b", "uint32_t", offsetof(Projections, b), NULL},
        {"c", "uint32_t", offsetof(Projections, c), NULL}
    };
    static const size_t inputs[] = {2, 4, 4, 4}, outputs[] = {2, 2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Projections), REDWOOD_ALIGNOF(Projections), 5, fields, 4, 3,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_parallel_ternary_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
