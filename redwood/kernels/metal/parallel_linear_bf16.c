typedef struct {
    unsigned int rows, width, a, b, c, biases;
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

static inline ushort finish(float value, device const ushort *bias, uint col) {
    ushort product = pack_bf16(value);
    if (!bias) return product;
    float rounded = as_type<float>(uint(product) << 16);
    return pack_bf16(rounded + as_type<float>(uint(bias[col]) << 16));
}

static inline float4 read_four(device const ushort *data) {
    return as_type<float4>(uint4(*reinterpret_cast<device const packed_ushort4 *>(data)) << 16);
}

static inline void stage(threadgroup bfloat *dest, device const ushort *src) {
    *reinterpret_cast<threadgroup ushort4 *>(dest) =
        ushort4(*reinterpret_cast<device const packed_ushort4 *>(src));
}

template<bool matrix, uint group_size = 0, uint count = 1, uint depth = 16, uint rows = 64, uint columns = 32>
kernel void project(
    device const ushort *x [[buffer(0)]],
    device const ushort *a [[buffer(1)]], device const ushort *b [[buffer(2)]],
    device const ushort *c [[buffer(3)]], device ushort *ya [[buffer(4)]],
    device ushort *yb [[buffer(5)]], device ushort *yc [[buffer(6)]],
    constant Projections &p [[buffer(7)]],
    device const ushort *ba [[buffer(8)]], device const ushort *bb [[buffer(9)]],
    device const ushort *bc [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr bool split = group_size > 0;
    // The entire threadgroup projects into one of three independent destinations.
    uint col = group.x * (matrix ? columns : split ? 1 : 4);
    bool first = col < p.a, last = col >= p.a + p.b;
    auto w = first ? a : last ? c : b;
    auto y = first ? ya : last ? yc : yb;
    auto bias = p.biases > (first ? 0u : last ? 2u : 1u) ? (first ? ba : last ? bc : bb) : nullptr;
    uint n = first ? p.a : last ? p.c : p.b;
    col -= first ? 0 : last ? p.a + p.b : p.a;
    if (matrix) {
        constexpr uint loaders = 128 / rows, weight_loaders = 128 / columns;
        uint row = group.y * rows;
        uint r = simd / 2 * (rows / 2), s = simd % 2 * (columns / 2);
        alignas(16) threadgroup bfloat a_tiles[2][rows * depth], b_tiles[2][columns * depth];
        simdgroup_float8x8 sums[rows / 16][columns / 16];
        for (uint i = 0; i < rows / 16; ++i) {
            for (uint j = 0; j < columns / 16; ++j) sums[i][j] = simdgroup_float8x8(0);
        }
        // Alternate tiles so staging can overlap the previous multiply.
        for (uint k = 0; k < p.width; k += depth) {
            auto left = a_tiles[k / depth % 2];
            auto right = b_tiles[k / depth % 2];
            uint m = min(row + tid / loaders, p.rows - 1);
            uint a_start = tid % loaders * (depth / loaders);
            #pragma clang loop unroll(full)
            for (uint d = a_start; d < a_start + depth / loaders; d += 4) {
                stage(left + tid / loaders * depth + d, x + size_t(m) * p.width + k + d);
            }
            uint n_col = col + tid / weight_loaders;
            uint b_start = tid % weight_loaders * (depth / weight_loaders);
            #pragma clang loop unroll(full)
            for (uint d = b_start; d < b_start + depth / weight_loaders; d += 4) {
                stage(right + tid / weight_loaders * depth + d, w + size_t(n_col) * p.width + k + d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < depth; d += 8) {
                simdgroup_matrix<bfloat, 8, 8> v[columns / 16];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < columns / 16; ++j) {
                    simdgroup_load(v[j], right + (s + j * 8) * depth + d, depth, ulong2(0), true);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < rows / 16; ++i) {
                    simdgroup_matrix<bfloat, 8, 8> u;
                    simdgroup_load(u, left + (r + i * 8) * depth + d, depth);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < columns / 16; ++j) {
                        simdgroup_multiply_accumulate(sums[i][j], u, v[j], sums[i][j]);
                    }
                }
            }
        }
        // Each lane holds two neighboring columns of an 8 x 8 fragment.
        r += row + ((lane & 16) >> 2) + ((lane >> 1) & 3);
        s += col + ((lane & 8) >> 1) + ((lane & 1) << 1);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < rows / 16; ++i) {
            if (r + i * 8 >= p.rows) continue;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < columns / 16; ++j) {
                uint column = s + j * 8;
                size_t index = size_t(r + i * 8) * n + column;
                y[index] = finish(sums[i][j].thread_elements()[0], bias, column);
                y[index + 1] = finish(sums[i][j].thread_elements()[1], bias, column + 1);
            }
        }
        return;
    }
    if (!split) col += simd;
    x += size_t(group.y) * p.width;
    w += size_t(col) * p.width;
    uint step = split ? group_size * 4 : 128;
    float sum[count] = {};
    #pragma clang loop unroll_count(4)
    for (uint k = (split ? tid : lane) * 4; k < p.width; k += step) {
        float4 v = read_four(w + k);
        for (uint r = 0; r < count; ++r) sum[r] += dot(read_four(x + size_t(r) * p.width + k), v);
    }
    for (uint r = 0; r < count; ++r) sum[r] = simd_sum(sum[r]);
    if (split) {
        threadgroup float partial[count][4];
        if (lane == 0) {
            for (uint r = 0; r < count; ++r) partial[r][simd] = sum[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd != 0) return;
        for (uint r = 0; r < count; ++r) {
            sum[r] = simd_sum(lane < group_size / 32 ? partial[r][lane] : 0.0f);
        }
    }
    if (lane == 0) {
        for (uint r = 0; r < count; ++r) y[size_t(group.y + r) * n + col] = finish(sum[r], bias, col);
    }
}

template [[host_name("vector_proj")]] kernel decltype(project<false>) project<false>;
template [[host_name("split_proj64_1")]] kernel decltype(project<false, 64, 1>) project<false, 64, 1>;
template [[host_name("split_proj64_2")]] kernel decltype(project<false, 64, 2>) project<false, 64, 2>;
template [[host_name("split_proj64_3")]] kernel decltype(project<false, 64, 3>) project<false, 64, 3>;
template [[host_name("split_proj64_4")]] kernel decltype(project<false, 64, 4>) project<false, 64, 4>;
template [[host_name("split_proj128_1")]] kernel decltype(project<false, 128, 1>) project<false, 128, 1>;
template [[host_name("split_proj128_2")]] kernel decltype(project<false, 128, 2>) project<false, 128, 2>;
template [[host_name("split_proj128_3")]] kernel decltype(project<false, 128, 3>) project<false, 128, 3>;
template [[host_name("split_proj128_4")]] kernel decltype(project<false, 128, 4>) project<false, 128, 4>;
template [[host_name("matrix_proj")]] kernel decltype(project<true>) project<true>;
template [[host_name("matrix_small")]] kernel decltype(project<true, 0, 1, 32, 32>) project<true, 0, 1, 32, 32>;
template [[host_name("matrix_wide")]]
kernel decltype(project<true, 0, 1, 32, 64, 64>) project<true, 0, 1, 32, 64, 64>;
template [[host_name("matrix_deep")]] kernel decltype(project<true, 0, 1, 32>) project<true, 0, 1, 32>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_parallel_linear_bf16);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Projections *p = parameters;
    const size_t columns[] = {p->a, p->b, p->c};
    if (p->biases > 3 || !p->width || p->width % 16 || p->width > UINT32_MAX - 512 ||
        columns[0] + columns[1] + columns[2] > UINT32_MAX / 128 ||
        p->rows > SIZE_MAX / 2 / p->width) return REDWOOD_ERROR;
    inputs[0] = (size_t)p->rows * p->width * 2;
    for (size_t i = 0; i < 3; ++i) {
        if (!columns[i] || columns[i] % 32) return REDWOOD_ERROR;
        inputs[i + 1] = columns[i] * p->width * 2;
        inputs[i + 4] = i < p->biases ? columns[i] * 2 : inputs[0];
        outputs[i] = columns[i] * p->rows * 2;
    }
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_parallel_linear_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Projections *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {outputs[2], 0}, {p, sizeof(*p)},
        {inputs[4], 0}, {inputs[5], 0}, {inputs[6], 0}
    };
    size_t columns = p->a + p->b + p->c;
    if (p->rows > 4) {
        RedwoodMetalGrid grid = {{columns * 4, ((size_t)p->rows + 63) / 64, 1}, {128, 1, 1}};
        const char *name = p->width % 32 ? "matrix_proj" : "matrix_deep";
        if (p->width % 32 == 0 && grid.threads[0] * grid.threads[1] <= 1024 * 128) {
            name = "matrix_small";
            grid.threads[1] = ((size_t)p->rows + 31) / 32;
        } else if (p->width % 32 == 0 && p->rows >= 16384 &&
                   grid.threads[0] * grid.threads[1] >= 32768 * 128 &&
                   p->a % 64 == 0 && p->b % 64 == 0 && p->c % 64 == 0) {
            name = "matrix_wide";
            grid.threads[0] = columns / 64 * 128;
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_linear_bf16, name, bindings, grid);
    }
    if (p->width >= 2048) {
        size_t threads = p->width >= 4096 ? 128 : 64;
        const RedwoodMetalGrid grid = {{columns * threads, 1, 1}, {threads, 1, 1}};
        const char *names[2][4] = {
            {"split_proj64_1", "split_proj64_2", "split_proj64_3", "split_proj64_4"},
            {"split_proj128_1", "split_proj128_2", "split_proj128_3", "split_proj128_4"}
        };
        const char *name = names[threads == 128][p->rows - 1];
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_linear_bf16, name, bindings, grid);
    }
    const RedwoodMetalGrid grid = {{columns * 32, p->rows, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_linear_bf16, "vector_proj", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_parallel_linear_bf16_rdl(void) {
    return "from redwood.rdl import Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor, a: Tensor, b: Tensor, c: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a), Linear(x, b), Linear(x, c)\n"
           "def one_bias(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b), Linear(x, c)\n"
           "def two_biases(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b, bias=bb), Linear(x, c)\n"
           "def biased(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor, bc: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b, bias=bb), Linear(x, c, bias=bc)\n"
           "operands = ('x', 'a', 'b', 'c')\n"
           "physical_inputs = (*operands, 'x', 'x', 'x')\n"
           "# The matcher permutes sibling projections, so biased outputs can come first.\n"
           "pattern_variants = {one_bias: (*operands, 'ba', 'x', 'x'),\n"
           "                    two_biases: (*operands, 'ba', 'bb', 'x'),\n"
           "                    biased: (*operands, 'ba', 'bb', 'bc')}\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if not x.shape or not x.shape[-1].value or x.shape[-1].value % 16:\n"
           "        raise ValueError('requires aligned input depth')\n"
           "    for v in (*ctx.inputs.values(), *ctx.outputs):\n"
           "        if v.dtype != 'bf16' or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('requires contiguous BF16 operands')\n"
           "    params = dict(rows=_product(x.shape[:-1]), width=x.shape[-1], biases=len(ctx.inputs) - 4)\n"
           "    for name, out in zip(('a', 'b', 'c'), ctx.outputs, strict=True):\n"
           "        w = ctx.inputs[name]\n"
           "        if len(w.shape) != 2 or w.shape[1] != x.shape[-1] or not w.shape[0].value or w.shape[0].value % 32:\n"
           "            raise ValueError('requires aligned weights')\n"
           "        if out.shape != x.shape[:-1] + w.shape[:1]:\n"
           "            raise ValueError('invalid projection output')\n"
           "        if 'b' + name in ctx.inputs and ctx.inputs['b' + name].shape != w.shape[:1]:\n"
           "            raise ValueError('requires a bias vector per projection')\n"
           "        params[name] = w.shape[0]\n"
           "    return params\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_parallel_linear_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Projections, rows), NULL},
        {"width", "uint32_t", offsetof(Projections, width), NULL},
        {"a", "uint32_t", offsetof(Projections, a), NULL},
        {"b", "uint32_t", offsetof(Projections, b), NULL},
        {"c", "uint32_t", offsetof(Projections, c), NULL},
        {"biases", "uint32_t", offsetof(Projections, biases), NULL}
    };
    static const size_t inputs[] = {2, 2, 2, 2, 2, 2, 2}, outputs[] = {2, 2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Projections), REDWOOD_ALIGNOF(Projections), sizeof(fields) / sizeof(fields[0]),
        fields, 7, 3, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_parallel_linear_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
