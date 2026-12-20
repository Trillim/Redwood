#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t m, n, k;
} Parameters;

#if defined(__METAL_VERSION__)

// Keep all fragment indices static so Metal can keep accumulators in registers.
#define FOUR(F) F(0) F(1) F(2) F(3)
#define ROW(F, i) F(i, 0) F(i, 1) F(i, 2) F(i, 3)
#define TILE(F) ROW(F, 0) ROW(F, 1) ROW(F, 2) ROW(F, 3)

kernel void values(device const bfloat4 *x [[buffer(0)]], device const bfloat4 *v [[buffer(1)]],
                   device bfloat2 *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                   uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                   ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint n = p.n, ic = p.k;
    uint row = tile.x * 64, col = tile.y * 64;
    threadgroup bfloat4 left[2][512], right[2][512];
    simdgroup_float8x8 sum[4][4];
#define INIT(i, j) sum[i][j] = simdgroup_float8x8(0);
    TILE(INIT)
#undef INIT
    for (uint g = 0; g < ic / 32; g++) {
        uint a = (row + tid / 2) * (ic / 4) + g * 8 + (tid % 2) * 4;
        uint b = (g * 32 + tid / 4) * (n / 4) + col / 4 + (tid % 4) * 4;
#define COPY(i)                                                                                                   \
    left[g % 2][tid * 4 + i] = x[a + i];                                                                          \
    right[g % 2][tid * 4 + i] = v[b + i];
        FOUR(COPY)
#undef COPY
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto l = (threadgroup bfloat *)left[g % 2] + sg / 2 * 1024;
        auto h = (threadgroup bfloat *)right[g % 2] + sg % 2 * 32;
#pragma unroll
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_matrix<bfloat, 8, 8> a[4], b[4];
#define LOAD(i)                                                                                                   \
    simdgroup_load(a[i], l + i * 256 + k, 32);                                                                    \
    simdgroup_load(b[i], h + k * 64 + i * 8, 64);
            FOUR(LOAD)
#undef LOAD
#define MAC(i, j) simdgroup_multiply_accumulate(sum[i][j], a[i], b[j], sum[i][j]);
            TILE(MAC)
#undef MAC
        }
    }
    row += sg / 2 * 32;
    col += sg % 2 * 32;
    uint r = row + ((lane & 16) >> 2) + ((lane >> 1) & 3), c = col + ((lane & 8) >> 1) + ((lane & 1) << 1);
#define WRITE(i, j)                                                                                               \
    {                                                                                                             \
        auto z = sum[i][j].thread_elements();                                                                     \
        out[((r + i * 8) * n + c + j * 8) / 2] = bfloat2(float2(z[0], z[1]));                                     \
    }
    TILE(WRITE)
#undef WRITE
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_matmul_bf16_tiled);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->m || !p->n || !p->k || p->m % 64 || p->n % 64 || p->k % 32 || p->m > 32768 || p->n > 32768 ||
        p->k > 32768) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->m * p->k * 2;
    inputs[1] = p->k * p->n * 2;
    outputs[0] = p->m * p->n * 2;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_matmul_bf16_tiled(void *const *outputs, const void *const *inputs,
                                                             void *scratch, const void *parameters,
                                                             const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->m * 2, p->n / 64, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_matmul_bf16_tiled, "values", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_matmul_bf16_tiled_rdl(void) {
    return "from redwood.rdl import Tensor, Matmul\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, v: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Matmul(x, v),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x, v = (ctx.inputs[i] for i in ('x', 'v'))\n"
           "    for t in (x, v, ctx.outputs[0]):\n"
           "        if t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous BF16')\n"
           "    if len(x.shape) != 2 or len(v.shape) != 2:\n"
           "        raise ValueError('requires two matrices')\n"
           "    m, k = (i.value for i in x.shape)\n"
           "    z, n = (i.value for i in v.shape)\n"
           "    if not all((m, n, k)) or m % 64 or n % 64 or k % 32 or k != z or max(m, n, k) > 32768:\n"
           "        raise ValueError('requires complete tiles')\n"
           "    return dict(m=m, n=n, k=k)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_matmul_bf16_tiled_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
    };
    static const size_t inputs[] = {8, 8}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  2,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_matmul_bf16_tiled_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
