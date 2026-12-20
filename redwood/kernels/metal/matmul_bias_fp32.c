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

kernel void dense(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                  device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
                  constant Parameters &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
                  ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]],
                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint m = p.m, n = p.n, k = p.k, base = (tile.y * 2 + tile.x % 2) * 64, off = tile.x / 2 * 64;
    if (base >= m) {
        return;
    }
    uint row = base + sg / 2 * 32, col = off + sg % 2 * 32;
    threadgroup float4 a_tiles[2][512], b_tiles[2][512];
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    simdgroup_float8x8 sum[4][4];
#define INIT(i, j) sum[i][j] = simdgroup_float8x8(0);
    TILE(INIT)
#undef INIT
    for (uint g = 0; g < k / 32; g++) {
        uint u = tid / 2, v = tid % 2 * 4;
        uint xi = min(base + u, m - 1) * (k / 4) + g * 8 + v, wi = (off + u) * (k / 4) + g * 8 + v;
#define COPY(i)                                                                                                   \
    a_tiles[g % 2][u * 8 + v + i] = reinterpret_cast<device const float4 *>(x)[xi + i];                           \
    b_tiles[g % 2][u * 8 + v + i] = reinterpret_cast<device const float4 *>(weight)[wi + i];
        FOUR(COPY)
#undef COPY
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xa = reinterpret_cast<threadgroup float *>(a_tiles[g % 2]) + sg / 2 * 1024;
        auto wb = reinterpret_cast<threadgroup float *>(b_tiles[g % 2]) + sg % 2 * 1024;
#define LOAD(i)                                                                                                   \
    simdgroup_load(a[i], xa + i * 256 + s, 32);                                                                   \
    simdgroup_load(b[i], wb + i * 256 + s, 32, ulong2(0), true);
#define MAC(i, j) simdgroup_multiply_accumulate(sum[i][j], a[i], b[j], sum[i][j]);
#pragma unroll
        for (uint s = 0; s < 32; s += 8) {
            simdgroup_float8x8 a[4], b[4];
            FOUR(LOAD)
            TILE(MAC)
        }
#undef MAC
#undef LOAD
    }
#define STORE(i, j)                                                                                               \
    {                                                                                                             \
        uint u = row + i * 8 + r, v = col + j * 8 + c;                                                            \
        if (u < m) {                                                                                              \
            out[u * n + v] = sum[i][j].thread_elements()[0] + bias[v];                                            \
            out[u * n + v + 1] = sum[i][j].thread_elements()[1] + bias[v + 1];                                    \
        }                                                                                                         \
    }
    TILE(STORE)
#undef STORE
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_matmul_bias_fp32);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->m < 32 || p->m > 4096 || !p->n || p->n > 4096 || !p->k || p->k > 4096 || p->n % 64 || p->k % 32) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->m * p->k * 4;
    inputs[1] = p->n * p->k * 4;
    inputs[2] = p->n * 4;
    outputs[0] = p->m * p->n * 4;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_matmul_bias_fp32(void *const *outputs, const void *const *inputs,
                                                            void *scratch, const void *parameters,
                                                            const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    const RedwoodMetalBinding b[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->n * 4, (p->m + 127) / 128, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_matmul_bias_fp32, "dense", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_matmul_bias_fp32_rdl(void) {
    return "from redwood.rdl import Add, Matmul, Permute, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(bias, Matmul(x, Permute(weight, (1, 0)))),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x, w, b = (ctx.inputs[i] for i in ('x', 'weight', 'bias'))\n"
           "    for t in (x, w, b, ctx.outputs[0]):\n"
           "        if t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('contiguous FP32 required')\n"
           "    if len(x.shape) != 2 or len(w.shape) != 2 or b.shape != w.shape[:1] or x.shape[1] != w.shape[1]:\n"
           "        raise ValueError('matrix and vector bias required')\n"
           "    m, k = (i.value for i in x.shape)\n"
           "    n = w.shape[0].value\n"
           "    if not m or not n or not k or m < 32 or n % 64 or k % 32 or max(m, n, k) > 4096:\n"
           "        raise ValueError('expected fixed tiled dimensions')\n"
           "    return dict(m=m, n=n, k=k)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_matmul_bias_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
    };
    static const size_t inputs[] = {16, 16, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_matmul_bias_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
