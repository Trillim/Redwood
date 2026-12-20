#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t heads, channels, length, chunks;
} Parameters;

#if defined(__METAL_VERSION__)

// Keep all fragment indices static so Metal can keep accumulators in registers.
#define FOUR(F) F(0) F(1) F(2) F(3)
#define ROW(F, i) F(i, 0) F(i, 1) F(i, 2) F(i, 3)
#define TILE(F) ROW(F, 0) ROW(F, 1) ROW(F, 2) ROW(F, 3)

// Split the long spatial axis so a 64-channel head still exposes enough GPU work.
kernel void cross(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                  device float *partials [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                  uint3 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint channel = p.channels, length = p.length, chunks = p.chunks;
    uint row = tile.x * 32, col = tile.y * 32, start = tile.z % chunks * 256;
    uint head = tile.z / chunks, stop = min(start + 256, length);
    q += (head * channel + row) * length;
    k += (head * channel + col) * length;
    simdgroup_float8x8 sum[4][4];
#define INIT(i, j) sum[i][j] = simdgroup_float8x8(0);
    TILE(INIT)
#undef INIT
    for (uint s = start; s + 8 <= stop; s += 8) {
        simdgroup_float8x8 a[4], b[4];
#define LOAD(i)                                                                                                   \
    simdgroup_load(a[i], q + i * 8 * length + s, length);                                                         \
    simdgroup_load(b[i], k + i * 8 * length + s, length, ulong2(0), true);
        FOUR(LOAD)
#undef LOAD
#define MAC(i, j) simdgroup_multiply_accumulate(sum[i][j], a[i], b[j], sum[i][j]);
        TILE(MAC)
#undef MAC
    }
    if (stop % 8) {
        uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3), c = ((lane & 8) >> 1) + ((lane & 1) << 1);
#define TAIL(i, j)                                                                                                \
    {                                                                                                             \
        float4 v = *(device const float4 *)(q + (i * 8 + r) * length + stop - 4);                                 \
        auto y = k + (j * 8 + c) * length + stop - 4;                                                             \
        sum[i][j].thread_elements()[0] += dot(v, *(device const float4 *)y);                                      \
        sum[i][j].thread_elements()[1] += dot(v, *(device const float4 *)(y + length));                           \
    }
        TILE(TAIL)
#undef TAIL
    }
    partials += (tile.z * channel + row) * channel + col;
#define STORE(i, j) simdgroup_store(sum[i][j], partials + i * 8 * channel + j * 8, channel);
    TILE(STORE)
#undef STORE
}
kernel void combine(device const float4 *partials [[buffer(0)]], device float4 *y [[buffer(1)]],
                    constant Parameters &p [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    uint stride = p.channels * p.channels / 4;
    float4 sum = 0;
    for (uint i = 0; i < p.chunks; i++) {
        sum += partials[(pos.y * p.chunks + i) * stride + pos.x];
    }
    y[pos.y * stride + pos.x] = sum;
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_batched_matmul_transposed_fp32);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || p->heads > 16 || !p->channels || p->channels > 512 || p->channels % 32 || !p->length ||
        p->length > 32768 || p->length % 4 || p->chunks != (p->length + 255) / 256) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = p->heads * p->channels * p->length * 4;
    outputs[0] = p->heads * p->channels * p->channels * 4;
    *scratch = outputs[0] * p->chunks;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_batched_matmul_transposed_fp32(void *const *outputs,
                                                                          const void *const *inputs, void *scratch,
                                                                          const void *parameters,
                                                                          const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {inputs[1], 0}, {scratch, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->channels, p->channels / 32, p->heads * p->chunks}, {32, 1, 1}};
    RedwoodStatus status =
        REDWOOD_METAL_DISPATCH(context, redwood_metal_batched_matmul_transposed_fp32, "cross", b, g);
    if (status != REDWOOD_OK) {
        return status;
    }
    const RedwoodMetalBinding a[] = {{scratch, 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid t = {{p->channels * p->channels / 4, p->heads, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_batched_matmul_transposed_fp32, "combine", a, t);
}

REDWOOD_KERNEL const char *redwood_metal_batched_matmul_transposed_fp32_rdl(void) {
    return "from redwood.rdl import Tensor, Matmul, Permute\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Matmul(q, Permute(k, (0, 2, 1))),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k = (ctx.inputs[a] for a in ('q', 'k'))\n"
           "    for x in (q, k):\n"
           "        if x.dtype != 'fp32' or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous fp32')\n"
           "    h, c, n = (i.value for i in q.shape)\n"
           "    if k.shape != q.shape or not all((h, c, n)) or h > 16 or c > 512 or n > 32768 or c % 32 or n % 4:\n"
           "        raise ValueError('expected matching channel blocks')\n"
           "    return dict(heads=h, channels=c, length=n, chunks=(n + 255) // 256)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_batched_matmul_transposed_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"chunks", "size_t", offsetof(Parameters, chunks), NULL},
    };
    static const size_t inputs[] = {16, 16}, outputs[] = {16};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 2, 1, requirements, NULL, inputs, outputs, 16};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_batched_matmul_transposed_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
