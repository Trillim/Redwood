#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, width, outputs, gated, residual;
} Parameters;

#if defined(__METAL_VERSION__)

// Keep all fragment indices static so Metal can keep accumulators in registers.
#define FOUR(F) F(0) F(1) F(2) F(3)
#define ROW(F, i) F(i, 0) F(i, 1) F(i, 2) F(i, 3)
#define TILE(F) ROW(F, 0) ROW(F, 1) ROW(F, 2) ROW(F, 3)

// Each SIMD group owns 32 rows and 32 columns. Scale each weight once per 64 rows.
template<bool residual> kernel void
project(device const char4 *x [[buffer(0)]], device const char4 *w [[buffer(1)]],
        device const float *multipliers [[buffer(2)]], device bfloat2 *out [[buffer(3)]],
        constant Parameters &p [[buffer(4)]], device const char4 *extra [[buffer(5)]],
        uint3 tile [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort simd [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    uint k = p.width, n = p.outputs, m = p.tokens;
    uint r = (tile.y * 2 + tile.x % 2) * 64, c = tile.x / 2 * 64;
    if (r >= m) {
        return;
    }
    if (!residual && tile.z) {
        w = extra;
        out += m * (n / 2);
    }
    auto scale = reinterpret_cast<device const bfloat *>(w + n * (k / 4));
    threadgroup half4 a[2][64 * 8];
    threadgroup half4 b[2][64 * 8];
    simdgroup_float8x8 sum[4][4];
#define INIT(i, j) sum[i][j] = simdgroup_float8x8(0);
    TILE(INIT)
#undef INIT

    for (uint g = 0; g < k / 32; g++) {
        uint row = tid / 2, col = (tid % 2) * 4;
        uint block = (c + row) * (k / 32) + g;
        uint index = min(r + row, m - 1) * (k / 4) + g * 8 + col;
        half factor = half(scale[block]);
#define COPY(i)                                                                                                   \
    a[g % 2][row * 8 + col + i] = half4(x[index + i]);                                                            \
    b[g % 2][row * 8 + col + i] = half4(w[block * 8 + col + i]) * factor;
        FOUR(COPY)
#undef COPY
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xa = reinterpret_cast<threadgroup half *>(a[g % 2]) + simd / 2 * 32 * 32;
        auto wb = reinterpret_cast<threadgroup half *>(b[g % 2]) + simd % 2 * 32 * 32;
#define LOAD(i)                                                                                                   \
    simdgroup_load(left[i], xa + i * 256 + t, 32);                                                                \
    simdgroup_load(right[i], wb + i * 256 + t, 32, ulong2(0), true);
#define MAC(i, j) simdgroup_multiply_accumulate(sum[i][j], left[i], right[j], sum[i][j]);
#define STEP(s)                                                                                                   \
    {                                                                                                             \
        constexpr ushort t = 8 * s;                                                                               \
        simdgroup_half8x8 left[4], right[4];                                                                      \
        FOUR(LOAD)                                                                                                \
        TILE(MAC)                                                                                                 \
    }
        STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
#undef MAC
#undef LOAD
    }
    r += simd / 2 * 32 + ((lane & 16) >> 2) + ((lane >> 1) & 3);
    c += simd % 2 * 32 + ((lane & 8) >> 1) + ((lane & 1) << 1);
#define STORE(i, j)                                                                                               \
    if (r + 8 * i < m) {                                                                                          \
        uint y = r + 8 * i;                                                                                       \
        thread auto &v = sum[i][j].thread_elements();                                                             \
        uint at = (y * n + c + 8 * j) / 2;                                                                        \
        bfloat2 z = bfloat2(float2(v[0], v[1]) / multipliers[y]);                                                 \
        if (residual)                                                                                             \
            z = bfloat2(float2(z) + float2(reinterpret_cast<device const bfloat2 *>(extra)[at]));                 \
        out[at] = z;                                                                                              \
    }
    TILE(STORE)
#undef STORE
}

template [[host_name("plain")]] kernel decltype(project<false>) project<false>;
template [[host_name("with_skip")]] kernel decltype(project<true>) project<true>;

#pragma clang fp contract(off) reassociate(off)
static inline bfloat4 gate(bfloat4 a, bfloat4 b) {
    float4 x = float4(a);
    float4 e = float4(bfloat4(exp(-abs(x))));
    float4 d = float4(bfloat4(1.f + e));
    float4 sig = select(float4(bfloat4(precise::divide(e, d))), precise::divide(float4(1), d), x >= 0.f);
    return bfloat4((x * sig) * float4(b));
}

kernel void activate(device const bfloat4 *pair [[buffer(0)]], device bfloat4 *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]], uint count [[threads_per_grid]]) {
    out[i] = gate(pair[i], pair[i + count]);
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_quantized_linear_bf16);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || !p->outputs || p->width % 64 || p->outputs % 64 || p->width > 65536 || p->outputs > 65536 ||
        p->tokens > 32768 || p->width * p->outputs > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->width * p->outputs / 32 * 34;
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * 2;
    if (p->gated + p->residual > 1) {
        return REDWOOD_ERROR;
    }
    inputs[3] = p->residual ? outputs[0] : inputs[1];
    *scratch = p->gated ? 2 * outputs[0] : 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_quantized_linear_bf16(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (!p->tokens) {
        return REDWOOD_OK;
    }
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0},  {inputs[1], 0},
                                            {inputs[2], 0},  {p->gated ? scratch : outputs[0], 0},
                                            {p, sizeof(*p)}, {inputs[3], 0}};
    const RedwoodMetalGrid grid = {{p->outputs / 64 * 128 * 2, (p->tokens + 127) / 128, 1 + p->gated},
                                   {128, 1, 1}};
    if (p->residual) {
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear_bf16, "with_skip", bindings, grid);
    }
    RedwoodStatus s =
        REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear_bf16, "plain", bindings, grid);
    if (!p->gated || s != REDWOOD_OK) {
        return s;
    }
    const RedwoodMetalBinding act[] = {{scratch, 0}, {outputs[0], 0}};
    const RedwoodMetalGrid rows = {{p->tokens * p->outputs / 4, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_quantized_linear_bf16, "activate", act, rows);
}

REDWOOD_KERNEL const char *redwood_metal_quantized_linear_bf16_rdl(void) {
    return "from redwood.rdl import (\n"
           "    Add,\n"
           "    Exp,\n"
           "    Abs,\n"
           "    Mul,\n"
           "    Select,\n"
           "    Compare,\n"
           "    Div,\n"
           "    Constant,\n"
           "    Cast,\n"
           "    QuantizedLinear,\n"
           "    Tensor,\n"
           "    DType,\n"
           ")\n"
           "from redwood.compiler.kernels.bindings import _group_int8_linear, _storage_shape, _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n"
           "\n"
           "\n"
           "physical_inputs = ('x', 'weight', 'scale', 'weight')\n"
           "\n"
           "\n"
           "def fused_skip(x: Tensor, weight: Tensor, scale: Tensor, skip: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(skip, QuantizedLinear(x, weight, scale, dtype='bf16')),)\n"
           "\n"
           "\n"
           "def fused_gate(x: Tensor, weight: Tensor, scale: Tensor, up: Tensor) -> tuple[Tensor, ...]:\n"
           "    a = QuantizedLinear(x, weight, scale, dtype='bf16')\n"
           "    b = QuantizedLinear(x, up, scale, dtype='bf16')\n"
           "    e = Exp(Mul(Abs(a), -1))\n"
           "    denom = Add(e, 1)\n"
           "    sig = Select(\n"
           "        Compare(a, 0, predicate='ge'),\n"
           "        Div(Constant(1.0), Cast(denom, 'fp32')),\n"
           "        Cast(Div(e, denom), 'fp32'),\n"
           "    )\n"
           "    return (Cast(Mul(Mul(Cast(a, 'fp32'), sig), Cast(b, 'fp32')), 'bf16'),)\n"
           "\n"
           "\n"
           "pattern_variants = {\n"
           "    fused_skip: ('x', 'weight', 'scale', 'skip'),\n"
           "    fused_gate: ('x', 'weight', 'scale', 'up'),\n"
           "}\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    w = c.inputs['weight']\n"
           "    params = _group_int8_linear(c)\n"
           "    if _storage_shape(w) != w.shape or c.outputs[0].dtype != 'bf16':\n"
           "        raise ValueError('requires complete grouped weights and BF16 output')\n"
           "    if not all(d.value and d.value <= 65536 and d.value % 64 == 0 for d in w.shape):\n"
           "        raise ValueError('requires aligned dimensions')\n"
           "    if params['tokens'].op == 'const' and not 64 <= params['tokens'].value <= 32768:\n"
           "        raise ValueError('requires a matrix projection')\n"
           "    del params['output_dtype']\n"
           "    if 'up' in c.inputs:\n"
           "        up = c.inputs['up']\n"
           "        if (\n"
           "            up.shape != w.shape\n"
           "            or up.dtype != w.dtype\n"
           "            or _storage_shape(up) != up.shape\n"
           "            or up.strides\n"
           "            and up.strides != _contiguous_strides(up.shape)\n"
           "        ):\n"
           "            raise ValueError('requires matching grouped weights')\n"
           "    if 'skip' in c.inputs:\n"
           "        skip = c.inputs['skip']\n"
           "        if (\n"
           "            skip.shape != c.inputs['x'].shape[:-1] + w.shape[:1]\n"
           "            or skip.dtype != 'bf16'\n"
           "            or skip.strides\n"
           "            and skip.strides != _contiguous_strides(skip.shape)\n"
           "        ):\n"
           "            raise ValueError('requires matching BF16 residual')\n"
           "    return dict(params, gated=int('up' in c.inputs), residual=int('skip' in c.inputs))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_quantized_linear_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"gated", "size_t", offsetof(Parameters, gated), NULL},
        {"residual", "size_t", offsetof(Parameters, residual), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {8};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  4,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  8};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_quantized_linear_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
