typedef struct {
    unsigned int rows, heads, keys, values;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

// A SIMD group owns four value columns for one head. The full state tile
// stays in registers across tokens, with a separate decay for every key.
template<uint tiles>
kernel void channel_delta(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const packed_float4 *v [[buffer(2)]], device const float *beta [[buffer(3)]],
    device const float *log_decay [[buffer(4)]], device const packed_float4 *initial [[buffer(5)]],
    device long *counter [[buffer(6)]], device packed_float4 *state [[buffer(7)]],
    device packed_float4 *output [[buffer(8)]], constant Parameters &p [[buffer(9)]],
    uint3 index [[thread_position_in_grid]]
) {
    if (all(index == 0)) *counter = p.rows;
    uint lane = index.x, col = index.y, head = index.z;
    uint width = p.values / 4;
    uint base = (head * p.keys + lane) * width + col;
    float4 memory[tiles];
    #pragma unroll
    for (uint i = 0; i < tiles; ++i) memory[i] = float4(initial[base + 32 * i * width]);
    for (uint t = 0; t < p.rows; ++t) {
        uint token = t * p.heads + head;
        uint pos = token * width + col;
        float query[tiles], key[tiles];
        float2 norms = 0;
        float4 predicted = 0;
        #pragma unroll
        for (uint i = 0; i < tiles; ++i) {
            uint at = token * p.keys + i * 32 + lane;
            query[i] = q[at];
            key[i] = k[at];
            norms += float2(query[i] * query[i], key[i] * key[i]);
            memory[i] *= precise::exp(log_decay[at]);
            predicted += memory[i] * key[i];
        }
        float2 scales = precise::rsqrt(simd_sum(norms) + 1e-6f);
        float4 residual = float4(v[pos]) - simd_sum(predicted) * scales.y;
        float4 update = residual * (beta[token] * scales.y);
        float4 result = 0;
        #pragma unroll
        for (uint i = 0; i < tiles; ++i) {
            memory[i] += key[i] * update;
            result += query[i] * memory[i];
        }
        result = simd_sum(result) * (scales.x * rsqrt(float(tiles * 32)));
        if (!lane) output[pos] = result;
    }
    #pragma unroll
    for (uint i = 0; i < tiles; ++i) state[base + 32 * i * width] = memory[i];
}

template [[host_name("delta32")]] kernel decltype(channel_delta<1>) channel_delta<1>;
template [[host_name("delta64")]] kernel decltype(channel_delta<2>) channel_delta<2>;
template [[host_name("delta128")]] kernel decltype(channel_delta<4>) channel_delta<4>;
template [[host_name("delta256")]] kernel decltype(channel_delta<8>) channel_delta<8>;

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_channel_delta);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || !p->values || p->values % 4 ||
        (p->keys != 32 && p->keys != 64 && p->keys != 128 && p->keys != 256) ||
        p->heads > UINT32_MAX / p->keys / p->values ||
        p->rows > UINT32_MAX / p->heads / p->keys || p->rows > UINT32_MAX / p->heads / p->values)
        return REDWOOD_ERROR;
    size_t tokens = p->rows * p->heads;
    inputs[0] = inputs[1] = inputs[4] = tokens * p->keys * sizeof(float);
    inputs[2] = outputs[2] = tokens * p->values * sizeof(float);
    inputs[3] = tokens * sizeof(float);
    inputs[5] = outputs[1] = p->heads * p->keys * p->values * sizeof(float);
    outputs[0] = sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 5;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_channel_delta(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {p->rows ? inputs[0] : inputs[5], 0}, {p->rows ? inputs[1] : inputs[5], 0},
        {p->rows ? inputs[2] : inputs[5], 0}, {p->rows ? inputs[3] : inputs[5], 0},
        {p->rows ? inputs[4] : inputs[5], 0}, {inputs[5], 0}, {outputs[0], 0},
        {outputs[1], 0}, {p->rows ? outputs[2] : outputs[1], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{32, p->values / 4, p->heads}, {32, 4, 1}};
    const char *entry = p->keys == 32 ? "delta32" : p->keys == 64 ? "delta64" :
                        p->keys == 128 ? "delta128" : "delta256";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_channel_delta, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_channel_delta_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "physical_inputs = ('q', 'k', 'v', 'beta', 'log_decay', 'initial.1')\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k, v, beta, decay, memory = (ctx.inputs[name] for name in physical_inputs)\n"
           "    counter, state, output = ctx.outputs\n"
           "    rows, heads, keys = q.shape\n"
           "    values = v.shape[2]\n"
           "    if (k.shape != q.shape or decay.shape != q.shape or v.shape != (rows, heads, values) or\n"
           "        beta.shape != (rows, heads) or memory.shape != (heads, keys, values) or\n"
           "        state.shape != memory.shape or output.shape != v.shape or counter.shape or counter.dtype != 'int64'):\n"
           "        raise ValueError('incompatible channel delta shapes')\n"
           "    if keys.value not in (32, 64, 128, 256) or not values.value or values.value % 4:\n"
           "        raise ValueError('unsupported channel delta tile')\n"
           "    for x in (q, k, v, beta, decay, memory, state, output):\n"
           "        if x.dtype != 'fp32' or x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32 recurrence tensors')\n"
           "    return dict(rows=rows, heads=heads, keys=keys, values=values)\n"
           "\n"
           "def pattern(initial: tuple, v: Tensor, q: Tensor, k: Tensor, beta: Tensor, log_decay: Tensor) -> tuple[Tensor, ...]:\n"
           "    queries = Div(L2Norm(q), Sqrt(Dim(q, -1)))\n"
           "    keys = L2Norm(k)\n"
           "    def step(carry):\n"
           "        index, memory, result = carry\n"
           "        qt = Take(queries, index, rank=3, index_rank=0)\n"
           "        kt = Take(keys, index, rank=3, index_rank=0)\n"
           "        vt = Take(v, index, rank=3, index_rank=0)\n"
           "        bt = Take(beta, index, rank=2, index_rank=0)\n"
           "        gt = Take(log_decay, index, rank=3, index_rank=0)\n"
           "        memory = Mul(memory, Reshape(Exp(gt), (Dim(gt, 0), Dim(gt, 1), 1)))\n"
           "        key = Reshape(kt, (Dim(kt, 0), Dim(kt, 1), 1))\n"
           "        residual = Sub(vt, Sum(Mul(memory, key), axes=(-2,)))\n"
           "        update = Mul(residual, Reshape(bt, (-1, 1)))\n"
           "        memory = Add(memory, Mul(key, Reshape(update, (Dim(update, 0), 1, Dim(update, 1)))))\n"
           "        token = Sum(Mul(memory, Reshape(qt, (Dim(qt, 0), Dim(qt, 1), 1))), axes=(-2,))\n"
           "        result = Scatter(result, indices=Reshape(index, (1,)), values=token)\n"
           "        return Add(index, 1), memory, result\n"
           "    return While((Constant(0), initial[1], initial[2]),\n"
           "                 condition=lambda s: Compare(s[0], Dim(v, 0), predicate='lt'), body=step)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_channel_delta_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {FIELD(rows), FIELD(heads), FIELD(keys), FIELD(values)};
#undef FIELD
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4}, outputs[] = {8, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 6, 3, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_channel_delta_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
