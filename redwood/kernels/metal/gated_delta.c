typedef struct {
    unsigned int rows, heads, keys, values;
    unsigned int decay_dtype;
} DeltaLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { FP16 = 9, BF16, FP32 };

static float decay_factor(device const ushort *log_decay, uint index, constant DeltaLayout &p) {
    if (p.decay_dtype == FP16) {
        return float(half(precise::exp(float(as_type<half>(log_decay[index])))));
    }
    if (p.decay_dtype == BF16) {
        float x = as_type<float>(uint(log_decay[index]) << 16);
        uint bits = as_type<uint>(precise::exp(x));
        return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1)) & 0xffff0000u);
    }
    return precise::exp(reinterpret_cast<device const float *>(log_decay)[index]);
}

// Each SIMD group owns independent value columns. Keep the state in registers
// across time and distribute the two reductions over the key axis.
template <typename Vector, typename Storage, uint full_tiles = 0>
static void recurrence(
    device const float *q, device const float *k, device const Storage *v,
    device const float *beta, device const ushort *log_decay,
    device const Storage *initial, device Storage *state, device Storage *output,
    constant DeltaLayout &p, uint3 index
) {
    uint lane = index.x, column = index.y, head = index.z;
    uint width = p.values / (sizeof(Vector) / sizeof(float));
    uint base = head * p.keys * width + column;
    constexpr uint tiles = full_tiles ? full_tiles : 8;
    Vector memory[tiles];
    #pragma unroll
    for (uint i = 0; i < tiles; ++i) {
        uint key = i * 32 + lane;
        memory[i] = (full_tiles || key < p.keys) ? Vector(initial[base + key * width]) : Vector(0);
    }
    if (!p.rows) {
        for (uint key = tiles * 32 + lane; !full_tiles && key < p.keys; key += 32) {
            state[base + key * width] = initial[base + key * width];
        }
    }
    for (uint row = 0; row < p.rows; ++row) {
        uint token = row * p.heads + head;
        uint value = token * width + column;
        float decay = decay_factor(log_decay, token, p);
        float keys[tiles];
        Vector predicted = 0;
        #pragma unroll
        for (uint i = 0; i < tiles; ++i) {
            uint key = i * 32 + lane;
            keys[i] = (full_tiles || key < p.keys) ? k[token * p.keys + key] : 0.0f;
            memory[i] *= decay;
            predicted += keys[i] * memory[i];
        }
        // Wider states spill only the excess keys to the state output.
        for (uint key = tiles * 32 + lane; !full_tiles && key < p.keys; key += 32) {
            uint offset = base + key * width;
            Vector previous = row ? Vector(state[offset]) : Vector(initial[offset]);
            Vector decayed = previous * decay;
            state[offset] = decayed;
            predicted += k[token * p.keys + key] * decayed;
        }
        Vector update = (Vector(v[value]) - simd_sum(predicted)) * beta[token];
        Vector result = 0;
        #pragma unroll
        for (uint i = 0; i < tiles; ++i) {
            uint key = i * 32 + lane;
            float query = (full_tiles || key < p.keys) ? q[token * p.keys + key] : 0.0f;
            memory[i] += keys[i] * update;
            result += query * memory[i];
        }
        for (uint key = tiles * 32 + lane; !full_tiles && key < p.keys; key += 32) {
            uint offset = base + key * width;
            Vector next = Vector(state[offset]) + k[token * p.keys + key] * update;
            state[offset] = next;
            result += q[token * p.keys + key] * next;
        }
        result = simd_sum(result);
        if (!lane) output[value] = result;
    }
    #pragma unroll
    for (uint i = 0; i < tiles; ++i) {
        uint key = i * 32 + lane;
        if (full_tiles || key < p.keys) state[base + key * width] = memory[i];
    }
}

kernel void gated_delta(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device const float *beta [[buffer(3)]],
    device const ushort *log_decay [[buffer(4)]], device const float *initial [[buffer(5)]],
    device long *counter [[buffer(6)]], device float *state [[buffer(7)]],
    device float *output [[buffer(8)]], constant DeltaLayout &p [[buffer(9)]],
    uint3 index [[thread_position_in_grid]]
) {
    if (all(index == 0)) *counter = p.rows;
    if (p.values % 4 == 0) {
        device const packed_float4 *values = reinterpret_cast<device const packed_float4 *>(v);
        device const packed_float4 *input = reinterpret_cast<device const packed_float4 *>(initial);
        device packed_float4 *memory = reinterpret_cast<device packed_float4 *>(state);
        device packed_float4 *result = reinterpret_cast<device packed_float4 *>(output);
        // Full SIMD tiles need neither padding checks nor overflow storage.
        #define FULL_TILE(N) case 32 * N: \
            recurrence<float4, packed_float4, N>(q, k, values, beta, log_decay, input, memory, result, p, index); \
            break
        switch (p.keys) {
            FULL_TILE(1);
            FULL_TILE(2);
            FULL_TILE(3);
            FULL_TILE(4);
            FULL_TILE(5);
            FULL_TILE(6);
            FULL_TILE(7);
            FULL_TILE(8);
            default:
                recurrence<float4, packed_float4>(q, k, values, beta, log_decay, input, memory, result, p, index);
        }
        #undef FULL_TILE
    } else {
        recurrence<float, float>(q, k, v, beta, log_decay, initial, state, output, p, index);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gated_delta);

typedef struct {
    size_t rows, heads, keys, values;
    uint32_t decay_dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!redwood_float(p->decay_dtype) || !p->heads || !p->keys || !p->values ||
        p->keys > UINT32_MAX - 31 || p->heads > UINT32_MAX / p->keys / p->values ||
        p->rows > UINT32_MAX / p->heads / p->keys ||
        p->rows > UINT32_MAX / p->heads / p->values) {
        return REDWOOD_ERROR;
    }
    size_t count = p->rows * p->heads;
    inputs[0] = inputs[1] = count * p->keys * sizeof(float);
    inputs[2] = outputs[2] = count * p->values * sizeof(float);
    inputs[3] = count * sizeof(float);
    inputs[4] = count * redwood_itemsize(p->decay_dtype);
    inputs[5] = outputs[1] = p->heads * p->keys * p->values * sizeof(float);
    outputs[0] = sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 5;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_delta(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    DeltaLayout layout = {
        p->rows, p->heads, p->keys, p->values, p->decay_dtype
    };
    // Empty sequences still copy state and write the counter. Bind the initial
    // state in place of the unallocated zero-length sequences.
    const RedwoodMetalBinding bindings[] = {
        {p->rows ? inputs[0] : inputs[5], 0}, {p->rows ? inputs[1] : inputs[5], 0},
        {p->rows ? inputs[2] : inputs[5], 0}, {p->rows ? inputs[3] : inputs[5], 0},
        {p->rows ? inputs[4] : inputs[5], 0}, {inputs[5], 0}, {outputs[0], 0},
        {outputs[1], 0}, {p->rows ? outputs[2] : outputs[1], 0}, {&layout, sizeof(layout)}
    };
    size_t columns = p->values % 4 ? p->values : p->values / 4;
    const RedwoodMetalGrid grid = {{32, columns, p->heads}, {32, 4, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_delta, "gated_delta", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gated_delta_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype\n"
           "\n"
           "physical_inputs = ('q', 'k', 'v', 'beta', 'log_decay', 'initial.1')\n"
           "\n"
           "def bind(context):\n"
           "    q, k, v, beta, log_decay, memory = (context.inputs[name] for name in physical_inputs)\n"
           "    counter, state, output = context.outputs\n"
           "    for tensor in (q, k, v, beta, memory, state, output):\n"
           "        if tensor.dtype != 'fp32' or tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('GatedDelta requires contiguous FP32 tensors')\n"
           "    if log_decay.dtype not in {'fp16', 'bf16', 'fp32'} or log_decay.strides != _contiguous_strides(log_decay.shape):\n"
           "        raise ValueError('GatedDelta requires contiguous floating decay values')\n"
           "    rows, heads, keys = q.shape\n"
           "    values = v.shape[2]\n"
           "    # The loop replaces every row in the initial output buffer.\n"
           "    if (k.shape != q.shape or v.shape != (rows, heads, values) or\n"
           "        context.inputs['initial.2'].shape != v.shape or\n"
           "        beta.shape != (rows, heads) or log_decay.shape != beta.shape or\n"
           "        memory.shape != (heads, keys, values) or state.shape != memory.shape or\n"
           "        output.shape[1:] != v.shape[1:] or counter.shape or counter.dtype != 'int64'):\n"
           "        raise ValueError('GatedDelta requires matching sequence and state dimensions')\n"
           "    return {'rows': rows, 'heads': heads, 'keys': keys, 'values': values, 'decay_dtype': _native_dtype(log_decay.dtype)}\n"
           "\n"
           "def pattern(initial: tuple, v: Tensor, q: Tensor, k: Tensor, beta: Tensor, log_decay: Tensor) -> tuple[Tensor, ...]:\n"
           "    def step(carry):\n"
           "        index, memory, result = carry\n"
           "        qt = Take(q, index, rank=3, index_rank=0)\n"
           "        kt = Take(k, index, rank=3, index_rank=0)\n"
           "        vt = Take(v, index, rank=3, index_rank=0)\n"
           "        bt = Take(beta, index, rank=2, index_rank=0)\n"
           "        gt = Take(log_decay, index, rank=2, index_rank=0)\n"
           "        memory = Mul(memory, Reshape(Exp(gt), (-1, 1, 1)))\n"
           "        key = Reshape(kt, (Dim(kt, 0), Dim(kt, 1), 1))\n"
           "        residual = Sub(vt, Sum(Mul(memory, key), axes=(-2,)))\n"
           "        update = Mul(residual, Reshape(bt, (-1, 1)))\n"
           "        memory = Add(memory, Mul(key, Reshape(update, (Dim(update, 0), 1, Dim(update, 1)))))\n"
           "        token = Sum(Mul(memory, Reshape(qt, (Dim(qt, 0), Dim(qt, 1), 1))), axes=(-2,))\n"
           "        result = Scatter(result, indices=Reshape(index, (1,)), values=token)\n"
           "        return Add(index, 1), memory, result\n"
           "\n"
           "    return While((Constant(0), initial[1], initial[2]),\n"
           "                 condition=lambda s: Compare(s[0], Dim(v, 0), predicate='lt'), body=step)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_delta_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"keys", "size_t", offsetof(Parameters, keys), NULL},
        {"values", "size_t", offsetof(Parameters, values), NULL},
        {"decay_dtype", "uint32_t", offsetof(Parameters, decay_dtype), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 2, 4};
    static const size_t outputs[] = {8, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 6, 3,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_delta_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
