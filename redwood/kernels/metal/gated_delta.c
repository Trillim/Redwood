typedef struct {
    unsigned int rows, heads, keys, values;
    unsigned int decay_dtype;
    unsigned int q_row, q_head, q_key;
    unsigned int k_row, k_head, k_key;
    unsigned int groups, repeats, value_row;
    float divisor;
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

kernel void prepare_decay(
    device const ushort *log_decay [[buffer(0)]], device float *decays [[buffer(1)]],
    constant DeltaLayout &p [[buffer(2)]], uint token [[thread_position_in_grid]]
) {
    decays[token] = decay_factor(log_decay, token, p);
}

// Normalize each query/key group once. Repeated heads share Q/K but have independent decay.
kernel void prepare(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const ushort *log_decay [[buffer(2)]], device float *queries [[buffer(3)]],
    device float *keys [[buffer(4)]], device float *decays [[buffer(5)]],
    constant DeltaLayout &p [[buffer(6)]], uint3 index [[thread_position_in_grid]]
) {
    uint lane = index.x, row = index.y, group = index.z;
    uint token = row * p.groups + group;
    for (size_t i = lane; i < p.repeats; i += 32) {
        uint head = token * p.repeats + i;
        decays[head] = decay_factor(log_decay, head, p);
    }
    // Keep grouped Q/K rows consecutive for each head's scan through time.
    uint base = (p.repeats > 1 ? group * p.rows + row : token) * p.keys;
    q += row * p.q_row + group * p.q_head;
    k += row * p.k_row + group * p.k_head;
    float qs = 0, ks = 0;
    for (uint i = lane; i < p.keys; i += 32) {
        float a = q[i * p.q_key], b = k[i * p.k_key];
        qs += a * a;
        ks += b * b;
    }
    float q_norm = sqrt(simd_sum(qs) + 1e-6f);
    float k_norm = sqrt(simd_sum(ks) + 1e-6f);
    for (uint i = lane; i < p.keys; i += 32) {
        queries[base + i] = precise::divide(q[i * p.q_key] / q_norm, p.divisor);
        keys[base + i] = k[i * p.k_key] / k_norm;
    }
}

// Each SIMD group owns independent value columns. Keep the state in registers
// across time and distribute the two reductions over the key axis.
template <typename Vector, typename Storage, uint full_tiles = 0, bool direct = false>
static void recurrence(
    device const float *q, device const float *k, device const Storage *v,
    device const float *beta, device const ushort *decays,
    device const Storage *initial, device Storage *state, device Storage *output,
    constant DeltaLayout &p, uint3 index
) {
    uint lane = index.x, column = index.y, head = index.z;
    constexpr uint lanes = sizeof(Vector) / sizeof(float);
    uint width = p.values / lanes;
    uint group = head / p.repeats;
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
    for (uint row = 0; row < (direct ? 1 : p.rows); ++row) {
        uint token = row * p.heads + head;
        uint source = (p.repeats > 1 ? group * p.rows + row : token) * p.keys;
        uint value = row * (p.value_row / lanes) + head * width + column;
        float decay = direct ? decay_factor(decays, head, p)
                             : reinterpret_cast<device const float *>(decays)[token];
        float keys[tiles], queries[tiles];
        if (direct) {
            q += group * p.q_head;
            k += group * p.k_head;
            float qs = 0, ks = 0;
            #pragma unroll
            for (uint i = 0; i < tiles; ++i) {
                uint key = i * 32 + lane;
                queries[i] = q[key * p.q_key];
                keys[i] = k[key * p.k_key];
                qs += queries[i] * queries[i];
                ks += keys[i] * keys[i];
            }
            float2 norm = sqrt(float2(simd_sum(qs), simd_sum(ks)) + 1e-6f);
            #pragma unroll
            for (uint i = 0; i < tiles; ++i) {
                queries[i] = precise::divide(queries[i] / norm.x, p.divisor);
                keys[i] /= norm.y;
            }
        }
        Vector predicted = 0;
        #pragma unroll
        for (uint i = 0; i < tiles; ++i) {
            uint key = i * 32 + lane;
            if (!direct) keys[i] = (full_tiles || key < p.keys) ? k[source + key] : 0.0f;
            memory[i] *= decay;
            predicted += keys[i] * memory[i];
        }
        // Wider states spill only the excess keys to the state output.
        for (uint key = tiles * 32 + lane; !full_tiles && key < p.keys; key += 32) {
            uint offset = base + key * width;
            Vector previous = row ? Vector(state[offset]) : Vector(initial[offset]);
            Vector decayed = previous * decay;
            state[offset] = decayed;
            predicted += k[source + key] * decayed;
        }
        Vector update = (Vector(v[value]) - simd_sum(predicted)) * beta[token];
        Vector result = 0;
        #pragma unroll
        for (uint i = 0; i < tiles; ++i) {
            uint key = i * 32 + lane;
            if (!direct) queries[i] = (full_tiles || key < p.keys) ? q[source + key] : 0.0f;
            memory[i] += keys[i] * update;
            result += queries[i] * memory[i];
        }
        for (uint key = tiles * 32 + lane; !full_tiles && key < p.keys; key += 32) {
            uint offset = base + key * width;
            Vector next = Vector(state[offset]) + k[source + key] * update;
            state[offset] = next;
            result += q[source + key] * next;
        }
        result = simd_sum(result);
        if (!lane) output[token * width + column] = result;
    }
    #pragma unroll
    for (uint i = 0; i < tiles; ++i) {
        uint key = i * 32 + lane;
        if (full_tiles || key < p.keys) state[base + key * width] = memory[i];
    }
}

template<bool direct>
kernel void gated_delta(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device const float *beta [[buffer(3)]],
    device const ushort *decays [[buffer(4)]], device const float *initial [[buffer(5)]],
    device long *counter [[buffer(6)]], device float *state [[buffer(7)]],
    device float *output [[buffer(8)]], constant DeltaLayout &p [[buffer(9)]],
    uint3 index [[thread_position_in_grid]]
) {
    if (all(index == 0)) *counter = p.rows;
    if (direct || (p.values | p.value_row) % 4 == 0) {
        device const packed_float4 *values = reinterpret_cast<device const packed_float4 *>(v);
        device const packed_float4 *input = reinterpret_cast<device const packed_float4 *>(initial);
        device packed_float4 *memory = reinterpret_cast<device packed_float4 *>(state);
        device packed_float4 *result = reinterpret_cast<device packed_float4 *>(output);
        // Full SIMD tiles need neither padding checks nor overflow storage.
        #define FULL_TILE(N) case 32 * N: \
            recurrence<float4, packed_float4, N, direct>(q, k, values, beta, decays, input, memory, result, p, index); \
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
                if (!direct) {
                    recurrence<float4, packed_float4>(q, k, values, beta, decays, input, memory, result, p, index);
                }
        }
        #undef FULL_TILE
    } else {
        recurrence<float, float>(q, k, v, beta, decays, initial, state, output, p, index);
    }
}

template [[host_name("gated_delta")]] kernel decltype(gated_delta<false>) gated_delta<false>;
template [[host_name("step")]] kernel decltype(gated_delta<true>) gated_delta<true>;

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_gated_delta);

typedef struct {
    size_t rows, heads, keys, values, packed_groups;
    uint32_t decay_dtype, normalize;
    size_t q_row, q_head, q_key;
    size_t k_row, k_head, k_key;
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
    if (!p->normalize && (p->q_row != p->heads * p->keys || p->k_row != p->heads * p->keys ||
                          p->q_head != p->keys || p->k_head != p->keys || p->q_key != 1 || p->k_key != 1)) {
        return REDWOOD_ERROR;
    }
    size_t count = p->rows * p->heads;
    size_t groups = p->packed_groups ? p->packed_groups : p->heads;
    outputs[2] = count * p->values * sizeof(float);
    if (p->packed_groups) {
        if (!p->normalize || p->heads % groups) return REDWOOD_ERROR;
        size_t columns = p->q_row;
        if (columns < 2 * groups * p->keys + p->heads * p->values) return REDWOOD_ERROR;
        if (columns > UINT32_MAX || p->rows > UINT32_MAX / columns) return REDWOOD_ERROR;
        inputs[0] = inputs[1] = inputs[2] = p->rows * columns * sizeof(float);
    } else {
        const size_t shape[] = {p->rows, p->heads, p->keys};
        const size_t strides[][3] = {
            {p->q_row, p->q_head, p->q_key}, {p->k_row, p->k_head, p->k_key}
        };
        for (size_t i = 0; i < 2; ++i) {
            size_t span;
            if (!redwood_span(3, shape, strides[i], &span) || span > UINT32_MAX) return REDWOOD_ERROR;
            inputs[i] = span * sizeof(float);
        }
        inputs[2] = outputs[2];
    }
    inputs[3] = count * sizeof(float);
    inputs[4] = count * redwood_itemsize(p->decay_dtype);
    inputs[5] = outputs[1] = p->heads * p->keys * p->values * sizeof(float);
    outputs[0] = sizeof(int64_t);
    *scratch = (count + (p->normalize ? p->rows * groups * p->keys * 2 : 0)) * sizeof(float);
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
    const Parameters *p = parameters;
    size_t groups = p->packed_groups ? p->packed_groups : p->heads;
    size_t split = p->packed_groups * p->keys;
    size_t columns = p->packed_groups ? p->q_row : p->heads * p->values;
    DeltaLayout layout = {
        p->rows, p->heads, p->keys, p->values, p->decay_dtype,
        p->q_row, p->q_head, p->q_key, p->k_row, p->k_head, p->k_key,
        groups, p->heads / groups, columns, sqrtf((float)p->keys)
    };
    if (p->packed_groups) {
        layout.q_row = layout.k_row = columns;
        layout.q_head = layout.k_head = p->keys;
        layout.q_key = layout.k_key = 1;
    }
    // Empty sequences still copy state and write the counter. Bind the initial
    // state in place of the unallocated zero-length sequences.
    const float *queries = p->rows ? inputs[0] : inputs[5];
    const float *keys = p->rows ? inputs[1] : inputs[5];
    const float *values = p->rows ? (const float *)inputs[2] + split * 2 : inputs[5];
    const void *decays = p->rows ? scratch : inputs[5];
    // A single aligned token can normalize and update the state in one dispatch.
    bool direct = p->rows == 1 && p->normalize && p->keys <= 256 && p->keys % 32 == 0 &&
                  (p->values | columns) % 4 == 0;
    if (direct) {
        keys += split;
        decays = inputs[4];
    } else if (p->rows && p->normalize) {
        size_t elements = p->rows * groups * p->keys;
        queries = scratch;
        keys = queries + elements;
        decays = keys + elements;
        const RedwoodMetalBinding prepare[] = {
            {inputs[0], 0}, {(const float *)inputs[1] + split, 0}, {inputs[4], 0}, {queries, 0},
            {keys, 0}, {decays, 0}, {&layout, sizeof(layout)}
        };
        const RedwoodMetalGrid grid = {{32, p->rows, groups}, {32, 4, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_gated_delta, "prepare", prepare, grid
        );
        if (status != REDWOOD_OK) return status;
    } else if (p->rows) {
        const RedwoodMetalBinding prepare[] = {
            {inputs[4], 0}, {decays, 0}, {&layout, sizeof(layout)}
        };
        const RedwoodMetalGrid grid = {{p->rows * p->heads, 1, 1}, {0, 1, 1}};
        RedwoodStatus status = REDWOOD_METAL_DISPATCH(
            context, redwood_metal_gated_delta, "prepare_decay", prepare, grid
        );
        if (status != REDWOOD_OK) return status;
    }
    const RedwoodMetalBinding bindings[] = {
        {queries, 0}, {keys, 0}, {values, 0},
        {p->rows ? inputs[3] : inputs[5], 0}, {decays, 0}, {inputs[5], 0}, {outputs[0], 0},
        {outputs[1], 0}, {p->rows ? outputs[2] : outputs[1], 0}, {&layout, sizeof(layout)}
    };
    size_t lanes = (p->values | columns) % 4 ? p->values : p->values / 4;
    const RedwoodMetalGrid grid = {{32, lanes, p->heads}, {32, 4, 1}};
    return REDWOOD_METAL_DISPATCH(
        context, redwood_metal_gated_delta, direct ? "step" : "gated_delta", bindings, grid
    );
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_gated_delta_rdl(void) {
    return "import numpy as np\n"
           "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype\n"
           "\n"
           "physical_inputs = ('q', 'k', 'v', 'beta', 'log_decay', 'initial.1')\n"
           "loop_inputs = ('queries', 'keys', *physical_inputs[2:])\n"
           "\n"
           "packed_inputs = ('mixed', 'mixed', 'mixed', 'beta', 'log_decay', 'memory')\n"
           "\n"
           "def _indices(context, name, expected):\n"
           "    source = context.attrs[name]._producer\n"
           "    if (not source or source.op != 'constant' or\n"
           "        not np.array_equal(source.args.value, expected[:, None])):\n"
           "        raise ValueError('GatedDelta requires contiguous Q/K/V slices and grouped heads')\n"
           "\n"
           "def _packed(context, mixed, memory):\n"
           "    heads, keys, values = (d.value for d in memory.shape)\n"
           "    width = context.inputs['qc'].shape[0].value\n"
           "    if not all(isinstance(d, int) and d > 0 for d in (heads, keys, values, width)) or width % keys:\n"
           "        raise ValueError('GatedDelta requires a static channel split')\n"
           "    groups = width // keys\n"
           "    columns = width * 2 + heads * values\n"
           "    if (mixed.dtype != 'fp32' or mixed.strides != _contiguous_strides(mixed.shape) or\n"
           "        len(mixed.shape) != 2 or mixed.shape[1].minimum is None or\n"
           "        mixed.shape[1].minimum < columns or heads % groups or\n"
           "        mixed.shape[0] != context.inputs['beta'].shape[0]):\n"
           "        raise ValueError('GatedDelta requires packed FP32 Q/K/V rows')\n"
           "    _indices(context, 'qc', np.arange(width))\n"
           "    _indices(context, 'kc', np.arange(width, 2 * width))\n"
           "    _indices(context, 'vc', np.arange(2 * width, columns))\n"
           "    mapping = np.repeat(np.arange(groups), heads // groups)\n"
           "    _indices(context, 'qh', mapping)\n"
           "    _indices(context, 'kh', mapping)\n"
           "    return groups\n"
           "\n"
           "def bind(context):\n"
           "    packed = 'mixed' in context.inputs\n"
           "    normalize = packed or 'q' in context.inputs\n"
           "    names = packed_inputs if packed else physical_inputs if normalize else loop_inputs\n"
           "    q, k, v, beta, log_decay, memory = (context.inputs[name] for name in names)\n"
           "    counter, state, output = context.outputs\n"
           "    rows, heads = beta.shape\n"
           "    _, keys, values = memory.shape\n"
           "    if packed:\n"
           "        if output.shape != (rows, heads, values):\n"
           "            raise ValueError('GatedDelta requires matching value and gate shapes')\n"
           "        groups = _packed(context, q, memory)\n"
           "        qs = ks = (q.shape[1], keys, 1)\n"
           "    else:\n"
           "        groups = 0\n"
           "        if (q.dtype != 'fp32' or k.dtype != 'fp32' or q.shape != (rows, heads, keys) or k.shape != q.shape or\n"
           "            v.shape != (rows, heads, values) or context.inputs['initial.2'].shape != v.shape or\n"
           "            v.dtype != 'fp32' or v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('GatedDelta requires matching FP32 query, key and value tensors')\n"
           "        qs, ks = (t.strides or _contiguous_strides(t.shape) for t in (q, k))\n"
           "        if not normalize and (qs != _contiguous_strides(q.shape) or ks != _contiguous_strides(k.shape)):\n"
           "            raise ValueError('GatedDelta loop requires contiguous queries and keys')\n"
           "    for tensor in (beta, memory, state, output):\n"
           "        if tensor.dtype != 'fp32' or tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('GatedDelta requires contiguous FP32 tensors')\n"
           "    if log_decay.dtype not in {'fp16', 'bf16', 'fp32'} or log_decay.strides != _contiguous_strides(log_decay.shape):\n"
           "        raise ValueError('GatedDelta requires contiguous floating decay values')\n"
           "    if (log_decay.shape != beta.shape or memory.shape[0] != heads or state.shape != memory.shape or\n"
           "        output.shape[1:] != (heads, values) or counter.shape or counter.dtype != 'int64'):\n"
           "        raise ValueError('GatedDelta requires matching sequence and state dimensions')\n"
           "    return {'rows': rows, 'heads': heads, 'keys': keys, 'values': values, 'decay_dtype': _native_dtype(log_decay.dtype),\n"
           "            'normalize': int(normalize), 'packed_groups': groups,\n"
           "            'q_row': qs[0], 'q_head': qs[1], 'q_key': qs[2],\n"
           "            'k_row': ks[0], 'k_head': ks[1], 'k_key': ks[2]}\n"
           "\n"
           "def pattern(initial: tuple, v: Tensor, q: Tensor, k: Tensor, beta: Tensor, log_decay: Tensor) -> tuple[Tensor, ...]:\n"
           "    q = Div(L2Norm(q), Sqrt(Dim(q, -1)))\n"
           "    k = L2Norm(k)\n"
           "    return loop(initial, v, q, k, beta, log_decay)\n"
           "\n"
           "def loop(initial: tuple, v: Tensor, queries: Tensor, keys: Tensor, beta: Tensor, log_decay: Tensor) -> tuple[Tensor, ...]:\n"
           "    def step(carry):\n"
           "        index, memory, result = carry\n"
           "        qt = Take(queries, index, rank=3, index_rank=0)\n"
           "        kt = Take(keys, index, rank=3, index_rank=0)\n"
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
           "                 condition=lambda s: Compare(s[0], Dim(v, 0), predicate='lt'), body=step)\n"
           "\n"
           "def packed(mixed: Tensor, qh: Tensor, kh: Tensor, qc: Tensor, kc: Tensor, vc: Tensor,\n"
           "           memory: Tensor, beta: Tensor, log_decay: Tensor, length: Tensor) -> tuple[Tensor, ...]:\n"
           "    def split(indices, shape):\n"
           "        rows = Permute(Gather(Permute(mixed, (1, 0)), indices=indices), (1, 0))\n"
           "        return Reshape(rows, shape)\n"
           "    def repeat(x, heads):\n"
           "        return Permute(Gather(Permute(x, (1, 0, 2)), indices=heads), (1, 0, 2))\n"
           "    keys = Dim(memory, 1)\n"
           "    qshape = (length, FloorDiv(Dim(qc, 0), keys), keys)\n"
           "    vshape = (length, Dim(memory, 0), Dim(memory, 2))\n"
           "    q = repeat(split(qc, qshape), qh)\n"
           "    k = repeat(split(kc, qshape), kh)\n"
           "    v = split(vc, vshape)\n"
           "    return pattern((Constant(0), memory, FullLike(v)), v, q, k, beta, log_decay)\n"
           "\n"
           "pattern_variants = {loop: loop_inputs, packed: packed_inputs}\n";
}

#pragma clang diagnostic pop

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_delta_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"keys", "size_t", offsetof(Parameters, keys), NULL},
        {"values", "size_t", offsetof(Parameters, values), NULL},
        {"packed_groups", "size_t", offsetof(Parameters, packed_groups), NULL},
        {"decay_dtype", "uint32_t", offsetof(Parameters, decay_dtype), NULL},
        {"normalize", "uint32_t", offsetof(Parameters, normalize), NULL},
        {"q_row", "size_t", offsetof(Parameters, q_row), NULL},
        {"q_head", "size_t", offsetof(Parameters, q_head), NULL},
        {"q_key", "size_t", offsetof(Parameters, q_key), NULL},
        {"k_row", "size_t", offsetof(Parameters, k_row), NULL},
        {"k_head", "size_t", offsetof(Parameters, k_head), NULL},
        {"k_key", "size_t", offsetof(Parameters, k_key), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 2, 4};
    static const size_t outputs[] = {8, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields, 6, 3,
        requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_delta_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
