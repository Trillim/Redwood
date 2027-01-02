typedef struct {
    unsigned int queries;
    unsigned int heads;
    unsigned int width;
    unsigned int count;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

#include <metal_simdgroup_matrix>

// Keep each key fragment live across several groups of heads.
template<uint blocks>
kernel void score_keys(
    device const float *q [[buffer(0)]], device const float *keys [[buffer(1)]],
    device const float *factors [[buffer(2)]], device float *out [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint base = pos.x / 32 * 16 + col;
    q += pos.y * p.heads * p.width;
    factors += pos.y * p.heads;
    float4 result = 0;
    for (uint h = 0; h < p.heads; h += 8 * blocks) {
        simdgroup_float8x8 score[blocks][2];
        for (uint j = 0; j < blocks; ++j) {
            for (uint i = 0; i < 2; ++i) score[j][i] = simdgroup_float8x8(0);
        }
        for (uint d = 0; d < p.width; d += 8) {
            simdgroup_float8x8 a[blocks];
            for (uint j = 0; j < blocks; ++j)
                simdgroup_load(a[j], q + (h + j * 8) * p.width + d, p.width);
            for (uint i = 0; i < 2; ++i) {
                simdgroup_float8x8 b;
                for (uint t = 0; t < 2; ++t) {
                    uint key = min(base + 8*i + t, p.count - 1);
                    b.thread_elements()[t] = keys[key * p.width + d + row];
                }
                for (uint j = 0; j < blocks; ++j)
                    simdgroup_multiply_accumulate(score[j][i], a[j], b, score[j][i]);
            }
        }
        for (uint j = 0; j < blocks; ++j) {
            for (uint i = 0; i < 2; ++i) {
                for (uint t = 0; t < 2; ++t) {
                    result[2*i+t] += max(0.0f, score[j][i].thread_elements()[t]) * factors[h + j * 8 + row];
                }
            }
        }
    }
    result += simd_shuffle_xor(result, ushort(2));
    result += simd_shuffle_xor(result, ushort(4));
    result += simd_shuffle_xor(result, ushort(16));
    if (!row) {
        for (uint j = 0; j < 4; ++j) {
            uint key = base + (j / 2) * 8 + j % 2;
            if (key < p.count) out[pos.y * p.count + key] = result[j];
        }
    }
}

template [[host_name("index_scores")]] kernel decltype(score_keys<1>) score_keys<1>;
template [[host_name("score_wide")]] kernel decltype(score_keys<4>) score_keys<4>;

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_index_scores);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || p->heads % 8 || !p->width || p->width % 8 || p->count > UINT32_MAX / p->width ||
        p->queries > UINT32_MAX / p->width / p->heads || (p->count && p->queries > UINT32_MAX / p->count))
        return REDWOOD_ERROR;
    inputs[0] = p->queries * p->heads * p->width * sizeof(float);
    inputs[1] = p->count * p->width * sizeof(float);
    inputs[2] = p->queries * p->heads * sizeof(float);
    outputs[0] = p->queries * p->count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_index_scores(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{((p->count + 15) / 16) * 32, p->queries, 1}, {128, 1, 1}};
    const char *entry = p->heads % 32 ? "index_scores" : "score_wide";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_index_scores, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_index_scores_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def IndexScores(q: Tensor, keys: Tensor, factors: Tensor):\n"
           "    rows, heads, depth = Dim(q, 0), Dim(q, 1), Dim(q, 2)\n"
           "    products = Matmul(Reshape(q, (-1, depth)), Permute(keys, (1, 0)))\n"
           "    scores = Reshape(Relu(products), (rows, heads, Dim(keys, 0)))\n"
           "    return Sum(Mul(scores, Reshape(factors, (rows, heads, 1))), axes=(1,))\n"
           "\n"
           "def pattern(q: Tensor, keys: Tensor, factors: Tensor):\n"
           "    return (IndexScores(q, keys, factors),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    q, keys, factors = (c.inputs[n] for n in ('q', 'keys', 'factors'))\n"
           "    rows, heads, width = q.shape\n"
           "    if (not heads.value or heads.value % 8 or not width.value or width.value % 8 or\n"
           "        keys.shape[1:] != (width,) or factors.shape != (rows, heads) or c.outputs[0].shape != (rows, keys.shape[0])):\n"
           "        raise ValueError('expected matching rows and multiples of eight heads and channels')\n"
           "    return dict(queries=rows, heads=heads, width=width, count=keys.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_index_scores_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"queries", "uint32_t", offsetof(Parameters, queries), NULL},
        {"heads", "uint32_t", offsetof(Parameters, heads), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"count", "uint32_t", offsetof(Parameters, count), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_index_scores_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
