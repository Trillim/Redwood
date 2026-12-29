typedef struct {
    unsigned int rows, blocks, q_row, q_head, q_col, k_row, k_col;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// A SIMD group scores four queries against 32 blocks. Combine the four
// heads in registers, so only one score per query and block reaches memory.
kernel void positive_scores(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint first = group.y * 16 + row, start = group.x * 32 + col;
    simdgroup_float8x8 sums[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) sums[i][j] = simdgroup_float8x8(0);
    }
    for (uint d = 0; d < 128; d += 8) {
        simdgroup_float8x8 keys[4];
        for (uint j = 0; j < 4; ++j) {
            uint b = start + j * 8;
            keys[j].thread_elements()[0] = k[min(b, p.blocks - 1) * p.k_row + (d + row) * p.k_col];
            keys[j].thread_elements()[1] = k[min(b + 1, p.blocks - 1) * p.k_row + (d + row) * p.k_col];
        }
        for (uint i = 0; i < 2; ++i) {
            simdgroup_float8x8 left;
            uint r = min(first + i * 8, p.rows * 4 - 1);
            uint a = (r / 4) * p.q_row + (r % 4) * p.q_head + (d + col) * p.q_col;
            left.thread_elements()[0] = q[a];
            left.thread_elements()[1] = q[a + p.q_col];
            for (uint j = 0; j < 4; ++j) {
                simdgroup_multiply_accumulate(sums[i][j], left, keys[j], sums[i][j]);
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        uint query = (first + i * 8) / 4;
        for (uint j = 0; j < 4; ++j) {
            for (uint t = 0; t < 2; ++t) {
                float score = max(0.f, sums[i][j].thread_elements()[t]);
                score += simd_shuffle_xor(score, ushort(2));
                score += simd_shuffle_xor(score, ushort(4));
                uint b = start + j * 8 + t;
                if (!(row & 3) && query < p.rows && b < p.blocks) {
                    out[query * p.blocks + b] = score / sqrt(128.f);
                }
            }
        }
    }
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_positive_scores);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->rows > UINT32_MAX / 512 || p->blocks > UINT32_MAX / 128 ||
        (p->blocks && p->rows > UINT32_MAX / p->blocks)) return REDWOOD_ERROR;
    const size_t qs[] = {p->rows, 4, 128}, q_stride[] = {p->q_row, p->q_head, p->q_col};
    const size_t ks[] = {p->blocks, 128}, k_stride[] = {p->k_row, p->k_col};
    size_t q, k;
    if (!redwood_span(3, qs, q_stride, &q) || q > UINT32_MAX ||
        !redwood_span(2, ks, k_stride, &k) || k > UINT32_MAX) return REDWOOD_ERROR;
    inputs[0] = q * sizeof(float);
    inputs[1] = k * sizeof(float);
    outputs[0] = (size_t)p->rows * p->blocks * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_positive_scores(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->rows || !p->blocks) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{(p->blocks + 31) / 32 * 32, (p->rows + 3) / 4, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_positive_scores, "positive_scores", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_positive_scores_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "@Construct\n"
           "def positive_scores(q: Tensor, k: Tensor) -> tuple[Tensor, ...]:\n"
           "    blocks = Dim(k, 0)\n"
           "    scores = Matmul(\n"
           "        Reshape(q, (-1, 128)), Permute(Reshape(k, (blocks, 128)), (1, 0))\n"
           "    )\n"
           "    scores = Sum(Relu(Reshape(scores, (Dim(q, 0), 4, blocks))), axes=(1,))\n"
           "    return (Div(scores, 128**0.5),)\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor) -> tuple[Tensor, ...]:\n"
           "    return positive_scores(q, k)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k = ctx.inputs['q'], ctx.inputs['k']\n"
           "    for x, heads in ((q, 4), (k, 1)):\n"
           "        if (x.dtype != 'fp32' or len(x.shape) != 3 or x.shape[1].value != heads or\n"
           "                x.shape[2].value != 128):\n"
           "            raise ValueError('expected FP32 queries and keys with width 128')\n"
           "    out = ctx.outputs[0]\n"
           "    if out.dtype != 'fp32' or out.strides and out.strides != _contiguous_strides(out.shape):\n"
           "        raise ValueError('expected contiguous FP32 scores')\n"
           "    qs = q.strides or _contiguous_strides(q.shape)\n"
           "    ks = k.strides or _contiguous_strides(k.shape)\n"
           "    return dict(rows=q.shape[0], blocks=k.shape[0], q_row=qs[0], q_head=qs[1],\n"
           "                q_col=qs[2], k_row=ks[0], k_col=ks[2])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_positive_scores_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(rows), FIELD(blocks), FIELD(q_row), FIELD(q_head), FIELD(q_col), FIELD(k_row), FIELD(k_col)
    };
#undef FIELD
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_positive_scores_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
