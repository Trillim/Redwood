#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp reassociate(off)

kernel void index_step(
    device const packed_float4 *queries [[buffer(0)]], device const packed_float4 *keys [[buffer(1)]],
    device float *out [[buffer(2)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    float4 key = keys[tid];
    float score = 0;
    for (uint h = 0; h < 4; ++h) {
        float4 query = queries[32 * h + lane];
        score += max(simd_sum(dot(query, key)), 0.0f);
    }
    if (!lane) {
        out[tid / 32] = score;
    }
}

kernel void index_fill(
    device const float *queries [[buffer(0)]], device const float *keys [[buffer(1)]],
    device float *out [[buffer(2)]], constant uint2 &shape [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    // One SIMD group handles 4 tokens x 4 heads against 16 keys.
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint first = group.x * 16 + col;
    uint head = group.y * 16 + row;
    simdgroup_float8x8 sums[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            sums[i][j] = simdgroup_float8x8(0);
        }
    }
    #pragma unroll
    for (uint d = 0; d < 128; d += 8) {
        simdgroup_float8x8 bank[2];
        for (uint j = 0; j < 2; ++j) {
            uint a = min(first + j * 8, shape.x - 1);
            uint b = min(a + 1, shape.x - 1);
            bank[j].thread_elements()[0] = keys[a * 128 + d + row];
            bank[j].thread_elements()[1] = keys[b * 128 + d + row];
        }
        for (uint i = 0; i < 2; ++i) {
            uint r = min(head + i * 8, shape.y * 4 - 1);
            simdgroup_float8x8 q;
            q.thread_elements()[0] = queries[r * 128 + d + col];
            q.thread_elements()[1] = queries[r * 128 + d + col + 1];
            for (uint j = 0; j < 2; ++j) {
                simdgroup_multiply_accumulate(sums[i][j], q, bank[j], sums[i][j]);
            }
        }
    }
    // Lanes differing in bits 1 and 2 hold consecutive heads of the same token.
    for (uint i = 0; i < 2; ++i) {
        uint token = head / 4 + i * 2;
        for (uint j = 0; j < 2; ++j) {
            for (uint t = 0; t < 2; ++t) {
                uint key = first + j * 8 + t;
                float v = max(sums[i][j].thread_elements()[t], 0.0f);
                float score = v + simd_shuffle_xor(v, 2) + simd_shuffle_xor(v, 4) + simd_shuffle_xor(v, 6);
                if (!(row % 4) && token < shape.y && key < shape.x) {
                    out[token * shape.x + key] = score;
                }
            }
        }
    }
}
#else
#include "common.h"
REDWOOD_METAL_LIBRARY(redwood_metal_index_scores);

typedef struct {
    size_t groups, rows;
} Layout;

static RedwoodStatus requirements(const void *params, size_t *in, size_t *out, size_t *scratch) {
    const Layout *p = params;
    if (p->rows > UINT32_MAX / 512 || p->groups > UINT32_MAX / 128 ||
        (p->rows && p->groups > UINT32_MAX / p->rows)) {
        return REDWOOD_ERROR;
    }
    in[0] = p->rows * 512 * sizeof(float);
    in[1] = p->groups * 128 * sizeof(float);
    out[0] = p->rows * p->groups * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_index_scores(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Layout *p = parameters;
    if (!p->rows || !p->groups) {
        return REDWOOD_OK;
    }
    if (p->rows == 1) {
        const RedwoodMetalBinding step[] = {{inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}};
        const RedwoodMetalGrid grid = {{p->groups * 32, 1, 1}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_index_scores, "index_step", step, grid);
    }
    const uint32_t shape[] = {p->groups, p->rows};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {shape, sizeof(shape)}
    };
    const RedwoodMetalGrid grid = {{((p->groups + 15) / 16) * 32, (p->rows + 3) / 4, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_index_scores, "index_fill", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_index_scores_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, bank: Tensor) -> tuple[Tensor, ...]:\n"
           "    rows, groups = Dim(x, 0), Dim(bank, 0)\n"
           "    logits = Linear(Reshape(x, (-1, 128)), bank)\n"
           "    scores = Reshape(Maximum(logits, 0.0), (rows, 4, groups))\n"
           "    heads = [Reshape(Slice(scores, axis=1, start=i, stop=i+1, rank=3), (rows, groups)) for i in range(4)]\n"
           "    return (Add(Add(Add(heads[0], heads[1]), heads[2]), heads[3]),)\n"
           "\n"
           "def bind(ctx):\n"
           "    for name, width in ((\"x\", 512), (\"bank\", 128)):\n"
           "        tensor = ctx.inputs[name]\n"
           "        if tensor.dtype != \"fp32\" or len(tensor.shape) != 2 or tensor.shape[1].value != width:\n"
           "            raise ValueError(\"expected four 128-wide query heads and 128-wide keys\")\n"
           "        if tensor.strides and tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError(\"expected contiguous index inputs\")\n"
           "    return dict(groups=ctx.inputs[\"bank\"].shape[0], rows=ctx.inputs[\"x\"].shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_index_scores_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"groups", "size_t", offsetof(Layout, groups), NULL},
        {"rows", "size_t", offsetof(Layout, rows), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Layout), REDWOOD_ALIGNOF(Layout), 2, fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_index_scores_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
