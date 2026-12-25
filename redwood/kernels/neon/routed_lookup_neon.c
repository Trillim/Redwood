#include "common.h"
#include <arm_neon.h>

typedef struct {
    size_t tokens, routes, experts, rows, k, pack, shared;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((p->pack != 1 && p->pack != 2) || !p->k || p->k % (32 / p->pack) || !p->experts || !p->rows ||
        p->experts > SIZE_MAX / p->rows / p->k || p->shared > 1 ||
        (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    size_t bank = p->experts * p->rows;
    if (items > SIZE_MAX / sizeof(int64_t) || items > SIZE_MAX / p->k / sizeof(uint16_t) ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = (p->shared && items ? p->tokens : items) * p->k * sizeof(uint16_t);
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / p->pack);
    inputs[3] = bank * (p->k / (32 / p->pack));
    inputs[4] = 256 * p->pack * sizeof(float);
    inputs[5] = 256 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *x;
    const int64_t *indices;
    const uint8_t *codes, *scales;
    const float *values, *factors;
    float *out;
    size_t tiles;
} Task;

enum { TILE = 16 };

static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t item = tile / task->tiles;
    size_t expert = (size_t)task->indices[item];
    if (expert >= p->experts) return REDWOOD_ERROR;
    const uint16_t *x = task->x + (p->shared ? item / p->routes : item) * p->k;
    size_t first = tile % task->tiles * TILE;
    size_t group = 32 / p->pack;
    for (size_t row = first; row < first + TILE && row < p->rows; ++row) {
        size_t index = expert * p->rows + row;
        const uint8_t *codes = task->codes + index * (p->k / p->pack);
        const uint8_t *scales = task->scales + index * (p->k / group);
        float32x4_t sum = vdupq_n_f32(0);
        for (size_t k = 0; k < p->k; k += group) {
            if (!(k % 1024) && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float scale = task->factors[scales[k / group]];
            for (size_t i = k; i < k + group; i += 4) {
                float32x4_t a = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + i), 16));
                const float *table = task->values;
                float32x4_t weights;
                if (p->pack == 2) {
                    const uint8_t *ids = codes + i / 2;
                    weights = vcombine_f32(vld1_f32(table + 2 * ids[0]), vld1_f32(table + 2 * ids[1]));
                } else {
                    const uint8_t *ids = codes + i;
                    weights = (float32x4_t){table[ids[0]], table[ids[1]], table[ids[2]], table[ids[3]]};
                }
                sum = vfmaq_f32(sum, a, vmulq_n_f32(weights, scale));
            }
        }
        task->out[item * p->rows + row] = vaddvq_f32(sum);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_routed_lookup_neon(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;
    size_t tiles = (p->rows + TILE - 1) / TILE;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], outputs[0], tiles};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->tokens * p->routes * tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_routed_lookup_neon_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values', 'factors')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor, factors: Tensor) -> tuple[Tensor, ...]:\n"
           "    tokens, routes = Dim(indices, 0), Dim(indices, 1)\n"
           "    rows, groups = Dim(codes, 1), Dim(scales, 2)\n"
           "    selected = Gather(codes, indices=indices)\n"
           "    scale_ids = Gather(scales, indices=indices)\n"
           "    decoded = Gather(values, indices=Reshape(Cast(selected, \"int64\"), (-1, 1)))\n"
           "    scale = Gather(factors, indices=Reshape(Cast(scale_ids, \"int64\"), (-1, 1)))\n"
           "    blocks = Reshape(decoded, (tokens, routes, rows, groups, -1))\n"
           "    scaled = Mul(blocks, Reshape(scale, (tokens, routes, rows, groups, 1)))\n"
           "    weights = Reshape(scaled, (tokens, routes, rows, Dim(x, 3)))\n"
           "    return (Matmul(x, Permute(weights, (0, 1, 3, 2))),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values, factors = inputs\n"
           "    out = c.outputs[0]\n"
           "    if tuple(v.dtype for v in inputs) != ('bf16', 'int64', 'uint8', 'uint8', 'fp32', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 activations, int64 routes, byte codes and FP32 tables and result')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3, 3, 2, 2):\n"
           "        raise ValueError('expected routed vectors, expert banks and lookup tables')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in inputs):\n"
           "        raise ValueError('routed lookup requires contiguous inputs')\n"
           "    tokens, routes, one = indices.shape\n"
           "    if one.value != 1 or x.shape[0] != tokens or x.shape[2].value != 1:\n"
           "        raise ValueError('expected one index and one activation vector per route')\n"
           "    if x.shape[1].value != 1 and x.shape[1] != routes:\n"
           "        raise ValueError('expected shared or per-route activations')\n"
           "    experts, rows, width = codes.shape\n"
           "    k = x.shape[3].value\n"
           "    pack = values.shape[1].value\n"
           "    if values.shape[0].value != 256 or tuple(d.value for d in factors.shape) != (256, 1) or pack not in (1, 2):\n"
           "        raise ValueError('expected a scale and one or two values per byte')\n"
           "    group = 32 // pack\n"
           "    if not k or k % group or width.value != k // pack:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // group:\n"
           "        raise ValueError('expected one scale per 8 pairs or 32 single values')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, pack=pack, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_routed_lookup_neon_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"pack", "size_t", offsetof(Parameters, pack), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
    };
    static const size_t inputs[] = {2, 8, 1, 1, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_routed_lookup_neon_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
