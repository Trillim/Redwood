#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, queries, width, k;
} Parameters;

#if defined(__METAL_VERSION__)

// Accumulate the weighted rows without materializing a gathered tensor.
kernel void readout(device const float4 *bank [[buffer(0)]], device const long *idx [[buffer(1)]],
                    device const float *weights [[buffer(2)]], device float4 *out [[buffer(3)]],
                    constant Parameters &p [[buffer(4)]], device atomic_uint *error [[buffer(5)]],
                    uint2 id [[thread_position_in_grid]]) {
    float4 z = 0.f;
    for (uint j = 0; j < p.k; j++) {
        uint item = id.y * p.k + j;
        long row = idx[item];
        if (ulong(row) >= p.rows) {
            atomic_store_explicit(error, 1u, memory_order_relaxed);
            return;
        }
        z += bank[uint(row) * (p.width / 4) + id.x] * weights[item];
    }
    out[id.y * (p.width / 4) + id.x] = z;
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_weighted_gather_sum);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->rows > 65536 || !p->width || p->width % 4 || p->width > 16384 ||
        p->queries > 65536 || p->k > 256) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->queries * p->k * sizeof(int64_t);
    inputs[2] = p->queries * p->k * sizeof(float);
    outputs[0] = p->queries * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_weighted_gather_sum(void *const *outputs, const void *const *inputs,
                                                               void *scratch, const void *parameters,
                                                               const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    // Empty inputs have no Metal buffer. The shader skips their loads.
    const RedwoodMetalBinding b[] = {
        {p->rows ? inputs[0] : outputs[0], 0}, {p->k ? inputs[1] : outputs[0], 0},
        {p->k ? inputs[2] : outputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}, {NULL, 0}
    };
    const RedwoodMetalGrid g = {{p->width / 4, p->queries, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_weighted_gather_sum, "readout", b, g);
}

REDWOOD_KERNEL const char *redwood_metal_weighted_gather_sum_rdl(void) {
    return "from redwood.rdl import Tensor, Sum, Mul, Gather\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(bank: Tensor, idx: Tensor, w: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Sum(Mul(Gather(bank, indices=idx), w), axes=(1,)),)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    bank, idx, w = (ctx.inputs[n] for n in ('bank', 'idx', 'w'))\n"
           "    for x, dt in zip((bank, idx, w), ('fp32', 'int64', 'fp32')):\n"
           "        if x.dtype != dt or x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32 values and int64 indices')\n"
           "    if len(bank.shape) != 2 or bank.maximum_shape[0] > 65536:\n"
           "        raise ValueError('expected a bounded matrix')\n"
           "    if len(idx.shape) != 3 or idx.shape[-1].value != 1 or idx.shape != w.shape:\n"
           "        raise ValueError('expected [queries, k, 1] indices and weights')\n"
           "    width = bank.shape[1].value\n"
           "    if (\n"
           "        not width\n"
           "        or width % 4\n"
           "        or width > 16384\n"
           "        or idx.maximum_shape[0] > 65536\n"
           "        or idx.maximum_shape[1] > 256\n"
           "    ):\n"
           "        raise ValueError('unsupported row size or number of matches')\n"
           "    return dict(rows=bank.shape[0], queries=idx.shape[0], width=bank.shape[1], k=idx.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_weighted_gather_sum_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"queries", "size_t", offsetof(Parameters, queries), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
    };
    static const size_t inputs[] = {16, 8, 4}, outputs[] = {16};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_weighted_gather_sum_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
