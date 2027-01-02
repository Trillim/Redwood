typedef struct {
    unsigned int length;
    unsigned int width;
    unsigned int block;
    unsigned int gate_length;
    unsigned int count;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void block_pool(
    device const float *keys [[buffer(0)]], device const float *gates [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]
) {
    float logits[8];
    float largest = -INFINITY;
    uint base = pos.y * p.block;
    for (uint i = 0; i < p.block; ++i) {
        uint row = min(base + i, p.length - 1);
        float score = gates[row * p.width + pos.x] + bias[i * p.width + pos.x];
        logits[i] = score;
        largest = max(largest, score);
    }
    float sum = 0.0f, value = 0.0f;
    for (uint i = 0; i < p.block; ++i) {
        uint row = min(base + i, p.length - 1);
        float w = precise::exp(logits[i] - largest);
        sum += w;
        value += w * keys[row * p.width + pos.x];
    }
    out[pos.y * p.width + pos.x] = value / sum;
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_block_pool);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->gate_length < p->length || !p->width || p->gate_length > UINT32_MAX / p->width ||
        !p->block || p->block > 8 ||
        p->count != ((size_t)p->length + p->block - 1) / p->block ||
        p->width > UINT32_MAX / p->block) return REDWOOD_ERROR;
    inputs[1] = (size_t)p->gate_length * p->width * sizeof(float);
    inputs[0] = p->length * p->width * sizeof(float);
    inputs[2] = p->block * p->width * sizeof(float);
    outputs[0] = p->count * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_block_pool(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->width, p->count, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_block_pool, "block_pool", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_block_pool_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def BlockPool(keys: Tensor, gates: Tensor, bias: Tensor, *, block: int):\n"
           "    length = Dim(keys, 0)\n"
           "    count = FloorDiv(Add(length, block - 1), block)\n"
           "    ids = Reshape(Minimum(Iota(Mul(count, block)), Sub(length, 1)), (count, block, 1))\n"
           "    logits = Gather(gates, indices=ids)\n"
           "    p = Softmax(Add(logits, bias), axis=1)\n"
           "    return Sum(Mul(Gather(keys, indices=ids), p), axes=(1,))\n"
           "\n"
           "def pattern(keys: Tensor, gates: Tensor, bias: Tensor, *, block: int):\n"
           "    return (BlockPool(keys, gates, bias, block=block),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    keys, gates, bias = (c.inputs[n] for n in ('keys', 'gates', 'bias'))\n"
           "    n, width = keys.shape\n"
           "    block = c.attrs['block']\n"
           "    if (not 1 <= block <= 8 or keys.shape[1:] != gates.shape[1:] or len(bias.shape) != 2 or\n"
           "        bias.shape[0].value != block or bias.shape[1] != width or c.outputs[0].shape[1:] != (width,)):\n"
           "        raise ValueError('expected block-by-channel bias and matching keys and gates')\n"
           "    return dict(length=n, gate_length=gates.shape[0], width=width, block=block, count=c.outputs[0].shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_block_pool_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"length", "uint32_t", offsetof(Parameters, length), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"block", "uint32_t", offsetof(Parameters, block), NULL},
        {"gate_length", "uint32_t", offsetof(Parameters, gate_length), NULL},
        {"count", "uint32_t", offsetof(Parameters, count), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_block_pool_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
