typedef struct {
    unsigned int rows;
    unsigned int streams;
    unsigned int width;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void stream_residual(
    device const float *residual [[buffer(0)]], device const float *post [[buffer(1)]],
    device const float *x [[buffer(2)]], device float *out [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]
) {
    uint base = pos.y * p.streams;
    float value = x[pos.y * p.width + pos.x];
    for (uint j = 0; j < p.streams; ++j) {
        uint index = (base + j) * p.width + pos.x;
        out[index] = residual[index] + value * post[base + j];
    }
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_stream_residual);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->streams || !p->width || p->rows > UINT32_MAX / p->width / p->streams) return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->rows * p->streams * p->width * sizeof(float);
    inputs[1] = p->rows * p->streams * sizeof(float);
    inputs[2] = p->rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_stream_residual(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->width, p->rows, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_stream_residual, "stream_residual", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_stream_residual_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def StreamResidual(residual: Tensor, post: Tensor, x: Tensor):\n"
           "    return Add(residual, Mul(post, Reshape(x, (-1, 1, Dim(x, 1)))))\n"
           "\n"
           "def pattern(residual: Tensor, post: Tensor, x: Tensor):\n"
           "    return (StreamResidual(residual, post, x),)\n"
           "\n"
           "def bind(c):\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'fp32' or t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous FP32 tensors')\n"
           "    h, post, x = (c.inputs[n] for n in ('residual', 'post', 'x'))\n"
           "    rows, streams, width = h.shape\n"
           "    if (x.shape != (rows, width) or post.shape[:2] != (rows, streams) or\n"
           "        len(post.shape) != 3 or post.shape[2].value != 1 or c.outputs[0].shape != h.shape):\n"
           "        raise ValueError('expected one gate per stream and one update per row')\n"
           "    return dict(rows=rows, streams=streams, width=width)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_stream_residual_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"streams", "uint32_t", offsetof(Parameters, streams), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_stream_residual_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
