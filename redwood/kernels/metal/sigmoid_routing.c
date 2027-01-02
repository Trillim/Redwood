#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

enum { LANES = 32, MAX_COLUMNS = 16 };

typedef struct {
    size_t rows, width, routes;
    float scale;
} Parameters;

#if defined(__METAL_VERSION__)

// One SIMD group ranks each row. Bias affects selection only.
template<uint COLUMNS>
kernel void choose(
    device const float *logits [[buffer(0)]], device const float *bias [[buffer(1)]],
    device long *indices [[buffer(2)]], device float *weights [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float scores[COLUMNS], ranked[COLUMNS];
    uint used = 0;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < COLUMNS; ++c) {
        uint id = c * LANES + lane;
        float x = id < p.width ? logits[row * p.width + id] : 0;
        float e = exp(-abs(x));
        scores[c] = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
        ranked[c] = id < p.width ? scores[c] + bias[id] : -INFINITY;
    }
    uint selected = 0;
    float weight = 0, sum = 0;
    for (uint t = 0; t < p.routes; ++t) {
        // Argmax resets at a NaN. The last remaining NaN wins if nothing follows it.
        uint start = 0;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < COLUMNS; ++c) {
            bool nan = (as_type<uint>(ranked[c]) & 0x7fffffffu) > 0x7f800000u;
            if (nan && !(used & (1u << c))) start = c * LANES + lane + 1;
        }
        start = simd_max(start);
        float best = -INFINITY;
        uint index = UINT_MAX;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < COLUMNS; ++c) {
            uint id = c * LANES + lane;
            if (id >= start && id < p.width && !(used & (1u << c)) && (index == UINT_MAX || ranked[c] > best)) {
                best = ranked[c];
                index = id;
            }
        }
        float high = simd_max(best);
        uint winner = simd_min(best == high ? index : UINT_MAX);
        if (winner == UINT_MAX) winner = start - 1;
        if (lane == winner % LANES) used |= 1u << (winner / LANES);
        float score = simd_shuffle(scores[winner / LANES], ushort(winner % LANES));
        sum += score;
        if (lane == t) {
            selected = winner;
            weight = score;
        }
    }
    // Use the same reduction order as the standalone Metal Sum.
    if (p.routes >= 16) sum = simd_sum(weight);
    if (lane < p.routes) {
        indices[row * p.routes + lane] = selected;
        weights[row * p.routes + lane] = precise::divide(weight, sum + 1e-20f) * p.scale;
    }
}

template [[host_name("choose_short")]] kernel decltype(choose<8>) choose<8>;
template [[host_name("choose_long")]] kernel decltype(choose<MAX_COLUMNS>) choose<MAX_COLUMNS>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_sigmoid_routing);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->routes || p->routes > LANES || p->routes > p->width || p->width > MAX_COLUMNS * LANES ||
        p->rows > UINT32_MAX / LANES || !isfinite(p->scale)) return REDWOOD_ERROR;
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->width * sizeof(float);
    outputs[0] = p->rows * p->routes * sizeof(int64_t);
    outputs[1] = p->rows * p->routes * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_sigmoid_routing(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->rows * LANES, 1, 1}, {LANES, 1, 1}};
    const char *entry = p->width <= 8 * LANES ? "choose_short" : "choose_long";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_sigmoid_routing, entry, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_sigmoid_routing_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def SigmoidRouting(logits: Tensor, bias: Tensor, *, routes: int, scale: float) -> tuple[Tensor, Tensor]:\n"
           "    scores = Sigmoid(logits)\n"
           "    _, selected = TopK(Add(scores, bias), k=routes, rank=2)\n"
           "    indices = Reshape(selected, (Dim(scores, 0), routes, 1))\n"
           "    positions = Mul(Iota(Dim(scores, 0)), Dim(scores, 1))\n"
           "    offsets = Add(selected, Reshape(positions, (-1, 1)))\n"
           "    weights = Gather(Reshape(scores, (-1,)), indices=Reshape(offsets, (-1, routes, 1)))\n"
           "    weights = Div(weights, Add(Sum(weights, axes=(1,), keepdims=True), 1e-20))\n"
           "    return indices, Reshape(Mul(weights, scale), (-1, routes, 1))\n"
           "def pattern(logits: Tensor, bias: Tensor, *, routes: int, scale: float) -> tuple[Tensor, ...]:\n"
           "    return SigmoidRouting(logits, bias, routes=routes, scale=scale)\n"
           "def bind(c):\n"
           "    x, bias = c.inputs['logits'], c.inputs['bias']\n"
           "    if len(x.shape) != 2 or bias.shape != x.shape[1:] or x.dtype != 'fp32' or bias.dtype != 'fp32':\n"
           "        raise ValueError('expected FP32 rows and per-expert bias')\n"
           "    if c.outputs[0].dtype != 'int64' or c.outputs[1].dtype != 'fp32':\n"
           "        raise ValueError('expected INT64 indices and FP32 weights')\n"
           "    for t in (x, bias, *c.outputs):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous routing tensors')\n"
           "    routes = c.attrs['routes']\n"
           "    width = x.shape[1].value\n"
           "    if width is None or not 1 <= routes <= min(width, 32) or width > 512:\n"
           "        raise ValueError('expected up to 32 routes and 512 experts')\n"
           "    return dict(rows=x.shape[0], width=width, routes=routes, scale=c.attrs['scale'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_sigmoid_routing_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL},
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {8, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 2, 2, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_sigmoid_routing_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
