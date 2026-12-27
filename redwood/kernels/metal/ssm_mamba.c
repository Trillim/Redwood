#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, channels, width, b_stride, b_column, c_stride, c_column;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void selective_scan(
    device const float *x [[buffer(0)]], device const float *a [[buffer(1)]],
    device const float *b [[buffer(2)]], device const float *c [[buffer(3)]],
    device const float *delta [[buffer(4)]], device const float *skip [[buffer(5)]],
    device const float *initial [[buffer(6)]], device long *counter [[buffer(7)]],
    device float *final_state [[buffer(8)]], device float *out [[buffer(9)]],
    constant Parameters &p [[buffer(10)]], uint2 pos [[thread_position_in_grid]]
) {
    // A SIMD group owns one channel. Each lane carries its recurrent state across tokens.
    uint n = pos.x, d = pos.y;
    uint index = d * uint(p.width) + n;
    bool live = n < p.width;
    float state = live ? initial[index] : 0.0f;
    float rate = live ? a[index] : 0.0f;
    for (uint t = 0; t < p.tokens; ++t) {
        uint j = t * uint(p.channels) + d;
        float dt = delta[j], input = x[j];
        float term = 0.0f;
        if (live) {
            state = state * precise::exp(dt * rate) + (dt * input) * b[t * p.b_stride + n * p.b_column];
            term = state * c[t * p.c_stride + n * p.c_column];
        }
        float value = simd_sum(term);
        if (!n) out[j] = value + input * skip[d];
    }
    if (live) final_state[index] = state;
    if (!d && !n) *counter = p.tokens;
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_ssm_mamba);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->channels || !p->width || p->width > 32 ||
        p->channels > UINT32_MAX / p->width || p->tokens > UINT32_MAX / p->channels) return REDWOOD_ERROR;
    const size_t shape[] = {p->tokens, p->width};
    const size_t strides[][2] = {{p->b_stride, p->b_column}, {p->c_stride, p->c_column}};
    for (size_t i = 0; i < 2; ++i) {
        size_t span;
        if (!redwood_span(2, shape, strides[i], &span) || span > UINT32_MAX) return REDWOOD_ERROR;
        inputs[i + 2] = span * sizeof(float);
    }
    inputs[0] = inputs[4] = outputs[2] = p->tokens * p->channels * sizeof(float);
    inputs[1] = inputs[6] = outputs[1] = p->channels * p->width * sizeof(float);
    inputs[5] = p->channels * sizeof(float);
    outputs[0] = sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 6;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_ssm_mamba(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {p->tokens ? inputs[0] : inputs[6], 0}, {inputs[1], 0},
        {p->tokens ? inputs[2] : inputs[6], 0}, {p->tokens ? inputs[3] : inputs[6], 0},
        {p->tokens ? inputs[4] : inputs[6], 0}, {inputs[5], 0},
        {inputs[6], 0}, {outputs[0], 0}, {outputs[1], 0},
        {p->tokens ? outputs[2] : outputs[1], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{32, p->channels, 1}, {32, 4, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_ssm_mamba, "selective_scan", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_ssm_mamba_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'a', 'b', 'c', 'delta', 'skip', 'initial.1')\n"
           "def pattern(initial: tuple, x: Tensor, a: Tensor, b: Tensor, c: Tensor, delta: Tensor, skip: Tensor):\n"
           "    def step(values):\n"
           "        i, memory, result = values\n"
           "        xt = Take(x, i, rank=2, index_rank=0)\n"
           "        dt = Reshape(Take(delta, i, rank=2, index_rank=0), (-1, 1))\n"
           "        bt = Take(b, i, rank=2, index_rank=0)\n"
           "        ct = Take(c, i, rank=2, index_rank=0)\n"
           "        update = Mul(Mul(dt, Reshape(xt, (-1, 1))), bt)\n"
           "        memory = Add(Mul(memory, Exp(Mul(dt, a))), update)\n"
           "        token = Add(Sum(Mul(memory, ct), axes=(-1,)), Mul(xt, skip))\n"
           "        result = Scatter(result, indices=Reshape(i, (1,)), values=token)\n"
           "        return Add(i, 1), memory, result\n"
           "    return While((Constant(0), initial[1], initial[2]),\n"
           "                 condition=lambda s: Compare(s[0], Dim(x, 0), predicate='lt'), body=step)\n"
           "def bind(context):\n"
           "    x, a, b, c, delta, skip, memory = (context.inputs[k] for k in physical_inputs)\n"
           "    counter, state, result = context.outputs\n"
           "    tokens, channels = x.shape\n"
           "    _, width = a.shape\n"
           "    if width.value is None or not 1 <= width.value <= 32 or a.shape != (channels, width):\n"
           "        raise ValueError('requires one to 32 states per channel')\n"
           "    if memory.shape != a.shape or state.shape != a.shape or skip.shape != (channels,):\n"
           "        raise ValueError('incompatible state dimensions')\n"
           "    if (counter.shape or counter.dtype != 'int64' or delta.shape != x.shape or result.shape != x.shape or\n"
           "            context.inputs['initial.2'].shape != x.shape or b.shape != (tokens, width) or c.shape != b.shape):\n"
           "        raise ValueError('incompatible selective scan dimensions')\n"
           "    for v in (x, a, delta, skip, memory, state, result):\n"
           "        if v.dtype != 'fp32' or v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous FP32 inputs and outputs')\n"
           "    def stride(v):\n"
           "        strides = v.strides or _contiguous_strides(v.shape)\n"
           "        if v.dtype != 'fp32':\n"
           "            raise ValueError('requires FP32 state coefficients')\n"
           "        return strides\n"
           "    bs, bc = stride(b)\n"
           "    cs, cc = stride(c)\n"
           "    return dict(tokens=tokens, channels=channels, width=width, b_stride=bs, b_column=bc, c_stride=cs, c_column=cc)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_ssm_mamba_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"b_stride", "size_t", offsetof(Parameters, b_stride), NULL},
        {"b_column", "size_t", offsetof(Parameters, b_column), NULL},
        {"c_stride", "size_t", offsetof(Parameters, c_stride), NULL},
        {"c_column", "size_t", offsetof(Parameters, c_column), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 4}, outputs[] = {8, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        7, 3, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_ssm_mamba_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}
#endif
