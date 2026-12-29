#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, heads, prefix, positions;
    float eps;
} Parameters;

#if defined(__METAL_VERSION__)

// Frequencies for each 32-channel section, rounded as in the RDL rotary table.
constant float freq[16] = {1.0f,
                           0.6218499541282654f,
                           0.386697381734848f,
                           0.24046777188777924f,
                           0.14953488111495972f,
                           0.0929882600903511f,
                           0.057824745774269104f,
                           0.035958316177129745f,
                           0.022360678762197495f,
                           0.01390498410910368f,
                           0.00864681601524353f,
                           0.005377023946493864f,
                           0.0033437013626098633f,
                           0.0020792800933122635f,
                           0.0012930005323141813f,
                           0.0008040525717660785f};

kernel void prepare(device const bfloat2 *x [[buffer(0)]], device const bfloat2 *weight [[buffer(1)]],
                    device const int *position [[buffer(2)]], device const bfloat2 *text [[buffer(3)]],
                    device const bfloat2 *tw [[buffer(4)]], device bfloat2 *out [[buffer(5)]],
                    constant Parameters &p [[buffer(6)]], uint2 id [[thread_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    uint row = id.y, head = id.x / 32;
    uint stride = p.heads * 64;
    uint offset = (row < p.prefix ? row : row - p.prefix) * stride + head * 64;
    if (row < p.prefix) {
        x = text;
        weight = tw;
    }
    float2 v[2];
    float sum = 0;
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        v[i] = float2(x[offset + lane + i * 32]);
        sum += dot(v[i], v[i]);
    }
    float norm = sqrt(simd_sum(sum) / 128.f + p.eps);
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint pair = lane + i * 32;
        float2 a = (v[i] / norm) * float2(weight[pair]);
        float angle = float(position[4 * row + pair / 16]) * freq[pair % 16];
        float c, s = precise::sincos(angle, c);
        out[row * stride + head * 64 + pair] = bfloat2(float2(a.x * c - a.y * s, a.y * c + a.x * s));
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_rmsnorm_axial_rotary);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!isfinite(p->eps) || p->eps < 0 || !p->heads || p->heads > 256 || p->prefix > p->rows || p->rows > 65536 || p->positions != p->rows) {
        return REDWOOD_ERROR;
    }
    size_t bytes = p->heads * 128 * 2;
    inputs[0] = (p->rows - p->prefix) * bytes;
    inputs[1] = inputs[4] = 128 * 2;
    inputs[2] = p->rows * 4 * sizeof(int32_t);
    inputs[3] = p->prefix ? p->prefix * bytes : inputs[0];
    outputs[0] = p->rows * bytes;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rmsnorm_axial_rotary(void *const *outputs, const void *const *inputs,
                                                                void *scratch, const void *parameters,
                                                                const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    const RedwoodMetalBinding bindings[] = {{inputs[0], 0}, {inputs[1], 0},  {inputs[2], 0}, {inputs[3], 0},
                                            {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->heads * 32, p->rows, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm_axial_rotary, "prepare", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_rmsnorm_axial_rotary_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, positions: Tensor, *, eps: float) -> tuple[Tensor, ...]:\n"
           "    h = RMSNorm(x, weight=weight, eps=eps)\n"
           "    return (AxialRotary(h, positions, sections=(32, 32, 32, 32), theta=2000.0, dtype='bf16'),)\n"
           "\n"
           "\n"
           "physical_inputs = ('x', 'weight', 'positions', 'x', 'weight')\n"
           "\n"
           "\n"
           "def joint(x: Tensor, weight: Tensor, positions: Tensor, text: Tensor, tw: Tensor, *, eps: float) -> tuple[Tensor, ...]:\n"
           "    a = RMSNorm(text, weight=tw, eps=eps)\n"
           "    b = RMSNorm(x, weight=weight, eps=eps)\n"
           "    length = Add(Add(Constant(0), Dim(a, 0)), Dim(b, 0))\n"
           "    h = FullLike(a, shape=(length, Dim(a, 1), Dim(a, 2)))\n"
           "    offset = Constant(0)\n"
           "    for v in (a, b):\n"
           "        idx = Reshape(Add(Iota(Dim(v, 0)), offset), (-1, 1))\n"
           "        h = Scatter(h, indices=idx, values=v)\n"
           "        offset = Add(offset, Dim(v, 0))\n"
           "    return (AxialRotary(h, positions, sections=(32, 32, 32, 32), theta=2000.0, dtype='bf16'),)\n"
           "\n"
           "\n"
           "pattern_variants = {joint: ('x', 'weight', 'positions', 'text', 'tw')}\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, w, pos = (c.inputs[n] for n in ('x', 'weight', 'positions'))\n"
           "    if len(x.shape) != 3 or not x.shape[1].value or x.shape[1].value > 256 or x.shape[2].value != 128:\n"
           "        raise ValueError('requires 128-channel heads')\n"
           "    if (\n"
           "        w.shape != x.shape[2:]\n"
           "        or w.dtype != 'bf16'\n"
           "        or x.dtype != 'bf16'\n"
           "        or pos.dtype != 'int32'\n"
           "        or len(pos.shape) != 2\n"
           "        or pos.shape[1].value != 4\n"
           "    ):\n"
           "        raise ValueError('expected BF16 normalization and four rotary coordinates')\n"
           "    if any(n is None or n > 65536 for n in (pos.maximum_shape[0], c.outputs[0].maximum_shape[0])):\n"
           "        raise ValueError('sequence exceeds index range')\n"
           "    prefix = 0\n"
           "    if 'text' in c.inputs:\n"
           "        text, tw = c.inputs['text'], c.inputs['tw']\n"
           "        if (\n"
           "            text.shape[1:] != x.shape[1:]\n"
           "            or tw.shape != w.shape\n"
           "            or text.dtype != 'bf16'\n"
           "            or tw.dtype != 'bf16'\n"
           "            or not text.shape[0].value\n"
           "        ):\n"
           "            raise ValueError('expected a nonempty prefix with matching heads')\n"
           "        prefix = text.shape[0]\n"
           "    for z in (*c.inputs.values(), *c.outputs):\n"
           "        if z.strides and z.strides != _contiguous_strides(z.shape):\n"
           "            raise ValueError('expected contiguous tensors')\n"
           "    return dict(rows=c.outputs[0].shape[0], heads=x.shape[1], prefix=prefix, positions=pos.shape[0], eps=float(c.attrs['eps']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rmsnorm_axial_rotary_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
        {"positions", "size_t", offsetof(Parameters, positions), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  5,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rmsnorm_axial_rotary_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
