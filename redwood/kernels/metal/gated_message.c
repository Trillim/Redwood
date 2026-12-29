#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, width, rank;
} Parameters;

#if defined(__METAL_VERSION__)

#pragma clang fp reassociate(off) contract(off)
static inline float gate(float v) {
    float e = exp(-abs(2.0f * v));
    return 2.0f * ((v >= 0.0f ? 1.0f : e) / (1.0f + e)) - 1.0f;
}

static inline float update(float x, float message, float forget, float gain) {
    return (1.0f - gate(forget)) * x + gate(gain) * message;
}

kernel void vector_update(
    device const float *x [[buffer(0)]], device const float *message [[buffer(1)]],
    device const bfloat4 *hidden [[buffer(2)]], device const bfloat4 *forget [[buffer(3)]],
    device const bfloat4 *gain [[buffer(4)]], device float *out [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint col = pos.x / 32, stride = p.rank / 4;
    float f = 0, g = 0;
    for (uint k = lane; k < stride; k += 32) {
        float4 h = float4(hidden[pos.y * stride + k]);
        f += dot(h, float4(forget[col * stride + k]));
        g += dot(h, float4(gain[col * stride + k]));
    }
    f = simd_sum(f);
    g = simd_sum(g);
    uint i = pos.y * p.width + col;
    if (!lane) out[i] = update(x[i], message[i], f, g);
}

kernel void matrix_update(
    device const float *x [[buffer(0)]], device const float *message [[buffer(1)]],
    device const bfloat *hidden [[buffer(2)]], device const bfloat *forget [[buffer(3)]],
    device const bfloat *gain [[buffer(4)]], device float *out [[buffer(5)]],
    constant Parameters &p [[buffer(6)]], uint2 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Slide the final fragment back into range and write only its new rows.
    uint start = pos.y * 8, row = min(start, uint(p.rows) - 8);
    uint col = pos.x / 32 * 16;
    simdgroup_float8x8 f[2], g[2];
    for (uint j = 0; j < 2; ++j) {
        f[j] = simdgroup_float8x8(0);
        g[j] = simdgroup_float8x8(0);
    }
    for (uint k = 0; k < p.rank; k += 8) {
        simdgroup_matrix<bfloat, 8, 8> h;
        simdgroup_load(h, hidden + row * p.rank + k, p.rank);
        for (uint j = 0; j < 2; ++j) {
            simdgroup_matrix<bfloat, 8, 8> a, b;
            uint offset = (col + j * 8) * p.rank + k;
            simdgroup_load(a, forget + offset, p.rank, ulong2(0), true);
            simdgroup_load(b, gain + offset, p.rank, ulong2(0), true);
            simdgroup_multiply_accumulate(f[j], h, a, f[j]);
            simdgroup_multiply_accumulate(g[j], h, b, g[j]);
        }
    }
    // Each lane owns two adjacent columns of an 8 by 8 fragment.
    row += ((lane & 16) >> 2) + ((lane >> 1) & 3);
    col += ((lane & 8) >> 1) + ((lane & 1) << 1);
    if (row < start) return;
    for (uint j = 0; j < 2; ++j) {
        for (uint t = 0; t < 2; ++t) {
            uint i = row * p.width + col + j * 8 + t;
            out[i] = update(x[i], message[i], f[j].thread_elements()[t], g[j].thread_elements()[t]);
        }
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_gated_message);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || !p->rank || p->width % 16 || p->rank % 8 ||
        p->width > UINT32_MAX / 32 || p->rank > UINT32_MAX / p->width ||
        p->rows > UINT32_MAX / p->width || p->rows > UINT32_MAX / p->rank) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = outputs[0] = p->rows * p->width * sizeof(float);
    inputs[2] = p->rows * p->rank * sizeof(uint16_t);
    inputs[3] = inputs[4] = p->width * p->rank * sizeof(uint16_t);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gated_message(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {inputs[4], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    if (p->rows < 8) {
        const RedwoodMetalGrid grid = {{p->width * 32, p->rows, 1}, {128, 1, 1}};
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_message, "vector_update", bindings, grid);
    }
    const RedwoodMetalGrid grid = {{p->width / 16 * 32, (p->rows + 7) / 8, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gated_message, "matrix_update", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gated_message_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def GatedMessage(\n"
           "    x: Tensor, message: Tensor, hidden: Tensor, forget_weight: Tensor, gain_weight: Tensor\n"
           ") -> Tensor:\n"
           "    state = Cast(hidden, 'fp32')\n"
           "    forget = Tanh(Linear(state, forget_weight))\n"
           "    gain = Tanh(Linear(state, gain_weight))\n"
           "    return Add(Mul(Sub(Constant(1.0), forget), x), Mul(gain, message))\n"
           "def pattern(x: Tensor, message: Tensor, hidden: Tensor, forget_weight: Tensor, gain_weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (GatedMessage(x, message, hidden, forget_weight, gain_weight),)\n"
           "def bind(c):\n"
           "    x, msg, h, f, g = (c.inputs[n] for n in ('x', 'message', 'hidden', 'forget_weight', 'gain_weight'))\n"
           "    if len(x.shape) != 2 or x.shape != msg.shape or len(h.shape) != 2 or h.shape[0] != x.shape[0]:\n"
           "        raise ValueError('expected matching controller rows')\n"
           "    if f.shape != (x.shape[1], h.shape[1]) or f.shape != g.shape:\n"
           "        raise ValueError('expected matching controller projections')\n"
           "    if not f.shape[0].value or f.shape[0].value % 16 or not f.shape[1].value or f.shape[1].value % 8:\n"
           "        raise ValueError('expected aligned controller matrices')\n"
           "    if x.dtype != 'fp32' or msg.dtype != 'fp32' or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('expected FP32 residuals')\n"
           "    if any(t.dtype != 'bf16' for t in (h, f, g)):\n"
           "        raise ValueError('expected BF16 projections')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (*c.inputs.values(), *c.outputs)):\n"
           "        raise ValueError('expected contiguous matrices')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], rank=h.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gated_message_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
    };
    static const size_t inputs[] = {4, 4, 8, 8, 8}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 5, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gated_message_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16
    };
    return &caps;
}

#endif
