typedef struct {
    unsigned int rows, width;
    float eps, next_eps, weight_offset;
} Parameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

static inline ushort pack(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline float unpack(ushort value) {
    return as_type<float>(uint(value) << 16);
}

static inline float norm(float sum, float eps, uint width, uint tid, threadgroup float *totals) {
    float part = simd_sum(sum);
    uint lane = tid % 32;
    if (!lane) totals[tid / 32] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A 1,024-thread row contributes exactly one partial sum per lane.
    float squares = simd_sum(totals[lane]);
    return sqrt(squares / float(width) + eps);
}

kernel void dual_rmsnorm(
    device const ushort *x [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device const ushort *residual [[buffer(2)]],
    device const ushort *next_weight [[buffer(3)]],
    device ushort *updated [[buffer(4)]],
    device ushort *output [[buffer(5)]],
    constant Parameters &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint offset = gid.y * p.width;
    threadgroup float first[32], second[32];
    float sum = 0.0f;
    for (uint i = gid.x; i < p.width; i += 1024) {
        float value = unpack(x[offset + i]);
        sum += value * value;
    }
    float denominator = norm(sum, p.eps, p.width, gid.x, first);
    sum = 0.0f;
    for (uint i = gid.x; i < p.width; i += 1024) {
        float value = unpack(x[offset + i]) / denominator * (unpack(weight[i]) + p.weight_offset);
        // Both RMSNorm and the residual addition produce BF16.
        ushort y = pack(unpack(residual[offset + i]) + unpack(pack(value)));
        updated[offset + i] = y;
        sum += unpack(y) * unpack(y);
    }
    denominator = norm(sum, p.next_eps, p.width, gid.x, second);
    for (uint i = gid.x; i < p.width; i += 1024) {
        float value = unpack(updated[offset + i]) / denominator;
        output[offset + i] = pack(value * (unpack(next_weight[i]) + p.weight_offset));
    }
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_dual_rmsnorm);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->width <= 1024 || p->width > UINT32_MAX - 1024 || p->rows > UINT32_MAX / p->width ||
        !isfinite(p->eps) || p->eps < 0 || !isfinite(p->next_eps) || p->next_eps < 0 ||
        !isfinite(p->weight_offset)) return REDWOOD_ERROR;
    inputs[0] = inputs[2] = outputs[0] = outputs[1] = (size_t)p->rows * p->width * sizeof(uint16_t);
    inputs[1] = inputs[3] = (size_t)p->width * sizeof(uint16_t);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return (output == 0 && input == 2) || (output == 1 && input == 0);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_dual_rmsnorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{1024, p->rows, 1}, {1024, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_dual_rmsnorm, "dual_rmsnorm", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_dual_rmsnorm_rdl(void) {
    return "from redwood.rdl import Add, RMSNorm, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor, weight: Tensor, residual: Tensor, next_weight: Tensor, *,\n"
           "            eps: float, next_eps: float, weight_offset: float) -> tuple[Tensor, ...]:\n"
           "    update = RMSNorm(x, weight=weight, weight_offset=weight_offset, eps=eps, dtype='bf16')\n"
           "    y = Add(residual, update)\n"
           "    return y, RMSNorm(y, weight=next_weight, weight_offset=weight_offset, eps=next_eps, dtype='bf16')\n"
           "def bind(c):\n"
           "    x, w, r, nw = (c.inputs[name] for name in ('x', 'weight', 'residual', 'next_weight'))\n"
           "    if not x.shape or w.shape != x.shape[-1:] or nw.shape != w.shape or x.shape != r.shape:\n"
           "        raise ValueError('requires matching residual and channel vectors')\n"
           "    if not x.shape[-1].value or x.shape[-1].value <= 1024:\n"
           "        raise ValueError('requires wide rows')\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.dtype != 'bf16' or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous BF16 operands')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], eps=c.attrs['eps'],\n"
           "                next_eps=c.attrs['next_eps'], weight_offset=c.attrs['weight_offset'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_dual_rmsnorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "uint32_t", offsetof(Parameters, rows), NULL},
        {"width", "uint32_t", offsetof(Parameters, width), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"next_eps", "float", offsetof(Parameters, next_eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {2, 2, 2, 2}, outputs[] = {2, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 2, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_dual_rmsnorm_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
