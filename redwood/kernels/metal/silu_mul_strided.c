#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    size_t a_row_stride;
    size_t a_column_stride;
    size_t b_row_stride;
    size_t b_column_stride;
} Parameters;

#if defined(__METAL_VERSION__)

kernel void apply(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant Parameters &p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    float gate = a[pos.y * p.a_row_stride + pos.x * p.a_column_stride];
    float up = b[pos.y * p.b_row_stride + pos.x * p.b_column_stride];
    float e = exp(-abs(gate));
    float probability = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    output[pos.y * p.width + pos.x] = (gate * probability) * up;
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_silu_mul_strided);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->rows, p->width};
    const size_t a_strides[] = {p->a_row_stride, p->a_column_stride};
    const size_t b_strides[] = {p->b_row_stride, p->b_column_stride};
    size_t a, b;
    if (p->rows > UINT32_MAX || p->width > UINT32_MAX ||
        p->rows * p->width > SIZE_MAX / sizeof(float) ||
        !redwood_span(2, shape, a_strides, &a) || a > SIZE_MAX / sizeof(float) ||
        !redwood_span(2, shape, b_strides, &b) || b > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = a * sizeof(float);
    inputs[1] = b * sizeof(float);
    outputs[0] = p->rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    if (!p || output || input > 1) return false;
    return input == 0 ? p->a_row_stride == p->width && p->a_column_stride == 1
                      : p->b_row_stride == p->width && p->b_column_stride == 1;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_silu_mul_strided(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{p->width, p->rows, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_silu_mul_strided, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_silu_mul_strided_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "from redwood.compiler.passes.infer import _expression\n"
           "def bind(c):\n"
           "    a, b, output = c.inputs['a'], c.inputs['b'], c.outputs[0]\n"
           "    if not output.shape or any(t.dtype != 'fp32' or t.shape != output.shape for t in (a, b, output)):\n"
           "        raise ValueError('gate activation requires matching FP32 tensors')\n"
           "    def matrix(t):\n"
           "        strides = t.strides or _contiguous_strides(t.shape)\n"
           "        axes = [(d, s) for d, s in zip(t.shape[:-1], strides[:-1]) if d.value != 1]\n"
           "        row = axes[-1][1] if axes else t.shape[-1]\n"
           "        expected = row\n"
           "        for dimension, stride in reversed(axes):\n"
           "            if stride != expected:\n"
           "                raise ValueError('gate activation requires regularly strided rows')\n"
           "            expected = _expression('mul', expected, dimension)\n"
           "        return row, strides[-1]\n"
           "    if all(not t.strides or t.strides == _contiguous_strides(t.shape) for t in (a, b)):\n"
           "        raise ValueError('contiguous SiLU-Mul uses a separate kernel')\n"
           "    ar, ac = matrix(a)\n"
           "    br, bc = matrix(b)\n"
           "    return dict(rows=_product(output.shape[:-1]), width=output.shape[-1], a_row_stride=ar,\n"
           "                a_column_stride=ac, b_row_stride=br, b_column_stride=bc)\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(Silu(a), b),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_silu_mul_strided_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"a_row_stride", "size_t", offsetof(Parameters, a_row_stride), NULL},
        {"a_column_stride", "size_t", offsetof(Parameters, a_column_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, b_row_stride), NULL},
        {"b_column_stride", "size_t", offsetof(Parameters, b_column_stride), NULL}
    };
    static const size_t inputs[] = {4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_silu_mul_strided_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
