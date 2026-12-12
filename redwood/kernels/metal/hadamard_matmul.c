typedef struct {
    unsigned int width, row_stride;
    float scale;
} HadamardLayout;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void hadamard(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant HadamardLayout &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    input += row * p.row_stride;
    output += row * p.width;
    if (p.width < 4) {
        float a = input[0], b = p.width == 2 ? input[1] : 0.0f;
        output[0] = (a + b) * p.scale;
        if (p.width == 2) output[1] = (a - b) * p.scale;
        return;
    }

    // Perform two stages in registers, then exchange butterflies within each SIMD group.
    float4 x = *reinterpret_cast<device const packed_float4 *>(input + 4 * lane);
    x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    x = float4(x.xy + x.zw, x.xy - x.zw);
    uint lanes = p.width / 4;
    for (uint step = 1; step < min(lanes, 32u); step *= 2) {
        float4 other = simd_shuffle_xor(x, ushort(step));
        x = lane & step ? other - x : x + other;
    }
    threadgroup float4 shared[1024];
    for (uint step = 32; step < lanes; step *= 2) {
        shared[lane] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 other = shared[lane ^ step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x = lane & step ? other - x : x + other;
    }
    *reinterpret_cast<device packed_float4 *>(output + 4 * lane) = x * p.scale;
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_hadamard_matmul);

typedef struct {
    size_t rows, width, row_stride;
    float scale;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->rows, p->width}, strides[] = {p->row_stride, 1};
    size_t span;
    if (!p->width || p->width > 4096 || (p->width & (p->width - 1)) ||
        p->rows > UINT32_MAX / p->width || !redwood_span(2, shape, strides, &span) ||
        span > UINT32_MAX) return REDWOOD_ERROR;
    inputs[0] = span * sizeof(float);
    outputs[0] = p->rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 && (!p || p->rows <= 1 || p->row_stride == p->width);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_hadamard_matmul(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    HadamardLayout layout = {p->width, p->row_stride, p->scale};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    const size_t threads = (p->width + 3) / 4;
    const RedwoodMetalGrid grid = {{threads * p->rows, 1, 1}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_hadamard_matmul, "hadamard", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_hadamard_matmul_rdl(void) {
    return "import numpy as np\n"
           "from redwood.rdl import Matmul, Mul, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x',)\n"
           "def pattern(x: Tensor, matrix: Tensor, multiplier: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(Matmul(x, matrix), multiplier),)\n"
           "def bind(c):\n"
           "    x, matrix = c.inputs['x'], c.inputs['matrix']\n"
           "    multiplier = c.attrs['multiplier']._producer\n"
           "    if not multiplier or multiplier.op != 'constant' or c.inputs['multiplier'].shape or c.inputs['multiplier'].dtype != 'fp32':\n"
           "        raise ValueError('requires constant FP32 scale')\n"
           "    scale = float(multiplier.args.value)\n"
           "    origin = c.attrs['matrix']._producer\n"
           "    if not origin or origin.op != 'constant' or not isinstance(origin.args.value, np.ndarray):\n"
           "        raise ValueError('requires constant Sylvester matrix')\n"
           "    h = origin.args.value\n"
           "    if x.dtype != 'fp32' or matrix.dtype != 'fp32' or c.outputs[0].dtype != 'fp32' or len(x.shape) != 2:\n"
           "        raise ValueError('requires rank-two FP32 inputs')\n"
           "    width = x.shape[1].value\n"
           "    if not width or width > 4096 or width & (width - 1) or h.shape != (width, width):\n"
           "        raise ValueError('requires square transform of power-of-two width up to 4096')\n"
           "    while h.shape[0] > 1:\n"
           "        n = h.shape[0] // 2\n"
           "        quadrant = h[:n, :n]\n"
           "        if not (np.array_equal(h[:n, n:], quadrant) and np.array_equal(h[n:, :n], quadrant)\n"
           "                and np.array_equal(h[n:, n:], -quadrant)):\n"
           "            raise ValueError('requires Sylvester matrix')\n"
           "        h = quadrant\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    if h[0, 0] != 1 or strides[1].value != 1:\n"
           "        raise ValueError('requires Sylvester matrix and contiguous channels')\n"
           "    return dict(rows=x.shape[0], width=width, row_stride=strides[0], scale=scale)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_hadamard_matmul_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"row_stride", "size_t", offsetof(Parameters, row_stride), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL}
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_hadamard_matmul_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
