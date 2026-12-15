#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    size_t row_stride;
    size_t column_stride;
    unsigned int dtype;
} Parameters;

#if defined(__METAL_VERSION__)

static inline float rounded(float x, uint dtype) {
    if (dtype == 9) return float(half(x));
    uint bits = as_type<uint>(x);
    uint rounded = (bits & 0x7fffffffu) > 0x7f800000u
        ? bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(rounded & 0xffff0000u);
}

static inline float silu(float value, uint dtype) {
    float x = rounded(value, dtype);
    float e = rounded(exp(-abs(x)), dtype);
    float denominator = rounded(e + 1.0f, dtype);
    return x * (x >= 0.0f ? 1.0f / denominator : rounded(e / denominator, dtype));
}

kernel void apply(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant Parameters &p [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]
) {
    float x = input[pos.y * p.row_stride + pos.x * p.column_stride];
    output[pos.y * p.width + pos.x] = silu(x, p.dtype);
}

kernel void transpose(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant Parameters &p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile[32][33];
    uint2 start = group * 32;
    for (uint i = tid.y; i < 32; i += 8) {
        uint row = start.y + tid.x, column = start.x + i;
        if (row < p.rows && column < p.width) {
            tile[i][tid.x] = input[row + column * p.column_stride];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid.y; i < 32; i += 8) {
        uint row = start.y + i, column = start.x + tid.x;
        if (row < p.rows && column < p.width) {
            output[row * p.width + column] = silu(tile[tid.x][i], p.dtype);
        }
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_silu_cast);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->rows, p->width};
    const size_t strides[] = {p->row_stride, p->column_stride};
    size_t span;
    if (p->rows > UINT32_MAX - 31 || p->width > UINT32_MAX - 31 ||
        p->rows * p->width > SIZE_MAX / sizeof(float) ||
        !redwood_span(2, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        (p->dtype != REDWOOD_FP16 && p->dtype != REDWOOD_BF16)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    outputs[0] = p->rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_silu_cast(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    if (p->row_stride == 1 && p->rows >= 16 && p->column_stride >= p->rows) {
        const RedwoodMetalGrid grid = {
            {(p->width + 31) / 32 * 32, (p->rows + 31) / 32 * 8, 1}, {32, 8, 1}
        };
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_silu_cast, "transpose", bindings, grid);
    }
    const RedwoodMetalGrid grid = {{p->width, p->rows, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_silu_cast, "apply", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_silu_cast_rdl(void) {
    return "from redwood.rdl import Cast, DType, Mul, Sigmoid, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "def bind(c):\n"
           "    x, output, dtype = c.inputs['x'], c.outputs[0], c.attrs['dtype']\n"
           "    if x.dtype != 'fp32' or output.dtype != 'fp32' or len(x.shape) != 2 or x.shape != output.shape:\n"
           "        raise ValueError('cast and SiLU requires FP32 matrices')\n"
           "    if dtype not in ('fp16', 'bf16'):\n"
           "        raise ValueError('cast and SiLU requires conversion to FP16 or BF16')\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], row_stride=strides[0],\n"
           "                column_stride=strides[1], dtype=_DTYPE_IDS[dtype])\n"
           "def pattern(x: Tensor, *, dtype: DType) -> tuple[Tensor, ...]:\n"
           "    gate = Cast(x, dtype)\n"
           "    return (Mul(Cast(gate, 'fp32'), Sigmoid(gate)),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_silu_cast_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"row_stride", "size_t", offsetof(Parameters, row_stride), NULL},
        {"column_stride", "size_t", offsetof(Parameters, column_stride), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_silu_cast_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
