typedef struct {
    unsigned int width, row_stride, blocks, input_dtype, output_dtype;
    float scale;
} SignedLayout;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

kernel void signed_hadamard(
    device const uchar *input [[buffer(0)]],
    device const float *signs [[buffer(1)]],
    device uchar *output [[buffer(2)]],
    constant SignedLayout &p [[buffer(3)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint column = block.x * p.width + 4 * lane;
    uint index = block.y * p.row_stride + column;
    float4 x;
    if (p.input_dtype == 11) {
        x = *reinterpret_cast<device const packed_float4 *>(input + ulong(index) * 4);
    } else {
        ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(input + ulong(index) * 2);
        x = p.input_dtype == 10 ? as_type<float4>(uint4(bits) << 16) : float4(as_type<half4>(bits));
    }
    x *= *reinterpret_cast<device const packed_float4 *>(signs + column);

    // Perform two stages in registers, then exchange butterflies within each SIMD group.
    x = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    x = float4(x.xy + x.zw, x.xy - x.zw);
    uint lanes = p.width / 4;
    for (uint step = 1; step < min(lanes, 32u); step *= 2) {
        float4 other = simd_shuffle_xor(x, ushort(step));
        x = lane & step ? other - x : x + other;
    }
    // Transpose once so each remaining butterfly stays within one SIMD group.
    threadgroup float4 shared[1024];
    if (lanes > 32) {
        shared[lane] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint groups = lanes / 32;
        uint source = (lane % groups) * 32 + lane / groups;
        x = shared[source];
        for (uint step = 1; step < groups; step *= 2) {
            float4 other = simd_shuffle_xor(x, ushort(step));
            x = lane & step ? other - x : x + other;
        }
        column = block.x * p.width + 4 * source;
    }
    uint destination = block.y * p.blocks * p.width + column;
    x *= p.scale;
    if (p.output_dtype == 9) {
        reinterpret_cast<device packed_half4 *>(output)[destination / 4] = half4(x);
    } else {
        reinterpret_cast<device packed_float4 *>(output)[destination / 4] = x;
    }
}

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_hadamard_signed);

typedef struct {
    size_t rows, channels, row_stride, width;
    uint32_t input_dtype, output_dtype;
    float scale;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->rows, p->channels}, strides[] = {p->row_stride, 1};
    size_t span;
    if ((p->output_dtype != REDWOOD_FP16 && p->output_dtype != REDWOOD_FP32) ||
        p->width < 4 || p->width > 4096 || (p->width & (p->width - 1)) ||
        !redwood_float(p->input_dtype) || !p->channels || p->channels > UINT32_MAX ||
        p->channels % p->width || p->rows > UINT32_MAX / p->channels ||
        !redwood_span(2, shape, strides, &span) ||
        span > UINT32_MAX) return REDWOOD_ERROR;
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = p->channels * sizeof(float);
    outputs[0] = p->rows * p->channels * redwood_itemsize(p->output_dtype);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return p && output == 0 && input == 0 && p->input_dtype == p->output_dtype &&
           (p->rows <= 1 || p->row_stride == p->channels);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_hadamard_signed(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    size_t blocks = p->channels / p->width, threads = p->width / 4;
    SignedLayout layout = {p->width, p->row_stride, blocks, p->input_dtype, p->output_dtype, p->scale};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{threads * blocks, p->rows, 1}, {threads, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_hadamard_signed, "signed_hadamard", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_hadamard_signed_rdl(void) {
    return "import numpy as np\n"
           "from redwood.rdl import Cast, DType, Matmul, Mul, Reshape, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype\n"
           "import math\n"
           "from redwood.rdl import Add, Constant, Construct, Dim, Stack, Sub, Take\n"
           "physical_inputs = ('x', 'signs')\n"
           "def pattern(x: Tensor, signs: Tensor, matrix: Tensor, multiplier: Tensor, *, shape: tuple, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    if len(shape) != 2 or not isinstance(shape[0], int) or shape[0] != -1 or not isinstance(shape[1], int):\n"
           "        raise ValueError('requires equal-width transform blocks')\n"
           "    blocks = Reshape(Mul(Cast(x, 'fp32'), signs), shape)\n"
           "    result = Mul(Matmul(blocks, matrix), multiplier)\n"
           "    return (Cast(result, dtype) if dtype else result,)\n"
           "def bind(c):\n"
           "    x, signs = c.inputs['x'], c.inputs['signs']\n"
           "    width = c.attrs['shape'][1] if 'matrix' in c.inputs else c.attrs['block_size']\n"
           "    if len(x.shape) != 2 or x.dtype not in ('fp32', 'fp16', 'bf16') or signs.dtype != 'fp32':\n"
           "        raise ValueError('requires floating activations and FP32 signs')\n"
           "    if signs.shape != x.shape[1:] or (signs.strides and signs.strides[0].value != 1):\n"
           "        raise ValueError('requires a contiguous per-channel sign vector')\n"
           "    channels = x.shape[1].value\n"
           "    if not channels or width < 4 or width > 4096 or width & (width - 1) or channels % width:\n"
           "        raise ValueError('requires power-of-two transform blocks that divide the channels')\n"
           "    return _parameters(c, x, width, channels)\n"
           "\n"
           "@Construct\n"
           "def SignedHadamard(x, signs, *, block_size):\n"
           "    if block_size <= 0 or block_size & (block_size - 1):\n"
           "        raise ValueError(\"Hadamard block size must be a positive power of two\")\n"
           "    value = Reshape(Mul(x, signs), (-1, block_size))\n"
           "    half = 1\n"
           "    while half < block_size:\n"
           "        pairs = Reshape(value, (-1, 2, half))\n"
           "        left = Take(pairs, Constant(0), axis=1, rank=3, index_rank=0)\n"
           "        right = Take(pairs, Constant(1), axis=1, rank=3, index_rank=0)\n"
           "        value = Reshape(Stack((Add(left, right), Sub(left, right)), axis=1, rank=2), (-1, block_size))\n"
           "        half *= 2\n"
           "    return Mul(Reshape(value, (Dim(x, 0), Dim(x, 1))), 1.0 / math.sqrt(block_size))\n"
           "\n"
           "def butterfly(x: Tensor, signs: Tensor, *, block_size: int) -> tuple[Tensor, ...]:\n"
           "    return (SignedHadamard(x, signs, block_size=block_size),)\n"
           "pattern_variants = {butterfly: physical_inputs}\n"
           "def _matrix_scale(c, width):\n"
           "    multiplier = c.attrs['multiplier']._producer\n"
           "    if not multiplier or multiplier.op != 'constant' or c.inputs['multiplier'].shape or c.inputs['multiplier'].dtype != 'fp32':\n"
           "        raise ValueError('requires a constant FP32 scale')\n"
           "    scale = float(multiplier.args.value)\n"
           "    origin = c.attrs['matrix']._producer\n"
           "    if not origin or origin.op != 'constant' or not isinstance(origin.args.value, np.ndarray):\n"
           "        raise ValueError('requires a constant Sylvester matrix')\n"
           "    h = origin.args.value\n"
           "    if c.inputs['matrix'].dtype != 'fp32' or h.shape != (width, width) or c.outputs[0].dtype not in ('fp16', 'fp32'):\n"
           "        raise ValueError('requires a square FP32 transform and FP16 or FP32 output')\n"
           "    while h.shape[0] > 1:\n"
           "        n = h.shape[0] // 2\n"
           "        quadrant = h[:n, :n]\n"
           "        if not (np.array_equal(h[:n, n:], quadrant) and np.array_equal(h[n:, :n], quadrant)\n"
           "                and np.array_equal(h[n:, n:], -quadrant)):\n"
           "            raise ValueError('requires Sylvester matrix')\n"
           "        h = quadrant\n"
           "    if h[0, 0] != 1:\n"
           "        raise ValueError('requires Sylvester matrix')\n"
           "    return scale\n"
           "def _parameters(c, x, width, channels):\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    if strides[1].value != 1:\n"
           "        raise ValueError('requires contiguous channels')\n"
           "    if 'matrix' in c.inputs:\n"
           "        scale = _matrix_scale(c, width)\n"
           "    else:\n"
           "        if x.dtype != 'fp32' or c.outputs[0].dtype != 'fp32' or c.outputs[0].shape != x.shape:\n"
           "            raise ValueError('requires matching FP32 transform rows')\n"
           "        scale = 1.0 / math.sqrt(width)\n"
           "    return dict(rows=x.shape[0], channels=channels, row_stride=strides[0], width=width,\n"
           "                input_dtype=_native_dtype(x.dtype), output_dtype=_native_dtype(c.outputs[0].dtype), scale=scale)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_hadamard_signed_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"row_stride", "size_t", offsetof(Parameters, row_stride), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL}
    };
    static const size_t inputs[] = {2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_hadamard_signed_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
