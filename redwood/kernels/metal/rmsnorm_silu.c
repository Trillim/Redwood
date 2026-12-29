#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows;
    size_t width;
    unsigned int input_dtype;
    unsigned int weight_dtype;
    unsigned int norm_dtype;
    unsigned int gate_dtype;
    unsigned int cast_dtype;
    unsigned int sigmoid;
    float eps;
    float weight_offset;
} Parameters;

#if defined(__METAL_VERSION__)

enum { FP16 = 9, BF16, FP32 };

static inline float load(device const ushort *data, size_t index, uint dtype) {
    if (dtype == FP32) return reinterpret_cast<device const float *>(data)[index];
    if (dtype == FP16) return float(as_type<half>(data[index]));
    return as_type<float>(uint(data[index]) << 16);
}

static inline float rounded(float x, uint dtype) {
    if (dtype == FP32) return x;
    if (dtype == FP16) return float(half(x));
    uint bits = as_type<uint>(x);
    uint result = (bits & 0x7fffffffu) > 0x7f800000u
        ? bits | 0x400000u : bits + 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(result & 0xffff0000u);
}

static inline float sigmoid(float x, uint dtype) {
    float e = rounded(exp(-abs(x)), dtype);
    float denominator = rounded(e + 1.0f, dtype);
    return x >= 0.0f ? 1.0f / denominator : rounded(e / denominator, dtype);
}

template<uint norm = 0, typename Index = size_t>
kernel void normalize_and_gate(
    device const ushort *input [[buffer(0)]],
    device const ushort *weight [[buffer(1)]],
    device const ushort *gate [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant Parameters &p [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]],
    uint2 group_size [[threads_per_threadgroup]]
) {
    Index start = pos.y * Index(p.width);
    float sum = 0.0f;
    for (Index i = pos.x; i < p.width; i += group_size.x) {
        float x = rounded(load(input, start + i, norm ? FP32 : p.input_dtype), norm ? norm : p.cast_dtype);
        sum += x * x;
    }
    sum = simd_sum(sum);
    // Short rows occupy one SIMD group. Wider rows share the whole threadgroup.
    threadgroup float sums[8];
    if (group_size.x > 32) {
        uint lane = pos.x % 32;
        if (lane == 0) sums[pos.x / 32] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(lane < group_size.x / 32 ? sums[lane] : 0.0f);
    }
    float denominator = sqrt(sum / float(p.width) + p.eps);
    for (Index i = pos.x; i < p.width; i += group_size.x) {
        float x = rounded(load(input, start + i, norm ? FP32 : p.input_dtype), norm ? norm : p.cast_dtype);
        float w = load(weight, i, norm ? FP32 : p.weight_dtype) + p.weight_offset;
        float normalized = rounded((x / denominator) * w, norm ? norm : p.norm_dtype);
        float g = load(gate, start + i, norm ? norm : p.gate_dtype);
        float scale = sigmoid(g, norm ? norm : p.gate_dtype);
        output[start + i] = normalized * (p.sigmoid ? scale : g * scale);
    }
}

template [[host_name("normalize_and_gate")]] kernel decltype(normalize_and_gate<>) normalize_and_gate<>;
template [[host_name("float_gate")]] kernel decltype(normalize_and_gate<FP32, uint>) normalize_and_gate<FP32, uint>;
template [[host_name("half_gate")]] kernel decltype(normalize_and_gate<FP16, uint>) normalize_and_gate<FP16, uint>;
template [[host_name("mixed_gate")]] kernel decltype(normalize_and_gate<BF16, uint>) normalize_and_gate<BF16, uint>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_rmsnorm_silu);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width > UINT32_MAX || p->rows > UINT32_MAX ||
        p->rows > SIZE_MAX / sizeof(float) / p->width ||
        !isfinite(p->eps) || p->eps < 0.0f || !isfinite(p->weight_offset) ||
        !redwood_float(p->input_dtype) || !redwood_float(p->weight_dtype) ||
        !redwood_float(p->cast_dtype) || p->sigmoid > 1 ||
        !redwood_float(p->norm_dtype) || !redwood_float(p->gate_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t count = p->rows * p->width;
    inputs[0] = count * redwood_itemsize(p->input_dtype);
    inputs[1] = p->width * redwood_itemsize(p->weight_dtype);
    inputs[2] = count * redwood_itemsize(p->gate_dtype);
    outputs[0] = count * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    if (output || (input != 0 && input != 2)) return false;
    return !p || (input == 0 ? p->input_dtype : p->gate_dtype) == REDWOOD_FP32;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_rmsnorm_silu(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    size_t threads = p->width <= 256 ? 32 : p->width <= 1024 ? 128 : 256;
    const RedwoodMetalGrid grid = {{threads, p->rows, 1}, {threads, threads == 32 ? 4 : 1, 1}};
    const char *entry = "normalize_and_gate";
    if (p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
        p->cast_dtype == p->norm_dtype && p->gate_dtype == p->norm_dtype &&
        p->width <= UINT32_MAX - threads && p->rows <= UINT32_MAX / p->width) {
        if (p->norm_dtype == REDWOOD_FP16) entry = "half_gate";
        if (p->norm_dtype == REDWOOD_BF16) entry = "mixed_gate";
        if (p->norm_dtype == REDWOOD_FP32) entry = "float_gate";
    }
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_rmsnorm_silu, entry, bindings, grid);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_metal_rmsnorm_silu_rdl(void) {
    return "from redwood.rdl import Add, Cast, Div, DType, Mean, Mul, Reshape, RMSNorm, Sigmoid, Silu, Sqrt, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product\n"
           "physical_inputs = ('x', 'weight', 'gate')\n"
           "def bind(c):\n"
           "    cast = 'source' in c.inputs\n"
           "    x = c.inputs['source' if cast else 'x']\n"
           "    sigmoid = 'sigmoid_gate' in c.inputs\n"
           "    w, g = c.inputs['weight'], c.inputs['sigmoid_gate' if sigmoid else 'gate']\n"
           "    dtype = c.attrs.get('dtype') or 'fp32'\n"
           "    if cast and (x.dtype != 'fp32' or dtype not in ('bf16', 'fp16')):\n"
           "        raise ValueError('gated RMSNorm fuses FP32 input casts to BF16 or FP16')\n"
           "    if not x.shape or w.shape != x.shape[-1:] or g.shape != c.outputs[0].shape:\n"
           "        raise ValueError('gated RMSNorm requires channel weights and an unbroadcast gate')\n"
           "    if g.shape != x.shape and (not sigmoid or _product(x.shape) != _product(g.shape)):\n"
           "        raise ValueError('gated RMSNorm requires matching rows and a channel vector')\n"
           "    if dtype not in ('fp16', 'bf16', 'fp32') or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('gated RMSNorm requires a floating norm and FP32 output')\n"
           "    for t in (x, w, g, *c.outputs):\n"
           "        if t.dtype not in ('fp16', 'bf16', 'fp32') or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('gated RMSNorm requires contiguous floating tensors')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=x.shape[-1], input_dtype=_DTYPE_IDS[x.dtype],\n"
           "                cast_dtype=_DTYPE_IDS[dtype if cast else 'fp32'],\n"
           "                weight_dtype=_DTYPE_IDS[w.dtype], norm_dtype=_DTYPE_IDS[dtype], gate_dtype=_DTYPE_IDS[g.dtype],\n"
           "                sigmoid=int(sigmoid), eps=float(c.attrs.get('eps', 1e-6)), weight_offset=float(c.attrs.get('weight_offset', 0.0)))\n"
           "def pattern(x: Tensor, weight: Tensor, gate: Tensor, *, eps: float, weight_offset: float = 0.0,\n"
           "            dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "    return (Mul(Cast(y, 'fp32'), Silu(gate)),)\n"
           "def with_cast(source: Tensor, weight: Tensor, gate: Tensor, *, eps: float, dtype: DType,\n"
           "              weight_offset: float = 0.0) -> tuple[Tensor, ...]:\n"
           "    # Expose the FP32 numerator cast inserted by inference ahead of division.\n"
           "    x = Cast(source, dtype)\n"
           "    ms = Mean(Mul(x, x), axes=(-1,), keepdims=True)\n"
           "    norm = Div(Cast(x, 'fp32'), Sqrt(Add(ms, eps)))\n"
           "    y = Cast(Mul(norm, Add(weight, weight_offset)), dtype)\n"
           "    return (Mul(Cast(y, 'fp32'), Silu(gate)),)\n"
           "def gated(x: Tensor, weight: Tensor, sigmoid_gate: Tensor, *, eps: float, weight_offset: float = 0.0,\n"
           "          dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    y = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "    return (Mul(y, Sigmoid(sigmoid_gate)),)\n"
           "def merged(x: Tensor, weight: Tensor, sigmoid_gate: Tensor, *, shape: tuple) -> tuple[Tensor, ...]:\n"
           "    y = Reshape(RMSNorm(x, weight=weight), shape)\n"
           "    return (Mul(y, Sigmoid(sigmoid_gate)),)\n"
           "operands = ('x', 'weight', 'sigmoid_gate')\n"
           "pattern_variants = {with_cast: ('source', 'weight', 'gate'), gated: operands, merged: operands}\n";
}

#pragma clang diagnostic pop

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_rmsnorm_silu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"norm_dtype", "uint32_t", offsetof(Parameters, norm_dtype), NULL},
        {"gate_dtype", "uint32_t", offsetof(Parameters, gate_dtype), NULL},
        {"cast_dtype", "uint32_t", offsetof(Parameters, cast_dtype), NULL},
        {"sigmoid", "uint32_t", offsetof(Parameters, sigmoid), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_rmsnorm_silu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
