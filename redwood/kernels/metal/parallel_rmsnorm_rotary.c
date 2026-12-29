typedef struct {
    unsigned int tokens, heads, k_heads, dim, rotary_dim;
    unsigned int position_stride, dtype, weight_dtype, interleaved, scaled;
    float eps, weight_offset, amplitude;
} RotaryParameters;

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;

static inline float unpack(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline float unpack(float value) { return value; }
static inline float unpack(half value) { return float(value); }

template<typename T>
static inline T pack(float value) { return T(value); }

template<>
inline ushort pack<ushort>(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

template<typename T>
static inline T normalized(
    device const T *x, device const ushort *weight, uint i,
    float denominator, constant RotaryParameters &p
) {
    float value = unpack(x[i]);
    if (p.scaled) {
        // The scalar query multiplier acts on the rounded RMSNorm output.
        T y = pack<T>(value / denominator);
        return weight ? pack<T>(unpack(y) * unpack(weight[0])) : y;
    }
    float w;
    if (p.weight_dtype == 11) w = reinterpret_cast<device const float *>(weight)[i];
    else if (p.weight_dtype == 10) w = unpack(weight[i]);
    else w = float(as_type<half>(weight[i]));
    return pack<T>(value / denominator * (w + p.weight_offset));
}

template<typename T>
kernel void parallel_rmsnorm_rotary(
    device const T *q [[buffer(0)]],
    device const ushort *q_weight [[buffer(1)]],
    device const T *k [[buffer(2)]],
    device const ushort *k_weight [[buffer(3)]],
    device const long *positions [[buffer(4)]],
    device const float *q_frequency [[buffer(5)]],
    device const float *k_frequency [[buffer(6)]],
    device T *q_out [[buffer(7)]],
    device T *k_out [[buffer(8)]],
    constant RotaryParameters &p [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // Each SIMD group owns a complete head, with query and key heads sharing one grid.
    uint lane = gid.x, head = gid.y, token = gid.z;
    bool key = head >= p.heads;
    uint row = key ? token * p.k_heads + (head - p.heads) : token * p.heads + head;
    auto x = (key ? k : q) + row * p.dim;
    auto weight = key ? (p.scaled ? nullptr : k_weight) : q_weight;
    auto frequency = key ? k_frequency : q_frequency;
    auto output = (key ? k_out : q_out) + row * p.dim;

    float sum = 0.0f;
    for (uint i = lane; i < p.dim; i += 32) {
        float value = unpack(x[i]);
        sum += value * value;
    }
    float denominator = sqrt(simd_sum(sum) / float(p.dim) + p.eps);
    float position = float(positions[token * p.position_stride]);
    uint pairs = p.rotary_dim / 2;
    for (uint pair = lane; pair < pairs; pair += 32) {
        uint a = p.interleaved ? pair * 2 : pair;
        uint b = p.interleaved ? a + 1 : a + pairs;
        float cosine, sine = precise::sincos(position * frequency[pair], cosine);
        cosine *= p.amplitude;
        sine *= p.amplitude;
        // Preserve the rounding boundary between RMSNorm and rotation.
        float first = unpack(normalized(x, weight, a, denominator, p));
        float second = unpack(normalized(x, weight, b, denominator, p));
        output[a] = pack<T>(first * cosine - second * sine);
        output[b] = pack<T>(second * cosine + first * sine);
    }
    for (uint i = p.rotary_dim + lane; i < p.dim; i += 32) {
        output[i] = normalized(x, weight, i, denominator, p);
    }
}

template<typename T>
kernel void parallel_rotary(
    device const T *q [[buffer(0)]],
    device const T *k [[buffer(1)]],
    device const long *positions [[buffer(2)]],
    device const float *q_frequency [[buffer(3)]],
    device const float *k_frequency [[buffer(4)]],
    device T *q_out [[buffer(5)]],
    device T *k_out [[buffer(6)]],
    constant RotaryParameters &p [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint pair = gid.x, head = gid.y, token = gid.z;
    bool key = head >= p.heads;
    uint row = key ? token * p.k_heads + (head - p.heads) : token * p.heads + head;
    auto x = (key ? k : q) + row * p.dim;
    auto output = (key ? k_out : q_out) + row * p.dim;
    uint pairs = p.rotary_dim / 2;
    if (pair >= pairs) {
        uint i = 2 * pair;
        output[i] = x[i];
        if (i + 1 < p.dim) output[i + 1] = x[i + 1];
        return;
    }
    auto frequency = key ? k_frequency : q_frequency;
    uint a = p.interleaved ? pair * 2 : pair;
    uint b = p.interleaved ? a + 1 : a + pairs;
    float position = float(positions[token * p.position_stride]);
    float cosine, sine = precise::sincos(position * frequency[pair], cosine);
    cosine *= p.amplitude;
    sine *= p.amplitude;
    float first = unpack(x[a]), second = unpack(x[b]);
    output[a] = pack<T>(first * cosine - second * sine);
    output[b] = pack<T>(second * cosine + first * sine);
}

#define INSTANTIATE(function, type, suffix) \
    template [[host_name(#function suffix)]] kernel decltype(function<type>) function<type>
INSTANTIATE(parallel_rmsnorm_rotary, ushort, "");
INSTANTIATE(parallel_rmsnorm_rotary, half, "_fp16");
INSTANTIATE(parallel_rmsnorm_rotary, float, "_fp32");
INSTANTIATE(parallel_rotary, ushort, "");
INSTANTIATE(parallel_rotary, half, "_fp16");
INSTANTIATE(parallel_rotary, float, "_fp32");

#else
#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_parallel_rmsnorm_rotary);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const RotaryParameters *p = parameters;
    if (!redwood_float(p->dtype) || !p->rotary_dim || p->rotary_dim % 2 || p->rotary_dim > p->dim ||
        p->dim > UINT32_MAX - 32 || p->heads > UINT32_MAX - p->k_heads ||
        (size_t)p->tokens * p->heads > UINT32_MAX / p->dim ||
        (size_t)p->tokens * p->k_heads > UINT32_MAX / p->dim ||
        (p->weight_dtype && !redwood_float(p->weight_dtype)) ||
        p->position_stride > 1 || p->interleaved > 1 || p->scaled > 1 || (p->scaled && (p->weight_dtype || p->dtype != REDWOOD_BF16)) ||
        !isfinite(p->eps) || p->eps < 0 || !isfinite(p->weight_offset) || !isfinite(p->amplitude)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = (size_t)p->tokens * p->heads * p->dim * redwood_itemsize(p->dtype);
    inputs[2] = outputs[1] = (size_t)p->tokens * p->k_heads * p->dim * redwood_itemsize(p->dtype);
    inputs[4] = (p->position_stride ? p->tokens : 1) * sizeof(int64_t);
    inputs[5] = inputs[6] = (p->rotary_dim / 2) * sizeof(float);
    inputs[1] = inputs[3] = p->scaled ? sizeof(uint16_t) :
        p->weight_dtype ? p->dim * redwood_itemsize(p->weight_dtype) : inputs[5];
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return (output == 0 && input == 0) || (output == 1 && input == 2);
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_parallel_rmsnorm_rotary(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const RotaryParameters *p = parameters;
    if (!p->weight_dtype && !p->scaled) {
        const RedwoodMetalBinding bindings[] = {
            {inputs[0], 0}, {inputs[2], 0}, {inputs[4], 0}, {inputs[5], 0}, {inputs[6], 0},
            {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}
        };
        bool in_place = outputs[0] == inputs[0] && outputs[1] == inputs[2];
        size_t width = in_place ? p->rotary_dim : p->dim;
        const RedwoodMetalGrid grid = {{(width + 1) / 2, p->heads + p->k_heads, p->tokens}, {32, 4, 1}};
        const char *shader = p->dtype == REDWOOD_FP32 ? "parallel_rotary_fp32" :
            p->dtype == REDWOOD_FP16 ? "parallel_rotary_fp16" : "parallel_rotary";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_rmsnorm_rotary, shader, bindings, grid);
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0},
        {inputs[4], 0}, {inputs[5], 0}, {inputs[6], 0}, {outputs[0], 0}, {outputs[1], 0},
        {p, sizeof(*p)}
    };
    const RedwoodMetalGrid grid = {{32, p->heads + p->k_heads, p->tokens}, {32, 4, 1}};
    const char *shader = p->dtype == REDWOOD_FP32 ? "parallel_rmsnorm_rotary_fp32" :
        p->dtype == REDWOOD_FP16 ? "parallel_rmsnorm_rotary_fp16" : "parallel_rmsnorm_rotary";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_parallel_rmsnorm_rotary, shader, bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_parallel_rmsnorm_rotary_rdl(void) {
    return "from redwood.rdl import DType, Mul, RMSNorm, Rotary, Tensor\n"
           "from redwood.compiler.kernels.bindings import _broadcast_strides, _contiguous_strides, _DTYPE_IDS\n"
           "physical_inputs = ('x', 'weight', 'k', 'k_weight', 'positions', 'frequency', 'k_frequency')\n"
           "def pattern(x: Tensor, weight: Tensor, k: Tensor, k_weight: Tensor, positions: Tensor,\n"
           "            frequency: Tensor, k_frequency: Tensor, *, eps: float, weight_offset: float,\n"
           "            dim: int, dtype: DType, theta: float, interleaved: bool, amplitude: float) -> tuple[Tensor, ...]:\n"
           "    q = RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "    k = RMSNorm(k, weight=k_weight, eps=eps, weight_offset=weight_offset, dtype=dtype)\n"
           "    return plain(q, k, positions, frequency, k_frequency, dim=dim, theta=theta,\n"
           "                 interleaved=interleaved, amplitude=amplitude, dtype=dtype)\n"
           "def plain(x: Tensor, k: Tensor, positions: Tensor, frequency: Tensor, k_frequency: Tensor, *,\n"
           "          dim: int, dtype: DType, theta: float, interleaved: bool, amplitude: float) -> tuple[Tensor, ...]:\n"
           "    return (Rotary(x, positions, dim=dim, theta=theta, frequencies=frequency,\n"
           "                   interleaved=interleaved, amplitude=amplitude, dtype=dtype),\n"
           "            Rotary(k, positions, dim=dim, theta=theta, frequencies=k_frequency,\n"
           "                   interleaved=interleaved, amplitude=amplitude, dtype=dtype))\n"
           "plain_inputs = ('x', 'frequency', 'k', 'k_frequency', 'positions', 'frequency', 'k_frequency')\n"
           "def scaled(x: Tensor, scale: Tensor, k: Tensor, positions: Tensor, frequency: Tensor, k_frequency: Tensor, *,\n"
           "           dim: int, theta: float, interleaved: bool, amplitude: float, dtype: DType, eps: float = 1e-5) -> tuple[Tensor, ...]:\n"
           "    q = Mul(RMSNorm(x, eps=eps, dtype=dtype), scale)\n"
           "    k = RMSNorm(k, eps=eps, dtype=dtype)\n"
           "    return plain(q, k, positions, frequency, k_frequency, dim=dim, theta=theta,\n"
           "                 interleaved=interleaved, amplitude=amplitude, dtype=dtype)\n"
           "scaled_inputs = ('x', 'scale', 'k', 'scale', 'positions', 'frequency', 'k_frequency')\n"
           "pattern_variants = {plain: plain_inputs, scaled: scaled_inputs}\n"
           "def bind(c):\n"
           "    normalized = 'weight' in c.inputs\n"
           "    query_scaled = 'scale' in c.inputs\n"
           "    names = physical_inputs if normalized else scaled_inputs if query_scaled else plain_inputs\n"
           "    x, w, k, kw, positions, freq, kfreq = (c.inputs[name] for name in names)\n"
           "    if len(x.shape) != 3 or len(k.shape) != 3 or x.shape[::2] != k.shape[::2]:\n"
           "        raise ValueError('token or head dimension mismatch')\n"
           "    if x.dtype not in ('bf16', 'fp16', 'fp32') or any(t.dtype != x.dtype for t in (k, *c.outputs)):\n"
           "        raise ValueError('unsupported rotary dtype')\n"
           "    if query_scaled and (x.dtype != 'bf16' or w.dtype != 'bf16' or w.shape):\n"
           "        raise ValueError('requires a BF16 scalar query scale')\n"
           "    if normalized and (w.dtype not in ('fp16', 'bf16', 'fp32') or w.dtype != kw.dtype or\n"
           "                       w.shape != x.shape[-1:] or kw.shape != w.shape):\n"
           "        raise ValueError('incompatible normalization vectors')\n"
           "    if positions.dtype != 'int64' or len(positions.shape) != 1:\n"
           "        raise ValueError('expected INT64 positions')\n"
           "    dim = c.attrs['dim']\n"
           "    for f in (freq, kfreq):\n"
           "        if f.dtype != 'fp32' or len(f.shape) != 1 or f.shape[0].value != dim // 2:\n"
           "            raise ValueError('invalid frequency vector')\n"
           "    for t in (*c.inputs.values(), *c.outputs):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    stride = _broadcast_strides(positions.shape, x.shape[:1], positions.strides)[0]\n"
           "    return dict(tokens=x.shape[0], heads=x.shape[1], k_heads=k.shape[1], dim=x.shape[2],\n"
           "                rotary_dim=dim, position_stride=stride, dtype=_DTYPE_IDS[x.dtype], weight_dtype=_DTYPE_IDS[w.dtype] if normalized else 0,\n"
           "                interleaved=int(c.attrs['interleaved']), scaled=int(query_scaled), eps=float(c.attrs.get('eps', 0.0)),\n"
           "                weight_offset=float(c.attrs.get('weight_offset', 0.0)), amplitude=float(c.attrs['amplitude']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_parallel_rmsnorm_rotary_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "uint32_t", offsetof(RotaryParameters, tokens), NULL},
        {"heads", "uint32_t", offsetof(RotaryParameters, heads), NULL},
        {"k_heads", "uint32_t", offsetof(RotaryParameters, k_heads), NULL},
        {"dim", "uint32_t", offsetof(RotaryParameters, dim), NULL},
        {"rotary_dim", "uint32_t", offsetof(RotaryParameters, rotary_dim), NULL},
        {"position_stride", "uint32_t", offsetof(RotaryParameters, position_stride), NULL},
        {"dtype", "uint32_t", offsetof(RotaryParameters, dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(RotaryParameters, weight_dtype), NULL},
        {"interleaved", "uint32_t", offsetof(RotaryParameters, interleaved), NULL},
        {"scaled", "uint32_t", offsetof(RotaryParameters, scaled), NULL},
        {"eps", "float", offsetof(RotaryParameters, eps), NULL},
        {"weight_offset", "float", offsetof(RotaryParameters, weight_offset), NULL},
        {"amplitude", "float", offsetof(RotaryParameters, amplitude), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 8, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(RotaryParameters), REDWOOD_ALIGNOF(RotaryParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 7, 2, requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_parallel_rmsnorm_rotary_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
