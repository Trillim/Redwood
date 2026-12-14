typedef struct {
    unsigned int heads, kv_heads, queries, length, key_dim, value_dim;
    unsigned int q_head, q_token, q_channel;
    unsigned int k_head, k_token, k_channel;
    unsigned int v_head, v_token, v_channel;
    unsigned int q_dtype, k_dtype, v_dtype, output_dtype;
    unsigned int causal, windowed, window, default_scale;
    unsigned int sinks, bias_dtype, bias_head, bias_query, bias_key;
    float scale;
} Attention;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

enum { FP16 = 9, BF16 = 10, FP32 = 11 };

static inline float read_value(device const uchar *data, size_t index, uint dtype) {
    if (dtype == BF16) return as_type<float>(uint(reinterpret_cast<device const ushort *>(data)[index]) << 16);
    if (dtype == FP16) return float(reinterpret_cast<device const half *>(data)[index]);
    return reinterpret_cast<device const float *>(data)[index];
}

static inline float4 read_four(device const uchar *data, size_t index, uint dtype) {
    if (dtype == FP32) return *reinterpret_cast<device const packed_float4 *>(data + index * 4);
    ushort4 bits = *reinterpret_cast<device const packed_ushort4 *>(data + index * 2);
    return dtype == BF16 ? as_type<float4>(uint4(bits) << 16) : float4(as_type<half4>(bits));
}

static inline ushort to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static inline void write_value(device uchar *data, size_t index, uint dtype, float value) {
    if (dtype == BF16) {
        reinterpret_cast<device ushort *>(data)[index] = to_bf16(value);
    } else if (dtype == FP16) {
        reinterpret_cast<device half *>(data)[index] = half(value);
    } else {
        reinterpret_cast<device float *>(data)[index] = value;
    }
}

static inline uint2 bounds(constant Attention &p, uint query) {
    uint position = uint(max(long(query) + p.length - p.queries + 1, 0L));
    return uint2(p.windowed && position > p.window ? position - p.window : 0,
                 p.causal ? position : p.length);
}

template <bool bf16_sinks>
static inline float score(
    device const uchar *bias, constant Attention &p, size_t offset, uint key,
    uint2 limits, float product
) {
    if (key < limits.x || key >= limits.y) return -INFINITY;
    if (bf16_sinks || p.q_dtype == p.k_dtype) {
        if (bf16_sinks || p.q_dtype == BF16) product = as_type<float>(uint(to_bf16(product)) << 16);
        else if (p.q_dtype == FP16) product = float(half(product));
    }
    float value = product * p.scale;
    if (!bf16_sinks && !p.sinks) value += read_value(bias, offset + size_t(key) * p.bias_key, p.bias_dtype) * 1.44269504089f;
    return value;
}

static inline simdgroup_float8x8 expand_bf16(simdgroup_half8x8 bits) {
    simdgroup_float8x8 result;
    for (uint i = 0; i < 2; ++i) {
        result.thread_elements()[i] = as_type<float>(uint(as_type<ushort>(bits.thread_elements()[i])) << 16);
    }
    return result;
}

// During prefill each SIMD group owns eight queries. For a split decode
// it instead owns up to eight query heads sharing the same KV head.
template <uint width, bool bf16_sinks, bool direct>
static inline void attention(
    device const uchar *q, device const uchar *k, device const uchar *v, device const uchar *bias,
    device uchar *output, constant Attention &p, uint blocks, uint3 group, uint lane,
    uint tid, uint simd, threadgroup float *keys, threadgroup float *values
) {
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint ratio = p.heads / p.kv_heads;
    uint head, kv, query, first, last;
    bool active;
    if (blocks) {
        kv = group.y;
        uint relative = 8 * group.z + row;
        active = relative < ratio;
        head = kv * ratio + min(relative, ratio - 1);
        query = 0;
        uint2 limits = bounds(p, 0);
        uint span = (limits.y - limits.x + blocks - 1) / blocks;
        first = limits.x + group.x * span;
        last = min(first + span, limits.y);
    } else {
        head = group.y;
        kv = head / ratio;
        uint start = 32 * group.x;
        active = start + simd * 8 + row < p.queries;
        query = min(start + simd * 8 + row, p.queries - 1);
        first = bounds(p, start).x;
        last = bounds(p, min(start + 31, p.queries - 1)).y;
    }
    uint2 limits = bounds(p, query);
    limits.y = min(limits.y, last);
    size_t offset = size_t(head) * p.bias_head + size_t(query) * p.bias_query;
    size_t q_row = size_t(query) * p.q_token + size_t(head) * p.q_head;
    simdgroup_float8x8 queries[width / 8], acc[width / 8];
    #pragma unroll
    for (uint i = 0; i < width / 8; ++i) {
        acc[i] = simdgroup_float8x8(0);
        thread auto &elements = queries[i].thread_elements();
        for (uint j = 0; j < 2; ++j) {
            uint d = i * 8 + col + j;
            elements[j] = d < p.key_dim ? read_value(q, q_row + size_t(d) * p.q_channel, p.q_dtype) : 0;
        }
    }
    float high = -INFINITY, mass = 0;
    if ((bf16_sinks || p.sinks) && (!blocks || group.x == 0)) {
        high = read_value(bias, head, p.bias_dtype) * 1.44269504089f;
        mass = high > -INFINITY ? 1 : 0;
    }
    bool dense = bf16_sinks || (p.key_dim == width && p.value_dim == width &&
                                p.k_channel == 1 && p.v_channel == 1);
    for (uint token = first; token < last; token += 16) {
        if (!direct) {
            for (uint chunk = tid; chunk < 16 * width / 4; chunk += blocks ? 32 : 128) {
                uint index = token + chunk / (width / 4), d = chunk * 4 % width;
                float4 key = 0, value = 0;
                if (index < last && dense) {
                    key = read_four(k, size_t(index) * p.k_token + size_t(kv) * p.k_head + d, bf16_sinks ? BF16 : p.k_dtype);
                    value = read_four(v, size_t(index) * p.v_token + size_t(kv) * p.v_head + d, bf16_sinks ? BF16 : p.v_dtype);
                } else if (index < last) {
                    size_t ki = size_t(index) * p.k_token + size_t(kv) * p.k_head;
                    size_t vi = size_t(index) * p.v_token + size_t(kv) * p.v_head;
                    for (uint j = 0; j < 4; ++j) {
                        if (d + j < p.key_dim) key[j] = read_value(k, ki + size_t(d + j) * p.k_channel, p.k_dtype);
                        if (d + j < p.value_dim) value[j] = read_value(v, vi + size_t(d + j) * p.v_channel, p.v_dtype);
                    }
                }
                *reinterpret_cast<threadgroup float4 *>(keys + chunk * 4) = key;
                *reinterpret_cast<threadgroup float4 *>(values + chunk * 4) = value;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Direct matrix loads need a complete 16-key tile. Shift the tail
        // left and mask the keys processed by the preceding tile.
        uint base = direct ? min(token, p.length - 16) : token;
        if (direct) limits.x = max(limits.x, token);
        simdgroup_float8x8 left(0), right(0);
        #pragma unroll
        for (uint i = 0; i < width / 8; ++i) {
            simdgroup_float8x8 a, b;
            if (direct) {
                simdgroup_half8x8 a16, b16;
                auto ptr = reinterpret_cast<device const half *>(k)
                           + size_t(base) * p.k_token + size_t(kv) * p.k_head + i * 8;
                simdgroup_load(a16, ptr, p.k_token, ulong2(0), true);
                simdgroup_load(b16, ptr + 8ul * p.k_token, p.k_token, ulong2(0), true);
                a = expand_bf16(a16);
                b = expand_bf16(b16);
            } else {
                simdgroup_load(a, keys + i * 8, width, ulong2(0), true);
                simdgroup_load(b, keys + 8 * width + i * 8, width, ulong2(0), true);
            }
            simdgroup_multiply_accumulate(left, queries[i], a, left);
            simdgroup_multiply_accumulate(right, queries[i], b, right);
        }
        thread auto &a = left.thread_elements();
        thread auto &b = right.thread_elements();
        uint j = base + col;
        a[0] = score<bf16_sinks>(bias, p, offset, j, limits, a[0]);
        a[1] = score<bf16_sinks>(bias, p, offset, j + 1, limits, a[1]);
        b[0] = score<bf16_sinks>(bias, p, offset, j + 8, limits, b[0]);
        b[1] = score<bf16_sinks>(bias, p, offset, j + 9, limits, b[1]);
        float next = max(max(a[0], a[1]), max(b[0], b[1]));
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(8)));
        next = max(high, next);
        float pivot = next == -INFINITY ? 0 : next;
        float old = fast::exp2(high - pivot);
        high = next;
        a[0] = fast::exp2(a[0] - pivot);
        a[1] = fast::exp2(a[1] - pivot);
        b[0] = fast::exp2(b[0] - pivot);
        b[1] = fast::exp2(b[1] - pivot);
        float sum = a[0] + a[1] + b[0] + b[1];
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        mass = fma(mass, old, sum);
        #pragma unroll
        for (uint i = 0; i < width / 8; ++i) {
            simdgroup_float8x8 va, vb;
            if (direct) {
                simdgroup_half8x8 a16, b16;
                auto ptr = reinterpret_cast<device const half *>(v)
                           + size_t(base) * p.v_token + size_t(kv) * p.v_head + i * 8;
                simdgroup_load(a16, ptr, p.v_token);
                simdgroup_load(b16, ptr + 8ul * p.v_token, p.v_token);
                va = expand_bf16(a16);
                vb = expand_bf16(b16);
            } else {
                simdgroup_load(va, values + i * 8, width);
                simdgroup_load(vb, values + 8 * width + i * 8, width);
            }
            thread auto &result = acc[i].thread_elements();
            result[0] *= old;
            result[1] *= old;
            simdgroup_multiply_accumulate(acc[i], left, va, acc[i]);
            simdgroup_multiply_accumulate(acc[i], right, vb, acc[i]);
        }
        if (!direct) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    auto dst = reinterpret_cast<device float *>(output);
    size_t index = blocks ? (size_t(head) * blocks + group.x) * (p.value_dim + 4)
                          : (size_t(query) * p.heads + head) * p.value_dim;
    if (blocks && col == 0) {
        dst[index + p.value_dim] = high;
        dst[index + p.value_dim + 1] = mass;
    }
    float inverse = mass > 0 ? 1.0f / mass : 0;
    #pragma unroll
    for (uint i = 0; i < width / 8; ++i) {
        thread auto &result = acc[i].thread_elements();
        for (uint j = 0; j < 2; ++j) {
            uint d = i * 8 + col + j;
            if (d < p.value_dim) {
                if (blocks) dst[index + d] = result[j];
                else write_value(output, index + d, p.output_dtype, result[j] * inverse);
            }
        }
    }
}

#define ATTENTION(width, bf16_sinks, direct, entry) \
    kernel void entry( \
        device const uchar *q [[buffer(0)]], device const uchar *k [[buffer(1)]], \
        device const uchar *v [[buffer(2)]], device const uchar *bias [[buffer(3)]], \
        device uchar *out [[buffer(4)]], constant Attention &p [[buffer(5)]], \
        constant uint &blocks [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], \
        uint simd [[simdgroup_index_in_threadgroup]] \
    ) { \
        threadgroup float4 keys[direct ? 1 : 4 * width], values[direct ? 1 : 4 * width]; \
        attention<width, bf16_sinks, direct>(q, k, v, bias, out, p, blocks, group, lane, tid, simd, \
            reinterpret_cast<threadgroup float *>(keys), reinterpret_cast<threadgroup float *>(values)); \
    }

ATTENTION(64, false, false, attention_64)
ATTENTION(128, false, false, attention_128)
ATTENTION(256, false, false, attention_256)
ATTENTION(64, true, false, attention_64_bf16_sinks)
ATTENTION(64, true, true, decode_64_bf16_sinks)

kernel void merge(
    device const float *partial [[buffer(0)]], device uchar *out [[buffer(1)]],
    constant Attention &p [[buffer(2)]], constant uint &blocks [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    uint width = p.value_dim, stride = width + 4, head = group.y, column = group.x * 32 + lane;
    partial += size_t(head) * blocks * stride;
    threadgroup float maxima[16], masses[16], sums[16][32];
    float high = -INFINITY;
    for (uint i = lane + simd * 32; i < blocks; i += 512) high = max(high, partial[i * stride + width]);
    high = simd_max(high);
    if (!lane) maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high = simd_max(maxima[lane & 15]);
    if (high == -INFINITY) high = 0;
    float acc = 0, mass = 0;
    for (uint i = simd; i < blocks; i += 16) {
        float weight = fast::exp2(partial[i * stride + width] - high);
        mass = fma(weight, partial[i * stride + width + 1], mass);
        if (column < width) acc = fma(weight, partial[i * stride + column], acc);
    }
    if (!lane) masses[simd] = mass;
    sums[simd][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd || column >= width) return;
    mass = 0;
    acc = 0;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        mass += masses[i];
        acc += sums[i][lane];
    }
    write_value(out, size_t(head) * width + column, p.output_dtype, mass > 0 ? acc / mass : 0);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_attention_bias);

// Allocation uses maximum shapes. Reserve split-query scratch even when the
// maximum query count selects the prefill path.
static uint32_t block_count(const Attention *p) {
    uint32_t n = p->windowed && p->window < p->length ? p->window : p->length;
    return n < 128 ? 0 : n >= 32768 ? 512 : (n + 63) / 64;
}

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Attention *p = parameters;
    if (!p->kv_heads || p->heads % p->kv_heads || !p->key_dim || !p->value_dim ||
        p->key_dim > 256 || p->value_dim > 256 || p->sinks > 1 || !redwood_float(p->bias_dtype) ||
        p->queries > INT32_MAX || p->length > INT32_MAX || !redwood_float(p->output_dtype) ||
        p->causal > 1 || p->windowed > 1 || p->default_scale > 1 || !isfinite(p->scale)) {
        return REDWOOD_ERROR;
    }
    const size_t shapes[][3] = {
        {p->heads, p->queries, p->key_dim},
        {p->kv_heads, p->length, p->key_dim},
        {p->kv_heads, p->length, p->value_dim}
    };
    const size_t strides[][3] = {
        {p->q_head, p->q_token, p->q_channel},
        {p->k_head, p->k_token, p->k_channel},
        {p->v_head, p->v_token, p->v_channel}
    };
    const uint32_t dtypes[] = {p->q_dtype, p->k_dtype, p->v_dtype};
    for (unsigned i = 0; i < 3; ++i) {
        size_t span;
        if (!redwood_float(dtypes[i]) || !redwood_span(3, shapes[i], strides[i], &span)
            || span > SIZE_MAX / redwood_itemsize(dtypes[i])) return REDWOOD_ERROR;
        inputs[i] = span * redwood_itemsize(dtypes[i]);
    }
    if (p->sinks) {
        inputs[3] = p->heads * redwood_itemsize(p->bias_dtype);
    } else {
        size_t span;
        const size_t shape[] = {p->heads, p->queries, p->length};
        const size_t stride[] = {p->bias_head, p->bias_query, p->bias_key};
        if (!redwood_span(3, shape, stride, &span) ||
            span > SIZE_MAX / redwood_itemsize(p->bias_dtype)) return REDWOOD_ERROR;
        inputs[3] = span * redwood_itemsize(p->bias_dtype);
    }
    size_t rows = (size_t)p->queries * p->heads;
    size_t partials = (size_t)block_count(p) * p->heads;
    if (rows > SIZE_MAX / p->value_dim / redwood_itemsize(p->output_dtype) ||
        partials > SIZE_MAX / (p->value_dim + 4ull) / sizeof(float)) return REDWOOD_ERROR;
    outputs[0] = rows * p->value_dim * redwood_itemsize(p->output_dtype);
    *scratch = partials * (p->value_dim + 4ull) * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_attention_bias(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    Attention p = *(const Attention *)parameters;
    if (!p.heads || !p.queries) return REDWOOD_OK;
    p.scale = (p.default_scale ? 1.0f / sqrtf((float)p.key_dim) : p.scale) * 1.44269504089f;

    uint32_t blocks = p.queries == 1 ? block_count(&p) : 0;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {p.length ? inputs[1] : inputs[0], 0}, {p.length ? inputs[2] : inputs[0], 0},
        {p.sinks || p.length ? inputs[3] : inputs[0], 0}, {blocks ? scratch : outputs[0], 0},
        {&p, sizeof(p)}, {&blocks, sizeof(blocks)}
    };
    uint32_t width = p.key_dim > p.value_dim ? p.key_dim : p.value_dim;
    const char *entry = width <= 64 ? "attention_64" : width <= 128 ? "attention_128" : "attention_256";
    if (p.sinks && p.key_dim == 64 && p.value_dim == 64 && p.k_channel == 1 && p.v_channel == 1 &&
        p.q_dtype == REDWOOD_BF16 && p.k_dtype == REDWOOD_BF16 && p.v_dtype == REDWOOD_BF16) {
        int aligned = !((p.k_token | p.k_head | p.v_token | p.v_head) & 3);
        entry = blocks >= 128 && aligned ? "decode_64_bf16_sinks" : "attention_64_bf16_sinks";
    }
    uint32_t ratio = p.heads / p.kv_heads;
    const RedwoodMetalGrid grid = {
        {blocks ? 32 * blocks : (p.queries + 31ull) / 32 * 128, blocks ? p.kv_heads : p.heads,
         blocks ? (ratio + 7ull) / 8 : 1}, {blocks ? 32 : 128, 1, 1}
    };
    RedwoodStatus status = REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bias, entry, bindings, grid);
    if (status != REDWOOD_OK || !blocks) return status;
    const RedwoodMetalBinding merge[] = {bindings[4], {outputs[0], 0}, bindings[5], bindings[6]};
    const RedwoodMetalGrid reduce = {{(p.value_dim + 31) / 32 * 512, p.heads, 1}, {512, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_attention_bias, "merge", merge, reduce);
}

REDWOOD_KERNEL const char *redwood_metal_attention_bias_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _broadcast_strides, _product, _contiguous_strides, _DTYPE_IDS\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, *, mask: Tensor | None = None, sinks: Tensor | None = None, causal: bool = True, scale = None, window = None, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    if (mask is None) == (sinks is None):\n"
           "        raise ValueError('expected a mask or sinks')\n"
           "    return (Attention(q, k, v, mask=mask, sinks=sinks, causal=causal, scale=scale, window=window, dtype=dtype),)\n"
           "def bind(context):\n"
           "    result = _attention(context)\n"
           "    if context.inputs['v'].shape[1] != context.inputs['k'].shape[1]:\n"
           "        raise ValueError('expected matching KV head counts')\n"
           "    del result['rank']\n"
           "    for name in ('q', 'k', 'v'):\n"
           "        if context.inputs[name].dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "            raise ValueError('Metal attention requires floating point inputs')\n"
           "        del result[name + '_rows'], result[name + '_columns']\n"
           "        strides = result.pop(name + '_strides')\n"
           "        for axis, stride in zip(('head', 'token', 'channel'), strides):\n"
           "            result[name + '_' + axis] = stride\n"
           "    has_sinks = 'sinks' in context.inputs\n"
           "    bias = context.inputs['sinks' if has_sinks else 'mask']\n"
           "    if bias.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('expected floating mask or sinks')\n"
           "    if has_sinks:\n"
           "        if _product(bias.shape) != result['heads'] or (bias.strides and bias.strides != _contiguous_strides(bias.shape)):\n"
           "            raise ValueError('expected one contiguous sink per query head')\n"
           "        strides = (0, 0, 0)\n"
           "    else:\n"
           "        shape = (result['heads'], result['queries'], result['length'])\n"
           "        strides = _broadcast_strides(bias.shape, shape, bias.strides)\n"
           "    result.update(sinks=int(has_sinks), bias_dtype=_DTYPE_IDS[bias.dtype],\n"
           "                  bias_head=strides[0], bias_query=strides[1], bias_key=strides[2])\n"
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_attention_bias_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Attention, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(heads), FIELD(kv_heads), FIELD(queries), FIELD(length), FIELD(key_dim), FIELD(value_dim),
        FIELD(q_head), FIELD(q_token), FIELD(q_channel),
        FIELD(k_head), FIELD(k_token), FIELD(k_channel),
        FIELD(v_head), FIELD(v_token), FIELD(v_channel),
        FIELD(q_dtype), FIELD(k_dtype), FIELD(v_dtype), FIELD(output_dtype),
        FIELD(causal), FIELD(windowed), FIELD(window), FIELD(default_scale),
        FIELD(sinks), FIELD(bias_dtype), FIELD(bias_head), FIELD(bias_query), FIELD(bias_key),
        {"scale", "float", offsetof(Attention, scale), NULL}
    };
#undef FIELD
    static const size_t inputs[] = {2, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Attention), REDWOOD_ALIGNOF(Attention), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_attention_bias_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
