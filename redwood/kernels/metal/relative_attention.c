typedef struct {
    unsigned int length, heads, keys, values;
    unsigned int q[3], k[3], v[3], r[3];
    unsigned int content[2], position[2];
    float scale;
} RelativeLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

kernel void relative_attention(
    device const float *query [[buffer(0)]], device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]], device const float *relative [[buffer(3)]],
    device const float *content_bias [[buffer(4)]], device const float *position_bias [[buffer(5)]],
    device float *output [[buffer(6)]], constant RelativeLayout &p [[buffer(7)]],
    uint3 index [[thread_position_in_grid]]
) {
    uint lane = index.x, row = index.y, head = index.z % p.heads;
    uint column = index.z / p.heads * 128 + lane;
    query += row * p.q[0] + head * p.q[1];
    keys += head * p.k[1];
    values += head * p.v[1];
    relative += (p.length - 1 - row) * p.r[0] + head * p.r[1];
    content_bias += head * p.content[0];
    position_bias += head * p.position[0];
    output += (row * p.heads + head) * p.values;

    // One SIMD group computes a query and up to 128 output channels. Keep
    // both biased query vectors in registers for the common head widths.
    float4 content = 0, position = 0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32;
        if (d < p.keys) {
            float q = query[d * p.q[2]];
            content[i] = q + content_bias[d * p.content[1]];
            position[i] = q + position_bias[d * p.position[1]];
        }
    }
    float peak = -INFINITY, total = 0;
    float4 result = 0;
    for (uint first = 0; first < p.length; first += 4) {
        float4 score = 0;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint key = first + j;
            if (key >= p.length) continue;
            device const float *k = keys + key * p.k[0];
            device const float *r = relative + key * p.r[0];
            float a = 0, b = 0;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                uint d = lane + i * 32;
                if (d < p.keys) {
                    a += content[i] * k[d * p.k[2]];
                    b += position[i] * r[d * p.r[2]];
                }
            }
            for (uint d = lane + 128; d < p.keys; d += 32) {
                float q = query[d * p.q[2]];
                a += (q + content_bias[d * p.content[1]]) * k[d * p.k[2]];
                b += (q + position_bias[d * p.position[1]]) * r[d * p.r[2]];
            }
            score[j] = a + b;
        }
        score = simd_sum(score) * p.scale;
        score = select(float4(-INFINITY), score, first + uint4(0, 1, 2, 3) < p.length);
        float next = max(peak, max(max(score.x, score.y), max(score.z, score.w)));
        float pivot = next == -INFINITY ? 0 : next;
        float correction = exp(peak - pivot);
        float4 weights = exp(score - pivot);
        total = total * correction + dot(weights, float4(1));
        result *= correction;
        peak = next;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint key = first + j;
            if (key >= p.length) continue;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                uint d = column + i * 32;
                if (d < p.values) {
                    result[i] += weights[j] * values[key * p.v[0] + d * p.v[2]];
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint d = column + i * 32;
        if (d < p.values) output[d] = result[i] / total;
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_relative_attention);

typedef struct {
    size_t length;
    size_t relative_length;
    size_t heads;
    size_t key_dim;
    size_t value_dim;
    size_t rank;
    const size_t *q_strides;
    const size_t *k_strides;
    const size_t *v_strides;
    const size_t *r_strides;
    size_t content_head_stride;
    size_t content_channel_stride;
    size_t position_head_stride;
    size_t position_channel_stride;
} RelativeParameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RelativeParameters *p = parameters;
    for (size_t input = 0; input < 6; ++input) {
        inputs[input] = 0;
    }
    outputs[0] = 0;
    *scratch = 0;
    if (!p->length || !p->heads) {
        return REDWOOD_OK;
    }
    if (p->rank != 3 || !p->key_dim || !p->value_dim || p->length > UINT32_MAX / 2 ||
        p->key_dim > UINT32_MAX - 31 || p->relative_length < p->length * 2 - 1 ||
        p->heads > UINT32_MAX / p->length / p->value_dim) {
        return REDWOOD_ERROR;
    }
    size_t key_shape[] = {p->length, p->heads, p->key_dim};
    size_t value_shape[] = {p->length, p->heads, p->value_dim};
    size_t relative_shape[] = {p->relative_length, p->heads, p->key_dim};
    size_t bias_shape[] = {p->heads, p->key_dim};
    size_t content_strides[] = {p->content_head_stride, p->content_channel_stride};
    size_t position_strides[] = {p->position_head_stride, p->position_channel_stride};
    const size_t *shapes[] = {key_shape, key_shape, value_shape, relative_shape, bias_shape, bias_shape};
    const size_t *strides[] = {p->q_strides, p->k_strides, p->v_strides, p->r_strides, content_strides, position_strides};
    for (size_t input = 0; input < 6; ++input) {
        size_t span;
        if (!redwood_span(input < 4 ? 3 : 2, shapes[input], strides[input], &span) || span > UINT32_MAX) {
            return REDWOOD_ERROR;
        }
        inputs[input] = span * sizeof(float);
    }
    outputs[0] = p->length * p->heads * p->value_dim * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_relative_attention(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const RelativeParameters *p = parameters;
    if (!p->length || !p->heads) return REDWOOD_OK;
    RelativeLayout layout = {
        .length = p->length, .heads = p->heads, .keys = p->key_dim, .values = p->value_dim,
        .content = {p->content_head_stride, p->content_channel_stride},
        .position = {p->position_head_stride, p->position_channel_stride},
        .scale = 1.0f / sqrtf((float)p->key_dim)
    };
    for (size_t i = 0; i < 3; ++i) {
        layout.q[i] = p->q_strides[i];
        layout.k[i] = p->k_strides[i];
        layout.v[i] = p->v_strides[i];
        layout.r[i] = p->r_strides[i];
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {inputs[5], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
    };
    size_t groups = p->heads * ((p->value_dim + 127) / 128);
    const RedwoodMetalGrid grid = {{32, p->length, groups}, {32, 4, 1}};
    return REDWOOD_METAL_DISPATCH(
        context, redwood_metal_relative_attention, "relative_attention", bindings, grid
    );
}

REDWOOD_KERNEL const char *redwood_metal_relative_attention_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('q', 'k', 'v', 'relative_keys', 'content_bias', 'position_bias')\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, relative_keys: Tensor, *, content_bias: Tensor, position_bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (RelativeAttention(q, k, v, relative_keys, content_bias=content_bias, position_bias=position_bias),)\n"
           "def bind(context):\n"
           "    if any(context.inputs[name].dtype != 'fp32' for name in physical_inputs) or context.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('relative attention requires FP32 tensors')\n"
           "    q, k, v, r, u, b = (context.inputs[name] for name in physical_inputs)\n"
           "    if len(q.shape) != 3 or k.shape != q.shape or len(v.shape) != 3 or v.shape[:2] != q.shape[:2] or len(r.shape) != 3 or r.shape[1:] != q.shape[1:] or u.shape != q.shape[1:] or b.shape != q.shape[1:]:\n"
           "        raise ValueError('relative attention shapes disagree')\n"
           "    us, bs = (tensor.strides or _contiguous_strides(tensor.shape) for tensor in (u, b))\n"
           "    result = dict(length=q.shape[0], relative_length=r.shape[0], heads=q.shape[1], key_dim=q.shape[2], value_dim=v.shape[2], rank=3, content_head_stride=us[0], content_channel_stride=us[1], position_head_stride=bs[0], position_channel_stride=bs[1])\n"
           "    for name, tensor in (('q', q), ('k', k), ('v', v), ('r', r)):\n"
           "        result[name + '_strides'] = tensor.strides or _contiguous_strides(tensor.shape)\n"
           "    return result\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_relative_attention_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"length", "size_t", offsetof(RelativeParameters, length), NULL},
        {"relative_length", "size_t", offsetof(RelativeParameters, relative_length), NULL},
        {"heads", "size_t", offsetof(RelativeParameters, heads), NULL},
        {"key_dim", "size_t", offsetof(RelativeParameters, key_dim), NULL},
        {"value_dim", "size_t", offsetof(RelativeParameters, value_dim), NULL},
        {"rank", "size_t", offsetof(RelativeParameters, rank), NULL},
        {"q_strides", "size_t", offsetof(RelativeParameters, q_strides), "rank"},
        {"k_strides", "size_t", offsetof(RelativeParameters, k_strides), "rank"},
        {"v_strides", "size_t", offsetof(RelativeParameters, v_strides), "rank"},
        {"r_strides", "size_t", offsetof(RelativeParameters, r_strides), "rank"},
        {"content_head_stride", "size_t", offsetof(RelativeParameters, content_head_stride), NULL},
        {"content_channel_stride", "size_t", offsetof(RelativeParameters, content_channel_stride), NULL},
        {"position_head_stride", "size_t", offsetof(RelativeParameters, position_head_stride), NULL},
        {"position_channel_stride", "size_t", offsetof(RelativeParameters, position_channel_stride), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(RelativeParameters), REDWOOD_ALIGNOF(RelativeParameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_relative_attention_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
