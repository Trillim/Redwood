typedef struct {
    unsigned int inputs, width;
    unsigned int weight_dtype, bias_dtype;
} LSTMLayout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { FP16 = 9, BF16, FP32 };

static float load(device const ushort *data, uint index, uint dtype) {
    if (dtype == FP16) return float(as_type<half>(data[index]));
    if (dtype == BF16) return as_type<float>(uint(data[index]) << 16);
    return reinterpret_cast<device const float *>(data)[index];
}

static float projection(
    device const float *input, device const ushort *weights, uint dtype,
    uint row, uint width, uint lane
) {
    float sum = 0;
    for (uint i = lane; i < width; i += 32) {
        sum += input[i] * load(weights, row * width + i, dtype);
    }
    return simd_sum(sum);
}

static float sigmoid(float x) {
    float e = exp(-abs(x));
    return (x >= 0 ? 1.0f : e) / (1.0f + e);
}

kernel void lstm_cell(
    device const float *x [[buffer(0)]], device const float *hidden [[buffer(1)]],
    device const float *cell [[buffer(2)]], device const ushort *input_weight [[buffer(3)]],
    device const ushort *recurrent_weight [[buffer(4)]], device const ushort *input_bias [[buffer(5)]],
    device const ushort *recurrent_bias [[buffer(6)]], device float *hidden_output [[buffer(7)]],
    device float *cell_output [[buffer(8)]], constant LSTMLayout &p [[buffer(9)]],
    uint channel [[threadgroup_position_in_grid]], uint gate [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // One SIMD group per gate, sharing the four projections for this channel.
    threadgroup float gates[4];
    uint row = gate * p.width + channel;
    float a = projection(x, input_weight, p.weight_dtype, row, p.inputs, lane);
    float b = projection(hidden, recurrent_weight, p.weight_dtype, row, p.width, lane);
    if (!lane) {
        a += load(input_bias, row, p.bias_dtype);
        b += load(recurrent_bias, row, p.bias_dtype);
        gates[gate] = a + b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!gate && !lane) {
        float next = sigmoid(gates[1]) * cell[channel] + sigmoid(gates[0]) * tanh(gates[2]);
        cell_output[channel] = next;
        hidden_output[channel] = sigmoid(gates[3]) * tanh(next);
    }
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_lstm_cell);

typedef struct {
    size_t inputs, width;
    uint32_t weight_dtype, bias_dtype;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->inputs || !p->width || !redwood_float(p->weight_dtype) ||
        !redwood_float(p->bias_dtype) || p->inputs > UINT32_MAX / 4 / p->width ||
        p->width > UINT32_MAX / 4 / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->inputs * sizeof(float);
    inputs[1] = inputs[2] = p->width * sizeof(float);
    inputs[3] = 4 * p->width * p->inputs * redwood_itemsize(p->weight_dtype);
    inputs[4] = 4 * p->width * p->width * redwood_itemsize(p->weight_dtype);
    inputs[5] = inputs[6] = 4 * p->width * redwood_itemsize(p->bias_dtype);
    outputs[0] = outputs[1] = p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_lstm_cell(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    LSTMLayout layout = {p->inputs, p->width, p->weight_dtype, p->bias_dtype};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {inputs[5], 0}, {inputs[6], 0}, {outputs[0], 0}, {outputs[1], 0},
        {&layout, sizeof(layout)}
    };
    const RedwoodMetalGrid grid = {{p->width * 128, 1, 1}, {128, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_lstm_cell, "lstm_cell", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_lstm_cell_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype\n"
           "from redwood.compiler.passes.infer import _expression, _constant_expression\n"
           "def bind(context):\n"
           "    x, hidden, cell = (context.inputs[name] for name in ('x', 'hidden', 'cell'))\n"
           "    iw, rw, ib, rb = (context.inputs[name] for name in ('input_weight', 'recurrent_weight', 'input_bias', 'recurrent_bias'))\n"
           "    if len(x.shape) != 1 or len(hidden.shape) != 1 or cell.shape != hidden.shape:\n"
           "        raise ValueError('LSTMCell requires vector activation tensors')\n"
           "    if any(t.dtype != 'fp32' for t in (x, hidden, cell, *context.outputs)):\n"
           "        raise ValueError('LSTMCell requires FP32 activations')\n"
           "    if iw.dtype not in {'fp16', 'bf16', 'fp32'} or rw.dtype != iw.dtype or ib.dtype not in {'fp16', 'bf16', 'fp32'} or rb.dtype != ib.dtype:\n"
           "        raise ValueError('LSTMCell requires matching native weight and bias pairs')\n"
           "    gates = _expression('mul', hidden.shape[0], _constant_expression(4))\n"
           "    if iw.shape != (gates, x.shape[0]) or rw.shape != (gates, hidden.shape[0]) or ib.shape != (gates,) or rb.shape != (gates,):\n"
           "        raise ValueError('invalid LSTMCell weight shapes')\n"
           "    if len(context.outputs) != 2 or any(t.shape != hidden.shape for t in context.outputs):\n"
           "        raise ValueError('invalid LSTMCell output shapes')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, hidden, cell, iw, rw, ib, rb)):\n"
           "        raise ValueError('LSTMCell requires contiguous tensors')\n"
           "    return {'inputs': x.shape[0], 'width': hidden.shape[0], 'weight_dtype': _native_dtype(iw.dtype), 'bias_dtype': _native_dtype(ib.dtype)}\n"
           "def pattern(x: Tensor, hidden: Tensor, cell: Tensor, *, input_weight: Tensor, recurrent_weight: Tensor, input_bias: Tensor, recurrent_bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    if input_bias is None or recurrent_bias is None:\n"
           "        raise ValueError('LSTMCell requires both bias vectors')\n"
           "    return LSTMCell(x, hidden, cell, input_weight=input_weight, recurrent_weight=recurrent_weight, input_bias=input_bias, recurrent_bias=recurrent_bias)\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 2;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_lstm_cell_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"inputs", "size_t", offsetof(Parameters, inputs), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 7, 2,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_lstm_cell_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL
    };
    return &capabilities;
}

#endif
