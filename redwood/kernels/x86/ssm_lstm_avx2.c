#include "common.h"
#include <math.h>
#include <immintrin.h>
#define REDWOOD_AVX2 __attribute__((target("avx2")))

REDWOOD_AVX2 static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)data + index);
    __m128i raw = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    __m256i bits = _mm256_cvtepu16_epi32(raw);
    if (dtype == REDWOOD_BF16) return _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
    __m256i magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
    __m256i exponent = _mm256_and_si256(bits, _mm256_set1_epi32(0x7c00));
    __m256 normal = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(magnitude, 13), _mm256_set1_epi32(0x38000000)));
    __m256 subnormal = _mm256_mul_ps(_mm256_cvtepi32_ps(magnitude), _mm256_set1_ps(0x1p-24f));
    __m256 special = _mm256_castsi256_ps(_mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x3ff)), 13), _mm256_set1_epi32(0x7f800000)));
    __m256 value = _mm256_blendv_ps(normal, subnormal, _mm256_castsi256_ps(_mm256_cmpeq_epi32(exponent, _mm256_setzero_si256())));
    value = _mm256_blendv_ps(value, special, _mm256_castsi256_ps(_mm256_cmpeq_epi32(exponent, _mm256_set1_epi32(0x7c00))));
    return _mm256_xor_ps(value, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x8000)), 16)));
}

REDWOOD_AVX2 static inline __m256 madd8(__m256 a, __m256 b, __m256 c) {
    return _mm256_add_ps(a, _mm256_mul_ps(b, c));
}

REDWOOD_AVX2 static inline float sum8(__m256 a) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
    s = _mm_hadd_ps(s,s);
    s = _mm_hadd_ps(s,s);
    return _mm_cvtss_f32(s);
}

typedef struct {
    size_t inputs, width;
    uint32_t weight_dtype, bias_dtype;
} Parameters;

typedef struct {
    float *hidden_output, *cell_output;
    const float *input, *hidden, *cell;
    const void *input_weight, *recurrent_weight, *input_bias, *recurrent_bias;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

REDWOOD_AVX2 static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    for (size_t i = 0; i < 7; ++i) {
        inputs[i] = 0;
    }
    outputs[0] = outputs[1] = *scratch = 0;
    if (!p->inputs || !p->width || !redwood_float(p->weight_dtype) ||
        !redwood_float(p->bias_dtype) || p->inputs > SIZE_MAX / sizeof(float) ||
        p->width > SIZE_MAX / 4 / sizeof(float) ||
        p->inputs > SIZE_MAX / redwood_itemsize(p->weight_dtype) / 4 / p->width ||
        p->width > SIZE_MAX / redwood_itemsize(p->weight_dtype) / 4 / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->inputs * sizeof(float);
    inputs[1] = inputs[2] = p->width * sizeof(float);
    inputs[3] = 4 * p->width * p->inputs * redwood_itemsize(p->weight_dtype);
    inputs[4] = 4 * p->width * p->width * redwood_itemsize(p->weight_dtype);
    inputs[5] = inputs[6] = 4 * p->width * redwood_itemsize(p->bias_dtype);
    outputs[0] = outputs[1] = p->width * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_AVX2 static float sigmoid(float x) {
    float e = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

REDWOOD_AVX2 static RedwoodStatus dot4(const Task *task, const float *input,
                          const void *weight, size_t width, size_t channel,
                          float *sums) {
    const Parameters *p = task->p;
    size_t w0 = channel * width, w1 = w0 + p->width * width;
    size_t w2 = w1 + p->width * width, w3 = w2 + p->width * width;
    __m256 a0 = _mm256_set1_ps(0.0f), a1 = a0, a2 = a0, a3 = a0;
    size_t k = 0;
    for (; width - k >= 8; k += 8) {
        if ((k & 1023) == 0 &&
            task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 x = _mm256_loadu_ps(input + k);
        a0 = madd8(a0, x, load8(weight, w0 + k, p->weight_dtype));
        a1 = madd8(a1, x, load8(weight, w1 + k, p->weight_dtype));
        a2 = madd8(a2, x, load8(weight, w2 + k, p->weight_dtype));
        a3 = madd8(a3, x, load8(weight, w3 + k, p->weight_dtype));
    }
    sums[0] = sum8(a0);
    sums[1] = sum8(a1);
    sums[2] = sum8(a2);
    sums[3] = sum8(a3);
    for (; k < width; ++k) {
        for (size_t gate = 0; gate < 4; ++gate) {
            sums[gate] += input[k] *
                redwood_load(weight, (gate * p->width + channel) * width + k,
                             p->weight_dtype).f;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t begin = tile * 8;
    size_t end = p->width - begin < 8 ? p->width : begin + 8;
    for (size_t channel = begin; channel < end; ++channel) {
        float gates[4], recurrent[4];
        RedwoodStatus status = dot4(task, task->input, task->input_weight,
                                    p->inputs, channel, gates);
        if (status != REDWOOD_OK) {
            return status;
        }
        status = dot4(task, task->hidden, task->recurrent_weight,
                       p->width, channel, recurrent);
        if (status != REDWOOD_OK) {
            return status;
        }
        for (size_t gate = 0; gate < 4; ++gate) {
            size_t row = gate * p->width + channel;
            gates[gate] += redwood_load(task->input_bias, row, p->bias_dtype).f;
            recurrent[gate] += redwood_load(task->recurrent_bias, row, p->bias_dtype).f;
            gates[gate] += recurrent[gate];
        }
        float cell = sigmoid(gates[1]) * task->cell[channel] +
                     sigmoid(gates[0]) * tanhf(gates[2]);
        task->cell_output[channel] = cell;
        task->hidden_output[channel] = sigmoid(gates[3]) * tanhf(cell);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_lstm_cell_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {
        outputs[0], outputs[1], inputs[0], inputs[1], inputs[2],
        inputs[3], inputs[4], inputs[5], inputs[6], p, context
    };
    size_t tiles = p->width / 8 + (p->width % 8 != 0);
    return context->thread_pool->run(context->thread_pool->context, tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_lstm_cell_avx2_rdl(void) {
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

REDWOOD_AVX2 static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 2;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_lstm_cell_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"inputs", "size_t", offsetof(Parameters, inputs), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 1, 1, 1, 1}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 7, 2,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_lstm_cell_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &caps;
}
