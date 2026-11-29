#include "common.h"
#include <immintrin.h>
#include <math.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))

typedef struct { size_t count; uint32_t dtype; } RedwoodActivationParameters;

typedef struct {
    void *output;
    const void *gate;
    const void *up;
    const RedwoodActivationParameters *parameters;
    const RedwoodKernelContext *context;
    bool silu;
} RedwoodActivationTask;


REDWOOD_AVX2 static __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)data + index);
    __m128i raw = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

REDWOOD_AVX2 static void store8(void *data, size_t index, uint32_t dtype, __m256 value) {
    if (dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)data + index, value);
        return;
    }
    __m256i bits = _mm256_castps_si256(value);
    __m256i upper = _mm256_srli_epi32(bits, 16);
    __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits,
        _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(upper, _mm256_set1_epi32(1)))), 16);
    __m256i nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff)), _mm256_set1_epi32(0x7f800000));
    rounded = _mm256_blendv_epi8(rounded, _mm256_or_si256(upper, _mm256_set1_epi32(0x40)), nan);
    _mm_storeu_si128((__m128i *)((uint16_t *)data + index),
        _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1)));
}

static inline RedwoodStatus redwood_activation_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    size_t bytes = redwood_itemsize(p->dtype);
    if ((p->dtype != REDWOOD_FP32 && p->dtype != REDWOOD_BF16) || p->count > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * bytes;
    inputs[1] = inputs[0];
    outputs[0] = inputs[0];
    return REDWOOD_OK;
}

REDWOOD_AVX2 static inline RedwoodStatus redwood_activation_task_avx2(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodActivationTask *task = (const RedwoodActivationTask *)opaque;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t begin = tile * 1024;
    size_t end = task->parameters->count - begin < 1024 ? task->parameters->count : begin + 1024;
    size_t i = begin;
    for (; end - i >= 8; i += 8) {
        __m256 gate = load8(task->gate, i, task->parameters->dtype);
        __m256 value;
        if (task->silu) {
            float probabilities[8];
            for (size_t lane = 0; lane < 8; ++lane) {
                float scalar = redwood_load(task->gate, i + lane, task->parameters->dtype).f;
                float e = expf(-fabsf(scalar));
                probabilities[lane] = scalar >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
            }
            value = _mm256_mul_ps(gate, _mm256_loadu_ps(probabilities));
        } else {
            value = _mm256_max_ps(gate, _mm256_setzero_ps());
            value = _mm256_mul_ps(value, value);
        }
        store8(task->output, i, task->parameters->dtype, _mm256_mul_ps(value, load8(task->up, i, task->parameters->dtype)));
    }
    for (; i < end; ++i) {
        float gate = redwood_load(task->gate, i, task->parameters->dtype).f;
        float value;
        if (task->silu) {
            float e = expf(-fabsf(gate));
            value = gate * (gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
        } else {
            value = gate >= 0.0f ? gate : 0.0f;
            value *= value;
        }
        RedwoodValue output = {.f = value * redwood_load(task->up, i, task->parameters->dtype).f};
        redwood_store(task->output, i, task->parameters->dtype, output);
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input < 2;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_relu_squared_mul_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    RedwoodActivationTask task = {outputs[0], inputs[0], inputs[1], p, context, false};
    if (p->count <= 1024) return redwood_activation_task_avx2(&task, 0, 0);
    return context->thread_pool->run(context->thread_pool->context,
        p->count / 1024 + (p->count % 1024 != 0), redwood_activation_task_avx2, &task);
}

REDWOOD_KERNEL const char *redwood_x86_relu_squared_mul_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_binary as bind\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Mul(ReluSquared(a), b),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_relu_squared_mul_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodActivationParameters, count), NULL},
        {"dtype", "uint32_t", offsetof(RedwoodActivationParameters, dtype), NULL}
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodActivationParameters), REDWOOD_ALIGNOF(RedwoodActivationParameters),
        2, fields, 2, 1, redwood_activation_requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_relu_squared_mul_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &capabilities;
}
