#include "common.h"
#include <immintrin.h>
#include <math.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))

// Sixteen consecutive BF16 exponents cover magnitudes in [2^-12, 16).
enum { FIRST_MAGNITUDE = 0x3980, MAGNITUDES = 16 * 128 };

typedef struct {
    size_t count;
    uint32_t input_dtype, output_dtype;
} RedwoodActivationParameters;

typedef struct {
    void *output;
    const void *gate;
    const void *up;
    const RedwoodActivationParameters *parameters;
    const RedwoodKernelContext *context;
    const float *table;
} RedwoodActivationTask;

REDWOOD_AVX2 static __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)data + index);
    if (dtype == REDWOOD_FP16) {
        __m128i raw = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
        __m256i h = _mm256_cvtepu16_epi32(raw);
        __m256i fraction = _mm256_and_si256(h, _mm256_set1_epi32(1023));
        __m256i exponent = _mm256_and_si256(h, _mm256_set1_epi32(0x7c00));
        __m256i sign = _mm256_slli_epi32(_mm256_and_si256(h, _mm256_set1_epi32(0x8000)), 16);
        __m256i normal = _mm256_add_epi32(_mm256_slli_epi32(_mm256_and_si256(h, _mm256_set1_epi32(0x7fff)), 13),
                                          _mm256_set1_epi32(112 << 23));
        __m256 subnormal = _mm256_mul_ps(_mm256_cvtepi32_ps(fraction), _mm256_set1_ps(0x1p-24f));
        normal = _mm256_blendv_epi8(normal, _mm256_castps_si256(subnormal),
                                    _mm256_cmpeq_epi32(exponent, _mm256_setzero_si256()));
        __m256i special = _mm256_or_si256(_mm256_set1_epi32(0x7f800000), _mm256_slli_epi32(fraction, 13));
        normal = _mm256_blendv_epi8(normal, special, _mm256_cmpeq_epi32(exponent, _mm256_set1_epi32(0x7c00)));
        return _mm256_castsi256_ps(_mm256_or_si256(normal, sign));
    }
    __m128i raw = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

REDWOOD_AVX2 static void store8(void *data, size_t index, uint32_t dtype, __m256 value) {
    if (dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)data + index, value);
        return;
    }
    if (dtype == REDWOOD_FP16) {
        float lanes[8];
        _mm256_storeu_ps(lanes, value);
        for (size_t lane = 0; lane < 8; ++lane) {
            RedwoodValue item = {.f = lanes[lane]};
            redwood_store(data, index + lane, dtype, item);
        }
        return;
    }
    __m256i bits = _mm256_castps_si256(value);
    __m256i upper = _mm256_srli_epi32(bits, 16);
    __m256i rounded =
        _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7fff),
                                                                  _mm256_and_si256(upper, _mm256_set1_epi32(1)))),
                          16);
    __m256i nan =
        _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff)), _mm256_set1_epi32(0x7f800000));
    rounded = _mm256_blendv_epi8(rounded, _mm256_or_si256(upper, _mm256_set1_epi32(0x40)), nan);
    _mm_storeu_si128((__m128i *)((uint16_t *)data + index),
                     _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1)));
}

static inline RedwoodStatus redwood_activation_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                            size_t *scratch) {
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    size_t bytes = redwood_itemsize(p->input_dtype), output_bytes = redwood_itemsize(p->output_dtype);
    if ((p->input_dtype != REDWOOD_FP32 && p->input_dtype != REDWOOD_BF16 && p->input_dtype != REDWOOD_FP16) ||
        (p->output_dtype != REDWOOD_FP32 && p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP16) ||
        p->count > SIZE_MAX / bytes || p->count > SIZE_MAX / output_bytes) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * bytes;
    inputs[1] = inputs[0];
    outputs[0] = p->count * output_bytes;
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
        if (task->table) {
            const uint16_t *input = task->gate;
            __m128i raw = _mm_loadu_si128((const __m128i *)(input + i));
            __m256i bits = _mm256_cvtepu16_epi32(raw);
            __m256i mag = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
            __m256i index = _mm256_sub_epi32(mag, _mm256_set1_epi32(FIRST_MAGNITUDE));
            if (_mm256_testz_si256(index, _mm256_set1_epi32(-MAGNITUDES))) {
                __m256i sign = _mm256_srli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x8000)), 4);
                __m256 value = _mm256_i32gather_ps(task->table, _mm256_or_si256(index, sign), 4);
                __m256 up = load8(task->up, i, REDWOOD_BF16);
                _mm256_storeu_ps((float *)task->output + i, _mm256_mul_ps(value, up));
                continue;
            }
        }
        __m256 gate = load8(task->gate, i, task->parameters->input_dtype);
        float probabilities[8];
        for (size_t lane = 0; lane < 8; ++lane) {
            float scalar = redwood_load(task->gate, i + lane, task->parameters->input_dtype).f;
            float e = expf(-fabsf(scalar));
            probabilities[lane] = scalar >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
        }
        __m256 value = _mm256_mul_ps(gate, _mm256_loadu_ps(probabilities));
        store8(task->output, i, task->parameters->output_dtype,
               _mm256_mul_ps(value, load8(task->up, i, task->parameters->input_dtype)));
    }
    for (; i < end; ++i) {
        float gate = redwood_load(task->gate, i, task->parameters->input_dtype).f;
        float e = expf(-fabsf(gate));
        float value = gate * (gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
        RedwoodValue output = {.f = value * redwood_load(task->up, i, task->parameters->input_dtype).f};
        redwood_store(task->output, i, task->parameters->output_dtype, output);
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (!parameters) return false;
    const RedwoodActivationParameters *p = parameters;
    return output == 0 && input < 2 && p->input_dtype == p->output_dtype;
}

REDWOOD_AVX2 static RedwoodStatus lookup_tiles(RedwoodActivationTask *task, size_t tiles) {
    float table[2 * MAGNITUDES];
    for (int i = 0; i < MAGNITUDES; ++i) {
        float x = redwood_bf16((uint16_t)(FIRST_MAGNITUDE + i));
        float e = expf(-x);
        table[i] = x * (1.0f / (1.0f + e));
        table[i + MAGNITUDES] = -x * (e / (1.0f + e));
    }
    task->table = table;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    return pool->run(pool->context, tiles, redwood_activation_task_avx2, task);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_silu_mul_avx2(void *const *outputs, const void *const *inputs, void *scratch,
                                                       const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodActivationParameters *p = (const RedwoodActivationParameters *)parameters;
    RedwoodActivationTask task = {outputs[0], inputs[0], inputs[1], p, context, NULL};
    size_t tiles = p->count / 1024 + (p->count % 1024 != 0);
    if (p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_FP32 && p->count >= 256 * 1024 &&
        (_mm_getcsr() & 0xffc0) == 0x1f80) {
        return lookup_tiles(&task, tiles);
    }
    if (tiles <= 1) return redwood_activation_task_avx2(&task, 0, 0);
    return context->thread_pool->run(context->thread_pool->context, tiles, redwood_activation_task_avx2, &task);
}

REDWOOD_KERNEL const char *redwood_x86_silu_mul_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _silu_mul, _product, "
           "_contiguous_strides, _DTYPE_IDS\n"
           "def bind(c):\n"
           "    if c.inputs['a'].dtype != 'fp16': return _silu_mul(c)\n"
           "    a, b = c.inputs['a'], c.inputs['b']\n"
           "    o = c.outputs[0]\n"
           "    if b.dtype != 'fp16' or a.shape != b.shape or a.shape != o.shape "
           "or o.dtype not in ('fp16', 'bf16', 'fp32'): raise "
           "ValueError('incompatible floating gate tensors')\n"
           "    if any((v.strides or _contiguous_strides(v.shape)) != "
           "_contiguous_strides(v.shape) for v in (a,b,o)): raise "
           "ValueError('gate requires contiguous tensors')\n"
           "    return dict(count=_product(o.shape), "
           "input_dtype=_DTYPE_IDS[a.dtype], output_dtype=_DTYPE_IDS[o.dtype])\n"
           "def pattern(a: Tensor, b: Tensor, *, dtype: DType = 'fp32') -> "
           "tuple[Tensor, ...]:\n"
           "    return (SiluMul(a, b, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_silu_mul_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodActivationParameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodActivationParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodActivationParameters, output_dtype), NULL}};
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(RedwoodActivationParameters),
                                                  REDWOOD_ALIGNOF(RedwoodActivationParameters),
                                                  3,
                                                  fields,
                                                  2,
                                                  1,
                                                  redwood_activation_requirements,
                                                  can_alias,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_silu_mul_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &capabilities;
}
