#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2")))

typedef struct { size_t tokens, width, outputs; uint32_t output_dtype; } Parameters;
typedef struct {
    void *output;
    const int8_t *input, *weight;
    const float *scales;
    const Parameters *p;
    size_t tiles_per_task;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    size_t bytes = redwood_itemsize(p->output_dtype);
    if (!redwood_float(p->output_dtype) || !p->width || p->width % 32 || p->outputs % 32 ||
        p->width > INT32_MAX / (128 * 127) || p->width > SIZE_MAX - 2 ||
        p->outputs > SIZE_MAX / (p->width + 2) || p->tokens > SIZE_MAX / p->width ||
        p->tokens > SIZE_MAX / sizeof(float) || (p->outputs && p->tokens > SIZE_MAX / bytes / p->outputs)) return REDWOOD_ERROR;
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->outputs * (p->width + 2);
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * bytes;
    return REDWOOD_OK;
}

SIMD static __m128i reduce4(__m256i a, __m256i b, __m256i c, __m256i d) {
    __m256i pairs = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_add_epi32(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
}

SIMD static RedwoodStatus project(void *opaque, size_t task_index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = p->outputs / 32;
    size_t chunks = tiles / task->tiles_per_task + (tiles % task->tiles_per_task != 0);
    size_t row = task_index / chunks;
    size_t first = (task_index % chunks) * task->tiles_per_task;
    size_t last = tiles - first < task->tiles_per_task ? tiles : first + task->tiles_per_task;
    const int8_t *input = task->input + row * p->width;
    bool prefetch = __builtin_cpu_is("intel");
    float multiplier = 1.0f / task->scales[row];
    for (size_t tile = first; tile < last; ++tile) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        __m256i sums[32];
        for (size_t i = 0; i < 32; ++i) sums[i] = _mm256_setzero_si256();
        const int8_t *weight = task->weight + tile * 32 * p->width;
        for (size_t k = 0; k < p->width; k += 32) {
            if (p->width > 32768 && (k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            __m256i x = _mm256_loadu_si256((const __m256i *)(input + k));
            __m256i magnitude = _mm256_abs_epi8(x);
            const int8_t *block = weight + k * 32;
            const int8_t *ahead = (last - tile) * p->width - k > 256 ? block + 8192 : block;
            #pragma GCC unroll 32
            for (size_t i = 0; i < 32; ++i) {
                if (prefetch && i % 4 == 0) {
                    _mm_prefetch((const char *)(ahead + i * 32), _MM_HINT_T0);
                    _mm_prefetch((const char *)(ahead + i * 32 + 64), _MM_HINT_T0);
                }
                __m256i w = _mm256_loadu_si256((const __m256i *)(block + i * 32));
                __m256i signed_weight = _mm256_sign_epi8(w, x);
                sums[i] = _mm256_add_epi32(sums[i], _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, signed_weight), _mm256_set1_epi16(1)));
            }
        }
        for (size_t i = 0; i < 32; i += 4) {
            size_t column = tile * 32 + i;
            __m128i total = reduce4(sums[i], sums[i + 1], sums[i + 2], sums[i + 3]);
            const uint8_t *scales = (const uint8_t *)task->weight + p->outputs * p->width + column * 2;
            __m128i bits = _mm_loadl_epi64((const __m128i *)scales);
            __m128 scale = _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), bits));
            __m128 values = _mm_mul_ps(_mm_cvtepi32_ps(total), _mm_mul_ps(scale, _mm_set1_ps(multiplier)));
            size_t index = row * p->outputs + column;
            if (p->output_dtype == REDWOOD_FP32) {
                memcpy((uint8_t *)task->output + index * 4, &values, sizeof(values));
            } else {
                float result[4];
                _mm_storeu_ps(result, values);
                for (size_t j = 0; j < 4; ++j) {
                    redwood_store(task->output, index + j, p->output_dtype, (RedwoodValue){.f = result[j]});
                }
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_row_int8_blocked_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    size_t workers = context->thread_pool->worker_count;
    if (!workers) return REDWOOD_ERROR;
    size_t tiles = p->outputs / 32;
    size_t per_worker = tiles / workers + (tiles % workers != 0);
    size_t per_task = per_worker / 32 + (per_worker % 32 != 0);
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, per_task, context};
    size_t chunks = tiles / per_task + (tiles % per_task != 0);
    return context->thread_pool->run(context->thread_pool->context, p->tokens * chunks, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_row_int8_blocked_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _row_int8_blocked as bind\n"
           "packings = {'weight': 'row_int8_block32'}\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_row_int8_blocked_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_row_int8_blocked_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &capabilities;
}
