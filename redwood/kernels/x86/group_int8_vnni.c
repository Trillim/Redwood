#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,fma,avxvnni")))

typedef struct {
    size_t tokens, width, outputs;
    uint32_t output_dtype;
} Parameters;
typedef struct {
    void *output;
    const int8_t *input, *weight;
    const float *scales;
    Parameters p;
    size_t columns;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    size_t bytes = redwood_itemsize(p->output_dtype), groups = p->width / 32;
    if (!redwood_float(p->output_dtype) || !p->width || p->width % 32 || groups > SIZE_MAX / 34 ||
        p->outputs > SIZE_MAX / (groups * 34) || p->tokens > SIZE_MAX / p->width ||
        p->tokens > SIZE_MAX / sizeof(float) || (p->outputs && p->tokens > SIZE_MAX / bytes / p->outputs))
        return REDWOOD_ERROR;
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->outputs * groups * 34;
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * bytes;
    return REDWOOD_OK;
}

SIMD static __m256 product(__m256i magnitude, __m256i x, __m256i weight) {
    __m256i signed_weight = _mm256_sign_epi8(weight, x);
    __m256i sum = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), magnitude, signed_weight);
    return _mm256_cvtepi32_ps(sum);
}

SIMD static float sum8(__m256 value) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

static float weight_scale(const Task *task, size_t column, size_t block) {
    uint16_t bits;
    memcpy(&bits,
           (const uint8_t *)task->weight + task->p.outputs * task->p.width +
               (column * (task->p.width / 32) + block) * 2,
           sizeof(bits));
    return redwood_bf16(bits);
}

SIMD static void store(const Task *task, size_t row, size_t column, float value) {
    RedwoodValue result = {.f = value / task->scales[row]};
    size_t index = row * task->p.outputs + column;
    if (task->p.output_dtype == REDWOOD_BF16) {
        uint16_t bits = redwood_to_bf16(result.f);
        memcpy((uint8_t *)task->output + index * 2, &bits, sizeof(bits));
    } else if (task->p.output_dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)task->output + index * 4, &result.f, sizeof(result.f));
    } else
        redwood_store(task->output, index, task->p.output_dtype, result);
}

SIMD static void store_pair(const Task *task, size_t row, size_t column, __m256 a, __m256 b) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    __m128 hi = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
    __m128 sums = _mm_hadd_ps(lo, hi);
    sums = _mm_hadd_ps(sums, sums);
    if (task->p.output_dtype == REDWOOD_FP32) {
        __m128 values = _mm_div_ps(sums, _mm_set1_ps(task->scales[row]));
        size_t index = row * task->p.outputs + column;
        _mm_storel_epi64((__m128i *)((uint8_t *)task->output + index * 4), _mm_castps_si128(values));
    } else {
        store(task, row, column, _mm_cvtss_f32(sums));
        store(task, row, column + 1, _mm_cvtss_f32(_mm_shuffle_ps(sums, sums, 0x55)));
    }
}

SIMD static RedwoodStatus decode(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task local = *(const Task *)opaque;
    const Task *task = &local;
    const Parameters *p = &task->p;
    size_t begin = tile * task->columns;
    size_t end = p->outputs - begin < task->columns ? p->outputs : begin + task->columns;
    for (size_t column = begin; column < end; column += 4) {
        if (((column - begin) & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context))
            return REDWOOD_CANCELLED;
        size_t count = end - column < 4 ? end - column : 4;
        size_t c1 = count > 1 ? column + 1 : column, c2 = count > 2 ? column + 2 : column,
               c3 = count > 3 ? column + 3 : column;
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        // Stream the next weight cache lines in address order across the four columns.
        const int8_t *ahead = NULL;
        if (end - column >= 4 && (end - column - 4) * p->width >= 8192)
            ahead = task->weight + column * p->width + 8192;
        for (size_t k = 0; k < p->width; k += 32) {
            if (p->width > 32768 && (k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context))
                return REDWOOD_CANCELLED;
            if (ahead) {
                _mm_prefetch((const char *)(ahead + 4 * k), _MM_HINT_T0);
                _mm_prefetch((const char *)(ahead + 4 * k + 64), _MM_HINT_T0);
            }
            __m256i x = _mm256_loadu_si256((const __m256i *)(task->input + k)), magnitude = _mm256_abs_epi8(x);
            a = _mm256_fmadd_ps(
                product(magnitude, x, _mm256_loadu_si256((const __m256i *)(task->weight + column * p->width + k))),
                _mm256_set1_ps(weight_scale(task, column, k / 32)), a);
            b = _mm256_fmadd_ps(
                product(magnitude, x, _mm256_loadu_si256((const __m256i *)(task->weight + c1 * p->width + k))),
                _mm256_set1_ps(weight_scale(task, c1, k / 32)), b);
            c = _mm256_fmadd_ps(
                product(magnitude, x, _mm256_loadu_si256((const __m256i *)(task->weight + c2 * p->width + k))),
                _mm256_set1_ps(weight_scale(task, c2, k / 32)), c);
            d = _mm256_fmadd_ps(
                product(magnitude, x, _mm256_loadu_si256((const __m256i *)(task->weight + c3 * p->width + k))),
                _mm256_set1_ps(weight_scale(task, c3, k / 32)), d);
        }
        if (count == 4) {
            store_pair(task, 0, column, a, b);
            store_pair(task, 0, c2, c, d);
            continue;
        }
        store(task, 0, column, sum8(a));
        if (count > 1) store(task, 0, c1, sum8(b));
        if (count > 2) store(task, 0, c2, sum8(c));
        if (count > 3) store(task, 0, c3, sum8(d));
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus prefill(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task local = *(const Task *)opaque;
    const Task *task = &local;
    const Parameters *p = &task->p;
    size_t row_tiles = p->tokens / 8 + (p->tokens % 8 != 0);
    size_t row = tile % row_tiles * 8, first = tile / row_tiles * 64;
    size_t rows = p->tokens - row < 8 ? p->tokens - row : 8;
    size_t end = p->outputs - first < 64 ? p->outputs : first + 64;
    const int8_t *input[8];
    for (size_t i = 0; i < 8; ++i)
        input[i] = task->input + (row + (i < rows ? i : 0)) * p->width;
    for (size_t column = first; column < end; column += 2) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        __m256 pair[2][8];
        for (size_t j = 0; j < 2 && column + j < end; ++j) {
            size_t c = column + j;
            __m256 acc[8] = {0};
            for (size_t k = 0; k < p->width; k += 32) {
                if (p->width > 32768 && (k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context))
                    return REDWOOD_CANCELLED;
                __m256i w = _mm256_loadu_si256((const __m256i *)(task->weight + c * p->width + k));
                __m256 scale = _mm256_set1_ps(weight_scale(task, c, k / 32));
                // Unsigned VNNI activations add 128 to each byte. Subtract that bias once for all eight rows.
                __m256i shift = _mm256_set1_epi8(-128);
                __m256i bias = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), shift, w);
                bias = _mm256_sub_epi32(_mm256_setzero_si256(), bias);
                #pragma GCC unroll 8
                for (size_t i = 0; i < 8; i++) {
                    __m256i x = _mm256_loadu_si256((const __m256i *)(input[i] + k));
                    __m256i sum = _mm256_dpbusd_avx_epi32(bias, _mm256_xor_si256(x, shift), w);
                    acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, acc[i]);
                }
            }
            memcpy(pair[j], acc, sizeof(acc));
        }
        for (size_t i = 0; i < rows; ++i) {
            if (column + 1 < end)
                store_pair(task, row + i, column, pair[0][i], pair[1][i]);
            else
                store(task, row + i, column, sum8(pair[0][i]));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_group_int8_vnni(void *const *outputs, const void *const *inputs, void *scratch,
                                                         const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    size_t workers = context->thread_pool->worker_count;
    if (!workers) return REDWOOD_ERROR;
    size_t per_worker = p->outputs / workers + (p->outputs % workers != 0);
    size_t columns = (per_worker / 16 + (per_worker % 16 != 0)) * 4;
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], *p, columns, context};
    if (p->tokens == 1)
        return context->thread_pool->run(context->thread_pool->context,
                                         p->outputs / columns + (p->outputs % columns != 0), decode, &task);
    size_t rows = p->tokens / 8 + (p->tokens % 8 != 0), tiles = p->outputs / 64 + (p->outputs % 64 != 0);
    return context->thread_pool->run(context->thread_pool->context, rows * tiles, prefill, &task);
}

REDWOOD_KERNEL const char *redwood_x86_group_int8_vnni_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _group_int8_linear as bind\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_group_int8_vnni_parameters(void) {
    static const RedwoodParameter fields[] = {{"tokens", "size_t", offsetof(Parameters, tokens), NULL},
                                              {"width", "size_t", offsetof(Parameters, width), NULL},
                                              {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
                                              {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}};
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_group_int8_vnni_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX_VNNI};
    return &capabilities;
}
