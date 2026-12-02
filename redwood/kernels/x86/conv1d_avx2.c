#include "common.h"
#include <immintrin.h>
#define SIMD __attribute__((target("avx2,fma")))
#define TILE 128
typedef struct {
    size_t channels, length, outputs, stride, output_length;
    uint32_t input_dtype, weight_dtype, bias_dtype, output_dtype;
} Parameters;
typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const Parameters *p;
    const RedwoodKernelContext *context;
    size_t tiles;
    bool round_dot;
} Task;
static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    uint32_t types[] = {p->input_dtype, p->weight_dtype, p->bias_dtype, p->output_dtype};
    for (size_t i = 0; i < 4; ++i)
        if (types[i] != REDWOOD_FP32 && types[i] != REDWOOD_BF16) return REDWOOD_ERROR;
    if ((p->stride != 1 && p->stride != 2) || !p->length || p->output_length != (p->length - 1) / p->stride + 1 ||
        p->channels > SIZE_MAX / 4 / p->length || p->channels > SIZE_MAX / 12 ||
        (p->channels && p->outputs > SIZE_MAX / 12 / p->channels) || p->outputs > SIZE_MAX / 4 / p->output_length)
        return REDWOOD_ERROR;
    inputs[0] = p->channels * p->length * redwood_itemsize(p->input_dtype);
    inputs[1] = p->outputs * p->channels * 3 * redwood_itemsize(p->weight_dtype);
    inputs[2] = p->outputs * redwood_itemsize(p->bias_dtype);
    outputs[0] = p->outputs * p->output_length * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
}
SIMD static inline __m256 load8(const Task *t, size_t index) {
    if (t->p->input_dtype == REDWOOD_FP32) {
        const float *data = (const float *)t->input + index;
        __m256 first = _mm256_loadu_ps(data);
        if (t->p->stride == 1) {
            return first;
        }
        /* The second load ends at the last even lane. */
        __m256 second = _mm256_loadu_ps(data + 7);
        __m256 alternate = _mm256_shuffle_ps(first, second, _MM_SHUFFLE(3, 1, 2, 0));
        return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(alternate), _MM_SHUFFLE(3, 1, 2, 0)));
    }
    const uint16_t *data = (const uint16_t *)t->input + index;
    __m256i bits = t->p->stride == 1
        ? _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)data))
        : _mm256_loadu_si256((const __m256i *)data);
    return _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
}

static inline float load_weight(const Task *t, size_t index) {
    if (t->p->weight_dtype == REDWOOD_FP32) {
        float value;
        memcpy(&value, (const float *)t->weight + index, sizeof(value));
        return value;
    }
    uint16_t bits;
    memcpy(&bits, (const uint16_t *)t->weight + index, sizeof(bits));
    return redwood_bf16(bits);
}

SIMD static inline __m256i to_bf16(__m256 values) {
    __m256i bits = _mm256_castps_si256(values);
    __m256i upper = _mm256_srli_epi32(bits, 16);
    __m256i absolute = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    __m256i nan = _mm256_cmpgt_epi32(absolute, _mm256_set1_epi32(0x7f800000));
    __m256i rounding = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(upper, _mm256_set1_epi32(1)));
    __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, rounding), 16);
    return _mm256_blendv_epi8(rounded, _mm256_or_si256(upper, _mm256_set1_epi32(0x40)), nan);
}

SIMD static inline void store8(const Task *t, size_t index, __m256 values, __m256 bias) {
    if (t->round_dot) {
        values = _mm256_castsi256_ps(_mm256_slli_epi32(to_bf16(values), 16));
    }
    values = _mm256_add_ps(values, bias);
    bool round_bias = t->round_dot && t->p->bias_dtype == REDWOOD_BF16;
    if (t->p->output_dtype == REDWOOD_FP32) {
        if (round_bias) {
            values = _mm256_castsi256_ps(_mm256_slli_epi32(to_bf16(values), 16));
        }
        _mm256_storeu_ps((float *)t->output + index, values);
        return;
    }
    __m256i bits = to_bf16(values);
    __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
    _mm_storeu_si128((__m128i *)((uint16_t *)t->output + index), packed);
}

static RedwoodStatus convolve_edge(const Task *t, size_t column, size_t position, float bias) {
    const Parameters *p = t->p;
    float sum = 0.0f;
    for (size_t channel = 0; channel < p->channels; ++channel) {
        if ((channel & 63) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t k = 0; k < 3; ++k) {
            size_t offset = position * p->stride + k;
            if (offset != 0 && offset <= p->length) {
                float value = redwood_load(t->input, channel * p->length + offset - 1, p->input_dtype).f;
                float weight = load_weight(t, (column * p->channels + channel) * 3 + k);
                sum += value * weight;
            }
        }
    }
    if (t->round_dot) {
        sum = redwood_bf16(redwood_to_bf16(sum));
    }
    sum += bias;
    if (t->round_dot && p->bias_dtype == REDWOOD_BF16) {
        sum = redwood_bf16(redwood_to_bf16(sum));
    }
    redwood_store(t->output, column * p->output_length + position, p->output_dtype, (RedwoodValue){.f = sum});
    return REDWOOD_OK;
}

SIMD __attribute__((always_inline)) static inline RedwoodStatus convolve_vectors(
    const Task *t, size_t column, size_t position, size_t vectors, float bias0, float bias1
) {
    const Parameters *p = t->p;
    bool pair = column + 1 < p->outputs;
    __m256 sums0[4], sums1[4];
    for (size_t i = 0; i < vectors; ++i) {
        sums0[i] = _mm256_setzero_ps();
        sums1[i] = _mm256_setzero_ps();
    }
    for (size_t channel = 0; channel < p->channels; ++channel) {
        if ((channel & 63) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t weight0 = (column * p->channels + channel) * 3;
        size_t weight1 = weight0 + (pair ? p->channels * 3 : 0);
        size_t input = channel * p->length + position * p->stride - 1;
        for (size_t k = 0; k < 3; ++k) {
            __m256 w0 = _mm256_set1_ps(load_weight(t, weight0 + k));
            __m256 w1 = _mm256_set1_ps(load_weight(t, weight1 + k));
            for (size_t i = 0; i < vectors; ++i) {
                __m256 x = load8(t, input + k + i * 8 * p->stride);
                sums0[i] = _mm256_fmadd_ps(x, w0, sums0[i]);
                sums1[i] = _mm256_fmadd_ps(x, w1, sums1[i]);
            }
        }
    }
    __m256 add0 = _mm256_set1_ps(bias0);
    __m256 add1 = _mm256_set1_ps(bias1);
    size_t out = column * p->output_length + position;
    for (size_t i = 0; i < vectors; ++i) {
        store8(t, out + i * 8, sums0[i], add0);
        if (pair) {
            store8(t, out + p->output_length + i * 8, sums1[i], add1);
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus convolve(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t column = 2 * (tile / t->tiles);
    size_t position = tile % t->tiles * TILE;
    size_t end = p->output_length - position < TILE ? p->output_length : position + TILE;
    size_t last_input = 2 + (p->stride == 2 && p->input_dtype == REDWOOD_BF16);
    size_t interior_end = p->length < last_input ? 0 : (p->length - last_input) / p->stride + 1;
    if (interior_end > end) {
        interior_end = end;
    }
    float bias0 = redwood_load(t->bias, column, p->bias_dtype).f;
    bool pair = column + 1 < p->outputs;
    float bias1 = pair ? redwood_load(t->bias, column + 1, p->bias_dtype).f : 0.0f;
    while (position < end) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        RedwoodStatus status;
        size_t remaining = position && position < interior_end ? interior_end - position : 0;
        if (remaining >= 32) {
            status = convolve_vectors(t, column, position, 4, bias0, bias1);
            position += 32;
        } else if (remaining >= 8) {
            status = convolve_vectors(t, column, position, 1, bias0, bias1);
            position += 8;
        } else {
            status = convolve_edge(t, column, position, bias0);
            if (status == REDWOOD_OK && pair) {
                status = convolve_edge(t, column + 1, position, bias1);
            }
            ++position;
        }
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_conv1d_avx2(void *const *outputs, const void *const *inputs, void *scratch,
                                                     const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t tiles = p->output_length / TILE + (p->output_length % TILE != 0);
    size_t pairs = p->outputs / 2 + (p->outputs % 2 != 0);
    bool round_dot = p->input_dtype == REDWOOD_BF16 && p->weight_dtype == REDWOOD_BF16;
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context, tiles, round_dot};
    return context->thread_pool->run(context->thread_pool->context, pairs * tiles, convolve, &task);
}
REDWOOD_KERNEL const char *redwood_x86_conv1d_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _conv1d as bind\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, kernel: tuple[int, ...] = (3,), stride = 1, "
           "padding = 1, dilation = 1, groups: int = 1, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (Conv(x, weight, bias=bias, kernel=kernel, stride=stride, padding=padding, dilation=dilation, "
           "groups=groups) if dtype is None else Cast(Conv(x, weight, bias=bias, kernel=kernel, stride=stride, "
           "padding=padding, dilation=dilation, groups=groups), dtype),)\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_conv1d_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"stride", "size_t", offsetof(Parameters, stride), NULL},
        {"output_length", "size_t", offsetof(Parameters, output_length), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 9, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}
REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_conv1d_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
