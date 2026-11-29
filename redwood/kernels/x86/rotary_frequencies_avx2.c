#include "common.h"
#include <immintrin.h>
#include <math.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))

static inline float redwood_read_float(const void *data, size_t index, uint32_t dtype) {
    RedwoodValue value = redwood_load(data, index, dtype);
    return redwood_float(dtype) ? value.f : (redwood_unsigned(dtype) ? (float)value.u : (float)value.i);
}

typedef struct {
    size_t heads;
    size_t tokens;
    size_t dim;
    size_t rotary_dim;
    size_t rank;
    const size_t *strides;
    size_t position_stride;
    uint32_t position_dtype;
    uint32_t input_dtype;
    uint32_t output_dtype;
    uint32_t interleaved;
    float amplitude;
} RedwoodRotaryParameters;

typedef struct {
    void *output;
    const void *input;
    const void *positions;
    const float *frequencies;
    float *angles;
    const RedwoodRotaryParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodRotaryTask;

static inline RedwoodStatus redwood_rotary_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                        size_t *scratch) {
    const RedwoodRotaryParameters *p = (const RedwoodRotaryParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    inputs[2] = 0;
    outputs[0] = 0;
    *scratch = 0;
    size_t position_bytes = redwood_itemsize(p->position_dtype);
    if (p->rank != 3 || p->rotary_dim == 0 || p->rotary_dim % 2 != 0 || p->rotary_dim > p->dim || position_bytes == 0 ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) || p->interleaved > 1 || p->strides[2] != 1) {
        return REDWOOD_ERROR;
    }
    if (p->heads == 0 || p->tokens == 0) {
        return REDWOOD_OK;
    }
    size_t shape[] = {p->heads, p->tokens, p->dim};
    size_t span;
    if (!redwood_span(3, shape, p->strides, &span) || span > SIZE_MAX / redwood_itemsize(p->input_dtype) ||
        p->heads > SIZE_MAX / p->tokens ||
        p->heads * p->tokens > SIZE_MAX / redwood_itemsize(p->output_dtype) / p->dim ||
        (p->position_stride != 0 && p->tokens - 1 > (SIZE_MAX - 1) / p->position_stride)) {
        return REDWOOD_ERROR;
    }
    size_t positions = (p->tokens - 1) * p->position_stride + 1;
    if (positions > SIZE_MAX / position_bytes) {
        return REDWOOD_ERROR;
    }
    if (p->rotary_dim / 2 > SIZE_MAX / sizeof(float)) return REDWOOD_ERROR;
    inputs[2] = p->rotary_dim / 2 * sizeof(float);
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = positions * position_bytes;
    outputs[0] = p->heads * p->tokens * p->dim * redwood_itemsize(p->output_dtype);
    if (p->tokens > SIZE_MAX / sizeof(float) / p->rotary_dim) return REDWOOD_ERROR;
    *scratch = p->tokens * p->rotary_dim * sizeof(float);
    return REDWOOD_OK;
}

static void store(const RedwoodRotaryTask *task, size_t index, float result) {
    RedwoodValue value;
    value.f = result;
    redwood_store(task->output, index, task->parameters->output_dtype, value);
}

static inline void redwood_rotate_pair(const RedwoodRotaryTask *task, size_t base, size_t output, const float *angles,
                                       size_t pair) {
    const RedwoodRotaryParameters *p = task->parameters;
    size_t a = p->interleaved ? pair * 2 : pair;
    size_t b = p->interleaved ? a + 1 : pair + p->rotary_dim / 2;
    float cosine = angles[pair], sine = angles[pair + p->rotary_dim / 2];
    float first = redwood_read_float(task->input, base + a * p->strides[2], p->input_dtype);
    float second = redwood_read_float(task->input, base + b * p->strides[2], p->input_dtype);
    store(task, output + a, first * cosine - second * sine);
    store(task, output + b, second * cosine + first * sine);
}

REDWOOD_AVX2 static __m256 load8(const RedwoodRotaryTask *task, size_t index) {
    uint32_t dtype = task->parameters->input_dtype;
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)task->input + index);
    }
    if (dtype == REDWOOD_BF16) {
        __m128i bits = _mm_loadu_si128((const __m128i *)((const uint16_t *)task->input + index));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }
    if (dtype == REDWOOD_FP16) {
        __m128i raw = _mm_loadu_si128((const __m128i *)((const uint16_t *)task->input + index));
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
    float values[8];
    for (size_t i = 0; i < 8; ++i) {
        values[i] = redwood_read_float(task->input, index + i, dtype);
    }
    return _mm256_loadu_ps(values);
}

REDWOOD_AVX2 static void store8(const RedwoodRotaryTask *task, size_t index, __m256 value) {
    if (task->parameters->output_dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)task->output + index, value);
    } else {
        float values[8];
        _mm256_storeu_ps(values, value);
        for (size_t i = 0; i < 8; ++i) {
            store(task, index + i, values[i]);
        }
    }
}

REDWOOD_AVX2 static RedwoodStatus redwood_rotary_task_avx2(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodRotaryTask *task = opaque;
    const RedwoodRotaryParameters *p = task->parameters;
    size_t rows = p->heads * p->tokens;
    size_t block = rows >= 128 ? 8 : 1;
    size_t first = tile * block;
    size_t last = rows - first < block ? rows : first + block;
    for (size_t index = first; index < last; ++index) {
        size_t head = index % p->heads;
        size_t token = index / p->heads;
        size_t base = head * p->strides[0] + token * p->strides[1];
        size_t output = (token * p->heads + head) * p->dim;
        size_t column = p->rotary_dim;
        for (; p->dim - column >= 8; column += 8) {
            if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            store8(task, output + column, load8(task, base + column));
        }
        for (; column < p->dim; ++column) {
            store(task, output + column, redwood_read_float(task->input, base + column, p->input_dtype));
        }
        const float *angles = task->angles + token * p->rotary_dim;
        size_t pairs = p->rotary_dim / 2;
        size_t pair = 0;
        for (; pairs - pair >= 8; pair += 8) {
            if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 a, b;
            if (p->interleaved) {
                __m256 low = load8(task, base + pair * 2);
                __m256 high = load8(task, base + pair * 2 + 8);
                __m256i even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
                __m256i odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
                a = _mm256_blend_ps(_mm256_permutevar8x32_ps(low, even), _mm256_permutevar8x32_ps(high, even), 0xf0);
                b = _mm256_blend_ps(_mm256_permutevar8x32_ps(low, odd), _mm256_permutevar8x32_ps(high, odd), 0xf0);
            } else {
                a = load8(task, base + pair);
                b = load8(task, base + pair + pairs);
            }
            __m256 c = _mm256_loadu_ps(angles + pair);
            __m256 s = _mm256_loadu_ps(angles + pairs + pair);
            __m256 first = _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s));
            __m256 second = _mm256_add_ps(_mm256_mul_ps(b, c), _mm256_mul_ps(a, s));
            if (p->interleaved) {
                __m256 low = _mm256_unpacklo_ps(first, second);
                __m256 high = _mm256_unpackhi_ps(first, second);
                store8(task, output + pair * 2, _mm256_permute2f128_ps(low, high, 0x20));
                store8(task, output + pair * 2 + 8, _mm256_permute2f128_ps(low, high, 0x31));
            } else {
                store8(task, output + pair, first);
                store8(task, output + pair + pairs, second);
            }
        }
        for (; pair < pairs; ++pair) {
            redwood_rotate_pair(task, base, output, angles, pair);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus prepare_angles(void *opaque, size_t token, size_t worker) {
    (void)worker;
    const RedwoodRotaryTask *task = opaque;
    const RedwoodRotaryParameters *p = task->parameters;
    float position = redwood_read_float(task->positions, token * p->position_stride, p->position_dtype);
    float *angles = task->angles + token * p->rotary_dim;
    size_t pairs = p->rotary_dim / 2;
    for (size_t pair = 0; pair < pairs; ++pair) {
        if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context))
            return REDWOOD_CANCELLED;
        float angle = position * task->frequencies[pair];
        angles[pair] = cosf(angle) * p->amplitude;
        angles[pairs + pair] = sinf(angle) * p->amplitude;
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (parameters == NULL) {
        return output == 0 && input == 0;
    }
    const RedwoodRotaryParameters *p = parameters;
    return output == 0 && input == 0 && p->input_dtype == p->output_dtype && p->strides[2] == 1 &&
           (p->heads <= 1 || p->strides[0] == p->dim) && (p->tokens <= 1 || p->strides[1] == p->heads * p->dim);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_rotary_frequencies_avx2(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodRotaryParameters *p = (const RedwoodRotaryParameters *)parameters;
    if (!p->heads || !p->tokens) return REDWOOD_OK;
    RedwoodRotaryTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context};
    RedwoodStatus status =
        p->tokens == 1 ? prepare_angles(&task, 0, 0)
                       : context->thread_pool->run(context->thread_pool->context, p->tokens, prepare_angles, &task);
    if (status != REDWOOD_OK) return status;
    size_t rows = p->heads * p->tokens, block = rows >= 128 ? 8 : 1;
    return context->thread_pool->run(context->thread_pool->context, rows / block + (rows % block != 0),
                                     redwood_rotary_task_avx2, &task);
}

REDWOOD_KERNEL const char *redwood_x86_rotary_frequencies_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _avx2_rotary, "
           "_contiguous_strides\n"
           "physical_inputs = ('x', 'positions', 'frequencies')\n"
           "def bind(c):\n"
           "    p = _avx2_rotary(c)\n"
           "    f = c.inputs['frequencies']\n"
           "    if f.dtype != 'fp32' or len(f.shape) != 1 or f.maximum_shape[0] "
           "!= c.attrs['dim'] // 2: raise ValueError('Rotary needs one FP32 "
           "frequency per pair')\n"
           "    if (f.strides or _contiguous_strides(f.shape)) != "
           "_contiguous_strides(f.shape): raise ValueError('frequencies must be "
           "contiguous')\n"
           "    del p['frequency_step']\n"
           "    return p\n"
           "def pattern(x: Tensor, positions: Tensor, frequencies: Tensor, *, "
           "dim: int, theta: float = 10000.0, interleaved: bool = False, "
           "amplitude: float = 1.0, dtype: DType = 'fp32') -> tuple[Tensor, "
           "...]:\n"
           "    return (Rotary(x, positions, dim=dim, theta=theta, "
           "frequencies=frequencies, interleaved=interleaved, "
           "amplitude=amplitude, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_rotary_frequencies_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(RedwoodRotaryParameters, heads), NULL},
        {"tokens", "size_t", offsetof(RedwoodRotaryParameters, tokens), NULL},
        {"dim", "size_t", offsetof(RedwoodRotaryParameters, dim), NULL},
        {"rotary_dim", "size_t", offsetof(RedwoodRotaryParameters, rotary_dim), NULL},
        {"rank", "size_t", offsetof(RedwoodRotaryParameters, rank), NULL},
        {"strides", "size_t", offsetof(RedwoodRotaryParameters, strides), "rank"},
        {"position_stride", "size_t", offsetof(RedwoodRotaryParameters, position_stride), NULL},
        {"position_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, position_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, output_dtype), NULL},
        {"interleaved", "uint32_t", offsetof(RedwoodRotaryParameters, interleaved), NULL},
        {"amplitude", "float", offsetof(RedwoodRotaryParameters, amplitude), NULL}};
    static const size_t inputs[] = {1, 1, 4};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(RedwoodRotaryParameters),
                                                  REDWOOD_ALIGNOF(RedwoodRotaryParameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  redwood_rotary_requirements,
                                                  can_alias,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_rotary_frequencies_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &capabilities;
}
