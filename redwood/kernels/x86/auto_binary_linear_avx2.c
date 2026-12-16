#include "common.h"
#include <stdatomic.h>
#include <immintrin.h>

enum { WEIGHT_GROUP = 128, ACTIVATION_GROUP = 32, ROWS = 4, COLUMNS = 16 };

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype, input_dtype;
} Parameters;

typedef struct {
    const void *input;
    const uint8_t *weight;
    void *output;
    int8_t *codes;
    float *scales;
    size_t activation_groups;
    atomic_bool ordinary;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static size_t ceil_div(size_t n, size_t d) {
    return n / d + (n % d != 0);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (p->weight_dtype != REDWOOD_GRP_BINARY || !redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    size_t in_bytes = redwood_itemsize(p->input_dtype), out_bytes = redwood_itemsize(p->output_dtype);
    if ((p->width && p->tokens > SIZE_MAX / p->width / in_bytes) ||
        p->tokens > SIZE_MAX / p->outputs / out_bytes ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    size_t count = p->tokens * p->width;
    size_t groups = ceil_div(p->width, ACTIVATION_GROUP);
    if (count > SIZE_MAX - 3 ||
        (groups && p->tokens > (SIZE_MAX - ((count + 3) & ~(size_t)3)) / sizeof(float) / groups)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = count * in_bytes;
    outputs[0] = p->tokens * p->outputs * out_bytes;
    *scratch = ((count + 3) & ~(size_t)3) + p->tokens * groups * sizeof(float);
    return REDWOOD_OK;
}

#define AVX2 __attribute__((target("avx2,fma")))

AVX2 static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    if (dtype == REDWOOD_BF16) {
        __m128i bits = _mm_loadu_si128((const __m128i *)((const uint8_t *)data + index * 2));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }
    float lanes[8];
    for (size_t lane = 0; lane < 8; ++lane) {
        lanes[lane] = redwood_load(data, index + lane, dtype).f;
    }
    return _mm256_loadu_ps(lanes);
}

AVX2 static inline void quantize8(int8_t *out, __m256 input, __m256 scale) {
    __m256 values = _mm256_mul_ps(input, scale);
    __m256 rounded = _mm256_round_ps(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i integers = _mm256_cvttps_epi32(rounded);
    __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(integers), _mm256_extracti128_si256(integers, 1));
    __m128i bytes = _mm_packs_epi16(words, words);
    _mm_storel_epi64((__m128i *)out, bytes);
}

AVX2 static RedwoodStatus prepare_row(void *opaque, size_t row, size_t worker) {
    (void)worker;
    Task *task = opaque;
    const Parameters *p = task->p;
    for (size_t group = 0; group < task->activation_groups; ++group) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t first = group * ACTIVATION_GROUP;
        size_t end = p->width - first < ACTIVATION_GROUP ? p->width : first + ACTIVATION_GROUP;
        float maximum = 0.0f;
        for (size_t k = first; k < end; ++k) {
            float x = redwood_load(task->input, row * p->width + k, p->input_dtype).f;
            if (!isfinite(x)) {
                atomic_store_explicit(&task->ordinary, false, memory_order_relaxed);
                return REDWOOD_OK;
            }
            maximum = fmaxf(maximum, fabsf(x));
        }
        /* Q8_0 rounds codes with the FP32 step and accumulates with its FP16 value. */
        float step = maximum / 127.0f;
        uint16_t bits = redwood_to_fp16(step);
        if (bits == 0x7c00 || (maximum != 0.0f && bits == 0)) {
            atomic_store_explicit(&task->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
        float inverse = step != 0.0f ? 1.0f / step : 0.0f;
        task->scales[row * task->activation_groups + group] = redwood_fp16(bits);
        size_t k = first;
        for (; end - k >= 8; k += 8) {
            size_t position = row * p->width + k;
            quantize8(task->codes + position, load8(task->input, position, p->input_dtype), _mm256_set1_ps(inverse));
        }
        for (; k < end; ++k) {
            float x = redwood_load(task->input, row * p->width + k, p->input_dtype).f * inverse;
            float magnitude = fabsf(x);
            int32_t code = (int32_t)magnitude;
            float fraction = magnitude - (float)code;
            if (fraction > 0.5f || (fraction == 0.5f && (code & 1))) {
                ++code;
            }
            task->codes[row * p->width + k] = (int8_t)(x < 0.0f ? -code : code);
        }
        if ((group & 3) == 3 && end - first == ACTIVATION_GROUP) {
            // Transpose 16 x 8 codes into four vectors, matching the weight bit planes.
            int8_t *codes = task->codes + row * p->width + end - WEIGHT_GROUP;
            int8_t packed[WEIGHT_GROUP];
            for (size_t i = 0; i < 16; ++i) {
                for (size_t bit = 0; bit < 8; ++bit) {
                    packed[(bit % 4) * 32 + (bit / 4) * 16 + i] = -codes[i * 8 + bit];
                }
            }
            memcpy(codes, packed, sizeof(packed));
        }
    }
    return REDWOOD_OK;
}

/* Each lane sums four bytes from the same Q8 block. The two halves cover
   bits 7..4 and 3..0 respectively, in the byte order of the packed weights. */
AVX2 static inline __m128 dot(const int8_t *x, __m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i ones = _mm256_set1_epi8(1);
    __m256i p0 = _mm256_maddubs_epi16(ones, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)x), a));
    __m256i p1 = _mm256_maddubs_epi16(ones, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x + 32)), b));
    __m256i p2 = _mm256_maddubs_epi16(ones, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x + 64)), c));
    __m256i p3 = _mm256_maddubs_epi16(ones, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x + 96)), d));
    __m256i pairs = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
    __m256i sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    return _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1)));
}

AVX2 static inline __attribute__((always_inline)) RedwoodStatus project_groups(
    const Task *task, size_t row, size_t rows, size_t column, size_t groups, float *totals
) {
    const Parameters *p = task->p;
    for (size_t g = 0; g < p->width / WEIGHT_GROUP; ++g) {
        if ((g & 15) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t block = column * groups + g;
        __m128i packed = _mm_loadu_si128((const __m128i *)(task->weight + block * 16));
        __m256i bits = _mm256_set_m128i(_mm_slli_epi16(packed, 4), packed);
        // Force nonzero sign operands. The codes were negated during packing.
        __m256i ones = _mm256_set1_epi8(1);
        __m256i a = _mm256_or_si256(bits, ones);
        __m256i b = _mm256_or_si256(_mm256_slli_epi16(bits, 1), ones);
        __m256i c = _mm256_or_si256(_mm256_slli_epi16(bits, 2), ones);
        __m256i d = _mm256_or_si256(_mm256_slli_epi16(bits, 3), ones);
        const int8_t *x = task->codes + row * p->width + g * WEIGHT_GROUP;
        const float *s = task->scales + row * task->activation_groups + g * 4;
        uint16_t scale;
        memcpy(&scale, task->weight + p->outputs * groups * 16 + block * 2, sizeof(scale));
        if (rows == ROWS) {
            __m128 v0 = dot(x, a, b, c, d);
            __m128 v1 = dot(x + p->width, a, b, c, d);
            __m128 v2 = dot(x + 2 * p->width, a, b, c, d);
            __m128 v3 = dot(x + 3 * p->width, a, b, c, d);
            _MM_TRANSPOSE4_PS(v0, v1, v2, v3);
            __m128 s0 = _mm_loadu_ps(s);
            __m128 s1 = _mm_loadu_ps(s + task->activation_groups);
            __m128 s2 = _mm_loadu_ps(s + 2 * task->activation_groups);
            __m128 s3 = _mm_loadu_ps(s + 3 * task->activation_groups);
            _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
            __m128 partial = _mm_mul_ps(v0, s0);
            partial = _mm_fmadd_ps(v1, s1, partial);
            partial = _mm_fmadd_ps(v2, s2, partial);
            partial = _mm_fmadd_ps(v3, s3, partial);
            __m128 w = _mm_set1_ps(redwood_bf16(scale));
            _mm_storeu_ps(totals, _mm_fmadd_ps(partial, w, _mm_loadu_ps(totals)));
        } else {
            for (size_t r = 0; r < rows; ++r) {
                float sums[4];
                _mm_storeu_ps(sums, dot(x + r * p->width, a, b, c, d));
                float partial = 0.0f;
                for (size_t i = 0; i < 4; ++i) {
                    partial = fmaf(sums[i], s[r * task->activation_groups + i], partial);
                }
                totals[r] = fmaf(partial, redwood_bf16(scale), totals[r]);
            }
        }
    }
    return REDWOOD_OK;
}

AVX2 static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = ceil_div(p->outputs, COLUMNS);
    size_t row = index / tiles * ROWS, first = index % tiles * COLUMNS;
    size_t rows = p->tokens - row < ROWS ? p->tokens - row : ROWS;
    size_t end = p->outputs - first < COLUMNS ? p->outputs : first + COLUMNS;
    size_t groups = ceil_div(p->width, WEIGHT_GROUP);
    bool ordinary = atomic_load_explicit(&task->ordinary, memory_order_relaxed);
    for (size_t column = first; column < end; ++column) {
        float totals[ROWS] = {0};
        if (ordinary) {
            RedwoodStatus status;
            if (rows == ROWS) {
                status = project_groups(task, row, ROWS, column, groups, totals);
            } else {
                status = project_groups(task, row, rows, column, groups, totals);
            }
            if (status != REDWOOD_OK) {
                return status;
            }
            if (p->width % WEIGHT_GROUP) {
                size_t g = groups - 1;
                if (task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float partial[ROWS] = {0};
                size_t first_group = g * (WEIGHT_GROUP / ACTIVATION_GROUP);
                size_t last_group = first_group + WEIGHT_GROUP / ACTIVATION_GROUP;
                if (last_group > task->activation_groups) {
                    last_group = task->activation_groups;
                }
                for (size_t a = first_group; a < last_group; ++a) {
                    size_t begin = a * ACTIVATION_GROUP;
                    size_t last = p->width - begin < ACTIVATION_GROUP ? p->width : begin + ACTIVATION_GROUP;
                    int32_t sums[ROWS] = {0};
                    const uint8_t *bits = task->weight + (column * groups + g) * 16 + (begin % WEIGHT_GROUP) / 8;
                    for (size_t k = 0; k < last - begin; ++k) {
                        int32_t sign = (bits[k / 8] >> (7 - k % 8)) & 1 ? 1 : -1;
                        for (size_t r = 0; r < rows; ++r) {
                            sums[r] += sign * task->codes[(row + r) * p->width + begin + k];
                        }
                    }
                    for (size_t r = 0; r < rows; ++r) {
                        partial[r] = fmaf((float)sums[r],
                            task->scales[(row + r) * task->activation_groups + a], partial[r]);
                    }
                }
                uint16_t bits;
                size_t block = column * groups + g;
                memcpy(&bits, task->weight + p->outputs * groups * 16 + block * 2, sizeof(bits));
                float scale = redwood_bf16(bits);
                for (size_t r = 0; r < rows; ++r) {
                    totals[r] = fmaf(partial[r], scale, totals[r]);
                }
            }
        } else {
            for (size_t k = 0; k < p->width; ++k) {
                if ((k & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float w = redwood_packed_read_float(task->weight, column * p->width + k,
                    p->weight_dtype, p->outputs, p->width);
                for (size_t r = 0; r < rows; ++r) {
                    float x = redwood_load(task->input, (row + r) * p->width + k, p->input_dtype).f;
                    totals[r] = fmaf(x, w, totals[r]);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            redwood_store(task->output, (row + r) * p->outputs + column,
                p->output_dtype, (RedwoodValue){.f = totals[r]});
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_auto_binary_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t sizes[2], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || !p->tokens || !p->outputs) {
        return status;
    }
    size_t count = p->tokens * p->width;
    Task task = {inputs[0], inputs[1], outputs[0], scratch,
        scratch ? (float *)((uint8_t *)scratch + ((count + 3) & ~(size_t)3)) : NULL,
        ceil_div(p->width, ACTIVATION_GROUP), ATOMIC_VAR_INIT(true), p, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    status = p->tokens == 1 ? prepare_row(&task, 0, 0) :
        pool->run(pool->context, p->tokens, prepare_row, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, ceil_div(p->tokens, ROWS) * ceil_div(p->outputs, COLUMNS), project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_auto_binary_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, output = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if weight.dtype != 'grp_binary' or x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires grouped binary weights and floating activations')\n"
           "    for tensor in (x, weight):\n"
           "        if (tensor.strides or _contiguous_strides(tensor.shape)) != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    p = _linear(context)\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'], weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'], input_dtype=p['a_dtype'])\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating linear projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_auto_binary_linear_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 2, 1,
        requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_auto_binary_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM | REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
