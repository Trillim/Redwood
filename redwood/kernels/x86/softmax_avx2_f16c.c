#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,f16c,fma")))
enum { LANES = 32 };
typedef struct {
    size_t rows, width;
    uint32_t dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    float *scratch;
    size_t lanes;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->dtype) || !p->width || p->rows > SIZE_MAX / sizeof(float) / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->rows * p->width * redwood_itemsize(p->dtype);
    *scratch = (p->rows < LANES ? p->rows : LANES) * p->width * sizeof(float);
    return REDWOOD_OK;
}

SIMD static inline __m256 load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)data + index);
    }
    __m128i v = _mm_loadu_si128((const __m128i *)((const uint16_t *)data + index));
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtph_ps(v);
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

SIMD static __m256i rounded(__m256 v) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i high = _mm256_srli_epi32(bits, 16);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(32767), _mm256_and_si256(high, _mm256_set1_epi32(1)));
    __m256i result = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    return _mm256_blendv_epi8(result, _mm256_or_si256(high, _mm256_set1_epi32(64)),
                              _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
}

SIMD static __m128i narrow(__m256 v, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    __m256i bits = rounded(v);
    return _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
}

SIMD static float maximum8(__m256 x) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
}
SIMD static float sum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55)));
}

SIMD static __m256 exponential(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-104), x);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)), _MM_FROUND_TO_NEAREST_INT);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(2.1219444e-4f), r);
    __m256 p = _mm256_set1_ps(1.f / 5040);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 720));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1));
    // Split the exponent to retain subnormals until BF16 rounding.
    __m256i biased = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(151));
    __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_fmadd_ps(p, r, _mm256_set1_ps(1)), factor),
                         _mm256_set1_ps(0x1p-24f));
}

SIMD static __m256 rounded8(__m256 v, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return v;
    }
    if (dtype == REDWOOD_FP16) {
        return _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(rounded(v), 16));
}
SIMD static RedwoodStatus softmax(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    uint32_t dtype = p->dtype;
    const size_t width = p->width, aligned = width / 8 * 8;
    float *scratch = t->scratch + lane * width;
    for (size_t row = lane; row < p->rows; row += t->lanes) {
        size_t start = row * width;
        __m256 peak = _mm256_set1_ps(-INFINITY);
        for (size_t c = 0; c < aligned; c += 8) {
            if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            peak = _mm256_max_ps(peak, load8(t->input, start + c, dtype));
        }
        float maximum = maximum8(peak);
        for (size_t c = aligned; c < width; c++) {
            float x = redwood_load(t->input, start + c, dtype).f;
            maximum = maximum >= x ? maximum : x;
        }
        if (maximum == -INFINITY) {
            maximum = 0;
        }
        __m256 sum = _mm256_setzero_ps();
        __m256 center = _mm256_set1_ps(maximum);
        for (size_t c = 0; c < width; c += 8) {
            if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 x;
            if (c < aligned) {
                x = load8(t->input, start + c, dtype);
            } else {
                float values[8];
                for (size_t i = 0; i < 8; i++) {
                    values[i] = i < width - c ? redwood_load(t->input, start + c + i, dtype).f : -INFINITY;
                }
                x = _mm256_loadu_ps(values);
            }
            __m256 delta = rounded8(_mm256_sub_ps(x, center), dtype);
            __m256 num = rounded8(exponential(delta), dtype);
            sum = _mm256_add_ps(sum, num);
            if (c < aligned) {
                _mm256_storeu_ps(scratch + c, num);
            } else {
                memcpy(scratch + c, &num, (width - c) * sizeof(float));
            }
        }
        float total = _mm_cvtss_f32(_mm256_castps256_ps128(rounded8(_mm256_set1_ps(sum8(sum)), dtype)));
        float den = total > 0 ? total : 1;
        for (size_t c = 0; c < aligned; c += 8) {
            if (!(c % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 v = _mm256_div_ps(_mm256_loadu_ps(scratch + c), _mm256_set1_ps(den));
            if (dtype == REDWOOD_FP32) {
                _mm256_storeu_ps((float *)t->output + start + c, v);
            } else {
                _mm_storeu_si128((__m128i *)((uint16_t *)t->output + start + c), narrow(v, dtype));
            }
        }
        for (size_t c = aligned; c < width; c++) {
            RedwoodValue value = {.f = scratch[c] / den};
            redwood_store(t->output, start + c, dtype, value);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_normalize_softmax_avx2_f16c(void *const *outputs,
                                                                     const void *const *inputs, void *scratch,
                                                                     const void *parameters,
                                                                     const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    size_t lanes = p->rows < LANES ? p->rows : LANES;
    Task task = {outputs[0], inputs[0], scratch, lanes, p, context};
    return lanes == 1 ? softmax(&task, 0, 0)
                      : context->thread_pool->run(context->thread_pool->context, lanes, softmax, &task);
}

REDWOOD_KERNEL const char *redwood_x86_normalize_softmax_avx2_f16c_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def bind(context):\n"
           "    x, output = context.inputs['x'], context.outputs[0]\n"
           "    axis = context.attrs.get('axis', -1)\n"
           "    if not x.shape or not isinstance(axis, int) or axis % len(x.shape) != len(x.shape) - 1:\n"
           "        raise ValueError('Softmax requires the final axis')\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype != x.dtype or output.shape != x.shape:\n"
           "        raise ValueError('Softmax requires matching floating input and output')\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('Softmax requires contiguous input')\n"
           "    return {'rows': _product(x.shape[:-1]), 'width': x.shape[-1], 'dtype': _native_dtype(x.dtype)}\n"
           "def pattern(x: Tensor, *, axis: int = -1) -> tuple[Tensor, ...]:\n"
           "    return (Softmax(x, axis=axis),)\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_normalize_softmax_avx2_f16c_parameters(void) {
    static const RedwoodParameter fields[] = {{"rows", "size_t", offsetof(Parameters, rows), NULL},
                                              {"width", "size_t", offsetof(Parameters, width), NULL},
                                              {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}};
    static const size_t inputs[] = {1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  3,
                                                  fields,
                                                  1,
                                                  1,
                                                  requirements,
                                                  can_alias,
                                                  inputs,
                                                  outputs,
                                                  4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_normalize_softmax_avx2_f16c_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_F16C | REDWOOD_CAP_X86_FMA};
    return &caps;
}
