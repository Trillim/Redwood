#include "common.h"
#include <immintrin.h>
#include <float.h>
#include <math.h>

#define REDWOOD_AVX512 __attribute__((target("avx2,avx512f")))

typedef struct {
    size_t rows, width;
    uint32_t input_dtype, weight_dtype, output_dtype;
    float eps, weight_offset;
} Parameters;

typedef struct {
    int8_t *codes;
    float *scales;
    const void *input, *weight;
    float *normalized;
    size_t lanes;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

enum { LANES = 32 };
static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = outputs[1] = *scratch = 0;
    if ((p->input_dtype != REDWOOD_BF16 && p->input_dtype != REDWOOD_FP32) ||
        (p->weight_dtype != REDWOOD_BF16 && p->weight_dtype != REDWOOD_FP32) ||
        (p->output_dtype != REDWOOD_BF16 && p->output_dtype != REDWOOD_FP32) || !p->width || p->width % 16 ||
        p->width > SIZE_MAX / 4 || p->rows > SIZE_MAX / 4 / p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * redwood_itemsize(p->input_dtype);
    inputs[1] = p->width * redwood_itemsize(p->weight_dtype);
    outputs[0] = p->rows * p->width;
    outputs[1] = p->rows * sizeof(float);
    *scratch = (p->rows < LANES ? p->rows : LANES) * p->width * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_AVX512 static __m512 load16(const void *base, size_t pos, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm512_loadu_ps((const float *)base + pos);
    }
    __m256i bits = _mm256_loadu_si256((const __m256i *)((const uint16_t *)base + pos));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}

// Round once to the declared normalization dtype before finding the row scale.
REDWOOD_AVX512 static __m512 bf16(__m512 value) {
    __m512i bits = _mm512_castps_si512(value);
    __m512i hi = _mm512_srli_epi32(bits, 16);
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_si512(hi, _mm512_set1_epi32(1)));
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(bits, bias), _mm512_set1_epi32(-65536)));
}

REDWOOD_AVX512 static RedwoodStatus normalize(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    float *temp = t->normalized + lane * p->width;
    for (size_t row = lane; row < p->rows; row += t->lanes) {
        size_t start = row * p->width;
        // Keep the AVX2 reduction order at INT8 rounding boundaries.
        __m256 sum = _mm256_setzero_ps();
        for (size_t j = 0; j < p->width; j += 16) {
            if (!(j % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m512 v = load16(t->input, start + j, p->input_dtype);
            __m512 squares = _mm512_mul_round_ps(v, v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            sum = _mm256_add_ps(sum, _mm512_castps512_ps256(squares));
            sum = _mm256_add_ps(sum, _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(squares), 1)));
        }
        float terms[8], total = 0;
        _mm256_storeu_ps(terms, sum);
        for (int i = 0; i < 8; ++i) {
            total += terms[i];
        }
        float inverse = 1.0f / sqrtf(total / (float)p->width + p->eps);
        __m512 peak = _mm512_set1_ps(1e-5f);
        for (size_t j = 0; j < p->width; j += 16) {
            if (!(j % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m512 x = _mm512_mul_ps(load16(t->input, start + j, p->input_dtype), _mm512_set1_ps(inverse));
            __m512 w = _mm512_add_ps(load16(t->weight, j, p->weight_dtype), _mm512_set1_ps(p->weight_offset));
            __m512 v = _mm512_mul_ps(x, w);
            if (_mm512_cmp_ps_mask(_mm512_abs_ps(v), _mm512_set1_ps(FLT_MAX), _CMP_NLE_UQ)) {
                return REDWOOD_ERROR;
            }
            if (p->output_dtype == REDWOOD_BF16) {
                v = bf16(v);
            }
            peak = _mm512_max_ps(peak, _mm512_abs_ps(v));
            _mm512_storeu_ps(temp + j, v);
        }
        float max = _mm512_reduce_max_ps(peak);
        if (!isfinite(max)) {
            return REDWOOD_ERROR;
        }
        float scale = 127.0f / max;
        t->scales[row] = scale;
        for (size_t j = 0; j < p->width; j += 16) {
            if (!(j % 1024) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m512 scaled = _mm512_mul_ps(_mm512_loadu_ps(temp + j), _mm512_set1_ps(scale));
            __m512i codes = _mm512_cvt_roundps_epi32(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128((__m128i *)(t->codes + start + j), _mm512_cvtepi32_epi8(codes));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_rmsnorm_quantize_avx512(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    size_t lanes = p->rows < LANES ? p->rows : LANES;
    Task task = {outputs[0], outputs[1], inputs[0], inputs[1], scratch, lanes, p, context};
    return lanes == 1 ? normalize(&task, 0, 0)
                      : context->thread_pool->run(context->thread_pool->context, lanes, normalize, &task);
}

REDWOOD_KERNEL const char *redwood_x86_rmsnorm_quantize_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _rmsnorm_quantize\n"
           "def bind(c):\n"
           "    width = c.inputs['x'].shape[-1].value\n"
           "    if not width or width % 16:\n"
           "        raise ValueError('requires aligned rows')\n"
           "    return _rmsnorm_quantize(c)\n"
           "def pattern(x: Tensor, weight: Tensor, *, eps: float = 1e-6, weight_offset: float = 0.0, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return QuantizeInt8(RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_rmsnorm_quantize_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
        {"weight_offset", "float", offsetof(Parameters, weight_offset), NULL}};
    static const size_t inputs[] = {1, 1}, outputs[] = {1, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 2, 2, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_rmsnorm_quantize_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_LIBM};
    return &capabilities;
}
