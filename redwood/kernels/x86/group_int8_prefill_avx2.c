#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,fma")))
enum { MR = 6, MC = MR * 8, NC = 64 };

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

typedef struct {
    const int8_t *x, *w;
    const float *scale;
    uint16_t *out;
    int32_t *a, *b;
    Parameters p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    size_t m = p->tokens, n = p->outputs, k = p->width;
    if (!k || k % 32 || k > 32768 || !n || n % 8 || n > 65536 || m > 65536) {
        return REDWOOD_ERROR;
    }
    inputs[0] = m * k;
    inputs[1] = n * (k / 32) * 34;
    inputs[2] = m * sizeof(float);
    outputs[0] = m * n * 2;
    *scratch = ((m + MR - 1) / MR * MR * k / 2 + n * (k / 32) * 17) * sizeof(int32_t);
    return REDWOOD_OK;
}

static bool stopped(const Task *t) {
    return t->ctx->is_cancelled(t->ctx->cancellation_context);
}

SIMD static RedwoodStatus pack(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    Task *t = opaque;
    size_t k = t->p.width, n = t->p.outputs, m = t->p.tokens;
    if (stopped(t)) {
        return REDWOOD_CANCELLED;
    }
    // Each 32-bit word holds two sign-extended INT8 values. One madd
    // accumulates those products without the saturation of maddubs.
    if (tile < n / 8) {
        size_t col = tile * 8;
        int32_t *dst = t->b + col * (k / 32) * 17;
        __m256i stride = _mm256_mullo_epi32(_mm256_set1_epi32((int)k), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        for (size_t g = 0; g < k / 32; ++g) {
            if (!(g % 64) && stopped(t)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t j = 0; j < 32; j += 4) {
                const int8_t *base = t->w + col * k + g * 32 + j;
                __m256i words = _mm256_i32gather_epi32((const int *)base, stride, 1);
                __m256i sign = _mm256_cmpgt_epi8(_mm256_setzero_si256(), words);
                __m256i lo = _mm256_unpacklo_epi8(words, sign);
                __m256i hi = _mm256_unpackhi_epi8(words, sign);
                _mm256_store_si256((__m256i *)dst, _mm256_castps_si256(_mm256_shuffle_ps(
                                                       _mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi), 0x88)));
                _mm256_store_si256((__m256i *)(dst + 8),
                                   _mm256_castps_si256(
                                       _mm256_shuffle_ps(_mm256_castsi256_ps(lo), _mm256_castsi256_ps(hi), 0xdd)));
                dst += 16;
            }
            for (size_t i = 0; i < 8; ++i) {
                uint16_t bits;
                memcpy(&bits, t->w + n * k + ((col + i) * (k / 32) + g) * 2, 2);
                dst[i] = (int32_t)((uint32_t)bits << 16);
            }
            dst += 8;
        }
    } else {
        size_t row = (tile - n / 8) * MR;
        int32_t *dst = t->a + row * (k / 2);
        for (size_t j = 0; j < k; j += 32) {
            if (!(j % 1024) && stopped(t)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t i = 0; i < MR; ++i) {
                __m256i a = _mm256_setzero_si256(), b = a;
                if (row + i < m) {
                    const int8_t *src = t->x + (row + i) * k + j;
                    a = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)src));
                    b = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(src + 16)));
                }
                _mm256_store_si256((__m256i *)dst, a);
                _mm256_store_si256((__m256i *)(dst + 8), b);
                dst += 16;
            }
        }
    }
    return REDWOOD_OK;
}

SIMD static __m256i rounded(__m256 v) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i high = _mm256_srli_epi32(bits, 16);
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(32767), _mm256_and_si256(high, _mm256_set1_epi32(1)));
    __m256i result = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    return _mm256_blendv_epi8(result, _mm256_or_si256(high, _mm256_set1_epi32(64)),
                              _mm256_castps_si256(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)));
}

SIMD static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const size_t k = t->p.width, m = t->p.tokens, n = t->p.outputs;
    size_t blocks = (n + NC - 1) / NC;
    size_t first = tile / blocks * MC, start = tile % blocks * NC;
    for (size_t col = start; col < n && col < start + NC; col += 8) {
        for (size_t row = first; row < m && row < first + MC; row += MR) {
            if (stopped(t)) {
                return REDWOOD_CANCELLED;
            }
            const int32_t *a = t->a + row * (k / 2), *b = t->b + col * (k / 32) * 17;
            __m256 sum[MR] = {0};
            for (size_t g = 0; g < k / 32; ++g) {
                __m256i dot[MR] = {0};
                for (int j = 0; j < 16; ++j) {
                    __m256i w = _mm256_load_si256((const __m256i *)(b + j * 8));
#pragma GCC unroll 6
                    for (int i = 0; i < MR; ++i) {
                        __m256i x = _mm256_set1_epi32(a[i * 16 + j]);
                        dot[i] = _mm256_add_epi32(dot[i], _mm256_madd_epi16(x, w));
                    }
                }
                __m256 scale = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *)(b + 128)));
#pragma GCC unroll 6
                for (int i = 0; i < MR; ++i) {
                    sum[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot[i]), scale, sum[i]);
                }
                a += MR * 16;
                b += 17 * 8;
            }
            for (size_t i = 0; i < MR && row + i < m; ++i) {
                __m256 v = _mm256_mul_ps(sum[i], _mm256_set1_ps(1.0f / t->scale[row + i]));
                __m256i u = rounded(v);
                _mm_storeu_si128((__m128i *)(t->out + (row + i) * n + col),
                                 _mm_packus_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1)));
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_group_int8_prefill_avx2(void *const *outputs, const void *const *inputs,
                                                               void *scratch, const void *parameters,
                                                               const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->tokens) {
        return REDWOOD_OK;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    Task t = {inputs[0],  inputs[1], inputs[2],
              outputs[0], scratch,   (int32_t *)scratch + (p->tokens + MR - 1) / MR * MR * (p->width / 2),
              *p,         context};
    RedwoodStatus status = pool->run(pool->context, p->outputs / 8 + (p->tokens + MR - 1) / MR, pack, &t);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, ((p->outputs + NC - 1) / NC) * ((p->tokens + MC - 1) / MC), compute, &t);
}

REDWOOD_KERNEL const char *redwood_x86_group_int8_prefill_avx2_rdl(void) {
    return "from math import prod\n"
           "from redwood.rdl import Tensor, DType, QuantizedLinear\n"
           "from redwood.compiler.kernels.bindings import _group_int8_linear, _storage_shape\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    p = _group_int8_linear(c)\n"
           "    if _storage_shape(c.inputs['weight']) != c.inputs['weight'].shape:\n"
           "        raise ValueError('expected full weights')\n"
           "    n, k = c.inputs['weight'].shape\n"
           "    if (\n"
           "        c.outputs[0].dtype != 'bf16'\n"
           "        or not n.value\n"
           "        or n.value % 8\n"
           "        or n.value > 65536\n"
           "        or not k.value\n"
           "        or k.value > 32768\n"
           "        or k.value % 32\n"
           "    ):\n"
           "        raise ValueError('requires aligned BF16 projection')\n"
           "    if not 1024 <= prod(c.inputs['x'].maximum_shape[:-1]) <= 65536:\n"
           "        raise ValueError('packing requires a large prefill')\n"
           "    del p['output_dtype']\n"
           "    return p\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_group_int8_prefill_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
    };
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  32};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_group_int8_prefill_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &capabilities;
}
