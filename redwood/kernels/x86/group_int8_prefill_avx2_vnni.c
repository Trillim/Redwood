#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,avxvnni,fma")))
enum { MR = 6, MC = MR * 16, NC = 64 };

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

typedef struct {
    const int8_t *x, *w;
    const float *scale;
    uint16_t *out;
    int *a, *b;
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
    inputs[2] = m * sizeof(int32_t);
    outputs[0] = m * n * 2;
    *scratch = ((m + MR - 1) / MR * MR * k / 4 + n * (k / 32) * 10) * sizeof(int32_t);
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
    if (tile < n / 8) {
        size_t col = tile * 8;
        const int8_t *w = t->w + col * k;
        int *dst = t->b + col * (k / 32) * 10;
        __m256i stride = _mm256_mullo_epi32(_mm256_set1_epi32((int)k), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        for (size_t g = 0; g < k / 32; ++g) {
            if (!(g % 64) && stopped(t)) {
                return REDWOOD_CANCELLED;
            }
            // Flipping the sign bit adds 128 to each activation. Subtract that
            // contribution once per weight group, shared by all input rows.
            __m256i correction = _mm256_setzero_si256();
            for (size_t j = 0; j < 32; j += 4) {
                __m256i words = _mm256_i32gather_epi32((const int *)(w + g * 32 + j), stride, 1);
                _mm256_store_si256((__m256i *)dst, words);
                correction = _mm256_dpbusd_avx_epi32(correction, _mm256_set1_epi8(1), words);
                dst += 8;
            }
            _mm256_store_si256((__m256i *)dst,
                               _mm256_slli_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), correction), 7));
            dst += 8;
            for (size_t i = 0; i < 8; ++i) {
                uint16_t bits;
                memcpy(&bits, t->w + n * k + ((col + i) * (k / 32) + g) * 2, 2);
                dst[i] = (int)((uint32_t)bits << 16);
            }
            dst += 8;
        }
    } else {
        size_t row = (tile - n / 8) * MR;
        int *dst = t->a + row * (k / 4);
        for (size_t j = 0; j < k; j += 32) {
            if (!(j % 1024) && stopped(t)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t i = 0; i < MR; ++i) {
                __m256i v = _mm256_setzero_si256();
                if (row + i < m) {
                    v = _mm256_loadu_si256((const __m256i *)(t->x + (row + i) * k + j));
                }
                _mm256_store_si256((__m256i *)(dst + i * 8), _mm256_xor_si256(v, _mm256_set1_epi8(-128)));
            }
            dst += MR * 8;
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
            const int *a = t->a + row * (k / 4), *b = t->b + col * (k / 32) * 10;
            __m256 sum[MR] = {0};
            for (size_t g = 0; g < k / 32; ++g) {

                __m256i dot[MR];
                __m256i initial = _mm256_load_si256((const __m256i *)(b + 64));
#pragma GCC unroll 6
                for (int i = 0; i < MR; ++i) {
                    dot[i] = initial;
                }
#pragma GCC unroll 8
                for (int j = 0; j < 8; ++j) {
                    __m256i w = _mm256_load_si256((const __m256i *)(b + j * 8));
#pragma GCC unroll 6
                    for (int i = 0; i < MR; ++i) {
                        dot[i] = _mm256_dpbusd_avx_epi32(dot[i], _mm256_set1_epi32(a[i * 8 + j]), w);
                    }
                }
                __m256 s = _mm256_castsi256_ps(_mm256_load_si256((const __m256i *)(b + 72)));
#pragma GCC unroll 6
                for (int i = 0; i < MR; ++i) {
                    sum[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot[i]), s, sum[i]);
                }
                a += 8 * MR;
                b += 10 * 8;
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

REDWOOD_KERNEL RedwoodStatus redwood_x86_group_int8_prefill_avx2_vnni(void *const *outputs,
                                                                    const void *const *inputs, void *scratch,
                                                                    const void *parameters,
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
              outputs[0], scratch,   (int *)scratch + (p->tokens + MR - 1) / MR * MR * (p->width / 4),
              *p,         context};
    RedwoodStatus status = pool->run(pool->context, p->outputs / 8 + (p->tokens + MR - 1) / MR, pack, &t);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, ((p->outputs + NC - 1) / NC) * ((p->tokens + MC - 1) / MC), compute, &t);
}

REDWOOD_KERNEL const char *redwood_x86_group_int8_prefill_avx2_vnni_rdl(void) {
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
           "    if not 256 <= prod(c.inputs['x'].maximum_shape[:-1]) <= 65536:\n"
           "        raise ValueError('packing requires a large prefill')\n"
           "    del p['output_dtype']\n"
           "    return p\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_group_int8_prefill_avx2_vnni_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_group_int8_prefill_avx2_vnni_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX_VNNI};
    return &capabilities;
}
