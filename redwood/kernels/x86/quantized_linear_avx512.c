#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx512f,avx512bw,fma")))
enum { MR = 12, MC = MR * 8, NC = 64 };

typedef struct {
    size_t tokens, width, outputs;
    uint32_t output_dtype;
} Parameters;

typedef struct {
    const int8_t *x, *w;
    const float *scale;
    uint16_t *out;
    float *a, *b;
    Parameters p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    size_t m = p->tokens, n = p->outputs, k = p->width;
    if (!k || k % 32 || k > 32768 || !n || n % 16 || n > 65536 || m > 65536 || p->output_dtype != REDWOOD_BF16) {
        return REDWOOD_ERROR;
    }
    inputs[0] = m * k;
    inputs[1] = n * (k / 32) * 34;
    inputs[2] = m * sizeof(float);
    outputs[0] = m * n * 2;
    *scratch = ((m + MR - 1) / MR * MR * k + n * (k / 32) * 33) * sizeof(float);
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
    if (tile < n / 16) {
        size_t col = tile * 16;
        const int8_t *w = t->w + col * k;
        float *dst = t->b + col * (k / 32) * 33;
        __m512i stride = _mm512_mullo_epi32(
            _mm512_set1_epi32((int)k), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        for (size_t g = 0; g < k / 32; ++g) {
            if (!(g % 64) && stopped(t)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t j = 0; j < 32; j += 4) {
                __m512i words = _mm512_i32gather_epi32(stride, w + g * 32 + j, 1);
                for (int i = 0; i < 4; ++i) {
                    _mm512_store_ps(dst, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 24), 24)));
                    dst += 16;
                    words = _mm512_srli_epi32(words, 8);
                }
            }
            for (size_t i = 0; i < 16; ++i) {
                uint16_t bits;
                memcpy(&bits, t->w + n * k + ((col + i) * (k / 32) + g) * 2, 2);
                dst[i] = redwood_bf16(bits);
            }
            dst += 16;
        }
    } else {
        size_t row = (tile - n / 16) * MR;
        float *dst = t->a + row * k;
        for (size_t j = 0; j < k; j += 16) {
            if (!(j % 1024) && stopped(t)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t i = 0; i < MR; ++i) {
                __m512 v = _mm512_setzero_ps();
                if (row + i < m) {
                    v = _mm512_cvtepi32_ps(
                        _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(t->x + (row + i) * k + j))));
                }
                _mm512_store_ps(dst + (j / 32 * MR + i) * 32 + j % 32, v);
            }
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const size_t k = t->p.width, m = t->p.tokens, n = t->p.outputs;
    size_t blocks = (n + NC - 1) / NC;
    size_t first = tile / blocks * MC, start = tile % blocks * NC;
    for (size_t col = start; col < n && col < start + NC; col += 16) {
        for (size_t row = first; row < m && row < first + MC; row += MR) {
            const float *a = t->a + row * k, *b = t->b + col * (k / 32) * 33;
            __m512 sum[MR] = {0};
            for (size_t g = 0; g < k / 32; ++g) {
                if (!(g % 128) && stopped(t)) {
                    return REDWOOD_CANCELLED;
                }
                // Every 32-term integer dot is exactly representable in FP32 on pre-VNNI CPUs.
                __m512 dot[MR] = {0};
                for (int j = 0; j < 32; ++j) {
                    __m512 w = _mm512_load_ps(b + j * 16);
#pragma GCC unroll 16
                    for (int i = 0; i < MR; ++i) {
                        dot[i] = _mm512_fmadd_ps(w, _mm512_set1_ps(a[i * 32 + j]), dot[i]);
                    }
                }
                __m512 s = _mm512_load_ps(b + 512);
#pragma GCC unroll 16
                for (int i = 0; i < MR; ++i) {
                    sum[i] = _mm512_fmadd_ps(dot[i], s, sum[i]);
                }
                a += 32 * MR;
                b += 33 * 16;
            }
            for (size_t i = 0; i < MR && row + i < m; ++i) {
                __m512 f = _mm512_mul_ps(sum[i], _mm512_set1_ps(1.0f / t->scale[row + i]));
                __m512i bits = _mm512_castps_si512(f);
                __m512i hi = _mm512_srli_epi32(bits, 16);
                __m512i bias =
                    _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_epi32(hi, _mm512_set1_epi32(1)));
                __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
                rounded = _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(f, f, _CMP_UNORD_Q),
                                                _mm512_or_epi32(hi, _mm512_set1_epi32(64)));
                _mm512_mask_cvtepi32_storeu_epi16(t->out + (row + i) * n + col, 0xffff, rounded);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_quantized_linear_avx512(void *const *outputs, const void *const *inputs,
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
              outputs[0], scratch,   (float *)scratch + (p->tokens + MR - 1) / MR * MR * p->width,
              *p,         context};
    RedwoodStatus status = pool->run(pool->context, p->outputs / 16 + (p->tokens + MR - 1) / MR, pack, &t);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, ((p->outputs + NC - 1) / NC) * ((p->tokens + MC - 1) / MC), compute, &t);
}

REDWOOD_KERNEL const char *redwood_x86_quantized_linear_avx512_rdl(void) {
    return "from redwood.rdl import Tensor, DType, QuantizedLinear\n"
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
           "        or n.value % 16\n"
           "        or n.value > 65536\n"
           "        or not k.value\n"
           "        or k.value > 32768\n"
           "        or k.value % 32\n"
           "    ):\n"
           "        raise ValueError('requires aligned BF16 projection')\n"
           "    if p['tokens'].op == 'const' and not 32 <= p['tokens'].value <= 65536:\n"
           "        raise ValueError('requires prefill')\n"
           "    return p\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_quantized_linear_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}};
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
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
                                                  64};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_quantized_linear_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_FMA};
    return &capabilities;
}
