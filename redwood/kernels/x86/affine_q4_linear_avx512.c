#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx512f,fma")))

// Round the 16 possible weights once per group, preserving the RDL's BF16 cast.
SIMD static inline __m512 table(float z, float s) {
    __m512 i = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512 values = _mm512_mul_ps(_mm512_add_ps(i, _mm512_set1_ps(z)), _mm512_set1_ps(s));
    __m512i bits = _mm512_castps_si512(values);
    __m512i odd = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(odd, _mm512_set1_epi32(0x7fff));
    __m512i normal = _mm512_add_epi32(bits, bias);
    __m512i nan = _mm512_or_si512(bits, _mm512_set1_epi32(0x00400000));
    __m512i rounded = _mm512_mask_mov_epi32(normal, _mm512_cmp_ps_mask(values, values, _CMP_UNORD_Q), nan);
    return _mm512_castsi512_ps(_mm512_and_si512(rounded, _mm512_set1_epi32(-65536)));
}

enum { M = 256, N = 128, K = 512, LANES = 32, OUTPUT_TILE = 8, SPACE = (M + N) * K + M * N };

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 256 || p->width > UINT32_MAX ||
        p->outputs > UINT32_MAX / 32 || p->tokens > UINT32_MAX ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width / 2, REDWOOD_UINT8, inputs + 1) ||
        !redwood_packed_payload_size(p->outputs, p->width / 256, REDWOOD_FP16, inputs + 2) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, REDWOOD_BF16, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = inputs[2];
    *scratch = p->tokens >= 8 ? LANES * SPACE * sizeof(float) : 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const uint16_t *x;
    const uint8_t *packed;
    const uint16_t *scales, *offsets;
    uint16_t *out;
    const RedwoodKernelContext *ctx;
    float *scratch;
} Task;

SIMD static inline float group(const Task *t, size_t g, const uint16_t *x, float *dest) {
    __m512 lut = table(redwood_fp16(t->offsets[g]), redwood_fp16(t->scales[g]));
    __m512 even = _mm512_setzero_ps(), odd = even;
    const uint8_t *p = t->packed + g * 128;
    for (int i = 0; i < 256; i += 32) {
        __m512i pair = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p + i / 2)));
        // VPERMPS uses only the low four bits of each lane.
        __m512 e = _mm512_permutexvar_ps(pair, lut);
        __m512 o = _mm512_permutexvar_ps(_mm512_srli_epi32(pair, 4), lut);
        if (dest) {
            __m512i first = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            _mm512_storeu_ps(dest + i, _mm512_permutex2var_ps(e, first, o));
            __m512i second = _mm512_add_epi32(first, _mm512_set1_epi32(8));
            _mm512_storeu_ps(dest + i + 16, _mm512_permutex2var_ps(e, second, o));
        } else {
            __m512i bits = _mm512_loadu_si512(x + i);
            __m512 xe = _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16));
            __m512 xo = _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(-65536)));
            even = _mm512_fmadd_ps(xe, e, even);
            odd = _mm512_fmadd_ps(xo, o, odd);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(even, odd));
}

SIMD static RedwoodStatus project(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t groups = p->width / 256;
    size_t first = tile * OUTPUT_TILE;
    for (size_t index = first; index < first + OUTPUT_TILE && index < p->tokens * p->outputs; ++index) {
        size_t row = index / p->outputs, col = index % p->outputs;
        float sum = 0;
        for (size_t g = 0; g < groups; ++g) {
            if (!(g % 16) && t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
            sum += group(t, col * groups + g, t->x + row * p->width + g * 256, NULL);
        }
        t->out[index] = redwood_to_bf16(sum);
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus tile(void *data, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t columns = (p->outputs + N - 1) / N, rows = (p->tokens + M - 1) / M;
    float *a = t->scratch + lane * SPACE, *b = a + M * K, *out = b + N * K;
    const RedwoodBlas *blas = redwood_blas(t->ctx);
    for (size_t id = lane; id < rows * columns; id += LANES) {
        size_t r = id / columns * M, c = id % columns * N;
        size_t m = p->tokens - r < M ? p->tokens - r : M;
        size_t n = p->outputs - c < N ? p->outputs - c : N;
        for (size_t start = 0; start < p->width; start += K) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
            size_t k = p->width - start < K ? p->width - start : K;
            for (size_t i = 0; i < m; ++i) {
                const uint16_t *x = t->x + (r + i) * p->width + start;
                for (size_t j = 0; j < k; ++j) a[i * k + j] = redwood_bf16(x[j]);
            }
            for (size_t i = 0; i < n; ++i) {
                size_t g = (c + i) * (p->width / 256) + start / 256;
                for (size_t j = 0; j < k; j += 256) {
                    group(t, g + j / 256, NULL, b + i * k + j);
                }
            }
            blas->sgemm(101, 111, 112, (int)m, (int)n, (int)k, 1.0f, a, (int)k,
                        b, (int)k, start ? 1.0f : 0.0f, out, (int)n);
        }
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                t->out[(r + i) * p->outputs + c + j] = redwood_to_bf16(out[i * n + j]);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_affine_q4_linear_avx512(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], context, scratch};
    if (p->tokens >= 8) return redwood_run_blas(context, LANES, tile, &task);
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t tiles = (p->tokens * p->outputs + OUTPUT_TILE - 1) / OUTPUT_TILE;
    return pool->run(pool->context, tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_affine_q4_linear_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor) -> tuple[Tensor, ...]:\n"
           "    codes = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(codes, (-1, 256)), 'fp32')\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), 'fp32'))\n"
           "    values = Mul(shifted, Cast(Reshape(scale, (-1, 1)), 'fp32'))\n"
           "    weight = Cast(Reshape(values, (Dim(packed, 0), -1)), 'bf16')\n"
           "    return (Linear(x, weight),)\n"
           "def bind(c):\n"
           "    x, packed, scale, offset = (c.inputs[k] for k in ('x', 'packed', 'scale', 'offset'))\n"
           "    out = c.outputs[0]\n"
           "    if (x.dtype, packed.dtype, scale.dtype, offset.dtype) != ('bf16', 'uint8', 'fp16', 'fp16') or out.dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 input and U8 codes with FP16 scales and offsets')\n"
           "    for t in (x, packed, scale, offset, out):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous matrices')\n"
           "    width, rows = x.shape[1].value, packed.shape[0]\n"
           "    if not width or width % 256 or packed.shape[1].value != width // 2 or out.shape != (x.shape[0], rows):\n"
           "        raise ValueError('requires complete groups of 256 weights per row')\n"
           "    if offset.shape != scale.shape or scale.shape[0] != rows or scale.shape[1].value != width // 256:\n"
           "        raise ValueError('requires matching group parameters')\n"
           "    return dict(tokens=x.shape[0], outputs=rows, width=width)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_affine_q4_linear_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
    };
    static const size_t inputs[] = {2, 1, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_affine_q4_linear_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_PLATFORM_BLAS
    };
    return &caps;
}
