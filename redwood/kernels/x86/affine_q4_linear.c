#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,fma")))
typedef __m256 Vector;
typedef __m128i Bytes;

SIMD static inline Vector widen(Bytes bits) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

SIMD static inline float dot(const Vector *x, const uint8_t *p, Bytes lo, Bytes hi, float *out) {
    Vector even = _mm256_setzero_ps(), odd = even;
    __m256i low = _mm256_broadcastsi128_si256(lo), high = _mm256_broadcastsi128_si256(hi);
    for (int i = 0; i < 256; i += 64) {
        __m256i pair = _mm256_loadu_si256((const __m256i *)(p + i / 2));
        __m256i e = _mm256_and_si256(pair, _mm256_set1_epi8(15));
        __m256i o = _mm256_and_si256(_mm256_srli_epi16(pair, 4), _mm256_set1_epi8(15));
        __m256i el = _mm256_shuffle_epi8(low, e), eh = _mm256_shuffle_epi8(high, e);
        __m256i ol = _mm256_shuffle_epi8(low, o), oh = _mm256_shuffle_epi8(high, o);
        // Unpack the two byte tables within each 128-bit lane.
        __m256i a = _mm256_unpacklo_epi8(el, eh), b = _mm256_unpackhi_epi8(el, eh);
        __m256i c = _mm256_unpacklo_epi8(ol, oh), d = _mm256_unpackhi_epi8(ol, oh);
        if (out) {
            for (int j = 0; j < 4; ++j) {
                __m256i u = j % 2 ? b : a, v = j % 2 ? d : c;
                Bytes we = j < 2 ? _mm256_castsi256_si128(u) : _mm256_extracti128_si256(u, 1);
                Bytes wo = j < 2 ? _mm256_castsi256_si128(v) : _mm256_extracti128_si256(v, 1);
                int start = i + j * 16;
                _mm256_storeu_ps(out + start, widen(_mm_unpacklo_epi16(we, wo)));
                _mm256_storeu_ps(out + start + 8, widen(_mm_unpackhi_epi16(we, wo)));
            }
        } else {
            const __m256i zero = _mm256_setzero_si256();
            const Vector *v = x + i / 8;
            even = _mm256_fmadd_ps(v[0], _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, a)), even);
            even = _mm256_fmadd_ps(v[1], _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, a)), even);
            even = _mm256_fmadd_ps(v[2], _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, b)), even);
            even = _mm256_fmadd_ps(v[3], _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, b)), even);
            odd = _mm256_fmadd_ps(v[4], _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, c)), odd);
            odd = _mm256_fmadd_ps(v[5], _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, c)), odd);
            odd = _mm256_fmadd_ps(v[6], _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, d)), odd);
            odd = _mm256_fmadd_ps(v[7], _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, d)), odd);
        }
    }
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(even), _mm256_extractf128_ps(even, 1));
    __m128 b = _mm_add_ps(_mm256_castps256_ps128(odd), _mm256_extractf128_ps(odd, 1));
    __m128 sum = _mm_add_ps(_mm_movelh_ps(a, b), _mm_movehl_ps(b, a));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

enum { M = 256, N = 128, K = 512, LANES = 32, OUTPUT_TILE = 16, SPACE = (M + N) * K + M * N };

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

SIMD static inline __m256i rounded(Vector values) {
    __m256i bits = _mm256_castps_si256(values);
    __m256i odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    __m256i bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
    __m256i normal = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    __m256i nan = _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(64));
    return _mm256_blendv_epi8(normal, nan, _mm256_castps_si256(_mm256_cmp_ps(values, values, _CMP_UNORD_Q)));
}

// Reuse the 16 rounded BF16 values across each group, in register byte tables.
SIMD static inline float group(const Task *t, size_t g, const Vector *x, float *dest) {
    Vector scale = _mm256_set1_ps(redwood_fp16(t->scales[g]));
    Vector offset = _mm256_set1_ps(redwood_fp16(t->offsets[g]));
    Vector a = _mm256_add_ps(offset, _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7));
    Vector b = _mm256_add_ps(offset, _mm256_setr_ps(8, 9, 10, 11, 12, 13, 14, 15));
    __m256i bits = _mm256_packus_epi32(rounded(_mm256_mul_ps(a, scale)), rounded(_mm256_mul_ps(b, scale)));
    bits = _mm256_permute4x64_epi64(bits, 0xd8);
    __m256i low = _mm256_and_si256(bits, _mm256_set1_epi16(255));
    __m256i lut = _mm256_permute4x64_epi64(_mm256_packus_epi16(low, _mm256_srli_epi16(bits, 8)), 0xd8);
    return dot(x, t->packed + g * 128, _mm256_castsi256_si128(lut), _mm256_extracti128_si256(lut, 1), dest);
}

// Match the two 128-bit shuffle lanes once, then reuse the expanded input across columns.
SIMD static inline void expand(const uint16_t *x, Vector *values) {
    for (int i = 0; i < 256; i += 64) {
        const __m256i *src = (const __m256i *)(x + i);
        __m256i a = _mm256_loadu_si256(src), b = _mm256_loadu_si256(src + 1);
        __m256i c = _mm256_loadu_si256(src + 2), d = _mm256_loadu_si256(src + 3);
        __m256i v[4] = {
            _mm256_permute2x128_si256(a, c, 0x20), _mm256_permute2x128_si256(a, c, 0x31),
            _mm256_permute2x128_si256(b, d, 0x20), _mm256_permute2x128_si256(b, d, 0x31)
        };
        for (int j = 0; j < 4; ++j) {
            values[i / 8 + j] = _mm256_castsi256_ps(_mm256_slli_epi32(v[j], 16));
            values[i / 8 + j + 4] = _mm256_castsi256_ps(_mm256_and_si256(v[j], _mm256_set1_epi32(-65536)));
        }
    }
}

SIMD static RedwoodStatus project(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t groups = p->width / 256;
    size_t tiles = (p->outputs + OUTPUT_TILE - 1) / OUTPUT_TILE;
    size_t row = tile / tiles, first = tile % tiles * OUTPUT_TILE;
    size_t count = p->outputs - first < OUTPUT_TILE ? p->outputs - first : OUTPUT_TILE;
    float sums[OUTPUT_TILE] = {0};
    for (size_t g = 0; g < groups; ++g) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
        Vector x[32];
        expand(t->x + row * p->width + g * 256, x);
        for (size_t j = 0; j < count; ++j) {
            sums[j] += group(t, (first + j) * groups + g, x, NULL);
        }
    }
    for (size_t j = 0; j < count; ++j) {
        t->out[row * p->outputs + first + j] = redwood_to_bf16(sums[j]);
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

REDWOOD_KERNEL RedwoodStatus redwood_x86_affine_q4_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], context, scratch};
    if (p->tokens >= 8) return redwood_run_blas(context, LANES, tile, &task);
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t tiles = p->tokens * ((p->outputs + OUTPUT_TILE - 1) / OUTPUT_TILE);
    return pool->run(pool->context, tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_affine_q4_linear_rdl(void) {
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

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_affine_q4_linear_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_affine_q4_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
