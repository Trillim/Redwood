#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma")))
enum { ROWS = 192, PANEL = 1536 };

typedef struct {
    size_t heads;
    size_t kv_heads;
    size_t queries;
    size_t length;
    size_t key_dim;
    size_t value_dim;
    size_t rank;
    const size_t *q_strides;
    const size_t *k_strides;
    const size_t *v_strides;
    size_t q_rows;
    size_t q_columns;
    size_t k_rows;
    size_t k_columns;
    size_t v_rows;
    size_t v_columns;
    size_t window;
    uint32_t output_dtype;
    uint32_t q_dtype;
    uint32_t k_dtype;
    uint32_t v_dtype;
    uint32_t causal;
    uint32_t windowed;
    uint32_t default_scale;
    float scale;
} RedwoodAttentionParameters;

typedef struct {
    void *output;
    const void *query;
    const void *keys;
    const void *values;
    float *scratch;
    const RedwoodAttentionParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodAttentionTask;

static inline bool redwood_attention_span(const size_t *shape, const size_t *strides, size_t rows,
                                          size_t columns) {
    size_t span;
    return (columns == 0 || rows <= SIZE_MAX / columns) && redwood_span(3, shape, strides, &span) &&
           span <= rows * columns;
}

static bool payload(size_t rows, size_t columns, size_t *bytes) {
    if (columns && rows > SIZE_MAX / 4 / columns) {
        return false;
    }
    *bytes = rows * columns * 4;
    return true;
}

static RedwoodStatus redwood_attention_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                    size_t *scratch) {
    const RedwoodAttentionParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->heads || !p->queries) {
        return REDWOOD_OK;
    }
    if (p->rank != 3 || !p->kv_heads || p->heads % p->kv_heads || (p->key_dim != 64) ||
        p->value_dim != p->key_dim || p->q_dtype != REDWOOD_FP32 || p->k_dtype != REDWOOD_FP32 ||
        p->v_dtype != REDWOOD_FP32 || (p->output_dtype != REDWOOD_FP32) || p->q_strides[2] != 1 ||
        p->k_strides[2] != 1 || p->v_strides[2] != 1 || p->causal > 1 || p->windowed > 1 || p->default_scale > 1 ||
        p->queries > INT64_MAX || p->length > INT64_MAX || p->heads > SIZE_MAX / p->queries ||
        p->heads * p->queries > SIZE_MAX / p->key_dim / redwood_itemsize(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t qshape[] = {p->heads, p->queries, p->key_dim}, kvshape[] = {p->kv_heads, p->length, p->key_dim};
    if (!redwood_attention_span(qshape, p->q_strides, p->q_rows, p->q_columns) ||
        !redwood_attention_span(kvshape, p->k_strides, p->k_rows, p->k_columns) ||
        !redwood_attention_span(kvshape, p->v_strides, p->v_rows, p->v_columns) ||
        !payload(p->q_rows, p->q_columns, &inputs[0]) || !payload(p->k_rows, p->k_columns, &inputs[1]) ||
        !payload(p->v_rows, p->v_columns, &inputs[2])) {
        return REDWOOD_ERROR;
    }
    if (p->length > 8192 || p->heads > 256 || p->kv_heads != p->heads || p->causal || p->windowed ||
        p->key_dim != 64 || p->output_dtype != REDWOOD_FP32) {
        return REDWOOD_ERROR;
    }
    if (p->length) {
        *scratch = p->heads * (2 * p->length * 64 + ROWS * (128 + p->length)) * sizeof(float);
    }
    outputs[0] = p->heads * p->queries * 64 * sizeof(float);
    return REDWOOD_OK;
}

SIMD static void unpack(float *dst, const float *src) {
    for (int i = 0; i < 64; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_loadu_ps(src + i));
    }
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
    // Split the exponent to retain subnormal results.
    __m256i biased = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(151));
    __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_fmadd_ps(p, r, _mm256_set1_ps(1)), factor),
                         _mm256_set1_ps(0x1p-24f));
}

SIMD static float normalize(float *x, size_t n) {
    __m256 max = _mm256_set1_ps(-INFINITY);
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        max = _mm256_max_ps(max, _mm256_loadu_ps(x + j));
    }
    float peak = maximum8(max);
    for (; j < n; ++j) {
        peak = fmaxf(peak, x[j]);
    }
    if (peak == -INFINITY) {
        memset(x, 0, n * sizeof(float));
        return 0;
    }
    __m256 sum = _mm256_setzero_ps();
    for (j = 0; j + 8 <= n; j += 8) {
        __m256 v = exponential(_mm256_sub_ps(_mm256_loadu_ps(x + j), _mm256_set1_ps(peak)));
        _mm256_storeu_ps(x + j, v);
        sum = _mm256_add_ps(sum, v);
    }
    float total = sum8(sum);
    for (; j < n; ++j) {
        x[j] = expf(x[j] - peak);
        total += x[j];
    }
    return total > 0 ? 1.f / total : 1;
}

SIMD static RedwoodStatus attend(void *opaque, size_t head, size_t worker) {
    (void)worker;
    const RedwoodAttentionTask *t = opaque;
    const RedwoodAttentionParameters *p = t->parameters;
    const RedwoodKernelContext *ctx = t->context;
    const RedwoodBlas *blas = redwood_blas(ctx);
    size_t n = p->length;
    if (!n) {
        for (size_t i = 0; i < p->queries; ++i) {
            if (ctx->is_cancelled(ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            memset((float *)t->output + (i * p->heads + head) * 64, 0, 64 * sizeof(float));
        }
        return REDWOOD_OK;
    }
    float *key = t->scratch + head * (2 * n * 64 + ROWS * (128 + n)), *value = key + n * 64;
    float *q = value + n * 64, *out = q + ROWS * 64, *scores = out + ROWS * 64;
    const float *k = (const float *)t->keys + head * p->k_strides[0];
    const float *v = (const float *)t->values + head * p->v_strides[0];
    const float *query = (const float *)t->query + head * p->q_strides[0];
    for (size_t i = 0; i < n; ++i) {
        if (!(i % 64) && ctx->is_cancelled(ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        unpack(key + i * 64, k + i * p->k_strides[1]);
        unpack(value + i * 64, v + i * p->v_strides[1]);
    }
    float scale = p->default_scale ? 1.f / sqrtf(64.f) : p->scale;
    for (size_t first = 0; first < p->queries; first += ROWS) {
        size_t rows = p->queries - first < ROWS ? p->queries - first : ROWS;
        for (size_t i = 0; i < rows; ++i) {
            unpack(q + i * 64, query + (i + first) * p->q_strides[1]);
        }
        for (size_t j = 0; j < n; j += PANEL) {
            if (ctx->is_cancelled(ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = n - j < PANEL ? n - j : PANEL;
            blas->sgemm(101, 111, 112, (int)rows, (int)count, 64, scale, q, 64, key + j * 64, 64, 0, scores + j,
                        (int)n);
        }
        float inverse[ROWS];
        for (size_t i = 0; i < rows; ++i) {
            if (ctx->is_cancelled(ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            inverse[i] = normalize(scores + i * n, n);
        }
        for (size_t j = 0; j < n; j += PANEL) {
            if (ctx->is_cancelled(ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t count = n - j < PANEL ? n - j : PANEL;
            blas->sgemm(101, 111, 111, (int)rows, 64, (int)count, 1, scores + j, (int)n, value + j * 64, 64,
                        j ? 1 : 0, out, 64);
        }
        for (size_t i = 0; i < rows; ++i) {
            float *dst = (float *)t->output + ((first + i) * p->heads + head) * 64;
            for (int c = 0; c < 64; c += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(out + i * 64 + c), _mm256_set1_ps(inverse[i]));
                _mm256_storeu_ps(dst + c, v);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_attention_fp32_blas_avx2(void *const *outputs, const void *const *inputs,
                                                                  void *scratch, const void *parameters,
                                                                  const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodAttentionParameters *p = parameters;
    if (!p->queries || !p->heads) {
        return REDWOOD_OK;
    }
    RedwoodAttentionTask t = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context};
    return redwood_run_blas(context, p->heads, attend, &t);
}

REDWOOD_KERNEL const char *redwood_x86_attention_fp32_blas_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _attention, _contiguous_strides\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    p = _attention(c)\n"
           "    if (\n"
           "        c.outputs[0].dtype != 'fp32'\n"
           "        or p['causal']\n"
           "        or p['windowed']\n"
           "        or not p['heads'].value\n"
           "        or p['heads'].value > 256\n"
           "        or p['kv_heads'] != p['heads']\n"
           "        or p['key_dim'].value != 64\n"
           "        or p['value_dim'].value != 64\n"
           "        or (p['length'].maximum or 0) > 8192\n"
           "    ):\n"
           "        raise ValueError('requires full 64-channel attention')\n"
           "    for name in ('q', 'k', 'v'):\n"
           "        x = c.inputs[name]\n"
           "        if x.dtype != 'fp32' or (x.strides or _contiguous_strides(x.shape))[-1].value != 1:\n"
           "            raise ValueError('expected dense FP32 channels')\n"
           "    return p\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    q: Tensor,\n"
           "    k: Tensor,\n"
           "    v: Tensor,\n"
           "    *,\n"
           "    causal: bool = True,\n"
           "    scale=None,\n"
           "    window=None,\n"
           "    dtype: DType = 'fp32',\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return (Attention(q, k, v, causal=causal, scale=scale, window=window, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_attention_fp32_blas_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(RedwoodAttentionParameters, heads), NULL},
        {"kv_heads", "size_t", offsetof(RedwoodAttentionParameters, kv_heads), NULL},
        {"queries", "size_t", offsetof(RedwoodAttentionParameters, queries), NULL},
        {"length", "size_t", offsetof(RedwoodAttentionParameters, length), NULL},
        {"key_dim", "size_t", offsetof(RedwoodAttentionParameters, key_dim), NULL},
        {"value_dim", "size_t", offsetof(RedwoodAttentionParameters, value_dim), NULL},
        {"rank", "size_t", offsetof(RedwoodAttentionParameters, rank), NULL},
        {"q_strides", "size_t", offsetof(RedwoodAttentionParameters, q_strides), "rank"},
        {"k_strides", "size_t", offsetof(RedwoodAttentionParameters, k_strides), "rank"},
        {"v_strides", "size_t", offsetof(RedwoodAttentionParameters, v_strides), "rank"},
        {"q_rows", "size_t", offsetof(RedwoodAttentionParameters, q_rows), NULL},
        {"q_columns", "size_t", offsetof(RedwoodAttentionParameters, q_columns), NULL},
        {"k_rows", "size_t", offsetof(RedwoodAttentionParameters, k_rows), NULL},
        {"k_columns", "size_t", offsetof(RedwoodAttentionParameters, k_columns), NULL},
        {"v_rows", "size_t", offsetof(RedwoodAttentionParameters, v_rows), NULL},
        {"v_columns", "size_t", offsetof(RedwoodAttentionParameters, v_columns), NULL},
        {"window", "size_t", offsetof(RedwoodAttentionParameters, window), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, output_dtype), NULL},
        {"q_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, q_dtype), NULL},
        {"k_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, k_dtype), NULL},
        {"v_dtype", "uint32_t", offsetof(RedwoodAttentionParameters, v_dtype), NULL},
        {"causal", "uint32_t", offsetof(RedwoodAttentionParameters, causal), NULL},
        {"windowed", "uint32_t", offsetof(RedwoodAttentionParameters, windowed), NULL},
        {"default_scale", "uint32_t", offsetof(RedwoodAttentionParameters, default_scale), NULL},
        {"scale", "float", offsetof(RedwoodAttentionParameters, scale), NULL},
    };
    static const size_t inputs[] = {4, 4, 4};
    static const size_t outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(RedwoodAttentionParameters),
                                                  REDWOOD_ALIGNOF(RedwoodAttentionParameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  redwood_attention_requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_attention_fp32_blas_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA |
                                                         REDWOOD_CAP_LIBM | REDWOOD_CAP_PLATFORM_BLAS};
    return &capabilities;
}
