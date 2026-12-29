#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t tokens, routes, experts, rows, k, shared, int8;
} Parameters;

typedef struct {
    int8_t planes[4][32];
    int32_t sums[8];
} Activation;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->k || p->k % 16 || !p->experts || !p->rows || p->experts > SIZE_MAX / p->rows / p->k ||
        p->shared > 1 || p->int8 > 1 || (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    size_t vectors = p->shared && items ? p->tokens : items;
    if (items > SIZE_MAX / sizeof(int64_t) || vectors > SIZE_MAX / p->k / sizeof(uint16_t) ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    size_t bank = p->experts * p->rows;
    inputs[0] = vectors * p->k * (p->int8 ? 1 : sizeof(uint16_t));
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / 4);
    inputs[3] = bank * (p->k / 16) * sizeof(uint16_t);
    inputs[4] = 256 * 4 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = p->int8 ? vectors * (p->k / 128) * sizeof(Activation) : 0;
    return REDWOOD_OK;
}

enum { TILE = 32 };
#define SIMD __attribute__((target("avx2,fma,f16c")))

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const void *x;
    const int64_t *indices;
    const uint8_t *codes;
    const uint16_t *scales;
    const float *values;
    float *out;
    Activation *packed;
    size_t tiles;
    bool ternary;
} Task;

static bool ternary_table(const float *values) {
    static const float alphabet[] = {-1, 0, 1, 0};
    for (size_t i = 0; i < 256; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            if (values[i * 4 + j] != alphabet[(i >> (2 * j)) & 3]) return false;
        }
    }
    return true;
}

// Match each bit pair in a code byte to its own plane of activations.
static RedwoodStatus pack(const Task *task, size_t vector) {
    size_t k = task->p->k;
    const int8_t *x = (const int8_t *)task->x + vector * k;
    for (size_t b = 0; b < k / 128; ++b, x += 128) {
        if (!(b % 16) && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        Activation *a = task->packed + vector * (k / 128) + b;
        for (size_t g = 0; g < 8; ++g) {
            int sum = 0;
            for (size_t i = 0; i < 16; ++i) {
                int8_t value = x[16 * g + i];
                a->planes[i % 4][4 * g + i / 4] = value;
                sum += value;
            }
            a->sums[g] = sum;
        }
    }
    return REDWOOD_OK;
}

SIMD static inline __m256i product(__m256i codes, const int8_t *x) {
    // Unsigned weights are offset by one. Both zero encodings map to one.
    __m256i table = _mm256_set1_epi32(0x01020100);
    __m256i weights = _mm256_shuffle_epi8(table, _mm256_and_si256(codes, _mm256_set1_epi8(3)));
    return _mm256_maddubs_epi16(weights, _mm256_loadu_si256((const __m256i *)x));
}

SIMD static inline __m256 dot(const Activation *a, const uint8_t *codes) {
    __m256i bytes = _mm256_loadu_si256((const __m256i *)codes);
    __m256i a0 = product(bytes, a->planes[0]);
    __m256i a1 = product(_mm256_srli_epi16(bytes, 2), a->planes[1]);
    __m256i a2 = product(_mm256_srli_epi16(bytes, 4), a->planes[2]);
    __m256i a3 = product(_mm256_srli_epi16(bytes, 6), a->planes[3]);
    __m256i pairs = _mm256_add_epi16(_mm256_add_epi16(a0, a1), _mm256_add_epi16(a2, a3));
    __m256i sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(sums, _mm256_loadu_si256((const __m256i *)a->sums)));
}

SIMD static inline __m256 decode(const uint8_t *codes, const uint16_t *x, float scale, __m256 acc) {
    __m128i bytes = _mm_loadu_si32(codes);
    __m128i nibbles = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    __m256i ids = _mm256_cvtepu8_epi32(nibbles);
    __m256 table = _mm256_mul_ps(_mm256_setr_ps(-1, 0, 1, 0, -1, 0, 1, 0), _mm256_set1_ps(scale));
    __m256 lo = _mm256_permutevar8x32_ps(table, ids);
    __m256 hi = _mm256_permutevar8x32_ps(table, _mm256_srli_epi32(ids, 2));
    __m256i pairs = _mm256_loadu_si256((const __m256i *)x);
    __m256 even = _mm256_castsi256_ps(_mm256_slli_epi32(pairs, 16));
    __m256 odd = _mm256_castsi256_ps(_mm256_and_si256(pairs, _mm256_set1_epi32(-65536)));
    return _mm256_fmadd_ps(odd, hi, _mm256_fmadd_ps(even, lo, acc));
}

SIMD static inline float reduce(__m256 sum) {
    __m128 halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    __m128 pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1)));
}

SIMD static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t item = tile / task->tiles;
    size_t expert = task->indices[item];
    if (expert >= p->experts) return REDWOOD_ERROR;
    size_t vector = p->shared ? item / p->routes : item;
    size_t start = tile % task->tiles * TILE;
    for (size_t row = start; row < start + TILE && row < p->rows; ++row) {
        size_t index = expert * p->rows + row;
        const uint8_t *codes = task->codes + index * (p->k / 4);
        const uint16_t *scales = task->scales + index * (p->k / 16);
        __m256 acc = _mm256_setzero_ps();
        float result = 0;
        for (size_t base = 0; base < p->k; base += 2048) {
            if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t end = base + 2048 < p->k ? base + 2048 : p->k;
            size_t k = base;
            if (task->ternary && p->int8 && k + 128 <= end) {
                const Activation *x = task->packed + vector * (p->k / 128);
                for (; k + 128 <= end; k += 128) {
                    __m256 scale = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(scales + k / 16)));
                    acc = _mm256_fmadd_ps(dot(x + k / 128, codes + k / 4), scale, acc);
                }
            } else if (task->ternary && !p->int8) {
                const uint16_t *x = (const uint16_t *)task->x + vector * p->k;
                for (; k < end; k += 16) {
                    acc = decode(codes + k / 4, x + k, _cvtsh_ss(scales[k / 16]), acc);
                }
            }
            // Non-ternary tables and partial integer blocks use the supplied values directly.
            for (; k < end; ++k) {
                size_t i = vector * p->k + k;
                float x = p->int8 ? ((const int8_t *)task->x)[i] : redwood_bf16(((const uint16_t *)task->x)[i]);
                float w = task->values[4 * codes[k / 4] + k % 4];
                result += x * (w * _cvtsh_ss(scales[k / 16]));
            }
        }
        task->out[item * p->rows + row] = result + reduce(acc);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_routed_lookup_quad_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], outputs[0],
                 scratch, (p->rows + TILE - 1) / TILE, ternary_table(inputs[4])};
    size_t items = p->tokens * p->routes;
    if (task.ternary && p->int8 && p->k >= 128) {
        size_t vectors = p->shared ? p->tokens : items;
        for (size_t i = 0; i < vectors; ++i) {
            RedwoodStatus status = pack(&task, i);
            if (status != REDWOOD_OK) return status;
        }
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, items * task.tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_routed_lookup_quad_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor) -> tuple[Tensor, ...]:\n"
           "    tokens, routes = Dim(indices, 0), Dim(indices, 1)\n"
           "    rows, groups = Dim(codes, 1), Dim(scales, 2)\n"
           "    selected = Gather(codes, indices=indices)\n"
           "    scale_ids = Gather(scales, indices=indices)\n"
           "    decoded = Gather(values, indices=Reshape(Cast(selected, \"int64\"), (-1, 1)))\n"
           "    scale = Cast(scale_ids, \"fp32\")\n"
           "    blocks = Reshape(decoded, (tokens, routes, rows, groups, -1))\n"
           "    scaled = Mul(blocks, Reshape(scale, (tokens, routes, rows, groups, 1)))\n"
           "    weights = Reshape(scaled, (tokens, routes, rows, Dim(x, 3)))\n"
           "    return (Matmul(x, Permute(weights, (0, 1, 3, 2))),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values = inputs\n"
           "    out = c.outputs[0]\n"
           "    if x.dtype not in ('bf16', 'int8') or tuple(v.dtype for v in inputs[1:]) != ('int64', 'uint8', 'fp16', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 or INT8 vectors, int64 routes, byte codes, FP16 scales and FP32 table and output')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3, 3, 2):\n"
           "        raise ValueError('expected routed vectors, expert banks and lookup tables')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*inputs, out)):\n"
           "        raise ValueError('routed lookup requires contiguous inputs and output')\n"
           "    tokens, routes, one = indices.shape\n"
           "    if one.value != 1 or x.shape[0] != tokens or x.shape[2].value != 1:\n"
           "        raise ValueError('expected one index and one activation vector per route')\n"
           "    if x.shape[1].value != 1 and x.shape[1] != routes:\n"
           "        raise ValueError('expected shared or per-route activations')\n"
           "    experts, rows, width = codes.shape\n"
           "    k = x.shape[3].value\n"
           "    if tuple(d.value for d in values.shape) != (256, 4):\n"
           "        raise ValueError('expected four values per byte')\n"
           "    if not k or k % 16 or width.value != k // 4:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // 16:\n"
           "        raise ValueError('expected one scale per sixteen values')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, shared=int(x.shape[1].value == 1), int8=int(x.dtype == 'int8'))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_routed_lookup_quad_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
        {"int8", "size_t", offsetof(Parameters, int8), NULL},
    };
    static const size_t inputs[] = {2, 8, 1, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 5, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(Activation)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_routed_lookup_quad_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C};
    return &caps;
}
