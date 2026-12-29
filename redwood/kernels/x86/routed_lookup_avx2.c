#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t tokens, routes, experts, rows, k, pack, shared;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((p->pack != 1 && p->pack != 2) || !p->k || p->k % (32 / p->pack) || !p->experts || !p->rows ||
        p->experts > SIZE_MAX / p->rows / p->k || p->shared > 1 ||
        (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    size_t bank = p->experts * p->rows;
    if (items > SIZE_MAX / sizeof(int64_t) || items > SIZE_MAX / p->k / sizeof(uint16_t) ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = (p->shared && items ? p->tokens : items) * p->k * sizeof(uint16_t);
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / p->pack);
    inputs[3] = bank * (p->k / (32 / p->pack));
    inputs[4] = 256 * p->pack * sizeof(float);
    inputs[5] = 256 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

enum { TILE = 32, BATCH = 8, BLOCK = 4096 };
#define SIMD __attribute__((target("avx2,fma")))

typedef struct {
    uint16_t count, items[BATCH];
} Batch;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *x;
    const int64_t *indices;
    const uint8_t *codes, *scales;
    const float *values, *factors;
    float *out;
    size_t tiles, base;
    Batch batches[BLOCK];
    uint8_t lo[16], hi[16];
    bool nibbles, signed_pairs;
    float magnitudes[8];
} Task;

// An arbitrary pair table needs gathers. Independent BF16 nibbles fit two byte shuffles.
static bool split_table(Task *task) {
    for (size_t i = 0; i < 256; ++i) {
        const float *pair = task->values + 2 * i;
        if (memcmp(pair, task->values + 2 * (i % 16), sizeof(float)) ||
            memcmp(pair + 1, task->values + 2 * (i / 16), sizeof(float))) return false;
        if (i < 16) {
            uint32_t bits;
            memcpy(&bits, pair, sizeof(bits));
            if (bits & 65535) return false;
            task->lo[i] = bits >> 16;
            task->hi[i] = bits >> 24;
        }
    }
    task->signed_pairs = true;
    for (size_t i = 0; i < 8; ++i) {
        task->magnitudes[i] = task->values[2 * i];
        float neg = -task->magnitudes[i];
        if (memcmp(&neg, task->values + 2 * i + 16, sizeof(float))) task->signed_pairs = false;
    }
    return true;
}

SIMD static inline __m256 widen(__m128i bits) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

SIMD static inline __m256 load8(const uint16_t *x) {
    return widen(_mm_loadu_si128((const __m128i *)x));
}

SIMD static inline float reduce(__m256 sum) {
    __m128 halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    __m128 pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1)));
}

// Four independent pair loads avoid a gather when only one route uses this row.
SIMD static inline __m256 load_pairs(const float *values, const uint8_t *ids) {
    __m128i a = _mm_loadl_epi64((const __m128i *)(values + 2 * ids[0]));
    __m128i b = _mm_loadl_epi64((const __m128i *)(values + 2 * ids[1]));
    __m128i c = _mm_loadl_epi64((const __m128i *)(values + 2 * ids[2]));
    __m128i d = _mm_loadl_epi64((const __m128i *)(values + 2 * ids[3]));
    __m256i lo = _mm256_castsi128_si256(_mm_unpacklo_epi64(a, b));
    return _mm256_castsi256_ps(_mm256_inserti128_si256(lo, _mm_unpacklo_epi64(c, d), 1));
}

SIMD static inline __attribute__((always_inline)) RedwoodStatus rows(
    const Task *task, size_t tile, size_t count
) {
    const Parameters *p = task->p;
    const Batch *batch = &task->batches[tile / task->tiles];
    size_t first = tile % task->tiles * TILE;
    size_t expert = task->indices[task->base + batch->items[0]];
    const uint16_t *x[BATCH];
    float *out[BATCH];
    for (size_t j = 0; j < count; ++j) {
        size_t item = task->base + batch->items[j];
        x[j] = task->x + (p->shared ? item / p->routes : item) * p->k;
        out[j] = task->out + item * p->rows;
    }
    size_t group = 32 / p->pack;
    for (size_t row = first; row < first + TILE && row < p->rows; ++row) {
        size_t index = expert * p->rows + row;
        const uint8_t *codes = task->codes + index * (p->k / p->pack);
        const uint8_t *scales = task->scales + index * (p->k / group);
        __m256 sums[BATCH] = {0};
        if (count == 1 && task->signed_pairs) {
            // A sign bit and three magnitude bits fit a pair of eight-way permutes.
            __m256 table = _mm256_loadu_ps(task->magnitudes);
            __m256 sign = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MIN));
            __m256 even = _mm256_setzero_ps(), odd = _mm256_setzero_ps();
            for (size_t k = 0; k < p->k; k += 16) {
                if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                if (!(k % 128) && row + 1 + 2048 / p->k < p->rows) {
                    _mm_prefetch((const char *)(codes + k / 2 + 1024), _MM_HINT_T0);
                }
                __m256 scale = _mm256_set1_ps(task->factors[scales[k / 16]]);
                __m256 values = _mm256_mul_ps(table, scale);
                __m128i bytes = _mm_loadl_epi64((const __m128i *)(codes + k / 2));
                __m256i ids = _mm256_cvtepu8_epi32(bytes);
                __m256 lo = _mm256_permutevar8x32_ps(values, ids);
                __m256 hi = _mm256_permutevar8x32_ps(values, _mm256_srli_epi32(ids, 4));
                lo = _mm256_xor_ps(lo, _mm256_and_ps(sign, _mm256_castsi256_ps(_mm256_slli_epi32(ids, 28))));
                hi = _mm256_xor_ps(hi, _mm256_and_ps(sign, _mm256_castsi256_ps(_mm256_slli_epi32(ids, 24))));
                __m256i pairs = _mm256_loadu_si256((const __m256i *)(x[0] + k));
                even = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(pairs, 16)), lo, even);
                odd = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(pairs, _mm256_set1_epi32(-65536))), hi, odd);
            }
            sums[0] = _mm256_add_ps(even, odd);
        } else if (task->nibbles) {
            __m128i lo = _mm_loadu_si128((const __m128i *)task->lo);
            __m128i hi = _mm_loadu_si128((const __m128i *)task->hi);
            for (size_t k = 0; k < p->k; k += 16) {
                if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                __m256 scale = _mm256_set1_ps(task->factors[scales[k / 16]]);
                __m128i bytes = _mm_loadl_epi64((const __m128i *)(codes + k / 2));
                __m128i ids = _mm_and_si128(_mm_unpacklo_epi64(bytes, _mm_srli_epi16(bytes, 4)), _mm_set1_epi8(15));
                __m128i l = _mm_shuffle_epi8(lo, ids), h = _mm_shuffle_epi8(hi, ids);
                __m128i lower = _mm_unpacklo_epi8(l, h), upper = _mm_unpackhi_epi8(l, h);
                __m256 a = _mm256_mul_ps(widen(lower), scale);
                __m256 b = _mm256_mul_ps(widen(upper), scale);
                for (size_t j = 0; j < count; ++j) {
                    __m256i pairs = _mm256_loadu_si256((const __m256i *)(x[j] + k));
                    __m256 even = _mm256_castsi256_ps(_mm256_slli_epi32(pairs, 16));
                    __m256 odd = _mm256_castsi256_ps(_mm256_and_si256(pairs, _mm256_set1_epi32(-65536)));
                    sums[j] = _mm256_fmadd_ps(even, a, sums[j]);
                    sums[j] = _mm256_fmadd_ps(odd, b, sums[j]);
                }
            }
        } else if (count == 1 && p->pack == 2) {
            __m256 a = _mm256_setzero_ps();
            for (size_t k = 0; k < p->k; k += 16) {
                if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                __m256 scale = _mm256_set1_ps(task->factors[scales[k / 16]]);
                __m256 lo = load_pairs(task->values, codes + k / 2);
                __m256 hi = load_pairs(task->values, codes + k / 2 + 4);
                a = _mm256_fmadd_ps(load8(x[0] + k), _mm256_mul_ps(scale, lo), a);
                a = _mm256_fmadd_ps(load8(x[0] + k + 8), _mm256_mul_ps(scale, hi), a);
            }
            sums[0] = a;
        } else {
            for (size_t k = 0; k < p->k; k += group) {
                if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                __m256 scale = _mm256_set1_ps(task->factors[scales[k / group]]);
                for (size_t i = k; i < k + group; i += 8) {
                    __m256 weights;
                    if (p->pack == 2) {
                        int32_t packed;
                        memcpy(&packed, codes + i / 2, sizeof(packed));
                        __m128i ids = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(packed));
                        weights = _mm256_castsi256_ps(_mm256_i32gather_epi64((const long long *)task->values, ids, 8));
                    } else {
                        __m128i packed = _mm_loadl_epi64((const __m128i *)(codes + i));
                        weights = _mm256_i32gather_ps(task->values, _mm256_cvtepu8_epi32(packed), 4);
                    }
                    weights = _mm256_mul_ps(weights, scale);
                    for (size_t j = 0; j < count; ++j) {
                        sums[j] = _mm256_fmadd_ps(load8(x[j] + i), weights, sums[j]);
                    }
                }
            }
        }
        for (size_t j = 0; j < count; ++j) out[j][row] = reduce(sums[j]);
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    // Constant batch sizes let the compiler keep each accumulator in a register.
    size_t n = task->batches[tile / task->tiles].count;
    if (n == 1) return rows(task, tile, 1);
    if (n == 2) return rows(task, tile, 2);
    if (n == 3) return rows(task, tile, 3);
    if (n == BATCH) return rows(task, tile, BATCH);
    return rows(task, tile, n);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_routed_lookup_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], outputs[0],
                 .tiles = (p->rows + TILE - 1) / TILE};
    task.nibbles = p->pack == 2 && split_table(&task);
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t items = p->tokens * p->routes;
    for (size_t base = 0; base < items; base += BLOCK) {
        task.base = base;
        size_t n = items - base < BLOCK ? items - base : BLOCK;
        // Keep one open batch per expert so each weight load serves up to eight tokens.
        uint16_t active[BLOCK] = {0};
        size_t batches = 0;
        for (size_t i = 0; i < n; ++i) {
            size_t expert = task.indices[base + i];
            if (expert >= p->experts) return REDWOOD_ERROR;
            size_t id = expert < BLOCK ? active[expert] : 0;
            if (!id) {
                task.batches[batches].count = 0;
                id = ++batches;
            }
            Batch *batch = &task.batches[id - 1];
            batch->items[batch->count++] = i;
            if (expert < BLOCK) active[expert] = batch->count < BATCH ? id : 0;
        }
        RedwoodStatus status = pool->run(pool->context, batches * task.tiles, project, &task);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_routed_lookup_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values', 'factors')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor, factors: Tensor) -> tuple[Tensor, ...]:\n"
           "    tokens, routes = Dim(indices, 0), Dim(indices, 1)\n"
           "    rows, groups = Dim(codes, 1), Dim(scales, 2)\n"
           "    selected = Gather(codes, indices=indices)\n"
           "    scale_ids = Gather(scales, indices=indices)\n"
           "    decoded = Gather(values, indices=Reshape(Cast(selected, \"int64\"), (-1, 1)))\n"
           "    scale = Gather(factors, indices=Reshape(Cast(scale_ids, \"int64\"), (-1, 1)))\n"
           "    blocks = Reshape(decoded, (tokens, routes, rows, groups, -1))\n"
           "    scaled = Mul(blocks, Reshape(scale, (tokens, routes, rows, groups, 1)))\n"
           "    weights = Reshape(scaled, (tokens, routes, rows, Dim(x, 3)))\n"
           "    return (Matmul(x, Permute(weights, (0, 1, 3, 2))),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values, factors = inputs\n"
           "    out = c.outputs[0]\n"
           "    if tuple(v.dtype for v in inputs) != ('bf16', 'int64', 'uint8', 'uint8', 'fp32', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 activations, int64 routes, byte codes and FP32 tables and result')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3, 3, 2, 2):\n"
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
           "    pack = values.shape[1].value\n"
           "    if values.shape[0].value != 256 or tuple(d.value for d in factors.shape) != (256, 1) or pack not in (1, 2):\n"
           "        raise ValueError('expected a scale and one or two values per byte')\n"
           "    group = 32 // pack\n"
           "    if not k or k % group or width.value != k // pack:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // group:\n"
           "        raise ValueError('expected one scale per 8 pairs or 32 single values')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, pack=pack, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_routed_lookup_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"pack", "size_t", offsetof(Parameters, pack), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
    };
    static const size_t inputs[] = {2, 8, 1, 1, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_routed_lookup_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
