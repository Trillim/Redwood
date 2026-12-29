#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t tokens, routes, experts, rows, k, pack, shared;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((p->pack != 1 && p->pack != 2) || !p->k || p->k % 32 || !p->experts || !p->rows ||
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
#define SIMD __attribute__((target("avx2,avx512f,avx512bw,avx512bf16")))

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
    uint16_t table[256][16];
    bool nibbles;
} Task;

// An arbitrary pair table needs gathers. Independent nibbles fit one register.
static bool split_table(Task *task) {
    for (size_t i = 0; i < 256; ++i) {
        const float *pair = task->values + 2 * i;
        if (memcmp(pair, task->values + 2 * (i % 16), sizeof(float)) ||
            memcmp(pair + 1, task->values + 2 * (i / 16), sizeof(float))) return false;
    }
    for (size_t scale = 0; scale < 256; ++scale) {
        for (size_t i = 0; i < 16; ++i) {
            task->table[scale][i] = redwood_to_bf16(task->values[i * 2] * task->factors[scale]);
        }
    }
    return true;
}

SIMD static inline __m512bh decode(
    const Task *task, const uint8_t *codes, const uint8_t *scales, bool nibbles
) {
    if (nibbles) {
        __m128i codes16 = _mm_loadu_si128((const __m128i *)codes);
        __m256i idx = _mm256_cvtepu8_epi16(codes16);
        idx = _mm256_or_si256(idx, _mm256_slli_epi16(idx, 4));
        __m512i offsets = _mm512_and_si512(_mm512_cvtepu8_epi16(idx), _mm512_set1_epi16(15));
        offsets = _mm512_mask_add_epi16(offsets, 0xffff0000, offsets, _mm512_set1_epi16(16));
        __m512i table = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)task->table[scales[0]]));
        table = _mm512_inserti64x4(table, _mm256_loadu_si256((const __m256i *)task->table[scales[1]]), 1);
        return (__m512bh)_mm512_permutexvar_epi16(offsets, table);
    }
    __m512 lo, hi;
    if (task->p->pack == 2) {
        __m128i raw = _mm_loadu_si128((const __m128i *)codes);
        lo = _mm512_castsi512_ps(_mm512_i32gather_epi64(_mm256_cvtepu8_epi32(raw), task->values, 8));
        hi = _mm512_castsi512_ps(_mm512_i32gather_epi64(_mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8)), task->values, 8));
        lo = _mm512_mul_ps(lo, _mm512_set1_ps(task->factors[scales[0]]));
        hi = _mm512_mul_ps(hi, _mm512_set1_ps(task->factors[scales[1]]));
    } else {
        __m512 scale = _mm512_set1_ps(task->factors[scales[0]]);
        lo = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)codes)), task->values, 4);
        hi = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(codes + 16))), task->values, 4);
        lo = _mm512_mul_ps(lo, scale);
        hi = _mm512_mul_ps(hi, scale);
    }
    return _mm512_cvtne2ps_pbh(hi, lo);
}

SIMD static inline __attribute__((always_inline)) RedwoodStatus rows(
    const Task *task, size_t tile, size_t count, bool nibbles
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
    size_t pack = nibbles ? 2 : p->pack;
    size_t group = 32 / pack;
    for (size_t row = first; row < first + TILE && row < p->rows; ++row) {
        size_t index = expert * p->rows + row;
        const uint8_t *codes = task->codes + index * (p->k / pack);
        const uint8_t *scales = task->scales + index * (p->k / group);
        // Four independent dot chains overlap weight decoding on a single route.
        if (nibbles && count == 1 && p->k % 128 == 0) {
            __m512 sums[4] = {0};
            for (size_t k = 0; k < p->k; k += 128) {
                if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
                if (row + 1 + 4096 / p->k < p->rows) {
                    _mm_prefetch((const char *)(codes + k / 2 + 2048), _MM_HINT_T0);
                }
                for (size_t i = 0; i < 4; ++i) {
                    __m512bh w = decode(task, codes + k / 2 + 16 * i, scales + k / 16 + 2 * i, true);
                    sums[i] = _mm512_dpbf16_ps(sums[i], (__m512bh)_mm512_loadu_si512(x[0] + k + 32 * i), w);
                }
            }
            for (size_t i = 1; i < 4; ++i) sums[0] = _mm512_add_ps(sums[0], sums[i]);
            out[0][row] = _mm512_reduce_add_ps(sums[0]);
            continue;
        }
        __m512 sums[BATCH] = {0};
        for (size_t k = 0; k < p->k; k += 32) {
            if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            __m512bh w = decode(task, codes + k / pack, scales + k / group, nibbles);
            for (size_t j = 0; j < count; ++j) {
                sums[j] = _mm512_dpbf16_ps(sums[j], (__m512bh)_mm512_loadu_si512(x[j] + k), w);
            }
        }
        for (size_t j = 0; j < count; ++j) out[j][row] = _mm512_reduce_add_ps(sums[j]);
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    // Constant batch sizes let the compiler keep each accumulator in a register.
    size_t n = task->batches[tile / task->tiles].count;
    if (task->nibbles) {
        if (n == 1) return rows(task, tile, 1, true);
        if (n == BATCH) return rows(task, tile, BATCH, true);
        return rows(task, tile, n, true);
    }
    if (n == 1) return rows(task, tile, 1, false);
    if (n == 2) return rows(task, tile, 2, false);
    if (n == 3) return rows(task, tile, 3, false);
    if (n == BATCH) return rows(task, tile, BATCH, false);
    return rows(task, tile, n, false);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_routed_lookup_avx512_bf16(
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

REDWOOD_KERNEL const char *redwood_x86_routed_lookup_avx512_bf16_rdl(void) {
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
           "    weights = Reshape(Cast(scaled, \"bf16\"), (tokens, routes, rows, Dim(x, 3)))\n"
           "    return (Matmul(Cast(x, \"fp32\"), Permute(weights, (0, 1, 3, 2))),)\n"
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
           "    if not k or k % 32 or width.value != k // pack:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // group:\n"
           "        raise ValueError('expected one scale per 8 pairs or 32 single values')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, pack=pack, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_routed_lookup_avx512_bf16_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_routed_lookup_avx512_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_AVX512_BF16};
    return &caps;
}
