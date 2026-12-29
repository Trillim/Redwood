#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t tokens, routes, experts, rows, k, shared;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->k || p->k % 8 || !p->experts || !p->rows ||
        p->experts > SIZE_MAX / p->rows / p->k / sizeof(uint16_t) || p->shared > 1 ||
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
    inputs[2] = bank * p->k * sizeof(uint16_t);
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
    const uint16_t *weight;
    float *out;
    size_t tiles, base;
    Batch batches[BLOCK];
} Task;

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
    for (size_t row = first; row < first + TILE && row < p->rows; ++row) {
        const uint16_t *weight = task->weight + (expert * p->rows + row) * p->k;
        if (count == 1 && p->k % 32 == 0) {
            __m256 sums[4] = {0};
            for (size_t k = 0; k < p->k; k += 32) {
                if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                if (row + 1 + 1024 / p->k < p->rows) {
                    _mm_prefetch((const char *)(weight + k + 1024), _MM_HINT_T0);
                }
                for (size_t i = 0; i < 4; ++i) {
                    __m256 w = load8(weight + k + i * 8);
                    sums[i] = _mm256_fmadd_ps(load8(x[0] + k + i * 8), w, sums[i]);
                }
            }
            __m256 lo = _mm256_add_ps(sums[0], sums[1]);
            __m256 hi = _mm256_add_ps(sums[2], sums[3]);
            out[0][row] = reduce(_mm256_add_ps(lo, hi));
            continue;
        }
        __m256 sums[BATCH] = {0};
        for (size_t k = 0; k < p->k; k += 8) {
            if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 w = load8(weight + k);
            for (size_t j = 0; j < count; ++j) {
                sums[j] = _mm256_fmadd_ps(load8(x[j] + k), w, sums[j]);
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

REDWOOD_KERNEL RedwoodStatus redwood_x86_routed_bf16_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], outputs[0],
                 .tiles = (p->rows + TILE - 1) / TILE};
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

REDWOOD_KERNEL const char *redwood_x86_routed_bf16_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'weight')\n"
           "def pattern(x: Tensor, indices: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    selected = Gather(weight, indices=indices)\n"
           "    return (Matmul(Cast(x, \"fp32\"), Permute(selected, (0, 1, 3, 2))),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, weight = inputs\n"
           "    out = c.outputs[0]\n"
           "    if tuple(v.dtype for v in inputs) != ('bf16', 'int64', 'bf16') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 activations and weights, int64 routes and an FP32 result')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3):\n"
           "        raise ValueError('expected routed vectors and an expert bank')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*inputs, out)):\n"
           "        raise ValueError('expected contiguous inputs and output')\n"
           "    tokens, routes, one = indices.shape\n"
           "    if one.value != 1 or x.shape[0] != tokens or x.shape[2].value != 1:\n"
           "        raise ValueError('expected one index and one activation vector per route')\n"
           "    if x.shape[1].value != 1 and x.shape[1] != routes:\n"
           "        raise ValueError('expected shared or per-route activations')\n"
           "    experts, rows, width = weight.shape\n"
           "    k = x.shape[3].value\n"
           "    if not k or k % 8 or width.value != k:\n"
           "        raise ValueError('expected equal, vector-aligned widths')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_routed_bf16_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
    };
    static const size_t inputs[] = {2, 8, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_routed_bf16_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
