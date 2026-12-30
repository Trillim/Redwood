#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t tokens, routes, experts, rows, k, shared;
} Parameters;

typedef struct {
    int8_t planes[4][64];
    int32_t sums[16];
} Activation;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->k || p->k % 256 || !p->experts || !p->rows || p->experts > SIZE_MAX / p->rows / p->k ||
        p->shared > 1 || (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    size_t vectors = p->shared && items ? p->tokens : items;
    if (items > SIZE_MAX / sizeof(int64_t) || vectors > SIZE_MAX / p->k / 2 ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    size_t bank = p->experts * p->rows;
    inputs[0] = vectors * p->k;
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / 4);
    inputs[3] = bank * (p->k / 16) * sizeof(uint16_t);
    inputs[4] = 256 * 4 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = vectors * (p->k / 256) * sizeof(Activation);
    return REDWOOD_OK;
}

enum { TILE = 32 };
#define SIMD __attribute__((target("avx512f,avx512bw,avx512vnni,fma")))

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const int8_t *x;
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

// VNNI combines four codes per lane. Store the corresponding activations in four planes.
static RedwoodStatus pack(const Task *task, size_t vectors) {
    size_t blocks = vectors * (task->p->k / 256);
    for (size_t b = 0; b < blocks; ++b) {
        if (!(b % 16) && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        Activation *a = task->packed + b;
        const int8_t *x = task->x + b * 256;
        for (size_t g = 0; g < 16; ++g) {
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

SIMD static inline __m512i product(__m512i codes, const int8_t *x, __m512i acc) {
    // Offset ternary weights by one for unsigned × signed dot products.
    __m512i table = _mm512_set1_epi32(0x01020100);
    __m512i weights = _mm512_shuffle_epi8(table, _mm512_and_si512(codes, _mm512_set1_epi8(3)));
    return _mm512_dpbusd_epi32(acc, weights, _mm512_loadu_si512(x));
}

SIMD static inline __m512 dot(const Activation *a, const uint8_t *codes) {
    __m512i bytes = _mm512_loadu_si512(codes);
    __m512i lo = product(bytes, a->planes[0], _mm512_setzero_si512());
    __m512i hi = product(_mm512_srli_epi16(bytes, 4), a->planes[2], _mm512_setzero_si512());
    lo = product(_mm512_srli_epi16(bytes, 2), a->planes[1], lo);
    hi = product(_mm512_srli_epi16(bytes, 6), a->planes[3], hi);
    __m512i sums = _mm512_add_epi32(lo, hi);
    return _mm512_cvtepi32_ps(_mm512_sub_epi32(sums, _mm512_loadu_si512(a->sums)));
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
    size_t end = p->rows - start < TILE ? p->rows : start + TILE;
    for (size_t row = start; row < end; ++row) {
        size_t index = expert * p->rows + row;
        const uint8_t *codes = task->codes + index * (p->k / 4);
        const uint16_t *scales = task->scales + index * (p->k / 16);
        float result = 0.0f;
        if (task->ternary) {
            __m512 acc = _mm512_setzero_ps();
            const Activation *x = task->packed + vector * (p->k / 256);
            for (size_t k = 0; k < p->k; k += 256) {
                if (!(k % 4096) && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                __m512 scale = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(scales + k / 16)));
                acc = _mm512_fmadd_ps(dot(x + k / 256, codes + k / 4), scale, acc);
            }
            result = _mm512_reduce_add_ps(acc);
        } else {
            const int8_t *x = task->x + vector * p->k;
            for (size_t k = 0; k < p->k; ++k) {
                if (!(k % 2048) && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float w = task->values[4 * codes[k / 4] + k % 4];
                result += x[k] * (w * redwood_fp16(scales[k / 16]));
            }
        }
        task->out[item * p->rows + row] = result;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_routed_lookup_quad_avx512_vnni(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[5], bytes, temporary;
    RedwoodStatus status = requirements(p, sizes, &bytes, &temporary);
    if (status != REDWOOD_OK || !bytes) return status;
    if (!scratch) return REDWOOD_ERROR;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], outputs[0],
                 scratch, 1 + (p->rows - 1) / TILE, ternary_table(inputs[4])};
    size_t items = p->tokens * p->routes;
    if (task.ternary) {
        status = pack(&task, p->shared ? p->tokens : items);
        if (status != REDWOOD_OK) return status;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, items * task.tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_routed_lookup_quad_avx512_vnni_rdl(void) {
    return "from redwood.rdl import RoutedLookup, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (RoutedLookup(x, indices, codes, scales, values),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values = inputs\n"
           "    out = c.outputs[0]\n"
           "    if x.dtype != 'int8' or tuple(v.dtype for v in inputs[1:]) != ('int64', 'uint8', 'fp16', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected INT8 vectors, int64 routes, byte codes, FP16 scales and FP32 table and output')\n"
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
           "    if not k or k % 256 or width.value != k // 4:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // 16:\n"
           "        raise ValueError('expected one scale per sixteen values')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_routed_lookup_quad_avx512_vnni_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
    };
    static const size_t inputs[] = {1, 8, 1, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 5, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(Activation)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_routed_lookup_quad_avx512_vnni_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW |
                                             REDWOOD_CAP_X86_AVX512_VNNI | REDWOOD_CAP_X86_FMA};
    return &caps;
}
