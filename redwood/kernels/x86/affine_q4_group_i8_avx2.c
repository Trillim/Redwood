#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t tokens, routes, experts, n, k, x_routes, x_stride;
} Parameters;

#define SIMD __attribute__((target("avx2,fma")))

typedef struct {
    int8_t even[32], odd[32];
    float inverse, sum;
} Group;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t banks = p->experts ? p->experts : 1;
    const size_t shape[] = {p->tokens, p->x_routes, p->k};
    const size_t strides[] = {p->x_stride, p->k, 1};
    size_t span;
    if (!p->k || p->k % 64 || !p->n || !p->routes || (!p->experts && p->routes != 1) ||
        (p->x_routes != 1 && p->x_routes != p->routes) ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        banks > SIZE_MAX / p->n / (p->k / 2) ||
        p->tokens > SIZE_MAX / p->routes / p->n / sizeof(float) ||
        p->tokens > SIZE_MAX / p->routes / sizeof(int64_t)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[1] = banks * p->n * (p->k / 2);
    inputs[2] = inputs[3] = banks * p->n * (p->k / 64) * sizeof(uint16_t);
    inputs[4] = p->experts ? p->tokens * p->routes * sizeof(int64_t) : inputs[0];
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    if (p->tokens * p->x_routes > SIZE_MAX / sizeof(Group) / (p->k / 64)) return REDWOOD_ERROR;
    *scratch = p->tokens * p->x_routes * (p->k / 64) * sizeof(Group);
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *x;
    const uint8_t *weight;
    const uint16_t *scales, *biases;
    const void *indices;
    float *output;
    Group *groups;
    size_t columns, tiles;
} Task;

SIMD static inline __m256i quantize(const float *x, __m256 factor) {
    __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(x), factor);
    return _mm256_cvttps_epi32(_mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

SIMD static inline __m256i bytes(const float *x, __m256 factor) {
    __m256i a = _mm256_packs_epi32(quantize(x, factor), quantize(x + 8, factor));
    __m256i b = _mm256_packs_epi32(quantize(x + 16, factor), quantize(x + 24, factor));
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), _mm256_setr_epi32(0,4,1,5,2,6,3,7));
}

SIMD static inline int32_t sum32(__m256i v) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 4)));
}

SIMD static RedwoodStatus prepare(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    const float *input = t->x + row / p->x_routes * p->x_stride + row % p->x_routes * p->k;
    for (size_t k = 0; k < p->k; k += 64) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        const float *x = input + k;
        Group *g = t->groups + row * (p->k / 64) + k / 64;
        // Compare magnitudes as bits so a later finite value cannot hide a NaN.
        __m256i peak = _mm256_castps_si256(_mm256_set1_ps(1e-5f));
        for (int i = 0; i < 64; i += 8) {
            __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(x + i));
            peak = _mm256_max_epi32(peak, _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)));
        }
        __m256 largest = _mm256_castsi256_ps(peak);
        if (_mm256_movemask_ps(_mm256_cmp_ps(largest, _mm256_set1_ps(INFINITY), _CMP_NLT_UQ))) {
            return REDWOOD_ERROR;
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(largest), _mm256_extractf128_ps(largest, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        float factor = 127.0f / _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)));
        g->inverse = 1.0f / factor;
        __m256i a = bytes(x, _mm256_set1_ps(factor));
        __m256i b = bytes(x + 32, _mm256_set1_ps(factor));
        // Separate the two nibbles once per activation instead of shuffling every weight row.
        __m256i lo = _mm256_packs_epi16(_mm256_srai_epi16(_mm256_slli_epi16(a, 8), 8),
                                        _mm256_srai_epi16(_mm256_slli_epi16(b, 8), 8));
        __m256i hi = _mm256_packs_epi16(_mm256_srai_epi16(a, 8), _mm256_srai_epi16(b, 8));
        _mm256_storeu_si256((__m256i *)g->even, _mm256_permute4x64_epi64(lo, 0xd8));
        _mm256_storeu_si256((__m256i *)g->odd, _mm256_permute4x64_epi64(hi, 0xd8));
        __m256i ones = _mm256_set1_epi8(1);
        __m256i sum = _mm256_add_epi16(_mm256_maddubs_epi16(ones, lo), _mm256_maddubs_epi16(ones, hi));
        g->sum = (float)sum32(_mm256_madd_epi16(sum, _mm256_set1_epi16(1))) * g->inverse;
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t slot = tile / t->tiles;
    size_t expert = p->experts ? (size_t)redwood_load(t->indices, slot, REDWOOD_INT64).i : 0;
    if (p->experts && expert >= p->experts) return REDWOOD_ERROR;
    size_t first = tile % t->tiles * t->columns;
    size_t end = p->n - first < t->columns ? p->n : first + t->columns;
    size_t row = slot / p->routes * p->x_routes + slot % p->x_routes;
    size_t groups = p->k / 64;
    const Group *x = t->groups + row * groups;
    for (size_t col = first; col < end; ++col) {
        size_t base = (expert * p->n + col) * groups;
        __m256 acc = _mm256_setzero_ps();
        float bias = 0;
        for (size_t i = 0; i < groups; ++i) {
            if (!(i % 256) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t g = base + i;
            __m256i w = _mm256_loadu_si256((const __m256i *)(t->weight + g * 32));
            __m256i lo = _mm256_and_si256(w, _mm256_set1_epi8(15));
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), _mm256_set1_epi8(15));
            __m256i a = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)x[i].even));
            __m256i b = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)x[i].odd));
            __m256i d = _mm256_madd_epi16(_mm256_add_epi16(a, b), _mm256_set1_epi16(1));
            float scale = redwood_bf16(t->scales[g]) * x[i].inverse;
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(scale), acc);
            bias += redwood_bf16(t->biases[g]) * x[i].sum;
        }
        __m128 sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        t->output[slot * p->n + col] = bias + _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)));
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_affine_q4_group_i8_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    const RedwoodThreadPool *pool = context->thread_pool;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    size_t sizes[5], output, temporary;
    RedwoodStatus status = requirements(p, sizes, &output, &temporary);
    if (status != REDWOOD_OK || !output) return status;
    if (!pool->worker_count) return REDWOOD_ERROR;
    Task task = {
        .p = p, .context = context, .x = inputs[0], .weight = inputs[1],
        .scales = inputs[2], .biases = inputs[3], .indices = inputs[4],
        .output = outputs[0], .groups = scratch
    };
    size_t rows = p->tokens * p->x_routes;
    status = rows == 1 ? prepare(&task, 0, 0) : pool->run(pool->context, rows, prepare, &task);
    if (status != REDWOOD_OK) return status;
    size_t slots = p->tokens * p->routes;
    size_t workers = pool->worker_count;
    size_t tiles = workers / slots + (workers % slots != 0);
    size_t columns = p->n / tiles + (p->n % tiles != 0);
    task.columns = (columns + 15) / 16 * 16;
    task.tiles = (p->n + task.columns - 1) / task.columns;
    return pool->run(pool->context, slots * task.tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_affine_q4_group_i8_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def unpack(weight, scales, biases):\n"
           "    powers = Stack(tuple(Constant(16**i) for i in range(8)), rank=0)\n"
           "    codes = Mod(FloorDiv(Reshape(Cast(weight, 'int64'), (-1, 1)), powers), 16)\n"
           "    groups = Reshape(Cast(codes, 'fp32'), (-1, 64))\n"
           "    return Add(Mul(groups, Reshape(Cast(scales, 'fp32'), (-1, 1))),\n"
           "               Reshape(Cast(biases, 'fp32'), (-1, 1)))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    values, factor = QuantizeInt8(Reshape(x, (-1, 64)))\n"
           "    x = Reshape(Div(Cast(values, \"fp32\"), factor), (Dim(x, 0), -1))\n"
           "    matrix = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Mul(Dim(weight, 1), 8)))\n"
           "    return (Matmul(x, Permute(matrix, (1, 0))),)\n"
           "\n"
           "def routed(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    values, factor = QuantizeInt8(Reshape(x, (-1, 64)))\n"
           "    x = Reshape(Div(Cast(values, \"fp32\"), factor), (Dim(x, 0), Dim(x, 1), -1))\n"
           "    bank = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Dim(weight, 1), Mul(Dim(weight, 2), 8)))\n"
           "    selected = Gather(bank, indices=indices)\n"
           "    a = Reshape(x, (Dim(x, 0), Dim(x, 1), 1, Dim(x, 2)))\n"
           "    product = Matmul(a, Permute(selected, (0, 1, 3, 2)))\n"
           "    return (Reshape(product, (Dim(indices, 0), Dim(indices, 1), Dim(weight, 1))),)\n"
           "\n"
           "operands = ('x', 'weight', 'scales', 'biases')\n"
           "physical_inputs = (*operands, 'x')\n"
           "pattern_variants = {routed: (*operands, 'indices')}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in operands)\n"
           "    y, = c.outputs\n"
           "    ids = c.inputs.get('indices')\n"
           "    rank = 2 if ids is None else 3\n"
           "    if len(x.shape) != rank or len(w.shape) != rank or len(s.shape) != rank:\n"
           "        raise ValueError('requires matrices or routed matrices')\n"
           "    if w.dtype != 'uint32' or s.dtype != 'bf16' or b.dtype != 'bf16' or x.dtype != 'fp32' or y.dtype != 'fp32':\n"
           "        raise ValueError('requires uint32 weights, BF16 scales and biases, FP32 activations')\n"
           "    k, n = x.shape[-1], w.shape[-2]\n"
           "    if not k.value or k.value % 64 or not n.value or w.shape[-1].value != k.value // 8:\n"
           "        raise ValueError('requires 64-value groups and fixed feature sizes')\n"
           "    if b.shape != s.shape or s.shape[:-1] != w.shape[:-1] or s.shape[-1].value != k.value // 64:\n"
           "        raise ValueError('invalid affine parameters')\n"
           "    stride = x.strides or _contiguous_strides(x.shape)\n"
           "    if stride[-1].value != 1 or y.shape[0] != x.shape[0] or y.shape[-1] != n:\n"
           "        raise ValueError('requires contiguous activation rows and matching output shape')\n"
           "    for v in (w, s, b, y) if ids is None else (w, s, b, y, x, ids):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    routes, experts, x_routes = 1, 0, 1\n"
           "    if ids is not None:\n"
           "        if ids.dtype != 'int64' or len(ids.shape) != 3 or ids.shape[-1].value != 1 or y.shape[:2] != ids.shape[:2]:\n"
           "            raise ValueError('requires one int64 index per route')\n"
           "        routes, experts, x_routes = ids.shape[1], w.shape[0], x.shape[1]\n"
           "        if not experts.value or not routes.value or x_routes.value not in (1, routes.value):\n"
           "            raise ValueError('requires static expert and route counts')\n"
           "    return dict(tokens=x.shape[0], routes=routes, experts=experts, n=n, k=k, x_routes=x_routes, x_stride=stride[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_affine_q4_group_i8_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_routes", "size_t", offsetof(Parameters, x_routes), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 5, 1,
        requirements, NULL, inputs, outputs, 8
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_affine_q4_group_i8_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM
    };
    return &caps;
}
