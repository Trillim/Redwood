#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t tokens, routes, experts, n, k, x_routes, x_stride, bits;
    float limit;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t banks = p->experts ? p->experts : 1;
    const size_t shape[] = {p->tokens, p->x_routes, p->k};
    const size_t strides[] = {p->x_stride, p->k, 1};
    size_t span;
    if (!isfinite(p->limit) || p->limit < 0 || (p->limit && p->experts) ||
        (p->bits != 5 && p->bits != 6) || p->n > SIZE_MAX - 31 ||
        !p->k || p->k % 64 || !p->n || !p->routes || (!p->experts && p->routes != 1) ||
        (p->x_routes != 1 && p->x_routes != p->routes) ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        banks > SIZE_MAX / p->n / (p->k / 8 * p->bits) ||
        p->tokens > SIZE_MAX / p->routes / p->n / sizeof(float) ||
        p->tokens > SIZE_MAX / p->routes / sizeof(int64_t)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[5] = inputs[1] = banks * p->n * (p->k / 8 * p->bits);
    inputs[6] = inputs[7] = inputs[2] = inputs[3] = banks * p->n * (p->k / 64) * sizeof(uint16_t);
    inputs[4] = p->experts ? p->tokens * p->routes * sizeof(int64_t) : inputs[0];
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const void *const *inputs;
    float *output;
} Task;

enum { BATCH = 8 };

__attribute__((target("avx2,avx512f,fma")))
static inline __attribute__((always_inline)) RedwoodStatus dot(
    const Task *task, const float *const *x, size_t count, size_t row, size_t input, float *value
) {
    const Parameters *p = task->p;
    const uint8_t *weights = task->inputs[input];
    const uint16_t *scales = task->inputs[input + 1];
    const uint16_t *biases = task->inputs[input + 2];
    unsigned bits = (unsigned)p->bits;
    unsigned mask = (1u << bits) - 1;
    // Each pair of adjacent bytes contains a code at a known bit offset.
    __m128i pairs = bits == 5 ?
        _mm_setr_epi8(0,1, 0,1, 1,2, 1,2, 2,3, 3,4, 3,4, 4,5) :
        _mm_setr_epi8(0,1, 0,1, 1,2, 2,3, 3,4, 3,4, 4,5, 5,6);
    __m256i indices = _mm256_set_m128i(_mm_add_epi8(pairs, _mm_set1_epi8((char)bits)), pairs);
    __m512i shifts = bits == 5 ?
        _mm512_setr_epi32(0,5,2,7,4,1,6,3, 0,5,2,7,4,1,6,3) :
        _mm512_setr_epi32(0,6,4,2,0,6,4,2, 0,6,4,2,0,6,4,2);
    __m512i masks = _mm512_set1_epi32((int)mask);
    __m512 sums[BATCH] = {0};
    for (size_t k = 0; k < p->k; k += 64) {
        if (k % 4096 == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t group = row * (p->k / 64) + k / 64;
        const uint8_t *block = weights + group * 8 * bits;
        float scale = redwood_fp16(scales[group]);
        float bias = redwood_fp16(biases[group]);
        for (size_t j = 0; j < 64; j += 16) {
            // The final load ends at the group boundary.
            unsigned back = j == 48 ? 16 - 2 * bits : 0;
            __m128i raw = _mm_loadu_si128((const __m128i *)(block + j / 8 * bits - back));
            __m256i select = _mm256_add_epi8(indices, _mm256_set1_epi8((char)back));
            __m256i words = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(raw), select);
            __m512i packed = _mm512_cvtepu16_epi32(words);
            __m512i q = _mm512_and_si512(_mm512_srlv_epi32(packed, shifts), masks);
            __m512 w = _mm512_fmadd_ps(_mm512_cvtepi32_ps(q), _mm512_set1_ps(scale), _mm512_set1_ps(bias));
            for (size_t i = 0; i < count; ++i) {
                sums[i] = _mm512_fmadd_ps(_mm512_loadu_ps(x[i] + k + j), w, sums[i]);
            }
        }
    }
    for (size_t i = 0; i < count; ++i) {
        value[i] = _mm512_reduce_add_ps(sums[i]);
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,avx512f,fma")))
static inline __attribute__((always_inline)) RedwoodStatus project_rows(
    const Task *task, size_t expert, size_t begin, const size_t *items, size_t count, size_t batch
) {
    const Parameters *p = task->p;
    const float *x[BATCH];
    for (size_t i = 0; i < count; ++i) {
        x[i] = (const float *)task->inputs[0] + items[i] / p->routes * p->x_stride +
               items[i] % p->x_routes * p->k;
    }
    // Keep the dot product unrolled for partial batches. Only store real rows.
    for (size_t i = count; i < batch; ++i) x[i] = x[0];
    for (size_t col = begin; col < begin + 32 && col < p->n; ++col) {
        size_t row = expert * p->n + col;
        float y[BATCH], up[BATCH];
        RedwoodStatus status = dot(task, x, batch, row, 1, y);
        if (status != REDWOOD_OK) return status;
        if (p->limit) {
            status = dot(task, x, batch, row, 5, up);
            if (status != REDWOOD_OK) return status;
            for (size_t i = 0; i < count; ++i) {
                float gate = fminf(y[i], p->limit);
                float value = fminf(fmaxf(up[i], -p->limit), p->limit);
                y[i] = gate * (1.0f / (1.0f + expf(-gate))) * value;
            }
        }
        for (size_t i = 0; i < count; ++i) task->output[items[i] * p->n + col] = y[i];
    }
    return REDWOOD_OK;
}

static bool group_rows(const Parameters *p) {
    return p->tokens * p->routes / (p->experts ? p->experts : 1) >= 2 &&
           p->experts <= 512 && p->k >= 128 && p->n >= 32;
}

// A column tile owns one expert during prefill. Gather a small batch of
// matching rows so a single unpack can feed several dot products.
__attribute__((target("avx2,avx512f,fma")))
static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = (p->n + 31) / 32;
    size_t begin = tile % tiles * 32;
    size_t group = tile / tiles;
    if (!group_rows(p)) {
        size_t expert = 0;
        if (p->experts) {
            int64_t index = redwood_load(task->inputs[4], group, REDWOOD_INT64).i;
            if (index < 0 || (uint64_t)index >= p->experts) return REDWOOD_ERROR;
            expert = (size_t)index;
        }
        return project_rows(task, expert, begin, &group, 1, 1);
    }
    size_t items[BATCH], count = 0;
    for (size_t i = 0; i < p->tokens * p->routes; ++i) {
        if (i % 1024 == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        if (p->experts) {
            int64_t index = redwood_load(task->inputs[4], i, REDWOOD_INT64).i;
            if (index < 0 || (uint64_t)index >= p->experts) return REDWOOD_ERROR;
            if ((size_t)index != group) continue;
        }
        items[count++] = i;
        if (count == BATCH) {
            RedwoodStatus status = project_rows(task, group, begin, items, BATCH, BATCH);
            if (status != REDWOOD_OK) return status;
            count = 0;
        }
    }
    if (!count) return REDWOOD_OK;
    if (count == 1) return project_rows(task, group, begin, items, 1, 1);
    if (count <= 4) return project_rows(task, group, begin, items, count, 4);
    return project_rows(task, group, begin, items, count, BATCH);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_affine_q56_avx512(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[8], output, temporary;
    RedwoodStatus status = requirements(p, sizes, &output, &temporary);
    if (status != REDWOOD_OK || !output) return status;
    Task task = {p, context, inputs, outputs[0]};
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t groups = group_rows(p) ? (p->experts ? p->experts : 1) : p->tokens * p->routes;
    size_t jobs = groups * ((p->n + 31) / 32);
    return jobs == 1 ? project(&task, 0, 0) : pool->run(pool->context, jobs, project, &task);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
REDWOOD_KERNEL const char *redwood_x86_affine_q56_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def unpack_bits(weight, scales, biases, bits):\n"
           "    # Pair adjacent words in int64, retaining only the possible spill bits.\n"
           "    words = Reshape(Cast(weight, \"int64\"), (-1, bits))\n"
           "    offsets = Mul(Iota(32), bits)\n"
           "    which = FloorDiv(offsets, 32)\n"
           "    low = Take(words, which, axis=1, rank=2)\n"
           "    high = Take(words, Minimum(Add(which, 1), bits - 1), axis=1, rank=2)\n"
           "    pair = Add(low, Mul(Mod(high, 32), 4294967296))\n"
           "    powers = Stack(tuple(Constant(2 ** (i * bits % 32)) for i in range(32)), rank=0)\n"
           "    codes = Mod(FloorDiv(pair, powers), 2 ** bits)\n"
           "    groups = Reshape(Cast(codes, \"fp32\"), (-1, 64))\n"
           "    return Add(Mul(groups, Reshape(Cast(scales, \"fp32\"), (-1, 1))),\n"
           "               Reshape(Cast(biases, \"fp32\"), (-1, 1)))\n"
           "\n"
           "\n"
           "@Construct\n"
           "def affine(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, *, bits: int):\n"
           "    values = unpack_bits(weight, scales, biases, bits)\n"
           "    matrix = Reshape(values, (Dim(weight, 0), Mul(Dim(scales, 1), 64)))\n"
           "    return Matmul(x, Permute(matrix, (1, 0)))\n"
           "\n"
           "\n"
           "@Construct\n"
           "def experts(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor, *, bits: int):\n"
           "    values = unpack_bits(weight, scales, biases, bits)\n"
           "    bank = Reshape(values, (Dim(weight, 0), Dim(weight, 1), Mul(Dim(scales, 2), 64)))\n"
           "    selected = Gather(bank, indices=indices)\n"
           "    a = Reshape(x, (Dim(x, 0), Dim(x, 1), 1, Dim(x, 2)))\n"
           "    product = Matmul(a, Permute(selected, (0, 1, 3, 2)))\n"
           "    return Reshape(product, (Dim(indices, 0), Dim(indices, 1), Dim(weight, 1)))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    return (affine(x, weight, scales, biases, bits=5),)\n"
           "\n"
           "def dense6(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    return (affine(x, weight, scales, biases, bits=6),)\n"
           "\n"
           "def routed5(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    return (experts(x, weight, scales, biases, indices, bits=5),)\n"
           "\n"
           "def routed6(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    return (experts(x, weight, scales, biases, indices, bits=6),)\n"
           "\n"
           "def bounded(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, up: Tensor, us: Tensor, ub: Tensor,\n"
           "            *, bits: int, low: float, high: float):\n"
           "    gate = affine(x, weight, scales, biases, bits=bits)\n"
           "    value = affine(x, up, us, ub, bits=bits)\n"
           "    return (Mul(Silu(Minimum(gate, high)), Clip(value, low, high)),)\n"
           "\n"
           "operands = ('x', 'weight', 'scales', 'biases')\n"
           "other = ('up', 'us', 'ub')\n"
           "physical_inputs = (*operands, 'x', *operands[1:])\n"
           "routed = (*operands, 'indices', *operands[1:])\n"
           "pattern_variants = {dense6: physical_inputs, routed5: routed, routed6: routed,\n"
           "                    bounded: (*operands, 'x', *other)}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in operands)\n"
           "    limit = c.attrs.get('high', 0.0)\n"
           "    if 'up' in c.inputs:\n"
           "        if limit <= 0 or c.attrs['low'] != -limit:\n"
           "            raise ValueError('expected a symmetric positive clipping limit')\n"
           "        for name, ref in zip(other, (w, s, b)):\n"
           "            arg = c.inputs[name]\n"
           "            if (arg.shape != ref.shape or arg.dtype != ref.dtype or\n"
           "                    (arg.strides and arg.strides != _contiguous_strides(arg.shape))):\n"
           "                raise ValueError('requires matching contiguous up weights')\n"
           "    y, = c.outputs\n"
           "    ids = c.inputs.get('indices')\n"
           "    rank = 2 if ids is None else 3\n"
           "    if len(x.shape) != rank or len(w.shape) != rank or len(s.shape) != rank:\n"
           "        raise ValueError('requires matrices or routed matrices')\n"
           "    if w.dtype != 'uint32' or s.dtype != 'fp16' or b.dtype != 'fp16' or x.dtype != 'fp32' or y.dtype != 'fp32':\n"
           "        raise ValueError('requires uint32 weights, FP16 affine parameters and FP32 activations')\n"
           "    k, n = x.shape[-1], w.shape[-2]\n"
           "    width = w.shape[-1].value\n"
           "    if not k.value or k.value % 64 or not n.value or not width:\n"
           "        raise ValueError('requires 64-value groups and fixed feature sizes')\n"
           "    bits, extra = divmod(32 * width, k.value)\n"
           "    if extra or bits not in (5, 6) or bits != c.attrs.get('bits', bits):\n"
           "        raise ValueError('requires 5-bit or 6-bit weights')\n"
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
           "    return dict(tokens=x.shape[0], routes=routes, experts=experts, n=n, k=k, x_routes=x_routes,\n"
           "                x_stride=stride[0], bits=bits, limit=limit)\n";
}

#pragma clang diagnostic pop
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_affine_q56_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_routes", "size_t", offsetof(Parameters, x_routes), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL},
        {"bits", "size_t", offsetof(Parameters, bits), NULL},
        {"limit", "float", offsetof(Parameters, limit), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2, 4, 4, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 9, fields, 8, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_affine_q56_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_FMA};
    return &caps;
}
