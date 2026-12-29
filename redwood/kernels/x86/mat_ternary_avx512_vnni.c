#include "common.h"
#include <immintrin.h>

#define VNNI __attribute__((target("avx2,avx512f,avx512bw,avx512vnni")))

enum { ROWS = 4, COLUMNS = 4, COLUMN_TILE = 128, MAX_WIDTH = 8192 };

typedef struct {
    size_t tokens;
    size_t width;
    size_t outputs;
    uint32_t output_dtype;
} LinearParameters;

typedef struct {
    void *output;
    const int8_t *codes;
    const uint8_t *weight;
    const float *scales;
    const LinearParameters *p;
    const RedwoodKernelContext *context;
    size_t tiles;
    float gamma;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const LinearParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->output_dtype) || !p->width || p->width % 256 || p->width > MAX_WIDTH ||
        !p->outputs || p->outputs % COLUMNS || p->outputs > (SIZE_MAX - sizeof(float)) / (p->width / 4) ||
        p->tokens > SIZE_MAX / p->width || p->tokens > SIZE_MAX / p->outputs / redwood_itemsize(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->outputs * (p->width / 4) + sizeof(float);
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
}

VNNI static inline __attribute__((always_inline)) RedwoodStatus project(
    const Task *t, size_t row, size_t count, size_t start, size_t end
) {
    const LinearParameters *p = t->p;
    // Two adjacent 128-trit groups share a register. Align their four 32-byte activation slices once.
    __m512i x[ROWS][MAX_WIDTH / 64];
    int32_t offsets[ROWS];
    for (size_t r = 0; r < count; ++r) {
        const int8_t *src = t->codes + (row + r) * p->width;
        __m512i sum = _mm512_setzero_si512();
        for (size_t k = 0; k < p->width; k += 256) {
            __m512i a = _mm512_loadu_si512(src + k);
            __m512i b = _mm512_loadu_si512(src + k + 64);
            __m512i c = _mm512_loadu_si512(src + k + 128);
            __m512i d = _mm512_loadu_si512(src + k + 192);
            x[r][k / 64] = _mm512_shuffle_i64x2(a, c, 0x44);
            x[r][k / 64 + 1] = _mm512_shuffle_i64x2(a, c, 0xee);
            x[r][k / 64 + 2] = _mm512_shuffle_i64x2(b, d, 0x44);
            x[r][k / 64 + 3] = _mm512_shuffle_i64x2(b, d, 0xee);
            __m512i ones = _mm512_set1_epi8(1);
            sum = _mm512_dpbusd_epi32(sum, ones, a);
            sum = _mm512_dpbusd_epi32(sum, ones, b);
            sum = _mm512_dpbusd_epi32(sum, ones, c);
            sum = _mm512_dpbusd_epi32(sum, ones, d);
        }
        offsets[r] = _mm512_reduce_add_epi32(sum);
    }
    // Unsigned codes 0, 1, 2 represent -1, 0, 1. Subtract the input sum once per result.
    const __m512i mask = _mm512_set1_epi8(3);
    for (size_t col = start; col < end; col += COLUMNS) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m512i sums[ROWS][COLUMNS] = {0};
        __m512i bad = _mm512_setzero_si512();
        for (size_t i = 0; i < p->width / 64; i += 4) {
#pragma clang loop unroll(full)
            for (size_t j = 0; j < COLUMNS; ++j) {
                const uint8_t *source = t->weight + (col + j) * (p->width / 4) + 16 * i;
                __m512i w = _mm512_loadu_si512(source);
                bad = _mm512_or_si512(bad, _mm512_and_si512(w, _mm512_srli_epi16(w, 1)));
                __m512i a = _mm512_and_si512(mask, _mm512_srli_epi16(w, 6));
                __m512i b = _mm512_and_si512(mask, _mm512_srli_epi16(w, 4));
                __m512i c = _mm512_and_si512(mask, _mm512_srli_epi16(w, 2));
                __m512i d = _mm512_and_si512(mask, w);
#pragma clang loop unroll(full)
                for (size_t r = 0; r < count; ++r) {
                    __m512i v = _mm512_dpbusd_epi32(sums[r][j], a, x[r][i]);
                    v = _mm512_dpbusd_epi32(v, b, x[r][i + 1]);
                    v = _mm512_dpbusd_epi32(v, c, x[r][i + 2]);
                    sums[r][j] = _mm512_dpbusd_epi32(v, d, x[r][i + 3]);
                }
            }
        }
        if (_mm512_test_epi32_mask(bad, _mm512_set1_epi8(0x55))) {
            return REDWOOD_ERROR;
        }
        for (size_t r = 0; r < count; ++r) {
#pragma clang loop unroll(full)
            for (size_t j = 0; j < COLUMNS; ++j) {
                int32_t dot = _mm512_reduce_add_epi32(sums[r][j]) - offsets[r];
                RedwoodValue value = {.f = ((float)dot * t->gamma) / t->scales[row + r]};
                redwood_store(t->output, (row + r) * p->outputs + col + j, p->output_dtype, value);
            }
        }
    }
    return REDWOOD_OK;
}

VNNI static RedwoodStatus tile(void *data, size_t index, size_t worker) {
    (void)worker;
    const Task *t = data;
    size_t row = index / t->tiles * ROWS;
    size_t c = index % t->tiles;
    size_t start = c * COLUMN_TILE;
    size_t end = t->p->outputs - start < COLUMN_TILE ? t->p->outputs : start + COLUMN_TILE;
    if (t->p->tokens - row >= ROWS) {
        return project(t, row, ROWS, start, end);
    }
    for (; row < t->p->tokens; ++row) {
        RedwoodStatus status = project(t, row, 1, start, end);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_mat_ternary_avx512_vnni(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const LinearParameters *p = parameters;
    if (!p->tokens) {
        return REDWOOD_OK;
    }
    float gamma;
    memcpy(&gamma, (const uint8_t *)inputs[1] + p->outputs * (p->width / 4), sizeof(float));
    size_t tiles = (p->outputs + COLUMN_TILE - 1) / COLUMN_TILE;
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context, tiles, gamma};
    size_t tasks = tiles * ((p->tokens + ROWS - 1) / ROWS);
    return context->thread_pool->run(context->thread_pool->context, tasks, tile, &task);
}

REDWOOD_KERNEL const char *redwood_x86_mat_ternary_avx512_vnni_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _quantized_linear as _bind, _storage_shape, _contiguous_strides\n"
           "def bind(context):\n"
           "    weight = context.inputs['weight']\n"
           "    y = context.outputs[0]\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous output')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('projection requires a complete packed weight matrix')\n"
           "    outputs, width = (d.value for d in weight.shape)\n"
           "    if not outputs or outputs % 4 or not width or width % 256 or width > 8192:\n"
           "        raise ValueError('requires aligned complete ternary groups')\n"
           "    return _bind(context)\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_mat_ternary_avx512_vnni_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(LinearParameters, tokens), NULL},
        {"width", "size_t", offsetof(LinearParameters, width), NULL},
        {"outputs", "size_t", offsetof(LinearParameters, outputs), NULL},
        {"output_dtype", "uint32_t", offsetof(LinearParameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1, 1, 4};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(LinearParameters), REDWOOD_ALIGNOF(LinearParameters),
        4, fields, 3, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_mat_ternary_avx512_vnni_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_AVX512_VNNI
    };
    return &capabilities;
}
