#include "common.h"
#include <immintrin.h>
#include <stdatomic.h>

#define LOWBIT_WIDTH 128
#define LOWBIT_TYPE REDWOOD_GRP_TERNARY
#define LOWBIT_BYTES 32

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype, input_dtype;
} Parameters;

typedef struct {
    const void *input;
    const uint8_t *weight;
    void *output;
    int8_t *codes;
    float *scales;
    atomic_bool ordinary;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static inline __attribute__((always_inline)) float load_activation(const void *input, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        float value;
        memcpy(&value, (const uint8_t *)input + index * sizeof(value), sizeof(value));
        return value;
    }
    uint16_t bits;
    memcpy(&bits, (const uint8_t *)input + index * sizeof(bits), sizeof(bits));
    return dtype == REDWOOD_BF16 ? redwood_bf16(bits) : redwood_fp16(bits);
}

static inline __attribute__((always_inline)) void store_projection(void *output, size_t index, uint32_t dtype, float value) {
    if (dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)output + index * sizeof(value), &value, sizeof(value));
    } else {
        uint16_t bits = dtype == REDWOOD_BF16 ? redwood_to_bf16(value) : redwood_to_fp16(value);
        memcpy((uint8_t *)output + index * sizeof(bits), &bits, sizeof(bits));
    }
}


static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (p->weight_dtype != LOWBIT_TYPE || !redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype) || !p->width || p->width % 256 || p->outputs % 8) {
        return REDWOOD_ERROR;
    }
    size_t in_bytes = redwood_itemsize(p->input_dtype), out_bytes = redwood_itemsize(p->output_dtype);
    if (p->tokens > SIZE_MAX / p->width ||
        (p->outputs && p->tokens > SIZE_MAX / out_bytes / p->outputs)) {
        return REDWOOD_ERROR;
    }
    size_t count = p->tokens * p->width;
    if (count > SIZE_MAX / in_bytes || count > SIZE_MAX - count / 4 ||
        p->tokens > (SIZE_MAX - (count + count / 4)) / sizeof(float) ||
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    inputs[0] = count * in_bytes;
    outputs[0] = p->tokens * p->outputs * out_bytes;
    *scratch = (count + count / 4) + p->tokens * sizeof(float);
    return REDWOOD_OK;
}

#define VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vnni")))
enum { ROWS = 4, NR = 4, DECODE = 4, COLUMNS = 64 };

VNNI static inline __m512 load16(const void *input, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return _mm512_loadu_ps((const float *)input + index);
    }
    __m256i x = _mm256_loadu_si256((const __m256i *)((const uint16_t *)input + index));
    if (dtype == REDWOOD_FP16) {
        return _mm512_cvtph_ps(x);
    }
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(x), 16));
}

VNNI static RedwoodStatus prepare_row(void *opaque, size_t row, size_t worker) {
    (void)worker;
    Task *t = opaque;
    const Parameters *p = t->p;
    __m512 peak = _mm512_set1_ps(1e-5f);
    size_t base = row * p->width;
    for (size_t i = 0; i < p->width; i += 16) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m512 v = _mm512_abs_ps(load16(t->input, base + i, p->input_dtype));
        if (_mm512_cmp_ps_mask(v, _mm512_set1_ps(INFINITY), _CMP_NLT_UQ)) {
            atomic_store_explicit(&t->ordinary, false, memory_order_relaxed);
            return REDWOOD_OK;
        }
        peak = _mm512_max_ps(peak, v);
    }
    float scale = 127.0f / _mm512_reduce_max_ps(peak);
    t->scales[row] = scale;
    // Each register pairs the same 32-byte slice in adjacent 128-value groups.
    for (size_t i = 0; i < p->width; i += 256) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        int8_t *codes = t->codes + (base + i) / 256 * 320;
        __m512i correction = _mm512_setzero_si512();
        for (size_t j = 0; j < 4; ++j) {
            for (size_t g = 0; g < 2; ++g) {
                for (size_t k = 0; k < 32; k += 16) {
                    __m512 x = load16(t->input, base + i + g * 128 + j * 32 + k, p->input_dtype);
                    __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(scale)),
                                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    _mm_storeu_si128((__m128i *)(codes + j * 64 + g * 32 + k), _mm512_cvtepi32_epi8(q));
                }
            }
            correction = _mm512_dpbusd_epi32(correction, _mm512_set1_epi8(1), _mm512_loadu_si512(codes + j * 64));
        }
        _mm512_storeu_si512(codes + 256, _mm512_sub_epi32(_mm512_setzero_si512(), correction));
    }
    return REDWOOD_OK;
}

VNNI static inline __attribute__((always_inline)) RedwoodStatus multiply(
    const Task *t, size_t row, size_t column, size_t rows, size_t cols
) {
    const Parameters *p = t->p;
    size_t pairs = p->width / 256;
    const uint8_t *scale = t->weight + p->outputs * pairs * 64;
    __m512 totals[ROWS][DECODE] = {0};
    __m512i invalid[DECODE] = {0};
    const __m512i mask = _mm512_set1_epi8(3);
    for (size_t i = 0; i < pairs; ++i) {
        if ((i & 63) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m512i weights[DECODE][4];
        __m512 factors[DECODE];
#pragma GCC unroll 8
        for (size_t c = 0; c < cols; ++c) {
            size_t block = (column + c) * pairs + i;
            __m512i w = _mm512_loadu_si512(t->weight + block * 64);
            invalid[c] = _mm512_or_si512(invalid[c], _mm512_and_si512(w, _mm512_srli_epi16(w, 1)));
            weights[c][0] = _mm512_and_si512(mask, _mm512_srli_epi16(w, 6));
            weights[c][1] = _mm512_and_si512(mask, _mm512_srli_epi16(w, 4));
            weights[c][2] = _mm512_and_si512(mask, _mm512_srli_epi16(w, 2));
            weights[c][3] = _mm512_and_si512(mask, w);
            uint32_t bits;
            memcpy(&bits, scale + block * 4, 4);
            __m512i v = _mm512_set1_epi32((int)bits);
            factors[c] = _mm512_castsi512_ps(_mm512_mask_blend_epi32(0xff00, _mm512_slli_epi32(v, 16),
                                                                      _mm512_and_si512(v, _mm512_set1_epi32(-65536))));
        }
#pragma GCC unroll 8
        for (size_t r = 0; r < rows; ++r) {
            const int8_t *x = t->codes + ((row + r) * pairs + i) * 320;
#pragma GCC unroll 8
            for (size_t c = 0; c < cols; ++c) {
                __m512i dp = _mm512_loadu_si512(x + 256);
#pragma GCC unroll 4
                for (size_t j = 0; j < 4; ++j) {
                    dp = _mm512_dpbusd_epi32(dp, weights[c][j], _mm512_loadu_si512(x + j * 64));
                }
                totals[r][c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), factors[c], totals[r][c]);
            }
        }
    }
    for (size_t c = 0; c < cols; ++c) {
        bool bad = _mm512_test_epi32_mask(invalid[c], _mm512_set1_epi8(0x55)) != 0;
        for (size_t r = 0; r < rows; ++r) {
            float value = bad ? NAN : _mm512_reduce_add_ps(totals[r][c]) / t->scales[row + r];
            store_projection(t->output, (row + r) * p->outputs + column + c, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

VNNI static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t tiles = (p->outputs + COLUMNS - 1) / COLUMNS;
    size_t row = index / tiles * ROWS;
    size_t begin = index % tiles * COLUMNS;
    size_t end = p->outputs - begin < COLUMNS ? p->outputs : begin + COLUMNS;
    size_t rows = p->tokens - row < ROWS ? p->tokens - row : ROWS;
    if (!atomic_load_explicit(&t->ordinary, memory_order_relaxed)) {
        for (size_t r = row; r < row + rows; ++r) {
            for (size_t c = begin; c < end; ++c) {
                float total = 0;
                for (size_t k = 0; k < p->width; ++k) {
                    if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                        return REDWOOD_CANCELLED;
                    }
                    float w = redwood_packed_read_float(t->weight, c * p->width + k,
                                                        p->weight_dtype, p->outputs, p->width);
                    total = fmaf(load_activation(t->input, r * p->width + k, p->input_dtype), w, total);
                }
                store_projection(t->output, r * p->outputs + c, p->output_dtype, total);
            }
        }
        return REDWOOD_OK;
    }
    if (rows == ROWS) {
        for (size_t c = begin; c < end; c += NR) {
            RedwoodStatus status = multiply(t, row, c, ROWS, NR);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
    } else {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = begin; c < end; c += DECODE) {
                RedwoodStatus status = multiply(t, row + r, c, 1, DECODE);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_auto_grouped_ternary_avx512_vnni(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    size_t sizes[2], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK) {
        return status;
    }
    size_t count = p->tokens * p->width;
    Task task = {inputs[0], inputs[1], outputs[0], scratch,
        (float *)((uint8_t *)scratch + (count + count / 4)), ATOMIC_VAR_INIT(true), p, context};
    status = p->tokens == 1 ? prepare_row(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, p->tokens, prepare_row, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    size_t tiles = (p->outputs + COLUMNS - 1) / COLUMNS;
    size_t rows = (p->tokens + ROWS - 1) / ROWS;
    return context->thread_pool->run(context->thread_pool->context, rows * tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_auto_grouped_ternary_avx512_vnni_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, output = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if weight.dtype != 'grp_ternary' or x.dtype not in {'fp16', 'bf16', 'fp32'} or output.dtype not in {'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires grouped ternary weights and floating activations')\n"
           "    for tensor in (x, weight, output):\n"
           "        if (tensor.strides or _contiguous_strides(tensor.shape)) != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('requires a complete packed matrix')\n"
           "    n, k = (d.value for d in weight.shape)\n"
           "    if not n or n % 8 or not k or k % 256:\n"
           "        raise ValueError('requires aligned pairs of ternary groups')\n"
           "    p = _linear(context)\n"
           "    return dict(tokens=p['m'], width=p['k'], outputs=p['n'], weight_dtype=p['b_dtype'], output_dtype=p['out_dtype'], input_dtype=p['a_dtype'])\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, *, bias, dtype=None) -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype not in {None, 'fp16', 'bf16', 'fp32'}:\n"
           "        raise ValueError('requires an unbiased floating linear projection')\n"
           "    result = Linear(x, weight)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_auto_grouped_ternary_avx512_vnni_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 2, 1,
        requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_auto_grouped_ternary_avx512_vnni_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM | REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_AVX512_VNNI};
    return &caps;
}
