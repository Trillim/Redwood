#include "common.h"
#include <immintrin.h>

static inline float redwood_packed_bf16(const uint8_t *data) {
    uint16_t bits;
    memcpy(&bits, data, sizeof(bits));
    return redwood_bf16(bits);
}

/* An eight-lane read within one logical row. */
__attribute__((target("avx2"))) static inline __m256 redwood_packed_decode8(const uint8_t *values, size_t rows, size_t columns, uint32_t dtype, size_t row, size_t k) {
    __m256i ones = _mm256_set1_epi32(1), mask = _mm256_set1_epi32(15);
    __m256i codes;
    float scale;
    if (dtype == REDWOOD_ROW_INT8) {
        scale = redwood_packed_bf16(values + rows * columns + row * 2);
        codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(values + row * columns + k)));
        return _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(scale));
    }
    size_t group = (dtype == REDWOOD_DUBGRP_INT6 ? 256 :
        (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY || dtype == REDWOOD_GRP_BINARY ? 128 : 32)), groups = columns / group + (columns % group != 0);
    size_t total = rows * groups, block = row * groups + k / group, offset = k % group;
    if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        if (dtype == REDWOOD_MAT_TERNARY) {
            memcpy(&scale, values + total * 32, sizeof(scale));
        } else {
            scale = redwood_packed_bf16(values + total * 32 + block * 2);
        }
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 32 + offset % 32)));
        codes = _mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32((int)(6 - offset / 32 * 2))), _mm256_set1_epi32(3));
        __m256 decoded = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(codes, ones)), _mm256_set1_ps(scale));
        return _mm256_blendv_ps(decoded, _mm256_set1_ps(NAN), _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes, _mm256_set1_epi32(3))));
    }
    if (dtype == REDWOOD_MXFP4) {
        static const float palette[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -.5f, -1, -1.5f, -2, -3, -4, -6};
        uint32_t bytes;
        memcpy(&bytes, values + block * 16 + offset / 2, 4);
        __m128i packed = _mm_cvtsi32_si128((int)bytes);
        __m128i low = _mm_and_si128(packed, _mm_set1_epi8(15));
        __m128i high = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(15));
        codes = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(low, high));
        uint8_t exponent = values[total * 16 + block];
        scale = redwood_mxfp4_scale(exponent);
        return _mm256_mul_ps(_mm256_i32gather_ps(palette, codes, 4), _mm256_set1_ps(scale));
    }
    size_t width = dtype == REDWOOD_GRP_INT8 ? 32 : dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16;
    size_t scale_start = total * width;
    scale = redwood_packed_bf16(values + scale_start + block * 2);
    if (dtype == REDWOOD_GRP_INT8) {
        codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 32 + offset)));
    } else if (dtype == REDWOOD_GRP_BINARY) {
        codes = _mm256_srlv_epi32(_mm256_set1_epi32(values[block * 16 + offset / 8]), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
        codes = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_and_si256(codes, ones), 1), ones);
    } else if (dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + block * 16 + offset % 16)));
        codes = _mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32((int)(offset / 16 * 4))), mask);
        if (dtype == REDWOOD_GRP_INT5) {
            __m256i high = _mm256_srlv_epi32(_mm256_set1_epi32(values[scale_start + total * 2 + block * 4 + offset / 8]), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            codes = _mm256_or_si256(codes, _mm256_slli_epi32(_mm256_and_si256(high, ones), 4));
        }
        codes = _mm256_sub_epi32(codes, _mm256_set1_epi32(dtype == REDWOOD_GRP_INT4 ? 8 : 16));
    } else {
        size_t half = offset / 128, lane = offset % 128 / 32;
        size_t low = block * 128 + half * 64 + lane / 2 * 32 + offset % 32;
        size_t high = scale_start + total * 2 + block * 64 + half * 32 + offset % 32;
        codes = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + low)));
        codes = _mm256_and_si256(_mm256_srlv_epi32(codes, _mm256_set1_epi32((int)(lane % 2 * 4))), mask);
        __m256i upper = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(values + high)));
        upper = _mm256_and_si256(_mm256_srlv_epi32(upper, _mm256_set1_epi32((int)(lane * 2))), _mm256_set1_epi32(3));
        codes = _mm256_sub_epi32(_mm256_or_si256(codes, _mm256_slli_epi32(upper, 4)), _mm256_set1_epi32(32));
        int8_t subscale;
        memcpy(&subscale, values + scale_start + total * 66 + block * 16 + offset / 16, 1);
        codes = _mm256_mullo_epi32(codes, _mm256_set1_epi32(subscale));
    }
    return _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(scale));
}

__attribute__((target("avx2"))) static inline void redwood_packed_store8(
    void *output, size_t index, uint32_t dtype, __m256 values
) {
    if (dtype == REDWOOD_FP32) {
        _mm256_storeu_ps((float *)output + index, values);
        return;
    }
    if (dtype == REDWOOD_BF16) {
        __m256i bits = _mm256_castps_si256(values);
        __m256i high = _mm256_srli_epi32(bits, 16);
        __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff),
                                      _mm256_and_si256(high, _mm256_set1_epi32(1)));
        __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
        __m256i quiet = _mm256_or_si256(high, _mm256_set1_epi32(0x40));
        __m256i nan = _mm256_castps_si256(_mm256_cmp_ps(values, values, _CMP_UNORD_Q));
        __m256i result = _mm256_blendv_epi8(rounded, quiet, nan);
        __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(result),
                                         _mm256_extracti128_si256(result, 1));
        _mm_storeu_si128((__m128i *)((uint16_t *)output + index), packed);
        return;
    }
    float lane_values[8];
    _mm256_storeu_ps(lane_values, values);
    for (size_t i = 0; i < 8; ++i) {
        redwood_store(output, index + i, dtype, (RedwoodValue){.f = lane_values[i]});
    }
}

typedef struct {
    size_t rows, width, tokens;
    uint32_t input_dtype, output_dtype;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    uint32_t type = p->input_dtype;
    if (type < REDWOOD_ROW_INT8 || type > REDWOOD_MXFP4 ||
        !redwood_float(p->output_dtype) || !p->width || !p->rows ||
        p->tokens > SIZE_MAX / sizeof(int64_t) ||
        !redwood_packed_payload_size(p->rows, p->width, type, &inputs[0]) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->output_dtype, &outputs[0])) {
        return REDWOOD_ERROR;
    }
    inputs[1] = p->tokens * sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    void *output;
    const uint8_t *table;
    const int64_t *indices;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

__attribute__((target("avx2"))) static RedwoodStatus compute(void *opaque, size_t token, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    int64_t row = task->indices[token];
    if (row < 0 || (uint64_t)row >= p->rows) {
        return REDWOOD_ERROR;
    }
    size_t dest = token * p->width;
    size_t col = 0;
    for (; p->width - col >= 8; col += 8) {
        if (col % 1024 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 values = redwood_packed_decode8(task->table, p->rows, p->width, p->input_dtype, row, col);
        redwood_packed_store8(task->output, dest + col, p->output_dtype, values);
    }
    for (; col < p->width; ++col) {
        if (col % 1024 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        RedwoodValue value = {.f = redwood_packed_read_float(
            task->table, row * p->width + col, p->input_dtype, p->rows, p->width
        )};
        redwood_store(task->output, dest + col, p->output_dtype, value);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_embedding_packed_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {outputs[0], inputs[0], inputs[1], parameters, context};
    if (!task.p->tokens) {
        return REDWOOD_OK;
    }
    if (task.p->tokens == 1) {
        return compute(&task, 0, 0);
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, task.p->tokens, compute, &task);
}

REDWOOD_KERNEL const char *redwood_x86_embedding_packed_avx2_rdl(void) {
    return "from redwood.rdl import Cast, DType, Gather, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape, _product\n"
           "def pattern(x: Tensor, indices: Tensor, *, dtype: DType, fill=0) -> tuple[Tensor, ...]:\n"
           "    return (Gather(Cast(x, dtype), indices=indices, fill=fill),)\n"
           "def bind(c):\n"
           "    x, indices = c.inputs['x'], c.inputs['indices']\n"
           "    out = c.outputs[0]\n"
           "    if not _DTYPE_IDS['row_int8'] <= _DTYPE_IDS[x.dtype] <= _DTYPE_IDS['mxfp4']:\n"
           "        raise ValueError('expected packed weights')\n"
           "    if (out.dtype not in ('bf16', 'fp16', 'fp32') or len(x.shape) != 2 or _storage_shape(x) != x.shape\n"
           "        or indices.dtype != 'int64' or not indices.shape or indices.shape[-1].value != 1\n"
           "        or out.shape != (*indices.shape[:-1], x.shape[1])):\n"
           "        raise ValueError('expected complete rows and floating output')\n"
           "    for t in (x, indices, out):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous tensors')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], tokens=_product(indices.shape[:-1]),\n"
           "                input_dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[out.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_embedding_packed_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1, 8}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_embedding_packed_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &capabilities;
}
