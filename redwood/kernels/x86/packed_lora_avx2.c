
#include "common.h"
#include <immintrin.h>

static inline float redwood_packed_bf16(const uint8_t *data) {
    uint16_t bits;
    memcpy(&bits, data, sizeof(bits));
    return redwood_bf16(bits);
}

/* An eight-lane read within one logical row. */
__attribute__((target("avx2"))) static inline __m256 redwood_packed_decode8(const uint8_t *values, size_t rows, size_t columns, uint32_t dtype, size_t row, size_t k) {
    if ((k & 7) != 0) {
        float lane_values[8];
        for (size_t i = 0; i < 8; ++i) {
            lane_values[i] = redwood_packed_read_float(values, row * columns + k + i, dtype, rows, columns);
        }
        return _mm256_loadu_ps(lane_values);
    }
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

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

enum { TILE_SIZE = 16 };

typedef struct {
    size_t tokens, width, outputs;
    size_t hidden_width;
    uint32_t input_dtype, output_dtype;
    uint32_t weight_dtype, a_dtype, b_dtype, hidden_dtype, delta_dtype, scale_dtype, scaled_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *const *inputs;
    void *hidden;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static bool packed(uint32_t dtype) {
    return dtype >= REDWOOD_ROW_INT8 && dtype <= REDWOOD_MXFP4;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    *scratch = outputs[0] = 0;
    memset(inputs, 0, 5 * sizeof(*inputs));
    if (!redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype) ||
        !packed(p->weight_dtype) ||
        (!redwood_float(p->a_dtype) && !packed(p->a_dtype)) ||
        (!redwood_float(p->b_dtype) && !packed(p->b_dtype)) ||
        !redwood_float(p->hidden_dtype) ||
        !redwood_float(p->delta_dtype) ||
        !redwood_float(p->scale_dtype) ||
        !redwood_float(p->scaled_dtype)) {
        return REDWOOD_ERROR;
    }
    if (p->tokens == 0 || p->outputs == 0) {
        return REDWOOD_OK;
    }
    if (!redwood_packed_payload_size(p->tokens, p->outputs, p->output_dtype, outputs) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->input_dtype, inputs)) {
        return REDWOOD_ERROR;
    }
    if (p->width != 0 && p->outputs != 0 &&
        !redwood_packed_payload_size(p->outputs, p->width, p->weight_dtype, inputs + 1)) {
        return REDWOOD_ERROR;
    }
    if (p->width != 0 && p->hidden_width != 0 &&
        !redwood_packed_payload_size(p->hidden_width, p->width, p->a_dtype, inputs + 2)) {
        return REDWOOD_ERROR;
    }
    if (p->hidden_width != 0 && p->outputs != 0 &&
        !redwood_packed_payload_size(p->outputs, p->hidden_width, p->b_dtype, inputs + 3)) {
        return REDWOOD_ERROR;
    }
    if (!redwood_packed_payload_size(p->tokens, p->hidden_width, p->hidden_dtype, scratch)) {
        return REDWOOD_ERROR;
    }
    inputs[4] = redwood_itemsize(p->scale_dtype);
    return REDWOOD_OK;
}

__attribute__((target("avx2"))) static __m256 load8(const void *data, size_t index, uint32_t dtype) {
    const uint8_t *bytes = data;
    if (dtype == REDWOOD_FP32) {
        return _mm256_loadu_ps((const float *)(bytes + index * sizeof(float)));
    }
    const uint8_t *narrow = bytes + index * sizeof(uint16_t);
    if (dtype == REDWOOD_BF16) {
        __m128i bits = _mm_loadu_si128((const __m128i *)narrow);
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }
    uint16_t bits[8];
    float values[8];
    memcpy(bits, narrow, sizeof(bits));
    for (size_t lane = 0; lane < 8; ++lane) {
        values[lane] = redwood_fp16(bits[lane]);
    }
    return _mm256_loadu_ps(values);
}

__attribute__((target("avx2"))) static RedwoodStatus dot(
    const void *input, uint32_t input_dtype, size_t row,
    const void *weight, uint32_t weight_dtype, size_t column,
    size_t width, size_t outputs, const RedwoodKernelContext *context, float *result
) {
    size_t x_start = row * width;
    size_t w_start = column * width;
    size_t k = 0;
    float sum = 0.0f;
    __m256 sums = _mm256_setzero_ps();
    for (; width - k >= 8; k += 8) {
        if (k % 256 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 x = load8(input, x_start + k, input_dtype);
        __m256 w = packed(weight_dtype)
            ? redwood_packed_decode8(weight, outputs, width, weight_dtype, column, k)
            : load8(weight, w_start + k, weight_dtype);
        sums = _mm256_add_ps(sums, _mm256_mul_ps(x, w));
    }
    __m128 partial = _mm_add_ps(_mm256_castps256_ps128(sums), _mm256_extractf128_ps(sums, 1));
    partial = _mm_hadd_ps(partial, partial);
    sum = _mm_cvtss_f32(_mm_hadd_ps(partial, partial));
    for (; k < width; ++k) {
        if (k % 256 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float x = redwood_load(input, x_start + k, input_dtype).f;
        float w = redwood_packed_read_float(weight, w_start + k, weight_dtype, outputs, width);
        sum += x * w;
    }
    *result = sum;
    return REDWOOD_OK;
}

static float round_to_dtype(float value, uint32_t dtype) {
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    return value;
}

static RedwoodStatus project_hidden(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t total = p->tokens * p->hidden_width;
    size_t first = tile * TILE_SIZE;
    size_t end = total - first < TILE_SIZE ? total : first + TILE_SIZE;
    for (size_t index = first; index < end; ++index) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t row = index / p->hidden_width, column = index % p->hidden_width;
        float value;
        RedwoodStatus status = dot(
            task->inputs[0], p->input_dtype, row, task->inputs[2], p->a_dtype,
            column, p->width, p->hidden_width, task->context, &value
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        redwood_store(task->hidden, index, p->hidden_dtype, (RedwoodValue){.f = value});
    }
    return task->context->is_cancelled(task->context->cancellation_context)
        ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t total = p->tokens * p->outputs;
    size_t first = tile * TILE_SIZE;
    size_t end = total - first < TILE_SIZE ? total : first + TILE_SIZE;
    for (size_t index = first; index < end; ++index) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t row = index / p->outputs, column = index % p->outputs;
        float value;
        RedwoodStatus status = dot(
            task->inputs[0], p->input_dtype, row, task->inputs[1], p->weight_dtype,
            column, p->width, p->outputs, task->context, &value
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        float delta;
        status = dot(
            task->hidden, p->hidden_dtype, row, task->inputs[3], p->b_dtype,
            column, p->hidden_width, p->outputs, task->context, &delta
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        /* Matmul and Mul can each produce a narrow floating intermediate. */
        delta = round_to_dtype(delta, p->delta_dtype);
        float scale = redwood_load(task->inputs[4], 0, p->scale_dtype).f;
        value += round_to_dtype(delta * scale, p->scaled_dtype);
        redwood_store(task->output, index, p->output_dtype, (RedwoodValue){.f = value});
    }
    return task->context->is_cancelled(task->context->cancellation_context)
        ? REDWOOD_CANCELLED : REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_packed_lora(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_sizes[5], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, input_sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || output_size == 0) {
        return status;
    }
    const Parameters *p = parameters;
    Task task = {outputs[0], inputs, scratch, p, context};
    if (scratch_size != 0) {
        size_t count = p->tokens * p->hidden_width;
        size_t tiles = count / TILE_SIZE + (count % TILE_SIZE != 0);
        status = tiles == 1 ? project_hidden(&task, 0, 0) :
            context->thread_pool->run(context->thread_pool->context, tiles, project_hidden, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    size_t count = p->tokens * p->outputs;
    size_t tiles = count / TILE_SIZE + (count % TILE_SIZE != 0);
    return tiles == 1 ? project(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_packed_lora_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product, _storage_shape\n"
           "from redwood.compiler.passes.infer import _promote\n"
           "physical_inputs = ('x', 'weight', 'a_weight', 'b_weight', 'scale')\n"
           "\n"
           "def bind(context):\n"
           "    x, weight, a_weight, b_weight, scale = (context.inputs[name] for name in physical_inputs)\n"
           "    output = context.outputs[0]\n"
           "    floating = {'fp16', 'bf16', 'fp32'}\n"
           "    packed = {'row_int8', 'mat_ternary', 'grp_int8', 'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_binary', 'grp_ternary', 'mxfp4'}\n"
           "    if not x.shape or x.dtype not in floating or output.dtype not in floating:\n"
           "        raise ValueError('packed fusion requires floating activations and output')\n"
           "    for tensor in (*context.inputs.values(), output):\n"
           "        strides = _contiguous_strides(tensor.shape)\n"
           "        if (tensor.strides or strides) != strides:\n"
           "            raise ValueError('packed fusion requires contiguous tensors')\n"
           "    matrices = weight, a_weight, b_weight\n"
           "    for matrix in matrices:\n"
           "        if len(matrix.shape) != 2 or _storage_shape(matrix) != matrix.shape:\n"
           "            raise ValueError('packed fusion requires complete canonical matrices')\n"
           "    if weight.dtype not in packed or x.shape[-1] != weight.shape[1]:\n"
           "        raise ValueError('packed fusion requires compatible compressed base weights')\n"
           "    if any(matrix.dtype not in floating | packed for matrix in (a_weight, b_weight)):\n"
           "        raise ValueError('LoRA adapters require floating or compressed matrices')\n"
           "    if a_weight.shape[1] != x.shape[-1] or b_weight.shape != (weight.shape[0], a_weight.shape[0]):\n"
           "        raise ValueError('incompatible LoRA adapter dimensions')\n"
           "    if scale.shape or scale.dtype not in floating:\n"
           "        raise ValueError('LoRA scale must be a floating scalar tensor')\n"
           "    hidden_dtype = _promote(x.dtype, a_weight.dtype)\n"
           "    delta_dtype = _promote(hidden_dtype, b_weight.dtype)\n"
           "    if output.shape != (*x.shape[:-1], weight.shape[0]):\n"
           "        raise ValueError('incompatible packed fusion output dimensions')\n"
           "    return dict(\n"
           "        tokens=_product(x.shape[:-1]), width=x.shape[-1],\n"
           "        outputs=weight.shape[0],\n"
           "        input_dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[output.dtype],\n"
           "        hidden_width=a_weight.shape[0],\n"
           "        weight_dtype=_DTYPE_IDS[weight.dtype],\n"
           "        a_dtype=_DTYPE_IDS[a_weight.dtype],\n"
           "        b_dtype=_DTYPE_IDS[b_weight.dtype],\n"
           "        hidden_dtype=_DTYPE_IDS[hidden_dtype],\n"
           "        delta_dtype=_DTYPE_IDS[delta_dtype],\n"
           "        scale_dtype=_DTYPE_IDS[scale.dtype],\n"
           "        scaled_dtype=_DTYPE_IDS[_promote(delta_dtype, scale.dtype)],\n"
           "    )\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, a_weight: Tensor, b_weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    result = Add(Linear(x, weight), Mul(Linear(Linear(x, a_weight), b_weight), scale))\n"
           "    return (result if dtype == 'fp32' else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_packed_lora_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"hidden_width", "size_t", offsetof(Parameters, hidden_width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, b_dtype), NULL},
        {"hidden_dtype", "uint32_t", offsetof(Parameters, hidden_dtype), NULL},
        {"delta_dtype", "uint32_t", offsetof(Parameters, delta_dtype), NULL},
        {"scale_dtype", "uint32_t", offsetof(Parameters, scale_dtype), NULL},
        {"scaled_dtype", "uint32_t", offsetof(Parameters, scaled_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        5, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_packed_lora_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &caps;
}
