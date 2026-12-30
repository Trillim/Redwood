#include "common.h"
#include <immintrin.h>

enum { TILE = 32768, CHUNK = 1024 };

typedef struct {
    size_t count;
    uint32_t input_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if ((p->input_dtype != REDWOOD_FP16 && p->input_dtype != REDWOOD_FP32) || p->count > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->count * redwood_itemsize(p->input_dtype);
    outputs[0] = p->count * (p->input_dtype == REDWOOD_FP16 ? sizeof(float) : sizeof(uint16_t));
    return REDWOOD_OK;
}

__attribute__((target("avx2,f16c")))
static RedwoodStatus convert(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t i = tile * TILE;
    size_t end = p->count - i < TILE ? p->count : i + TILE;
    while (i < end) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t stop = end - i < CHUNK ? end : i + CHUNK;
        if (p->input_dtype == REDWOOD_FP16) {
            const uint16_t *src = task->input;
            float *dst = task->output;
            for (; stop - i >= 8; i += 8) {
                __m128i h = _mm_loadu_si128((const __m128i *)(src + i));
                __m256 v = _mm256_cvtph_ps(h);
                // F16C quiets signaling NaNs. Preserve the source bits as the scalar cast does.
                __m256i bits = _mm256_cvtepu16_epi32(h);
                __m256i magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fff));
                __m256i nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7c00));
                if (!_mm256_testz_si256(nan, nan)) {
                    __m256i sign = _mm256_slli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x8000)), 16);
                    __m256i payload = _mm256_slli_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(1023)), 13);
                    __m256i raw = _mm256_or_si256(sign, _mm256_or_si256(payload, _mm256_set1_epi32(0x7f800000)));
                    v = _mm256_blendv_ps(v, _mm256_castsi256_ps(raw), _mm256_castsi256_ps(nan));
                }
                _mm256_storeu_ps(dst + i, v);
            }
            for (; i < stop; ++i) {
                uint16_t bits;
                memcpy(&bits, src + i, sizeof(bits));
                float value = redwood_fp16(bits);
                memcpy(dst + i, &value, sizeof(value));
            }
        } else {
            const float *src = task->input;
            uint16_t *dst = task->output;
            for (; stop - i >= 8; i += 8) {
                __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
                _mm_storeu_si128((__m128i *)(dst + i), h);
            }
            for (; i < stop; ++i) {
                float value;
                memcpy(&value, src + i, sizeof(value));
                uint16_t bits = redwood_to_fp16(value);
                memcpy(dst + i, &bits, sizeof(bits));
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_cast_avx2_f16c(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->count) return REDWOOD_OK;
    Task task = {outputs[0], inputs[0], p, context};
    size_t tiles = p->count / TILE + (p->count % TILE != 0);
    if (tiles == 1) return convert(&task, 0, 0);
    return context->thread_pool->run(context->thread_pool->context, tiles, convert, &task);
}

REDWOOD_KERNEL const char *redwood_x86_cast_avx2_f16c_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _cast, _contiguous_strides\n"
           "def bind(context):\n"
           "    x, y = context.inputs['x'], context.outputs[0]\n"
           "    if (x.dtype, y.dtype) not in (('fp16', 'fp32'), ('fp32', 'fp16')):\n"
           "        raise ValueError('requires a cast between fp16 and fp32')\n"
           "    for t in (x, y):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous tensors')\n"
           "    p = _cast(context)\n"
           "    return dict(count=p['count'], input_dtype=p['input_dtype'])\n"
           "def pattern(x: Tensor, *, dtype: DType) -> tuple[Tensor, ...]:\n"
           "    return (Cast(x, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_cast_avx2_f16c_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
    };
    static const size_t inputs[] = {1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 1, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_cast_avx2_f16c_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_F16C
    };
    return &capabilities;
}
