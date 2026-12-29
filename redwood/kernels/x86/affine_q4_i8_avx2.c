#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,fma,f16c")))

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

typedef struct {
    int8_t codes[256];
    float inverse;
    int32_t sum;
} Group;

typedef struct {
    const Parameters *p;
    const uint16_t *x;
    const uint8_t *packed;
    const uint16_t *scales, *offsets;
    uint16_t *out;
    Group *groups;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 256 || p->width > UINT32_MAX ||
        p->outputs > UINT32_MAX || p->tokens > UINT32_MAX ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width / 2, REDWOOD_UINT8, inputs + 1) ||
        !redwood_packed_payload_size(p->outputs, p->width / 256, REDWOOD_FP16, inputs + 2) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, REDWOOD_BF16, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = inputs[2];
    *scratch = p->tokens * (p->width / 256) * sizeof(Group);
    return REDWOOD_OK;
}

SIMD static inline int32_t sum32(__m256i x) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_srli_si128(sum, 4)));
}

SIMD static inline __m256i quantize(const uint16_t *x, __m256 factor) {
    __m256i bits = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)x));
    __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
    return _mm256_cvttps_epi32(_mm256_round_ps(_mm256_mul_ps(v, factor), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

SIMD static RedwoodStatus prepare(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t groups = t->p->width / 256;
    for (size_t g = row * groups; g < (row + 1) * groups; ++g) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
        const uint16_t *x = t->x + g * 256;
        Group *a = t->groups + g;
        __m256i peak = _mm256_setzero_si256();
        for (int k = 0; k < 256; k += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(x + k));
            peak = _mm256_max_epu16(peak, _mm256_and_si256(v, _mm256_set1_epi16(0x7fff)));
        }
        __m128i halves = _mm_max_epu16(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
        __m128i diff = _mm_sub_epi16(_mm_set1_epi16(0x7fff), halves);
        uint16_t maximum = 0x7fff - _mm_extract_epi16(_mm_minpos_epu16(diff), 0);
        if (maximum >= 0x7f80) return REDWOOD_ERROR;
        float multiplier = 127.0f / fmaxf(1e-5f, redwood_bf16(maximum));
        a->inverse = 1.0f / multiplier;
        __m256 factor = _mm256_set1_ps(multiplier);
        __m256i total = _mm256_setzero_si256();
        for (int k = 0; k < 256; k += 32) {
            __m256i lo = _mm256_packs_epi32(quantize(x + k, factor), quantize(x + k + 8, factor));
            __m256i hi = _mm256_packs_epi32(quantize(x + k + 16, factor), quantize(x + k + 24, factor));
            __m256i bytes = _mm256_packs_epi16(lo, hi);
            bytes = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256((__m256i *)(a->codes + k), bytes);
            total = _mm256_add_epi16(total, _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes));
        }
        a->sum = sum32(_mm256_madd_epi16(total, _mm256_set1_epi16(1)));
    }
    return REDWOOD_OK;
}

SIMD static inline int32_t dot(const uint8_t *weights, const int8_t *x) {
    __m256i sums = _mm256_setzero_si256();
    for (int i = 0; i < 128; i += 32) {
        __m256i codes = _mm256_loadu_si256((const __m256i *)(weights + i));
        __m256i lo = _mm256_and_si256(codes, _mm256_set1_epi8(15));
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(codes, 4), _mm256_set1_epi8(15));
        __m256i even = _mm256_unpacklo_epi8(lo, hi);
        __m256i odd = _mm256_unpackhi_epi8(lo, hi);
        __m256i a = _mm256_permute2x128_si256(even, odd, 0x20);
        __m256i b = _mm256_permute2x128_si256(even, odd, 0x31);
        __m256i u = _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i *)(x + 2 * i)));
        __m256i v = _mm256_maddubs_epi16(b, _mm256_loadu_si256((const __m256i *)(x + 2 * i + 32)));
        sums = _mm256_add_epi16(sums, _mm256_add_epi16(u, v));
    }
    // Each lane sums 16 products, bounded by 16 * 15 * 127.
    return sum32(_mm256_madd_epi16(sums, _mm256_set1_epi16(1)));
}

SIMD static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t tiles = (p->outputs + 31) / 32, groups = p->width / 256;
    size_t row = tile / tiles, first = tile % tiles * 32;
    const Group *a = t->groups + row * groups;
    for (size_t j = first; j < first + 32 && j < p->outputs; ++j) {
        float result = 0;
        for (size_t i = 0; i < groups; ++i) {
            if ((i & 63) == 0 && t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
            size_t g = j * groups + i;
            int32_t product = dot(t->packed + g * 128, a[i].codes);
            float shifted = fmaf(_cvtsh_ss(t->offsets[g]), (float)a[i].sum, (float)product);
            result = fmaf(shifted, _cvtsh_ss(t->scales[g]) * a[i].inverse, result);
        }
        t->out[row * p->outputs + j] = redwood_to_bf16(result);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_affine_q4_i8_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], scratch, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    RedwoodStatus status = p->tokens == 1 ? prepare(&task, 0, 0) : pool->run(pool->context, p->tokens, prepare, &task);
    if (status != REDWOOD_OK) return status;
    return pool->run(pool->context, p->tokens * ((p->outputs + 31) / 32), project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_affine_q4_i8_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor):\n"
           "    codes, multiplier = QuantizeInt8(Reshape(x, (-1, 256)))\n"
           "    values = Div(Cast(codes, \"fp32\"), multiplier)\n"
           "    pairs = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(pairs, (-1, 256)), \"fp32\")\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), \"fp32\"))\n"
           "    weights = Mul(shifted, Cast(Reshape(scale, (-1, 1)), \"fp32\"))\n"
           "    matrix = Reshape(weights, (Dim(packed, 0), -1))\n"
           "    return (Cast(Linear(Reshape(values, (Dim(x, 0), -1)), matrix), \"bf16\"),)\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[k] for k in (\"x\", \"packed\", \"scale\", \"offset\"))\n"
           "    y, = c.outputs\n"
           "    if (x.dtype, w.dtype, s.dtype, b.dtype, y.dtype) != (\"bf16\", \"uint8\", \"fp16\", \"fp16\", \"bf16\"):\n"
           "        raise ValueError(\"requires BF16 inputs, packed U8 weights and FP16 affine parameters\")\n"
           "    for t in (x, w, s, b, y):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError(\"requires contiguous matrices\")\n"
           "    n, k = w.shape[0], x.shape[1].value\n"
           "    if not k or k % 256 or w.shape[1].value != k // 2 or y.shape != (x.shape[0], n):\n"
           "        raise ValueError(\"requires complete 256-element groups\")\n"
           "    if s.shape != b.shape or s.shape[0] != n or s.shape[1].value != k // 256:\n"
           "        raise ValueError(\"one scale and offset per group required\")\n"
           "    return dict(tokens=x.shape[0], outputs=n, width=x.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_affine_q4_i8_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
    };
    static const size_t inputs[] = {2, 1, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_affine_q4_i8_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_F16C | REDWOOD_CAP_LIBM};
    return &caps;
}
