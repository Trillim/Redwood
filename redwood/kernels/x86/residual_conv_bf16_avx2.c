#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx2,fma")))
enum { TILE = 128 };

typedef struct {
    size_t tokens, channels, promote, skip;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *x, *weight, *previous;
    const void *skip;
    void *out;
    uint16_t *next;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->channels || p->channels % 8 || p->channels > SIZE_MAX / 4 / sizeof(uint16_t) ||
        p->tokens > SIZE_MAX / p->channels / sizeof(float) || p->skip > 1 || p->promote > 1) {
        return REDWOOD_ERROR;
    }
    size_t count = p->tokens * p->channels;
    inputs[0] = count * sizeof(uint16_t);
    inputs[1] = p->channels * 4 * sizeof(uint16_t);
    inputs[2] = outputs[1] = p->channels * 3 * sizeof(uint16_t);
    inputs[3] = p->skip ? count * (p->promote ? sizeof(uint16_t) : sizeof(float)) : 0;
    outputs[0] = count * (p->promote ? sizeof(float) : sizeof(uint16_t));
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 2;
}

SIMD static inline __m256 load8(const uint16_t *x) {
    __m128i raw = _mm_loadu_si128((const __m128i *)x);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

SIMD static inline __m256 load_column(const uint16_t *x, size_t stride) {
    uint16_t v[8];
    for (size_t i = 0; i < 8; ++i) v[i] = x[i * stride];
    return load8(v);
}

SIMD static inline __m256 rounded(__m256 x) {
    __m256i bits = _mm256_castps_si256(x);
    __m256i nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)), _mm256_set1_epi32(0x7f800000));
    __m256i odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    __m256i value = _mm256_add_epi32(bits, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff)));
    value = _mm256_blendv_epi8(value, _mm256_or_si256(bits, _mm256_set1_epi32(0x400000)), nan);
    return _mm256_castsi256_ps(_mm256_and_si256(value, _mm256_set1_epi32(-65536)));
}

SIMD static inline __m128i pack(__m256 v) {
    __m256i bits = _mm256_srli_epi32(_mm256_castps_si256(v), 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(bits), _mm256_extracti128_si256(bits, 1));
}

SIMD static RedwoodStatus convolve(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
    size_t first = tile * TILE;
    for (size_t c = first; c < first + TILE && c < p->channels; c += 8) {
        __m256 w[4], h[3];
        for (size_t i = 0; i < 4; ++i) w[i] = load_column(task->weight + 4 * c + i, 4);
        for (size_t i = 0; i < 3; ++i) h[i] = load_column(task->previous + 3 * c + i, 3);
        for (size_t t = 0; t < p->tokens; ++t) {
            if (t && !(t % 256) && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            size_t index = t * p->channels + c;
            __m256 x = load8(task->x + index);
            __m256 sum = _mm256_mul_ps(w[0], h[0]);
            sum = _mm256_fmadd_ps(w[1], h[1], sum);
            sum = _mm256_fmadd_ps(w[2], h[2], sum);
            sum = _mm256_fmadd_ps(w[3], x, sum);
            __m256 y = rounded(_mm256_mul_ps(_mm256_add_ps(x, rounded(sum)), _mm256_set1_ps(0.4472135954999579f)));
            if (p->promote) {
                if (p->skip) y = _mm256_add_ps(y, load8((const uint16_t *)task->skip + index));
                _mm256_storeu_ps((float *)task->out + index, y);
            } else {
                if (p->skip) y = rounded(_mm256_add_ps(y, _mm256_loadu_ps((const float *)task->skip + index)));
                _mm_storeu_si128((__m128i *)((uint16_t *)task->out + index), pack(y));
            }
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
        }
        for (size_t i = 0; i < 3; ++i) {
            uint16_t v[8];
            _mm_storeu_si128((__m128i *)v, pack(h[i]));
            for (size_t j = 0; j < 8; ++j) task->next[3 * (c + j) + i] = v[j];
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_residual_conv_bf16_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], outputs[1]};
    size_t tiles = (p->channels + TILE - 1) / TILE;
    const RedwoodThreadPool *pool = context->thread_pool;
    if (p->tokens > 4) return pool->run(pool->context, tiles, convolve, &task);
    for (size_t tile = 0; tile < tiles; ++tile) {
        RedwoodStatus status = convolve(&task, tile, 0);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_residual_conv_bf16_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "@Construct\n"
           "def ShortConv(\n"
           "    x: Tensor, weight: Tensor, previous: Tensor, skip: Tensor | None, *, channels: int, promote: bool\n"
           ") -> tuple[Tensor, Tensor]:\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    filtered = Conv(sequence, weight, kernel=(4,), groups=channels)\n"
           "    residual = Add(Cast(x, \"fp32\"), Permute(filtered, (1, 0)))\n"
           "    result = Cast(Mul(residual, 5 ** -0.5), \"bf16\")\n"
           "    if promote:\n"
           "        result = Cast(result, \"fp32\")\n"
           "        if skip is not None:\n"
           "            result = Add(result, skip)\n"
           "    elif skip is not None:\n"
           "        result = Cast(Add(skip, result), \"bf16\")\n"
           "    return result, Reshape(Slice(sequence, axis=1, start=-3, rank=2), (channels, 3))\n"
           "def pattern(x: Tensor, weight: Tensor, previous: Tensor, *, channels: int, promote: bool):\n"
           "    return ShortConv(x, weight, previous, None, channels=channels, promote=promote)\n"
           "def residual(x: Tensor, weight: Tensor, previous: Tensor, skip: Tensor, *, channels: int, promote: bool):\n"
           "    return ShortConv(x, weight, previous, skip, channels=channels, promote=promote)\n"
           "physical_inputs = ('x', 'weight', 'previous', 'weight')\n"
           "pattern_variants = {residual: ('x', 'weight', 'previous', 'skip')}\n"
           "def bind(c):\n"
           "    channels, promote = c.attrs['channels'], c.attrs['promote']\n"
           "    x, w, h = (c.inputs[name] for name in ('x', 'weight', 'previous'))\n"
           "    if not channels or channels % 8 or len(x.shape) != 2 or x.shape[1].value != channels:\n"
           "        raise ValueError('expected token rows with a multiple of eight channels')\n"
           "    if tuple(d.value for d in w.shape) != (channels, 1, 4) or tuple(d.value for d in h.shape) != (channels, 3):\n"
           "        raise ValueError('expected four taps and three previous samples per channel')\n"
           "    for name, v in c.inputs.items():\n"
           "        dtype = 'fp32' if name == 'skip' and not promote else 'bf16'\n"
           "        if v.dtype != dtype or v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('expected contiguous samples with matching precision')\n"
           "    if 'skip' in c.inputs and c.inputs['skip'].shape != x.shape:\n"
           "        raise ValueError('expected one residual per sample')\n"
           "    if c.outputs[0].dtype != ('fp32' if promote else 'bf16') or c.outputs[1].dtype != 'bf16':\n"
           "        raise ValueError('unexpected output precision')\n"
           "    return dict(tokens=x.shape[0], channels=channels, promote=int(promote), skip=int('skip' in c.inputs))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_residual_conv_bf16_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"promote", "size_t", offsetof(Parameters, promote), NULL},
        {"skip", "size_t", offsetof(Parameters, skip), NULL}
    };
    static const size_t inputs[] = {2, 2, 2, 4}, outputs[] = {4, 2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 4, 2,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_residual_conv_bf16_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
