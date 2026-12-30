#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx512f,avx512bw,fma")))

typedef struct {
    size_t rows, offset, hidden, prefix;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *input, *prefix;
    uint16_t *output;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!p->hidden || p->hidden % 16 || p->hidden > (SIZE_MAX - p->offset) / 2 ||
        p->prefix > SIZE_MAX - p->hidden) return REDWOOD_ERROR;
    size_t input = p->offset + 2 * p->hidden, output = p->prefix + p->hidden;
    if (p->rows > SIZE_MAX / sizeof(uint16_t) / input || p->rows > SIZE_MAX / sizeof(uint16_t) / output) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * input * sizeof(uint16_t);
    inputs[1] = p->prefix ? p->rows * p->prefix * sizeof(uint16_t) : inputs[0];
    outputs[0] = p->rows * output * sizeof(uint16_t);
    return REDWOOD_OK;
}

SIMD static __m512 exp_negative(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-104.0f), _mm512_min_ps(_mm512_setzero_ps(), x));
    __m512 n = _mm512_floor_ps(_mm512_fmadd_ps(x, _mm512_set1_ps(1.4426950408889634f), _mm512_set1_ps(0.5f)));
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fmadd_ps(n, _mm512_set1_ps(0.00021219444005469058f), r);
    // Range reduction bounds |r| by ln(2)/2 for this Taylor polynomial.
    __m512 value = _mm512_set1_ps(1.0f / 5040.0f);
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 720.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 120.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 24.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f / 6.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(0.5f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f));
    value = _mm512_fmadd_ps(value, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(value, n);
}

SIMD static inline __m512 expand(const uint16_t *x) {
    __m256i bits = _mm256_loadu_si256((const __m256i *)x);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}

SIMD static RedwoodStatus activate(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    const uint16_t *gate = t->input + row * (p->offset + 2 * p->hidden) + p->offset;
    const uint16_t *up = gate + p->hidden;
    uint16_t *dst = t->output + row * (p->prefix + p->hidden);
    for (size_t j = 0; j < p->prefix; j += 4096) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t chunk = p->prefix - j < 4096 ? p->prefix - j : 4096;
        memcpy(dst + j, t->prefix + row * p->prefix + j, chunk * sizeof(uint16_t));
    }
    dst += p->prefix;
    for (size_t j = 0; j < p->hidden; j += 16) {
        if (!(j % 2048) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        __m512 x = expand(gate + j);
        __m512 one = _mm512_set1_ps(1);
        __m512 neg = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(x), _mm512_set1_epi32(INT32_MIN)));
        __m512 e = exp_negative(neg);
        __m512 num = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ), one, e);
        __m512 sigmoid = _mm512_div_ps(num, _mm512_add_ps(one, e));
        __m512 y = _mm512_mul_ps(_mm512_mul_ps(x, sigmoid), expand(up + j));
        __m512i bits = _mm512_castps_si512(y);
        __m512i high = _mm512_srli_epi32(bits, 16);
        __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(32767), _mm512_and_epi32(high, _mm512_set1_epi32(1)));
        __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
        rounded = _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(y, y, _CMP_UNORD_Q),
                                        _mm512_or_epi32(high, _mm512_set1_epi32(64)));
        _mm512_mask_cvtepi32_storeu_epi16(dst + j, 0xffff, rounded);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_packed_swiglu_avx512(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    Task task = {p, context, inputs[0], inputs[1], outputs[0]};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->rows, activate, &task);
}

REDWOOD_KERNEL const char *redwood_x86_packed_swiglu_avx512_rdl(void) {
    return "from redwood.rdl import DType, PackedSwiGLU, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, *, offset: int, split: int, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (PackedSwiGLU(x, offset=offset, split=split, dtype=dtype),)\n"
           "\n"
           "def joined(x: Tensor, prefix: Tensor, *, offset: int, split: int, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (PackedSwiGLU(x, offset=offset, split=split, prefix=prefix, dtype=dtype),)\n"
           "\n"
           "physical_inputs = ('x', 'x')\n"
           "pattern_variants = {joined: ('x', 'prefix')}\n"
           "\n"
           "def bind(c):\n"
           "    x, y = c.inputs['x'], c.outputs[0]\n"
           "    for t in (*c.inputs.values(), y):\n"
           "        if t.dtype != 'bf16' or len(t.shape) != 2 or t.shape[0] != x.shape[0]:\n"
           "            raise ValueError('expected BF16 matrices with equal row counts')\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('expected contiguous matrices')\n"
           "    offset, split = c.attrs['offset'], c.attrs['split']\n"
           "    hidden = split - offset\n"
           "    if offset < 0 or hidden <= 0 or hidden % 16 or x.shape[1].value != split + hidden:\n"
           "        raise ValueError('expected two equally sized gate and up projections')\n"
           "    prefix = c.inputs['prefix'].shape[1].value if 'prefix' in c.inputs else 0\n"
           "    if prefix is None or y.shape[1].value != prefix + hidden:\n"
           "        raise ValueError('expected a fixed output width')\n"
           "    return dict(rows=x.shape[0], offset=offset, hidden=hidden, prefix=prefix)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_packed_swiglu_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"offset", "size_t", offsetof(Parameters, offset), NULL},
        {"hidden", "size_t", offsetof(Parameters, hidden), NULL},
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
    };
    static const size_t inputs[] = {2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_packed_swiglu_avx512_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_FMA
    };
    return &capabilities;
}
