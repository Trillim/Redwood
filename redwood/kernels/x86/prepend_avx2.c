#include "common.h"
#include <immintrin.h>

typedef struct { size_t prefix, rows, width; } Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    *scratch = 0;
    if (p->prefix > SIZE_MAX - p->rows ||
        (p->width && p->rows + p->prefix > SIZE_MAX / sizeof(float) / p->width)) return REDWOOD_ERROR;
    inputs[0] = p->width * p->prefix * sizeof(float);
    inputs[1] = p->width * p->rows * sizeof(uint16_t);
    outputs[0] = p->width * (p->prefix + p->rows) * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_KERNEL __attribute__((target("avx2"))) RedwoodStatus redwood_x86_prepend_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    const float *prefix = inputs[0];
    const uint16_t *x = inputs[1];
    float *out = outputs[0];
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->width) return REDWOOD_OK;
    for (size_t row = 0; row < p->prefix; row++) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        for (size_t i = 0; i < p->width; ++i) out[i] = prefix[i * p->prefix + row];
        out += p->width;
    }
    size_t count = p->width * p->rows;
    for (size_t begin = 0; begin < count; begin += 16384) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t end = count - begin < 16384 ? count : begin + 16384;
        size_t i = begin;
        for (; end - i >= 8; i += 8) {
            __m128i raw = _mm_loadu_si128((const __m128i *)(x + i));
            __m256i bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
            _mm256_storeu_ps(out + i, _mm256_castsi256_ps(bits));
        }
        for (; i < end; ++i) out[i] = redwood_bf16(x[i]);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_prepend_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('prefix', 'x')\n"
           "def pattern(prefix: Tensor, x: Tensor) -> tuple[Tensor,...]:\n"
           "    offset = Dim(prefix, 0)\n"
           "    length = Add(offset, Dim(x, 0))\n"
           "    y = FullLike(prefix, shape=(length, Dim(prefix, 1)))\n"
           "    y = Scatter(y, indices=Reshape(Iota(offset), (-1,1)), values=prefix)\n"
           "    return (Scatter(y, indices=Reshape(Iota(length,start=offset), (-1,1)), values=x),)\n"
           "def bind(c):\n"
           "    a,b,y = c.inputs['prefix'],c.inputs['x'],c.outputs[0]\n"
           "    if a.dtype != 'fp32' or b.dtype != 'bf16' or y.dtype != 'fp32':\n"
           "        raise ValueError('Requires FP32 prefix and BF16 rows')\n"
           "    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[1]:\n"
           "        raise ValueError('Requires matrices of equal width')\n"
           "    if (a.strides or _contiguous_strides(a.shape)) != _contiguous_strides(a.shape[::-1])[::-1]:\n"
           "        raise ValueError('Requires transposed prefix')\n"
           "    for v in (b,y):\n"
           "        if (v.strides or _contiguous_strides(v.shape)) != _contiguous_strides(v.shape):\n"
           "            raise ValueError('Requires contiguous rows')\n"
           "    return dict(prefix=a.shape[0], rows=b.shape[0], width=a.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_prepend_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"prefix", "size_t", offsetof(Parameters, prefix), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 2, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_prepend_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &capabilities;
}
