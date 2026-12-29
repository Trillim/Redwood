#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t rows, cols, channels;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *input;
    float *output;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->rows || !p->cols || !p->channels || p->channels % 8 ||
        p->rows > SIZE_MAX / sizeof(float) / 4 / p->channels / p->cols) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->rows * p->cols * p->channels * 4 * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

// Convert adjacent 2x2 patches from channels-last storage to four values per channel.
__attribute__((target("avx2")))
static RedwoodStatus pack(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t channels = p->channels;
    size_t pixels = 2 * p->cols * channels;
    const float *src = t->input + (tile / p->cols * p->cols + tile) * 2 * channels;
    float *dst = t->output + tile * 4 * channels;
    for (size_t c = 0; c < channels; c += 8) {
        if (!(c % 2048) && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256 a = _mm256_loadu_ps(src + c);
        __m256 b = _mm256_loadu_ps(src + c + channels);
        __m256 d = _mm256_loadu_ps(src + c + pixels);
        __m256 e = _mm256_loadu_ps(src + c + pixels + channels);
        __m256 ab0 = _mm256_unpacklo_ps(a, b), ab1 = _mm256_unpackhi_ps(a, b);
        __m256 de0 = _mm256_unpacklo_ps(d, e), de1 = _mm256_unpackhi_ps(d, e);
        __m256 p0 = _mm256_shuffle_ps(ab0, de0, 0x44), p1 = _mm256_shuffle_ps(ab0, de0, 0xee);
        __m256 p2 = _mm256_shuffle_ps(ab1, de1, 0x44), p3 = _mm256_shuffle_ps(ab1, de1, 0xee);
        _mm256_storeu_ps(dst + c * 4, _mm256_permute2f128_ps(p0, p1, 0x20));
        _mm256_storeu_ps(dst + c * 4 + 8, _mm256_permute2f128_ps(p2, p3, 0x20));
        _mm256_storeu_ps(dst + c * 4 + 16, _mm256_permute2f128_ps(p0, p1, 0x31));
        _mm256_storeu_ps(dst + c * 4 + 24, _mm256_permute2f128_ps(p2, p3, 0x31));
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_reshape_patches_avx2(void *const *outputs, const void *const *inputs,
                                                              void *scratch, const void *parameters,
                                                              const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    Task t = {parameters, context, inputs[0], outputs[0]};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, t.p->rows * t.p->cols, pack, &t);
}

REDWOOD_KERNEL const char *redwood_x86_reshape_patches_avx2_rdl(void) {
    return "from redwood.rdl import Reshape, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, *, shape) -> tuple[Tensor, ...]:\n"
           "    return (Reshape(x, shape),)\n"
           "def bind(c):\n"
           "    x, y = c.inputs['x'], c.outputs[0]\n"
           "    if x.dtype != 'fp32' or y.dtype != 'fp32' or len(x.shape) != 5 or not x.strides:\n"
           "        raise ValueError('requires strided FP32 patches')\n"
           "    if any(d.op != 'const' for d in (*x.shape, *x.strides)):\n"
           "        raise ValueError('requires a static patch layout')\n"
           "    h, w, c, kh, kw = (d.value for d in x.shape)\n"
           "    if min(h,w,c) <= 0 or c % 8 or kh != 2 or kw != 2 or y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires 2x2 patches with aligned channels')\n"
           "    if tuple(s.value for s in x.strides) != (4*w*c, 2*c, 1, 2*w*c, c):\n"
           "        raise ValueError('requires non-overlapping channels-last patches')\n"
           "    return dict(rows=h, cols=w, channels=c)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_reshape_patches_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"cols", "size_t", offsetof(Parameters, cols), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_reshape_patches_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &caps;
}
