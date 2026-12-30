#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t channels, height, width, out_height, out_width;
    uint32_t align_corners;
} Parameters;

typedef struct {
    const Parameters *p;
    const float *input;
    float *output;
    const int32_t *left, *right;
    const float *fraction;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!p->channels || !p->height || !p->width || !p->out_height || !p->out_width || p->align_corners > 1 ||
        p->height > INT32_MAX || p->width > INT32_MAX || p->out_height > INT32_MAX || p->out_width > INT32_MAX ||
        p->channels > SIZE_MAX / sizeof(float) / p->height / p->width ||
        p->channels > SIZE_MAX / sizeof(float) / p->out_height / p->out_width ||
        p->out_width > SIZE_MAX / (2 * sizeof(int32_t) + sizeof(float))) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->channels * p->height * p->width * sizeof(float);
    outputs[0] = p->channels * p->out_height * p->out_width * sizeof(float);
    *scratch = p->out_width * (2 * sizeof(int32_t) + sizeof(float));
    return REDWOOD_OK;
}

static float coordinate(size_t i, size_t source, size_t target, bool corners, int32_t *lo, int32_t *hi) {
    float x = corners ? (float)(i * (source - 1)) / (float)(target > 1 ? target - 1 : 1)
                      : ((float)i + 0.5f) * (float)source / (float)target - 0.5f;
    int64_t base = (int64_t)x - (x < 0.0f);
    int64_t last = (int64_t)source - 1;
    *lo = (int32_t)(base < 0 ? 0 : base < last ? base : last);
    *hi = (int32_t)(base < last ? base + 1 : last);
    return x - (float)base;
}

__attribute__((target("avx2"))) static inline __m256 mix(__m256 a, __m256 b, __m256 t) {
    return _mm256_add_ps(a, _mm256_mul_ps(_mm256_sub_ps(b, a), t));
}

__attribute__((target("avx2"))) static RedwoodStatus resize_rows(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t first = index * 8, total = p->channels * p->out_height;
    for (size_t row = first; row < total && row - first < 8; ++row) {
        int32_t top, bottom;
        float y = coordinate(row % p->out_height, p->height, p->out_height, p->align_corners, &top, &bottom);
        const float *image = t->input + row / p->out_height * p->height * p->width;
        const float *a = image + (size_t)top * p->width;
        const float *b = image + (size_t)bottom * p->width;
        float *out = t->output + row * p->out_width;
        size_t col = 0;
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        for (; col + 8 <= p->out_width; col += 8) {
            if (col && !(col % 4096) && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256i l = _mm256_loadu_si256((const __m256i *)(t->left + col));
            __m256i r = _mm256_loadu_si256((const __m256i *)(t->right + col));
            __m256 left, right;
            size_t x = (size_t)t->left[col];
            // Upsampling usually fits both horizontal neighbors of eight pixels into a single vector.
            if (x + 8 <= p->width && (size_t)t->right[col + 7] < x + 8) {
                __m256 vertical = mix(_mm256_loadu_ps(a + x), _mm256_loadu_ps(b + x), _mm256_set1_ps(y));
                __m256i origin = _mm256_set1_epi32((int)x);
                left = _mm256_permutevar8x32_ps(vertical, _mm256_sub_epi32(l, origin));
                right = _mm256_permutevar8x32_ps(vertical, _mm256_sub_epi32(r, origin));
            } else {
                left = mix(_mm256_i32gather_ps(a, l, 4), _mm256_i32gather_ps(b, l, 4), _mm256_set1_ps(y));
                right = mix(_mm256_i32gather_ps(a, r, 4), _mm256_i32gather_ps(b, r, 4), _mm256_set1_ps(y));
            }
            _mm256_storeu_ps(out + col, mix(left, right, _mm256_loadu_ps(t->fraction + col)));
        }
        for (; col < p->out_width; ++col) {
            int32_t l = t->left[col], r = t->right[col];
            float left = a[l] + (b[l] - a[l]) * y;
            float right = a[r] + (b[r] - a[r]) * y;
            out[col] = left + (right - left) * t->fraction[col];
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_resize_bilinear_avx2(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    int32_t *left = scratch, *right = left + p->out_width;
    float *fraction = (float *)(right + p->out_width);
    for (size_t i = 0; i < p->out_width; ++i) {
        if (!(i % 4096) && context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        fraction[i] = coordinate(i, p->width, p->out_width, p->align_corners, left + i, right + i);
    }
    Task task = {p, inputs[0], outputs[0], left, right, fraction, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, (p->channels * p->out_height + 7) / 8, resize_rows, &task);
}

REDWOOD_KERNEL const char *redwood_x86_resize_bilinear_avx2_rdl(void) {
    return "from redwood.rdl import Resize, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, *, sizes: tuple[int, ...], align_corners: bool = False) -> tuple[Tensor, ...]:\n"
           "    return (Resize(x, sizes=sizes, mode='linear', align_corners=align_corners),)\n"
           "\n"
           "def bind(ctx):\n"
           "    x, y = ctx.inputs['x'], ctx.outputs[0]\n"
           "    if len(ctx.attrs['sizes']) != 2 or x.shape[:1] != y.shape[:1]:\n"
           "        raise ValueError('expected two spatial sizes and unchanged channels')\n"
           "    for t in (x, y):\n"
           "        if len(t.shape) != 3 or t.dtype != 'fp32' or t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous FP32 CHW')\n"
           "        if not all(t.maximum_shape) or max(t.maximum_shape) > 2147483647:\n"
           "            raise ValueError('requires bounded spatial dimensions')\n"
           "    return dict(channels=x.shape[0], height=x.shape[1], width=x.shape[2],\n"
           "                out_height=y.shape[1], out_width=y.shape[2],\n"
           "                align_corners=int(ctx.attrs.get('align_corners', False)))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_resize_bilinear_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"height", "size_t", offsetof(Parameters, height), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"out_height", "size_t", offsetof(Parameters, out_height), NULL},
        {"out_width", "size_t", offsetof(Parameters, out_width), NULL},
        {"align_corners", "uint32_t", offsetof(Parameters, align_corners), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 1, 1, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_resize_bilinear_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &caps;
}
