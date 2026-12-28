#include "common.h"
#include <immintrin.h>
#include <limits.h>

typedef struct {
    size_t channels, outputs, height, width, out_height, out_width, kernel, stride, pad_y, pad_x;
    uint32_t weight_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const Parameters *p;
    size_t input_volume, output_volume, kernel_volume;
    const RedwoodKernelContext *context;
} Task;

static bool product(size_t a, size_t b, size_t *result) {
    if (b && a > SIZE_MAX / b) {
        return false;
    }
    *result = a * b;
    return true;
}

enum { SLOTS = 32, BLOCK = 256 };
static bool direct(const Parameters *p) {
    return p->kernel == 1 && p->stride == 1 && !p->pad_y && !p->pad_x;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->channels || p->channels > 4096 || !p->outputs || p->outputs > 4096 ||
        (p->weight_dtype != REDWOOD_BF16 && p->weight_dtype != REDWOOD_FP32) || !p->height || !p->width ||
        !p->out_height || !p->out_width || (p->kernel != 1 && p->kernel != 3 && p->kernel != 7) ||
        (p->stride != 1 && p->stride != 2) || p->pad_y > INT_MAX || p->pad_x > INT_MAX) {
        return REDWOOD_ERROR;
    }
    size_t in, out;
    if (!product(p->height, p->width, &in) || !product(p->out_height, p->out_width, &out) || in > INT_MAX ||
        out > INT_MAX) {
        return REDWOOD_ERROR;
    }
    size_t h = p->height + 2 * p->pad_y, w = p->width + 2 * p->pad_x;
    size_t width = p->kernel * p->kernel * p->channels;
    if (width > 16384 || h < p->kernel || w < p->kernel || p->out_height != (h - p->kernel) / p->stride + 1 ||
        p->out_width != (w - p->kernel) / p->stride + 1) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->channels * in * sizeof(float);
    inputs[1] = p->outputs * width * redwood_itemsize(p->weight_dtype);
    inputs[2] = p->outputs * redwood_itemsize(p->weight_dtype);
    outputs[0] = p->outputs * out * sizeof(float);
    *scratch = (p->outputs * width + (direct(p) ? 0 : SLOTS * BLOCK * width)) * sizeof(float);
    return REDWOOD_OK;
}

typedef struct {
    Task t;
    float *packed;
} Dense;

#define SIMD __attribute__((target("avx2,avx512f,avx512bw")))
SIMD static RedwoodStatus convert(void *opaque, size_t row, size_t worker) {
    (void)worker;
    Dense *d = opaque;
    const Task *t = &d->t;
    const size_t width = t->kernel_volume * t->p->channels;
    if (t->context->is_cancelled(t->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const uint16_t *src = (const uint16_t *)t->weight + row * width;
    float *dst = d->packed + row * width;
    size_t i = 0;
    for (; i + 32 <= width; i += 32) {
        __m512i u = _mm512_loadu_si512(src + i);
        __m512i a = _mm512_unpacklo_epi16(_mm512_setzero_si512(), u);
        __m512i b = _mm512_unpackhi_epi16(_mm512_setzero_si512(), u);
        _mm512_storeu_si512(dst + i, _mm512_permutex2var_epi64(a, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), b));
        _mm512_storeu_si512(dst + i + 16,
                            _mm512_permutex2var_epi64(a, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), b));
    }
    for (; i < width; ++i) {
        dst[i] = redwood_bf16(src[i]);
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus dense(void *opaque, size_t slot, size_t worker) {
    (void)worker;
    const Dense *d = opaque;
    const Task *t = &d->t;
    const Parameters *p = t->p;
    const size_t k = t->kernel_volume * p->channels, total = t->output_volume;
    const float *weight = p->weight_dtype == REDWOOD_FP32 ? t->weight : d->packed;
    const float *input = t->input;
    const RedwoodBlas *blas = redwood_blas(t->context);
    const size_t slots = (total + BLOCK - 1) / BLOCK < SLOTS ? (total + BLOCK - 1) / BLOCK : SLOTS;
    for (size_t pos = slot * BLOCK; pos < total; pos += slots * BLOCK) {
        size_t count = total - pos < BLOCK ? total - pos : BLOCK;
        const float *x = input;
        size_t ldx = total;
        if (direct(p)) {
            x += pos;
        } else {
            float *panel = d->packed + (p->outputs + slot * BLOCK) * k;
            const size_t h = p->height, w = p->width, ow = p->out_width;
            for (size_t j = 0; j < k; ++j) {
                if (!(j % 64) && t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                const float *channel = input + j / t->kernel_volume * t->input_volume;
                size_t dy = j % t->kernel_volume / p->kernel, dx = j % p->kernel;
                for (size_t i = 0; i < count;) {
                    size_t col = (pos + i) % ow;
                    size_t n = count - i < ow - col ? count - i : ow - col;
                    size_t y = (pos + i) / ow * p->stride + dy - p->pad_y;
                    size_t x0 = col * p->stride + dx - p->pad_x;
                    float *dst = panel + j * BLOCK + i;
                    if (y >= h) {
                        memset(dst, 0, n * sizeof(float));
                    } else {
                        const float *src = channel + y * w;
                        for (size_t l = 0; l < n; ++l) {
                            size_t xx = x0 + l * p->stride;
                            dst[l] = xx < w ? src[xx] : 0;
                        }
                    }
                    i += n;
                }
            }
            x = panel;
            ldx = BLOCK;
        }
        for (size_t row = 0; row < p->outputs; row += 128) {
            size_t rows = p->outputs - row < 128 ? p->outputs - row : 128;
            float *out = (float *)t->output + row * total + pos;
            for (size_t start = 0; start < k; start += 1024) {
                if (t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t depth = k - start < 1024 ? k - start : 1024;
                blas->sgemm(101, 111, 111, (int)rows, (int)count, (int)depth, 1, weight + row * k + start, (int)k,
                            x + start * ldx, (int)ldx, start ? 1 : 0, out, (int)total);
            }
            for (size_t i = 0; i < rows; ++i) {
                float bias = p->weight_dtype == REDWOOD_FP32 ? ((const float *)t->bias)[row + i]
                                                             : redwood_bf16(((const uint16_t *)t->bias)[row + i]);
                float *dst = out + i * total;
                size_t j = 0;
                for (; j + 8 <= count; j += 8) {
                    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_set1_ps(bias)));
                }
                for (; j < count; ++j) {
                    dst[j] += bias;
                }
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_conv2d_bias_blas_avx512(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    const RedwoodThreadPool *pool = context->thread_pool;
    Dense d = {{outputs[0], inputs[0], inputs[1], inputs[2], p, p->height * p->width, p->out_height * p->out_width,
                p->kernel * p->kernel, context},
               scratch};
    if (p->weight_dtype == REDWOOD_BF16) {
        RedwoodStatus result = pool->run(pool->context, p->outputs, convert, &d);
        if (result != REDWOOD_OK) {
            return result;
        }
    }
    size_t slots = (p->out_height * p->out_width + BLOCK - 1) / BLOCK;
    return redwood_run_blas(context, slots < SLOTS ? slots : SLOTS, dense, &d);
}

REDWOOD_KERNEL const char *redwood_x86_conv2d_bias_blas_avx512_rdl(void) {
    return "from redwood.rdl import Cast, Conv, DType, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    x: Tensor,\n"
           "    weight: Tensor,\n"
           "    bias: Tensor,\n"
           "    *,\n"
           "    kernel: tuple[int, ...] = (3,),\n"
           "    stride=1,\n"
           "    padding=0,\n"
           "    dilation=1,\n"
           "    groups: int = 1,\n"
           "    dtype: DType | None = None,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    result = Conv(\n"
           "        x,\n"
           "        weight,\n"
           "        kernel=kernel,\n"
           "        stride=stride,\n"
           "        padding=padding,\n"
           "        dilation=dilation,\n"
           "        groups=groups,\n"
           "        bias=bias,\n"
           "    )\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, w, o = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    bias = c.inputs['bias']\n"
           "    for t in (x, w, bias, o):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous tensors')\n"
           "    if len(x.shape) != 3 or len(w.shape) != 4 or len(o.shape) != 3 or any(\n"
           "        not v.value for v in (x.shape[0], *w.shape)\n"
           "    ):\n"
           "        raise ValueError('requires fixed channels and filter dimensions')\n"
           "    out = w.shape[0]\n"
           "    k = c.attrs.get('kernel', (3,))\n"
           "    if (w.shape[1] != x.shape[0] or o.shape[0] != out or bias.shape != (out,)\n"
           "        or tuple(v.value for v in w.shape[2:]) != k):\n"
           "        raise ValueError('invalid filter or bias shape')\n"
           "\n"
           "    def pair(name, default):\n"
           "        v = c.attrs.get(name, default)\n"
           "        return (v, v) if isinstance(v, int) else v\n"
           "\n"
           "    s, p, d = pair('stride', 1), pair('padding', 0), pair('dilation', 1)\n"
           "    g = c.attrs.get('groups', 1)\n"
           "    if (\n"
           "        g != 1\n"
           "        or d != (1, 1)\n"
           "        or k not in ((1, 1), (3, 3), (7, 7))\n"
           "        or s not in ((1, 1), (2, 2))\n"
           "        or x.dtype != 'fp32'\n"
           "        or o.dtype != 'fp32'\n"
           "        or w.dtype not in ('fp32', 'bf16')\n"
           "        or w.dtype != c.inputs['bias'].dtype\n"
           "    ):\n"
           "        raise ValueError('requires dense convolution')\n"
           "    if (\n"
           "        not 1 <= x.shape[0].value <= 4096\n"
           "        or out.value > 4096\n"
           "        or (k == (3, 3) and s == (1, 1) and p == (1, 1) and x.shape[0].value >= 16 and out.value >= 16)\n"
           "        or x.shape[0].value * k[0] * k[1] > 16384\n"
           "        or (x.maximum_shape[1] or 0) * (x.maximum_shape[2] or 0) < 64\n"
           "    ):\n"
           "        raise ValueError('requires a bounded dense image')\n"
           "    return dict(channels=x.shape[0], outputs=out, height=x.shape[1], width=x.shape[2],\n"
           "                out_height=o.shape[1], out_width=o.shape[2], kernel=k[0], stride=s[0],\n"
           "                pad_y=p[0], pad_x=p[1],\n"
           "                weight_dtype=_DTYPE_IDS[w.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_conv2d_bias_blas_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"height", "size_t", offsetof(Parameters, height), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"out_height", "size_t", offsetof(Parameters, out_height), NULL},
        {"out_width", "size_t", offsetof(Parameters, out_width), NULL},
        {"kernel", "size_t", offsetof(Parameters, kernel), NULL},
        {"stride", "size_t", offsetof(Parameters, stride), NULL},
        {"pad_y", "size_t", offsetof(Parameters, pad_y), NULL},
        {"pad_x", "size_t", offsetof(Parameters, pad_x), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
    };
    static const size_t inputs[] = {4, 2, 2}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  32};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_conv2d_bias_blas_avx512_capabilities(void) {

    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512BW |
                                                 REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
