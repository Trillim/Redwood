#include "common.h"
#include <immintrin.h>

enum { CHANNELS = 32, ROWS = 8 };

typedef struct {
    size_t channels, height, width, size, pixel_stride;
    uint32_t flattened;
} Parameters;
typedef struct {
    const float *x, *w, *bias;
    float *y;
    const Parameters *p;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!p->channels || !p->width || !p->height || p->channels > 4096 || p->width > 1024 || p->height > 1024 ||
        (p->flattened && (p->channels % CHANNELS || p->pixel_stride != p->channels)) ||
        (p->pixel_stride != 1 && p->pixel_stride != p->channels) ||
        (p->size != 3 && p->size != 5 && p->size != 7)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = outputs[0] = p->channels * p->height * p->width * sizeof(float);
    inputs[1] = p->channels * p->size * p->size * sizeof(float);
    inputs[2] = p->channels * sizeof(float);
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma"))) static RedwoodStatus compute(void *opaque, size_t ch, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const size_t k = t->p->size, h = t->p->height, w = t->p->width;
    const size_t stride = t->p->pixel_stride;
    const float *src = t->x + ch * (stride == 1 ? h * w : 1), *filter = t->w + ch * k * k;
    float *dst = t->y + ch * h * w;
    float padded[7][1040];
    for (size_t y = 0; y < h + k - 1; ++y) {
        if (!(y % 8) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float *line = padded[y % k];
        memset(line, 0, (w + k + 6) * sizeof(float));
        if (y >= k / 2 && y - k / 2 < h) {
            const float *row = src + (y - k / 2) * w * stride;
            if (stride == 1) {
                memcpy(line + k / 2, row, w * sizeof(float));
            } else {
                for (size_t x = 0; x < w; ++x) {
                    line[k / 2 + x] = row[x * stride];
                }
            }
        }
        if (y < k - 1) {
            continue;
        }
        const float *rows[7] = {0};
        for (size_t j = 0; j < k; ++j) {
            rows[j] = padded[(y + 1 + j) % k];
        }
        for (size_t x = 0; x < w; x += 8) {

            __m256 sum = _mm256_set1_ps(t->bias[ch]);
            for (size_t j = 0; j < k; ++j) {
                for (size_t i = 0; i < k; ++i) {
                    __m256 input = _mm256_loadu_ps(rows[j] + x + i);
                    sum = _mm256_fmadd_ps(input, _mm256_set1_ps(filter[j * k + i]), sum);
                }
            }
            if (w - x >= 8) {
                _mm256_storeu_ps(dst + x, sum);
            } else {
                memcpy(dst + x, &sum, (w - x) * sizeof(float));
            }
        }
        dst += w;
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma"))) static RedwoodStatus channels_last(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t k = p->size, n = p->channels;
    size_t ch = tile % (n / CHANNELS) * CHANNELS, row = tile / (n / CHANNELS) * ROWS;
    const float padding[CHANNELS] = {0};
    __m256 filters[49][CHANNELS / 8];
    for (size_t i = 0; i < k * k; ++i) {
        for (size_t j = 0; j < CHANNELS; j += 8) {
            float block[8];
            for (size_t c = 0; c < 8; ++c) {
                block[c] = t->w[(ch + j + c) * k * k + i];
            }
            filters[i][j / 8] = _mm256_loadu_ps(block);
        }
    }
    for (size_t y = row; y < row + ROWS && y < p->height; ++y) {
        for (size_t x = 0; x < p->width; ++x) {
            if (!(x % 64) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 sums[CHANNELS / 8];
            for (size_t c = 0; c < CHANNELS; c += 8) {
                sums[c / 8] = _mm256_loadu_ps(t->bias + ch + c);
            }
            for (size_t j = 0; j < k; ++j) {
                size_t iy = y + j - k / 2;
                for (size_t i = 0; i < k; ++i) {
                    size_t ix = x + i - k / 2;
                    const float *input = iy < p->height && ix < p->width
                        ? t->x + (iy * p->width + ix) * n + ch : padding;
                    for (size_t c = 0; c < CHANNELS; c += 8) {
                        sums[c / 8] = _mm256_fmadd_ps(_mm256_loadu_ps(input + c), filters[j * k + i][c / 8], sums[c / 8]);
                    }
                }
            }
            for (size_t c = 0; c < CHANNELS; c += 8) {
                _mm256_storeu_ps(t->y + (y * p->width + x) * n + ch + c, sums[c / 8]);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_conv2d_depthwise_bias_avx2(void *const *outputs,
                                                                    const void *const *inputs, void *scratch,
                                                                    const void *parameters,
                                                                    const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task t = {inputs[0], inputs[1], inputs[2], outputs[0], parameters, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    if (t.p->flattened) {
        size_t tiles = (t.p->channels / CHANNELS) * ((t.p->height + ROWS - 1) / ROWS);
        return pool->run(pool->context, tiles, channels_last, &t);
    }
    return pool->run(pool->context, t.p->channels, compute, &t);
}

REDWOOD_KERNEL const char *redwood_x86_conv2d_depthwise_bias_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    x: Tensor,\n"
           "    weight: Tensor,\n"
           "    bias: Tensor,\n"
           "    *,\n"
           "    kernel: tuple[int, ...],\n"
           "    stride=1,\n"
           "    padding=0,\n"
           "    dilation=1,\n"
           "    groups: int = 1,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return (\n"
           "        Conv(\n"
           "            x,\n"
           "            weight,\n"
           "            bias=bias,\n"
           "            kernel=kernel,\n"
           "            stride=stride,\n"
           "            padding=padding,\n"
           "            dilation=dilation,\n"
           "            groups=groups,\n"
           "        ),\n"
           "    )\n"
           "\n"
           "\n"
           "def flattened(x: Tensor, weight: Tensor, bias: Tensor, *, kernel: tuple[int, ...],\n"
           "              stride=1, padding=0, dilation=1, groups: int = 1) -> tuple[Tensor, ...]:\n"
           "    y, = pattern(x, weight, bias, kernel=kernel, stride=stride, padding=padding, dilation=dilation, groups=groups)\n"
           "    return (Reshape(Permute(y, (1, 2, 0)), (-1,)),)\n"
           "\n"
           "pattern_variants = {flattened: ('x', 'weight', 'bias')}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, b = (c.inputs[name] for name in ('x', 'weight', 'bias'))\n"
           "    for v in (x, w, b, c.outputs[0]):\n"
           "        if (\n"
           "            v.dtype != 'fp32'\n"
           "            or (v is not x and v.strides and v.strides != _contiguous_strides(v.shape))\n"
           "            or any(d.op != 'const' for d in v.shape)\n"
           "        ):\n"
           "            raise ValueError('requires static FP32 and contiguous filter, bias and output')\n"
           "    k = c.attrs['kernel']\n"
           "\n"
           "    def pair(n, d):\n"
           "        a = c.attrs.get(n, d)\n"
           "        return (a, a) if isinstance(a, int) else a\n"
           "\n"
           "    if (\n"
           "        k not in ((3, 3), (5, 5), (7, 7))\n"
           "        or pair('stride', 1) != (1, 1)\n"
           "        or pair('dilation', 1) != (1, 1)\n"
           "        or pair('padding', 0) != (k[0] // 2,) * 2\n"
           "        or len(x.shape) != 3\n"
           "    ):\n"
           "        raise ValueError('requires same-size depthwise convolution')\n"
           "    ch, h, width = (d.value for d in x.shape)\n"
           "    if (\n"
           "        c.attrs.get('groups', 1) != ch\n"
           "        or tuple(d.value for d in w.shape) != (ch, 1, *k)\n"
           "        or b.shape != x.shape[:1]\n"
           "        or ch > 4096\n"
           "        or max(h, width) > 1024\n"
           "    ):\n"
           "        raise ValueError('invalid depthwise shape')\n"
           "    stride = 1\n"
           "    if x.strides and x.strides != _contiguous_strides(x.shape):\n"
           "        sy, sx, sc = _contiguous_strides((*x.shape[1:], x.shape[0]))\n"
           "        if x.strides != (sc, sy, sx):\n"
           "            raise ValueError('requires CHW or HWC storage')\n"
           "        stride = ch\n"
           "    flat = len(c.outputs[0].shape) == 1\n"
           "    if flat:\n"
           "        if stride != ch or ch % 32 or c.outputs[0].shape[0].value != h * width * ch:\n"
           "            raise ValueError('requires channels-last storage in blocks of 32')\n"
           "    elif c.outputs[0].shape != x.shape:\n"
           "        raise ValueError('requires matching output shape')\n"
           "    return dict(channels=ch, height=h, width=width, size=k[0], pixel_stride=stride, flattened=int(flat))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_conv2d_depthwise_bias_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {{"channels", "size_t", offsetof(Parameters, channels), NULL},
                                              {"height", "size_t", offsetof(Parameters, height), NULL},
                                              {"width", "size_t", offsetof(Parameters, width), NULL},
                                              {"size", "size_t", offsetof(Parameters, size), NULL},
                                              {"pixel_stride", "size_t", offsetof(Parameters, pixel_stride), NULL},
                                              {"flattened", "uint32_t", offsetof(Parameters, flattened), NULL}};
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_conv2d_depthwise_bias_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA};
    return &caps;
}
