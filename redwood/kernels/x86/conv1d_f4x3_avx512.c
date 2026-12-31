#include "common.h"
#include <immintrin.h>

enum { LANES = 10, TILES = 48 };

typedef struct {
    size_t samples, channels, taps, dilation;
    uint32_t skip;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *ctx;
    const float *input, *weight, *bias, *extra;
    float *output, *filters, *workspace;
    size_t lanes;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->channels < 32 || p->channels > 256 || p->channels % 8 || p->taps < 3 || p->taps > 11 || !(p->taps & 1) || p->skip > 1 ||
        p->dilation < 1 || p->dilation > 8 || p->samples > SIZE_MAX / p->channels / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    size_t c = p->channels, width = c * ((p->taps + 2) / 3);
    inputs[0] = outputs[0] = p->samples * c * sizeof(float);
    inputs[1] = p->taps * c * c * sizeof(float);
    inputs[2] = c * sizeof(float);
    inputs[3] = p->skip ? inputs[0] : sizeof(float);
    *scratch = 6 * (width * c + LANES * TILES * (width + c)) * sizeof(float);
    return REDWOOD_OK;
}

// F(4,3) across filter triplets. Each transform coordinate is a single matrix product.
static RedwoodStatus transform(void *opaque, size_t output, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t channels = t->p->channels, outputs = t->p->channels, taps = t->p->taps;
    size_t parts = (taps + 2) / 3, width = channels * parts;
    const float *w = (const float *)t->weight + output * channels * taps;
    if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    for (size_t j = 0; j < parts; ++j) {
        for (size_t i = 0; i < channels; ++i) {
            const float *f = w + i * taps + j * 3;
            float a = f[0], b = j * 3 + 1 < taps ? f[1] : 0, c = j * 3 + 2 < taps ? f[2] : 0;
            float *p = t->filters + output * width + j * channels + i;
            size_t stride = width * outputs;
            p[0] = a * 0.25f;
            p[stride] = -(a + b + c) * (1.0f / 6.0f);
            p[2 * stride] = (-a + b - c) * (1.0f / 6.0f);
            p[3 * stride] = (a + 2 * b + 4 * c) * (1.0f / 24.0f);
            p[4 * stride] = (a - 2 * b + 4 * c) * (1.0f / 24.0f);
            p[5 * stride] = c;
        }
    }
    return REDWOOD_OK;
}

#define VECTOR __attribute__((target("avx512f,fma")))

// Transpose four 4x4 tiles at once, retaining the same lane order through the matrix product.
VECTOR static inline void transpose(__m512 *a, __m512 *b, __m512 *c, __m512 *d) {
    __m512 ab = _mm512_unpacklo_ps(*a, *b), cd = _mm512_unpacklo_ps(*c, *d);
    __m512 ef = _mm512_unpackhi_ps(*a, *b), gh = _mm512_unpackhi_ps(*c, *d);
    *a = _mm512_shuffle_ps(ab, cd, 0x44);
    *b = _mm512_shuffle_ps(ab, cd, 0xee);
    *c = _mm512_shuffle_ps(ef, gh, 0x44);
    *d = _mm512_shuffle_ps(ef, gh, 0xee);
}

VECTOR static inline void forward16(const float *x, float *p, size_t stride) {
    __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    __m512 c = _mm512_loadu_ps(x + 32), d = _mm512_loadu_ps(x + 48);
    transpose(&a, &b, &c, &d);
    __m512i next = _mm512_setr_epi32(4,5,6,7,8,9,10,11,12,13,14,15,1,2,3,0);
    __m512 e = _mm512_mask_mov_ps(_mm512_permutexvar_ps(next, a), 0x8000, _mm512_set1_ps(x[64]));
    __m512 f = _mm512_mask_mov_ps(_mm512_permutexvar_ps(next, b), 0x8000, _mm512_set1_ps(x[65]));
    _mm512_storeu_ps(p, 4 * a - 5 * c + e);
    _mm512_storeu_ps(p + stride, (d + e) - 4 * (b + c));
    _mm512_storeu_ps(p + 2 * stride, (e - d) + 4 * (b - c));
    _mm512_storeu_ps(p + 3 * stride, (e - c) + 2 * (d - b));
    _mm512_storeu_ps(p + 4 * stride, (e - c) - 2 * (d - b));
    _mm512_storeu_ps(p + 5 * stride, 4 * b - 5 * d + f);
}

VECTOR static inline void inverse16(const float *p, size_t stride, float bias, float *dst) {
    __m512 a = _mm512_loadu_ps(p + stride), b = _mm512_loadu_ps(p + 2 * stride);
    __m512 c = _mm512_loadu_ps(p + 3 * stride), d = _mm512_loadu_ps(p + 4 * stride);
    __m512 v = a + b, w = a - b, r = c + d, z = c - d;
    __m512 u0 = _mm512_loadu_ps(p) + v + r + bias;
    __m512 u1 = w + 2 * z + bias;
    __m512 u2 = v + 4 * r + bias;
    __m512 u3 = w + 8 * z + _mm512_loadu_ps(p + 5 * stride) + bias;
    transpose(&u0, &u1, &u2, &u3);
    _mm512_storeu_ps(dst, u0);
    _mm512_storeu_ps(dst + 16, u1);
    _mm512_storeu_ps(dst + 32, u2);
    _mm512_storeu_ps(dst + 48, u3);
}

static inline void forward(const float *x, float *p, size_t stride) {
    __m128 a = _mm_loadu_ps(x), b = _mm_loadu_ps(x + 4);
    __m128 c = _mm_loadu_ps(x + 8), d = _mm_loadu_ps(x + 12);
    _MM_TRANSPOSE4_PS(a, b, c, d);
    __m128 tail = _mm_set_ps(0, 0, x[17], x[16]);
    __m128 e = __builtin_shufflevector(a, tail, 1, 2, 3, 4);
    __m128 f = __builtin_shufflevector(b, tail, 1, 2, 3, 5);
    _mm_storeu_ps(p, 4 * a - 5 * c + e);
    _mm_storeu_ps(p + stride, (d + e) - 4 * (b + c));
    _mm_storeu_ps(p + 2 * stride, (e - d) + 4 * (b - c));
    _mm_storeu_ps(p + 3 * stride, (e - c) + 2 * (d - b));
    _mm_storeu_ps(p + 4 * stride, (e - c) - 2 * (d - b));
    _mm_storeu_ps(p + 5 * stride, 4 * b - 5 * d + f);
}

static inline void inverse(const float *p, size_t stride, float bias, float *dst) {
    __m128 a = _mm_loadu_ps(p + stride), b = _mm_loadu_ps(p + 2 * stride);
    __m128 c = _mm_loadu_ps(p + 3 * stride), d = _mm_loadu_ps(p + 4 * stride);
    __m128 v = a + b, w = a - b, r = c + d, z = c - d;
    __m128 u0 = _mm_loadu_ps(p) + v + r + bias;
    __m128 u1 = w + 2 * z + bias;
    __m128 u2 = v + 4 * r + bias;
    __m128 u3 = w + 8 * z + _mm_loadu_ps(p + 5 * stride) + bias;
    _MM_TRANSPOSE4_PS(u0, u1, u2, u3);
    _mm_storeu_ps(dst, u0);
    _mm_storeu_ps(dst + 4, u1);
    _mm_storeu_ps(dst + 8, u2);
    _mm_storeu_ps(dst + 12, u3);
}

// One 8x48 register tile spans the temporal panel, including any padded tail.
__attribute__((target("avx512f,fma")))
static void multiply(const float *weight, const float *input, float *output, size_t c, size_t count, size_t width) {
    enum { MR = 8, WR = 3 };
    for (size_t col = 0; col < count; col += WR * 16) {
        __mmask16 valid[WR];
        for (size_t v = 0; v < WR; ++v) {
            size_t offset = col + 16 * v;
            valid[v] = count <= offset ? 0 : count - offset >= 16 ? 0xffff : (1u << (count - offset)) - 1;
        }
        for (size_t row = 0; row < c; row += MR) {
            __m512 acc[MR][WR] = {0};
            for (size_t k = 0; k < width; k++) {
                __m512 in[WR];
#pragma clang loop unroll(full)
                for (int v = 0; v < WR; ++v) {
                    in[v] = _mm512_maskz_loadu_ps(valid[v], input + k * TILES + col + 16 * v);
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < MR; ++r) {
                    __m512 w = _mm512_set1_ps(weight[(row + r) * width + k]);
#pragma clang loop unroll(full)
                    for (int v = 0; v < WR; ++v) {
                        acc[r][v] = _mm512_fmadd_ps(in[v], w, acc[r][v]);
                    }
                }
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < MR; ++r) {
#pragma clang loop unroll(full)
                for (int v = 0; v < WR; ++v) {
                    _mm512_storeu_ps(output + (row + r) * TILES + col + 16 * v, acc[r][v]);
                }
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static RedwoodStatus blocks(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t c = p->channels, parts = (p->taps + 2) / 3, width = c * parts;
    size_t n = p->samples, d = p->dilation, pad = d * (p->taps / 2);
    size_t phases = (TILES / d) & ~(size_t)3;
    size_t step = 4 * phases * d;
    float *a = t->workspace + lane * (width + c) * TILES * 6;
    float *b = a + 6 * width * TILES;
    for (size_t start = lane * step; start < n; start += step * t->lanes) {
        size_t end = n - start < step ? n - start : step;
        size_t group = ((end + 16 * d - 1) / (16 * d)) * 4;
        size_t count = group * d;
        for (size_t i = 0; i < c; ++i) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const float *src = t->input + i * n;
            for (size_t r = 0; r < d; ++r) {
                float buf[4 * TILES + 12];
                size_t first = start + r - pad;
                size_t extent = 4 * group + 3 * parts - 1;
                const float *x;
                if (d == 1 && first < n && extent <= n - first) {
                    x = src + first;
                } else {
                    for (size_t k = 0; k < extent; ++k) {
                        size_t pos = first + k * d;
                        buf[k] = pos < n ? src[pos] : 0;
                    }
                    x = buf;
                }
                for (size_t j = 0; j < parts; ++j) {
                    float *target = a + (j * c + i) * TILES + r * group;
                    size_t k = 0;
                    for (; k + 16 <= group; k += 16) {
                        forward16(x + 4 * k + 3 * j, target + k, width * TILES);
                    }
                    for (; k < group; k += 4) {
                        forward(x + 4 * k + 3 * j, target + k, width * TILES);
                    }
                }
            }
        }
        for (size_t j = 0; j < 6; ++j) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            multiply(t->filters + j * c * width, a + j * width * TILES, b + j * c * TILES, c, count, width);
        }
        for (size_t i = 0; i < c; ++i) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float block[4 * TILES], phase[4 * TILES];
            for (size_t r = 0; r < d; ++r) {
                const float *src = b + i * TILES + r * group;
                size_t k = 0;
                for (; k + 16 <= group; k += 16) {
                    inverse16(src + k, c * TILES, t->bias[i], (d == 1 ? block : phase) + 4 * k);
                }
                for (; k < group; k += 4) {
                    inverse(src + k, c * TILES, t->bias[i], (d == 1 ? block : phase) + 4 * k);
                }
                if (d > 1) {
                    for (size_t k = 0; k < group * 4; ++k) {
                        block[r + k * d] = phase[k];
                    }
                }
            }
            size_t offset = i * n + start;
            float *dst = t->output + offset;
            if (p->skip) {
                const float *extra = t->extra + offset;
                for (size_t k = 0; k < end; ++k) {
                    dst[k] = extra[k] + block[k];
                }
            } else {
                float slope = t->extra[0];
                for (size_t k = 0; k < end; ++k) {
                    float x = block[k], y = x * slope;
                    dst[k] = x >= y ? x : y;
                }
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_conv1d_f4x3_avx512(void *const *outputs, const void *const *inputs, void *scratch,
                                                         const void *parameters, const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->samples) {
        return REDWOOD_OK;
    }
    size_t c = p->channels, width = c * ((p->taps + 2) / 3);
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t lanes = pool->worker_count < LANES ? pool->worker_count : LANES;
    Task task = {p,          context,   inputs[0],
                 inputs[1],  inputs[2], inputs[3],
                 outputs[0], scratch,   (float *)scratch + 6 * c * width,
                 lanes};
    RedwoodStatus status = pool->run(pool->context, c, transform, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    return pool->run(pool->context, lanes, blocks, &task);
}

REDWOOD_KERNEL const char *redwood_x86_conv1d_f4x3_avx512_rdl(void) {
    return "from redwood.rdl import Add, Conv, Maximum, Mul, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, slope: Tensor, *,\n"
           "            kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1) -> tuple[Tensor, ...]:\n"
           "    y = Conv(x, weight, bias=bias, kernel=kernel, stride=stride, padding=padding, dilation=dilation, groups=groups)\n"
           "    return (Maximum(y, Mul(y, slope)),)\n"
           "\n"
           "def skip(x: Tensor, weight: Tensor, bias: Tensor, residual: Tensor, *,\n"
           "         kernel: tuple[int, ...], stride=1, padding=0, dilation=1, groups: int=1) -> tuple[Tensor, ...]:\n"
           "    y = Conv(x, weight, bias=bias, kernel=kernel, stride=stride, padding=padding, dilation=dilation, groups=groups)\n"
           "    return (Add(residual, y),)\n"
           "\n"
           "pattern_variants = {skip: ('x','weight','bias','residual')}\n"
           "\n"
           "def bind(c):\n"
           "    def axis(key, default):\n"
           "        v = c.attrs.get(key, default)\n"
           "        return v[0] if isinstance(v, tuple) and len(v) == 1 else v\n"
           "    x, w, b = (c.inputs[k] for k in ('x','weight','bias'))\n"
           "    y = c.outputs[0]\n"
           "    if len(x.shape) != 2 or len(w.shape) != 3 or c.attrs.get('groups', 1) != 1 or axis('stride', 1) != 1:\n"
           "        raise ValueError('requires unit stride dense temporal convolution')\n"
           "    k, d = axis('kernel',3), axis('dilation',1)\n"
           "    if k not in (3,5,7,9,11) or not 1 <= d <= 8 or axis('padding',0) != d * (k//2):\n"
           "        raise ValueError('requires centered odd-length filters')\n"
           "    if w.shape[:2] != (x.shape[0],x.shape[0]) or w.shape[2].value != k or b.shape != x.shape[:1]:\n"
           "        raise ValueError('requires equal input and output channels')\n"
           "    channels = x.shape[0].value\n"
           "    if not channels or channels % 8 or not 32 <= channels <= 256 or (x.shape[1].maximum or 0) < 512:\n"
           "        raise ValueError('requires a long channel sequence')\n"
           "    residual = c.inputs.get('residual')\n"
           "    if (residual is not None and residual.shape != y.shape) or (residual is None and c.inputs['slope'].shape):\n"
           "        raise ValueError('requires a scalar slope or matching residual')\n"
           "    for t in (*c.inputs.values(), y):\n"
           "        if t.dtype != 'fp32' or (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous FP32')\n"
           "    return dict(samples=x.shape[1], channels=channels, taps=k, dilation=d, skip=int(residual is not None))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_conv1d_f4x3_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"samples", "size_t", offsetof(Parameters, samples), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"taps", "size_t", offsetof(Parameters, taps), NULL},
        {"dilation", "size_t", offsetof(Parameters, dilation), NULL},
        {"skip", "uint32_t", offsetof(Parameters, skip), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 4, 1, requirements, NULL, inputs, outputs, 64};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_conv1d_f4x3_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_FMA};
    return &caps;
}
