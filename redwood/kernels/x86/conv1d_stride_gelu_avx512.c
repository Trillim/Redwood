#include "common.h"
#include <immintrin.h>

enum { TILE = 48, CHANNELS = 256, ROWS = 8 };
typedef struct {
    size_t samples, inputs, outputs, taps;
} Parameters;
typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *input, *weight, *bias;
    float *output;
} Task;

static size_t frames(const Parameters *p) {
    return p->samples >= p->taps ? (p->samples - p->taps) / 2 + 1 : 0;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->taps < 2 || p->taps > 3 || !p->inputs || p->inputs > 8192 || !p->outputs ||
        p->outputs > 8192 || p->outputs % ROWS || p->samples > SIZE_MAX / 8192 / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->samples * p->inputs * sizeof(float);
    inputs[1] = p->inputs * p->outputs * p->taps * sizeof(float);
    inputs[2] = p->outputs * sizeof(float);
    outputs[0] = frames(p) * p->outputs * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

#define VEC __attribute__((target("avx512f,fma")))
VEC static inline __m512 geluv(__m512 x) {
    // Approximate erfc(z) as the inverse sixteenth power of a polynomial.
    __m512 z = _mm512_mul_ps(_mm512_abs_ps(x), _mm512_set1_ps(0.7071067811865476f));
    z = _mm512_min_ps(_mm512_set1_ps(6.0f), z);
    __m512 a = _mm512_set1_ps(0.0000430638f);
    a = _mm512_fmadd_ps(a, z, _mm512_set1_ps(0.0002765672f));
    a = _mm512_fmadd_ps(a, z, _mm512_set1_ps(0.0001520143f));
    a = _mm512_fmadd_ps(a, z, _mm512_set1_ps(0.0092705272f));
    a = _mm512_fmadd_ps(a, z, _mm512_set1_ps(0.0422820123f));
    a = _mm512_fmadd_ps(a, z, _mm512_set1_ps(0.0705230784f));
    __m512 one = _mm512_set1_ps(1.0f);
    a = _mm512_div_ps(one, _mm512_fmadd_ps(a, z, one));
    a = _mm512_mul_ps(a, a);
    a = _mm512_mul_ps(a, a);
    a = _mm512_mul_ps(a, a);
    a = _mm512_mul_ps(a, a);
    // Match the rounded FP32 erf in GELU, including its saturated negative tail.
    __m512 erf = _mm512_sub_ps(one, a);
    __m512 t = _mm512_mul_ps(_mm512_set1_ps(0.5f), _mm512_sub_ps(one, erf));
    __mmask16 pos = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GE_OQ);
    return _mm512_mul_ps(x, _mm512_mask_sub_ps(t, pos, one, t));
}

// Deinterleave independent windows once per channel block, then share across output filters.
VEC static void windows(float *panel, const float *input, size_t samples, size_t channels, size_t taps, size_t count) {
    const __m512i even = _mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    const __m512i odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    for (size_t i = 0; i < channels; ++i) {
        const float *x = input + i * samples;
        float *dst = panel + i * taps * TILE;
        if (count < TILE) {
            for (size_t t = 0; t < taps; ++t) {
                for (size_t j = 0; j < TILE; ++j) {
                    dst[t * TILE + j] = j < count ? x[j * 2 + t] : 0;
                }
            }
            continue;
        }
        for (size_t j = 0; j < TILE; j += 16) {
            __m512 a = _mm512_loadu_ps(x + 2 * j);
            __m512 b = _mm512_loadu_ps(x + 2 * j + 16);
            _mm512_store_ps(dst + j, _mm512_permutex2var_ps(a, even, b));
            _mm512_store_ps(dst + TILE + j, _mm512_permutex2var_ps(a, odd, b));
            if (taps == 3) {
                __m512 c = _mm512_loadu_ps(x + 2 * j + 1);
                __m512 d = _mm512_loadu_ps(x + 2 * j + 17);
                _mm512_store_ps(dst + 2 * TILE + j, _mm512_permutex2var_ps(c, odd, d));
            }
        }
    }
}

VEC static __attribute__((noinline)) void block(float *tmp, const float *weights, const float *panel,
                                                size_t rows, size_t width, size_t depth, bool add) {
    for (size_t row = 0; row < rows; row += ROWS) {
        __m512 sums[ROWS][TILE / 16];
        float *out = tmp + row * TILE;
#pragma clang loop unroll(full)
        for (int i = 0; i < ROWS; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TILE / 16; ++j) {
                sums[i][j] = add ? _mm512_load_ps(out + i * TILE + j * 16) : _mm512_setzero_ps();
            }
        }
        for (size_t k = 0; k < depth; ++k) {
            __m512 x[TILE / 16];
#pragma clang loop unroll(full)
            for (int j = 0; j < TILE / 16; ++j) {
                x[j] = _mm512_load_ps(panel + k * TILE + j * 16);
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < ROWS; ++i) {
                __m512 w = _mm512_set1_ps(weights[(row + i) * width + k]);
#pragma clang loop unroll(full)
                for (int j = 0; j < TILE / 16; ++j) {
                    sums[i][j] = _mm512_fmadd_ps(w, x[j], sums[i][j]);
                }
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < ROWS; ++i) {
#pragma clang loop unroll(full)
            for (int j = 0; j < TILE / 16; ++j) {
                _mm512_store_ps(out + i * TILE + j * 16, sums[i][j]);
            }
        }
    }
}

VEC static RedwoodStatus tile(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const size_t n = frames(p), width = p->inputs * p->taps;
    size_t first = index * TILE, count = n - first < TILE ? n - first : TILE;
    _Alignas(64) float panel[CHANNELS * 3 * TILE];
    __mmask16 mask[TILE / 16];
    for (size_t j = 0; j < TILE; j += 16) {
        mask[j / 16] = count <= j ? 0 : count - j >= 16 ? 0xffff : (1u << (count - j)) - 1;
    }
    enum { BLOCK = 512 };
    _Alignas(64) float tmp[BLOCK * TILE];
    for (size_t first_row = 0; first_row < p->outputs; first_row += BLOCK) {
        size_t rows = p->outputs - first_row < BLOCK ? p->outputs - first_row : BLOCK;
        for (size_t start = 0; start < p->inputs; start += CHANNELS) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t size = p->inputs - start < CHANNELS ? p->inputs - start : CHANNELS;
            windows(panel, task->input + start * p->samples + 2 * first, p->samples, size, p->taps, count);
            const float *weights = task->weight + first_row * width + start * p->taps;
            block(tmp, weights, panel, rows, width, p->taps * size, start != 0);
        }
        for (size_t row = 0; row < rows; ++row) {
            float *out = task->output + (first_row + row) * n + first;
            for (size_t j = 0; j < count; j += 16) {
                __m512 y = _mm512_load_ps(tmp + row * TILE + j);
                y = geluv(_mm512_add_ps(y, _mm512_set1_ps(task->bias[first_row + row])));
                _mm512_mask_storeu_ps(out + j, mask[j / 16], y);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_conv1d_stride_gelu_avx512(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t n = frames(parameters);
    if (!n) {
        return REDWOOD_OK;
    }
    Task task = {parameters, context, inputs[0], inputs[1], inputs[2], outputs[0]};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, (n + TILE - 1) / TILE, tile, &task);
}

REDWOOD_KERNEL const char *redwood_x86_conv1d_stride_gelu_avx512_rdl(void) {
    return "from redwood.rdl import Conv, Gelu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, kernel: tuple[int, ...]=(3,),\n"
           "            stride=2, padding=0, dilation=1, groups: int=1) -> tuple[Tensor, ...]:\n"
           "    y = Conv(x, weight, bias=bias, kernel=kernel, stride=stride, padding=padding, dilation=dilation, groups=groups)\n"
           "    return (Gelu(y),)\n"
           "\n"
           "def bind(c):\n"
           "    def axis(key, default):\n"
           "        v = c.attrs.get(key, default)\n"
           "        return v[0] if isinstance(v, tuple) and len(v) == 1 else v\n"
           "    x, w, b = (c.inputs[k] for k in ('x','weight','bias'))\n"
           "    if len(x.shape) != 2 or len(w.shape) != 3 or c.attrs.get('groups',1) != 1 or axis('stride',1) != 2:\n"
           "        raise ValueError('requires dense temporal convolution with stride two')\n"
           "    k = axis('kernel',3)\n"
           "    if k not in (2,3) or axis('dilation',1) != 1 or axis('padding',0) or c.attrs.get('approximate','none') != 'none':\n"
           "        raise ValueError('requires valid two- or three-tap convolution and erf GELU')\n"
           "    if w.shape[1] != x.shape[0] or w.shape[2].value != k or b.shape != w.shape[:1]:\n"
           "        raise ValueError('mismatched convolution')\n"
           "    o, i = w.shape[0].value, w.shape[1].value\n"
           "    if not o or not i or o % 8 or max(i,o) > 8192:\n"
           "        raise ValueError('requires aligned static channels')\n"
           "    for t in (*c.inputs.values(), c.outputs[0]):\n"
           "        if t.dtype != 'fp32' or (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous FP32')\n"
           "    return dict(samples=x.shape[1], inputs=i, outputs=o, taps=k)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_conv1d_stride_gelu_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"samples", "size_t", offsetof(Parameters, samples), NULL},
        {"inputs", "size_t", offsetof(Parameters, inputs), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"taps", "size_t", offsetof(Parameters, taps), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_conv1d_stride_gelu_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_FMA};
    return &caps;
}
