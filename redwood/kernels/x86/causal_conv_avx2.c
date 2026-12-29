#include "common.h"
#include <immintrin.h>

enum { CHANNEL_TILE = 128 };

typedef struct {
    size_t tokens, channels, taps, token_stride, biased;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *x, *weight, *previous, *bias;
    float *result, *next;
} Task;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    const size_t shape[] = {p->tokens, p->channels}, strides[] = {p->token_stride, 1};
    size_t span;
    if (!p->channels || p->taps != 4 || p->channels % 8 || p->channels > SIZE_MAX / sizeof(float) / p->taps ||
        p->tokens > SIZE_MAX / sizeof(float) / p->channels ||
        !redwood_span(2, shape, strides, &span) || span > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = p->biased ? p->channels * sizeof(float) : 0;
    inputs[0] = span * sizeof(float);
    inputs[1] = p->channels * p->taps * sizeof(float);
    inputs[2] = outputs[1] = p->channels * (p->taps - 1) * sizeof(float);
    outputs[0] = p->tokens * p->channels * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 2;
}

__attribute__((target("avx2,fma")))
static inline __m256 silu(__m256 value) {
    __m256 x = _mm256_or_ps(value, _mm256_set1_ps(-0.0f));
    __m256 e;
    if (_mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_GE_OQ)) != 255) {
        float lanes[8];
        _mm256_storeu_ps(lanes, x);
        for (size_t i = 0; i < 8; ++i) {
            lanes[i] = expf(lanes[i]);
        }
        e = _mm256_loadu_ps(lanes);
    } else {
        /* Split ln(2) keeps the polynomial argument in [-ln(2)/2, ln(2)/2]. */
        __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i power = _mm256_cvttps_epi32(n);
        __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), x);
        r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-6f), r);
        __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(power, _mm256_set1_epi32(127)), 23);
        e = _mm256_mul_ps(p, _mm256_castsi256_ps(bits));
    }
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 numerator = _mm256_blendv_ps(one, e, value);
    return _mm256_mul_ps(value, _mm256_div_ps(numerator, _mm256_add_ps(one, e)));
}

__attribute__((target("avx2,fma")))
static RedwoodStatus convolve(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    size_t first = tile * CHANNEL_TILE;
    size_t end = p->channels - first < CHANNEL_TILE ? p->channels : first + CHANNEL_TILE;
    __m256i taps = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    __m256i history = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    for (size_t c = first; c < end; c += 8) {
        __m256 w[4], h[3];
        for (size_t i = 0; i < 4; ++i) {
            w[i] = _mm256_i32gather_ps(task->weight + 4 * c + i, taps, 4);
        }
        for (size_t i = 0; i < 3; ++i) {
            h[i] = _mm256_i32gather_ps(task->previous + 3 * c + i, history, 4);
        }
        for (size_t t = 0; t < p->tokens; ++t) {
            if ((t & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256 x = _mm256_loadu_ps(task->x + t * p->token_stride + c);
            __m256 sum = _mm256_mul_ps(w[0], h[0]);
            sum = _mm256_fmadd_ps(w[1], h[1], sum);
            sum = _mm256_fmadd_ps(w[2], h[2], sum);
            sum = _mm256_fmadd_ps(w[3], x, sum);
            if (task->bias) sum = _mm256_add_ps(sum, _mm256_loadu_ps(task->bias + c));
            _mm256_storeu_ps(task->result + t * p->channels + c, silu(sum));
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
        }
        for (size_t i = 0; i < 3; ++i) {
            float lanes[8];
            _mm256_storeu_ps(lanes, h[i]);
            for (size_t j = 0; j < 8; ++j) {
                task->next[(c + j) * 3 + i] = lanes[j];
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_causal_conv_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t sizes[4], spans[2], workspace;
    RedwoodStatus status = requirements(p, sizes, spans, &workspace);
    if (status != REDWOOD_OK) {
        return status;
    }
    Task task = {p, context, inputs[0], inputs[1], inputs[2], p->biased ? inputs[3] : NULL, outputs[0], outputs[1]};
    size_t tiles = (p->channels + CHANNEL_TILE - 1) / CHANNEL_TILE;
    const RedwoodThreadPool *pool = context->thread_pool;
    return tiles == 1 ? convolve(&task, 0, 0) : pool->run(pool->context, tiles, convolve, &task);
}

REDWOOD_KERNEL const char *redwood_x86_causal_conv_avx2_rdl(void) {
    return "from redwood.rdl import Add, Concat, Conv, Permute, Silu, Slice, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, weight: Tensor, previous: Tensor, *, kernel: tuple, groups: int):\n"
           "    if len(kernel) != 1 or kernel[0] < 2:\n"
           "        raise ValueError('causal convolution requires history')\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    activated = Silu(Permute(result, (1, 0)))\n"
           "    tail = Slice(sequence, axis=1, start=-(kernel[0] - 1), rank=2)\n"
           "    return activated, tail\n"
           "def biased(x: Tensor, weight: Tensor, previous: Tensor, bias: Tensor, *, kernel: tuple, groups: int):\n"
           "    if len(kernel) != 1 or kernel[0] < 2:\n"
           "        raise ValueError('causal convolution requires history')\n"
           "    x = Slice(x, axis=1, stop=groups, rank=2)\n"
           "    sequence = Concat((previous, Permute(x, (1, 0))), axis=1, rank=2)\n"
           "    result = Conv(sequence, weight, kernel=kernel, groups=groups)\n"
           "    activated = Silu(Add(Permute(result, (1, 0)), bias))\n"
           "    tail = Slice(sequence, axis=1, start=-(kernel[0] - 1), rank=2)\n"
           "    return activated, tail\n"
           "physical_inputs = ('x', 'weight', 'previous', 'weight')\n"
           "pattern_variants = {biased: ('x', 'weight', 'previous', 'bias')}\n"
           "def bind(c):\n"
           "    x, w, previous = (c.inputs[k] for k in ('x', 'weight', 'previous'))\n"
           "    groups, taps = c.attrs['groups'], c.attrs['kernel'][0]\n"
           "    if (taps != 4 or groups % 8 or len(x.shape) != 2 or (x.shape[1].value or 0) < groups or\n"
           "        tuple(d.value for d in w.shape) != (groups, 1, taps) or\n"
           "        tuple(d.value for d in previous.shape) != (groups, taps - 1)):\n"
           "        raise ValueError('expected depthwise weights and matching history')\n"
           "    if 'bias' not in c.inputs and x.shape[1].value != groups:\n"
           "        raise ValueError('expected one filter per channel')\n"
           "    xs = x.strides or _contiguous_strides(x.shape)\n"
           "    if x.dtype != 'fp32' or xs[1].value != 1:\n"
           "        raise ValueError('expected FP32 input with contiguous channels')\n"
           "    if 'bias' in c.inputs and c.inputs['bias'].shape != w.shape[:1]:\n"
           "        raise ValueError('expected one bias per channel')\n"
           "    for v in (w, previous, c.inputs.get('bias', w)):\n"
           "        if v.dtype != 'fp32' or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('expected contiguous FP32 weights and history')\n"
           "    if any(v.dtype != 'fp32' or (v.strides and v.strides != _contiguous_strides(v.shape)) for v in c.outputs):\n"
           "        raise ValueError('expected contiguous FP32 outputs')\n"
           "    return dict(tokens=x.shape[0], channels=groups, taps=taps, token_stride=xs[0], biased=int('bias' in c.inputs))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_causal_conv_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"taps", "size_t", offsetof(Parameters, taps), NULL},
        {"token_stride", "size_t", offsetof(Parameters, token_stride), NULL},
        {"biased", "size_t", offsetof(Parameters, biased), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 4, 2,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_causal_conv_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM};
    return &caps;
}
