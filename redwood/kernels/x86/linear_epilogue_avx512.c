#include "common.h"
#include <immintrin.h>

enum { ACTIVATION, RESIDUAL, SCALED_RESIDUAL, RELU_FFN };

typedef struct {
    size_t rows, width, channels;
    uint32_t operation;
} Parameters;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *input, *weight, *bias, *residual, *scale;
    float *output;
} Task;

#define VEC __attribute__((target("avx512f,avx2,fma")))

static bool wide(const Parameters *p) {
    return p->rows > 512 && p->width >= 384 && p->channels >= 384 && !(p->channels % 48);
}

VEC static inline void transpose8(const float *weight, size_t stride, float *dest, size_t nr) {
    __m256 a[8], b[8];
    for (size_t i = 0; i < 8; ++i) {
        a[i] = _mm256_loadu_ps(weight + i * stride);
    }
    for (size_t i = 0; i < 8; i += 2) {
        b[i] = _mm256_unpacklo_ps(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_ps(a[i], a[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        a[i] = _mm256_shuffle_ps(b[i], b[i + 2], 0x44);
        a[i + 1] = _mm256_shuffle_ps(b[i], b[i + 2], 0xee);
        a[i + 2] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0x44);
        a[i + 3] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0xee);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_ps(dest + i * nr, _mm256_permute2f128_ps(a[i], a[i + 4], 0x20));
        _mm256_storeu_ps(dest + (i + 4) * nr, _mm256_permute2f128_ps(a[i], a[i + 4], 0x31));
    }
}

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

// Both register tiles use the same workspace. The wider tile reduces input reloads on large projections.
VEC static inline __attribute__((always_inline)) RedwoodStatus products(
    const Task *task, const float *input, const float *weights, float *output, size_t m, size_t n, size_t k,
    size_t col, const float *bias, const float *residual, int nr, int mr, size_t kr
) {
    _Alignas(64) float panel[32 * 384];
    for (size_t start = 0; start < k; start += kr) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t depth = k - start < kr ? k - start : kr;
        if (depth % 16 == 0) {
            for (int c = 0; c < nr; c += 16) {
                for (size_t i = 0; i < depth; i += 16) {
                    __m512 tile[4][4];
#pragma GCC unroll 4
                    for (size_t g = 0; g < 4; ++g) {
                        const float *p = weights + (col + c + 4 * g) * k + start + i;
                        __m512 a = _mm512_loadu_ps(p), b = _mm512_loadu_ps(p + k);
                        __m512 d = _mm512_loadu_ps(p + 2 * k), e = _mm512_loadu_ps(p + 3 * k);
                        __m512 ab0 = _mm512_unpacklo_ps(a, b), ab1 = _mm512_unpackhi_ps(a, b);
                        __m512 de0 = _mm512_unpacklo_ps(d, e), de1 = _mm512_unpackhi_ps(d, e);
                        tile[g][0] = _mm512_shuffle_ps(ab0, de0, 0x44);
                        tile[g][1] = _mm512_shuffle_ps(ab0, de0, 0xee);
                        tile[g][2] = _mm512_shuffle_ps(ab1, de1, 0x44);
                        tile[g][3] = _mm512_shuffle_ps(ab1, de1, 0xee);
                    }
#pragma GCC unroll 4
                    for (size_t t = 0; t < 4; ++t) {
                        __m512 a = _mm512_shuffle_f32x4(tile[0][t], tile[1][t], 0x44);
                        __m512 b = _mm512_shuffle_f32x4(tile[2][t], tile[3][t], 0x44);
                        __m512 d = _mm512_shuffle_f32x4(tile[0][t], tile[1][t], 0xee);
                        __m512 e = _mm512_shuffle_f32x4(tile[2][t], tile[3][t], 0xee);
                        float *out = panel + nr * (i + t) + c;
                        _mm512_storeu_ps(out, _mm512_shuffle_f32x4(a, b, 0x88));
                        _mm512_storeu_ps(out + 4 * nr, _mm512_shuffle_f32x4(a, b, 0xdd));
                        _mm512_storeu_ps(out + 8 * nr, _mm512_shuffle_f32x4(d, e, 0x88));
                        _mm512_storeu_ps(out + 12 * nr, _mm512_shuffle_f32x4(d, e, 0xdd));
                    }
                }
            }
        } else {
            for (size_t i = 0; i < depth; i += 8) {
                for (int c = 0; c < nr; c += 8) {
                    transpose8(weights + (col + c) * k + start + i, k, panel + i * nr + c, nr);
                }
            }
        }
        for (size_t row = 0; row < m; row += mr) {
            size_t count = m - row < (size_t)mr ? m - row : (size_t)mr;
            float *out = output + row * n + col;
            const float *x = input + row * k + start;
            __m512 sum[12][3];
#pragma clang loop unroll(full)
            for (int r = 0; r < mr; r++) {
#pragma clang loop unroll(full)
                for (int j = 0; j < nr / 16; j++) {
                    sum[r][j] =
                        start && (size_t)r < count ? _mm512_loadu_ps(out + r * n + 16 * j) : _mm512_setzero_ps();
                }
            }
            const float *src[12];
#pragma clang loop unroll(full)
            for (int r = 0; r < mr; r++) {
                src[r] = x + ((size_t)r < count ? r : 0) * k;
            }
#pragma clang loop unroll_count(2)
            for (size_t i = 0; i < depth; i++) {
                __m512 w[3];
#pragma clang loop unroll(full)
                for (int j = 0; j < nr / 16; j++) {
                    w[j] = _mm512_load_ps(panel + i * nr + 16 * j);
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < mr; r++) {
                    __m512 a = _mm512_set1_ps(src[r][i]);
#pragma clang loop unroll(full)
                    for (int j = 0; j < nr / 16; j++) {
                        sum[r][j] = _mm512_fmadd_ps(a, w[j], sum[r][j]);
                    }
                }
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < mr; r++) {
                if ((size_t)r < count) {
#pragma clang loop unroll(full)
                    for (int j = 0; j < nr / 16; j++) {
                        __m512 v = sum[r][j];
                        if (start + depth == k) {
                            size_t c = col + 16 * j;
                            if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + c));
                            if (residual) {
                                if (task->p->operation == SCALED_RESIDUAL) {
                                    v = _mm512_mul_ps(v, _mm512_loadu_ps(task->scale + c));
                                }
                                v = _mm512_add_ps(v, _mm512_loadu_ps(residual + (row + r) * n + c));
                            } else {
                                v = bias ? geluv(v) : _mm512_max_ps(_mm512_setzero_ps(), v);
                            }
                        }
                        _mm512_storeu_ps(out + r * n + 16 * j, v);
                    }
                }
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus requirements(const void *params, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = params;
    if (p->operation > RELU_FFN || p->rows > 8192 || !p->channels || p->channels % 32 || p->width % 8 || p->width < 64 ||
        p->width > 4096 || p->channels > SIZE_MAX / 8192 / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    inputs[1] = p->channels * p->width * sizeof(float);
    inputs[2] = p->channels * sizeof(float);
    outputs[0] = p->rows * p->channels * sizeof(float);
    inputs[3] = p->operation ? outputs[0] : inputs[0];
    inputs[4] = inputs[2];
    *scratch = 0;
    if (p->operation == RELU_FFN) {
        if (p->width % 32 || p->channels > 4096) return REDWOOD_ERROR;
        inputs[2] = inputs[1];
        inputs[3] = inputs[4] = inputs[0];
        *scratch = outputs[0];
        outputs[0] = inputs[0];
    }
    return REDWOOD_OK;
}

VEC static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    if (t->context->is_cancelled(t->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = t->p;
    bool large = wide(p);
    size_t nr = large ? 48 : 32, mb = large ? 192 : 384;
    size_t col = (index % (p->channels / nr)) * nr;
    size_t row = index / (p->channels / nr) * mb;
    size_t rows = p->rows - row < mb ? p->rows - row : mb;
    const float *residual = t->residual ? t->residual + row * p->channels : NULL;
    const float *x = t->input + row * p->width;
    float *out = t->output + row * p->channels;
    if (large) {
        return products(t, x, t->weight, out, rows, p->channels, p->width, col, t->bias, residual, 48, 8, 256);
    }
    return products(t, x, t->weight, out, rows, p->channels, p->width, col, t->bias, residual, 32, 12, 384);
}

static RedwoodStatus run(Task *task) {
    const Parameters *p = task->p;
    bool large = wide(p);
    size_t nr = large ? 48 : 32, mb = large ? 192 : 384;
    size_t tiles = ((p->rows + mb - 1) / mb) * (p->channels / nr);
    const RedwoodThreadPool *pool = task->context->thread_pool;
    return pool->run(pool->context, tiles, project, task);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_epilogue_avx512(void *const *outputs, const void *const *inputs,
                                                                void *scratch, const void *parameters,
                                                                const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->rows) {
        return REDWOOD_OK;
    }
    if (p->operation == RELU_FFN) {
        if (!scratch) return REDWOOD_ERROR;
        Task up = {p, context, inputs[0], inputs[1], NULL, NULL, NULL, scratch};
        RedwoodStatus status = run(&up);
        if (status != REDWOOD_OK) return status;
        Parameters back = {p->rows, p->channels, p->width, RESIDUAL};
        Task down = {&back, context, scratch, inputs[2], NULL, inputs[3], NULL, outputs[0]};
        return run(&down);
    }
    const float *residual = p->operation == ACTIVATION ? NULL : inputs[3];
    Task task = {p, context, inputs[0], inputs[1], inputs[2], residual, inputs[4], outputs[0]};
    return run(&task);
}

REDWOOD_KERNEL const char *redwood_x86_linear_epilogue_avx512_rdl(void) {
    return "from redwood.rdl import Add, Gelu, Linear, Matmul, Mul, Permute, Relu, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, approximate: str = 'none') -> tuple[Tensor, ...]:\n"
           "    if approximate != 'none':\n"
           "        raise ValueError('requires erf GELU')\n"
           "    return (Gelu(Linear(x, weight, bias=bias)),)\n"
           "\n"
           "def skip(x: Tensor, weight: Tensor, bias: Tensor, residual: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(residual, Linear(x, weight, bias=bias)),)\n"
           "\n"
           "def skip_bias_first(x: Tensor, weight: Tensor, bias: Tensor, residual: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(residual, Add(bias, Matmul(x, Permute(weight, (1, 0))))),)\n"
           "\n"
           "def scaled(x: Tensor, weight: Tensor, bias: Tensor, residual: Tensor, scale: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(residual, Mul(Linear(x, weight, bias=bias), scale)),)\n"
           "\n"
           "def relu_ffn(x: Tensor, weight: Tensor, down: Tensor, residual: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Add(residual, Linear(Relu(Linear(x, weight)), down)),)\n"
           "\n"
           "physical_inputs = ('x', 'weight', 'bias', 'x', 'bias')\n"
           "pattern_variants = {skip: ('x', 'weight', 'bias', 'residual', 'bias'),\n"
           "                    skip_bias_first: ('x', 'weight', 'bias', 'residual', 'bias'),\n"
           "                    scaled: ('x', 'weight', 'bias', 'residual', 'scale'),\n"
           "                    relu_ffn: ('x', 'weight', 'down', 'residual', 'x')}\n"
           "\n"
           "def bind(c):\n"
           "    x, w = c.inputs['x'], c.inputs['weight']\n"
           "    y = c.outputs[0]\n"
           "    if c.attrs.get('approximate', 'none') != 'none':\n"
           "        raise ValueError('requires erf GELU')\n"
           "    for t in (*c.inputs.values(), y):\n"
           "        if t.dtype != 'fp32' or (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous FP32')\n"
           "    if len(w.shape) != 2 or not x.shape or w.shape[1] != x.shape[-1]:\n"
           "        raise ValueError('invalid projection')\n"
           "    residual = c.inputs.get('residual')\n"
           "    rows = _product(x.shape[:-1])\n"
           "    n, k = (d.value for d in w.shape)\n"
           "    if not n or n < 64 or not k or n % 32 or k % 8 or not 32 <= (rows.maximum or 0) <= 8192 or not 64 <= k <= 4096:\n"
           "        raise ValueError('requires an aligned projection')\n"
           "    if 'down' in c.inputs:\n"
           "        if k % 32 or n > 4096 or c.inputs['down'].shape != w.shape[::-1] or x.shape != residual.shape or y.shape != x.shape:\n"
           "            raise ValueError('requires matched hidden, residual and output dimensions')\n"
           "        return dict(rows=rows, width=k, channels=n, operation=3)\n"
           "    b = c.inputs['bias']\n"
           "    if w.shape[:1] != b.shape or y.shape != (*x.shape[:-1], *b.shape) or (residual is not None and residual.shape != y.shape):\n"
           "        raise ValueError('requires matching bias, skip and projection shapes')\n"
           "    if 'scale' in c.inputs and c.inputs['scale'].shape != b.shape:\n"
           "        raise ValueError('requires channel scales')\n"
           "    op = 2 if 'scale' in c.inputs else int(residual is not None)\n"
           "    return dict(rows=rows, width=k, channels=n, operation=op)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_epilogue_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"operation", "uint32_t", offsetof(Parameters, operation), NULL},
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 5, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_epilogue_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F};
    return &caps;
}
