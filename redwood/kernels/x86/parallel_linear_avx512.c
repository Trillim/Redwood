#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t rows, width, a, b, c, biases;
} Projections;

typedef struct {
    const Projections *p;
    const RedwoodKernelContext *context;
    void *const *out;
    const void *const *in;
    size_t columns[3], panels, panel_width;
} Task;

enum { KR = 256, MB = 192 };

static size_t panel_width(const Projections *p) {
    return p->a % 48 || p->b % 48 || p->c % 48 ? 32 : 48;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Projections *p = parameters;
    const size_t columns[] = {p->a, p->b, p->c};
    if (p->biases > 3 || !p->width || p->width % 16 || p->width > 8192 || p->rows > 8192) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(float);
    for (size_t i = 0; i < 3; ++i) {
        size_t n = columns[i];
        if (!n || n % panel_width(p) || n > 32768) {
            return REDWOOD_ERROR;
        }
        inputs[i + 1] = n * p->width * sizeof(float);
        inputs[i + 4] = i < p->biases ? n * sizeof(float) : inputs[0];
        outputs[i] = n * p->rows * sizeof(float);
    }
    *scratch = 0;
    return REDWOOD_OK;
}

#define VEC __attribute__((target("avx512f,fma")))
VEC static inline __attribute__((always_inline)) RedwoodStatus products(const Task *task, const float *input, const float *weights, float *output, size_t m,
                                  size_t n, size_t k, size_t col, const float *bias, const int nr, const int mr) {
    _Alignas(64) float panel[48 * KR];
    for (size_t start = 0; start < k; start += KR) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t depth = k - start < KR ? k - start : KR;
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
                        if (bias && start + depth == k) {
                            v = _mm512_add_ps(v, _mm512_loadu_ps(bias + col + 16 * j));
                        }
                        _mm512_storeu_ps(out + r * n + 16 * j, v);
                    }
                }
            }
        }
    }
    return REDWOOD_OK;
}

VEC static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Projections *p = t->p;
    size_t row = tile / t->panels * MB;
    size_t col = tile % t->panels * t->panel_width;
    size_t index = 0;
    while (col >= t->columns[index]) {
        col -= t->columns[index++];
    }
    size_t n = t->columns[index];
    size_t rows = p->rows - row < MB ? p->rows - row : MB;
    const float *bias = index < p->biases ? t->in[index + 4] : NULL;
    const float *x = (const float *)t->in[0] + row * p->width;
    const float *weights = t->in[index + 1];
    float *y = (float *)t->out[index] + row * n;
    if (t->panel_width == 48) {
        return products(t, x, weights, y, rows, n, p->width, col, bias, 48, 8);
    }
    return products(t, x, weights, y, rows, n, p->width, col, bias, 32, 12);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_parallel_linear_avx512(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Projections *p = parameters;
    if (!p->rows) {
        return REDWOOD_OK;
    }
    size_t groups = (p->rows + MB - 1) / MB;
    size_t nr = panel_width(p);
    Task task = {p, context, outputs, inputs, {p->a, p->b, p->c}, (p->a + p->b + p->c) / nr, nr};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, task.panels * groups, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_parallel_linear_avx512_rdl(void) {
    return "from redwood.rdl import Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product\n"
           "def pattern(x: Tensor, a: Tensor, b: Tensor, c: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a), Linear(x, b), Linear(x, c)\n"
           "def one_bias(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b), Linear(x, c)\n"
           "def two_biases(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b, bias=bb), Linear(x, c)\n"
           "def biased(x: Tensor, a: Tensor, b: Tensor, c: Tensor, ba: Tensor, bb: Tensor, bc: Tensor) -> tuple[Tensor, ...]:\n"
           "    return Linear(x, a, bias=ba), Linear(x, b, bias=bb), Linear(x, c, bias=bc)\n"
           "operands = ('x', 'a', 'b', 'c')\n"
           "physical_inputs = (*operands, 'x', 'x', 'x')\n"
           "# The matcher permutes sibling projections, so biased outputs can come first.\n"
           "pattern_variants = {one_bias: (*operands, 'ba', 'x', 'x'),\n"
           "                    two_biases: (*operands, 'ba', 'bb', 'x'),\n"
           "                    biased: (*operands, 'ba', 'bb', 'bc')}\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if not x.shape or not x.shape[-1].value or x.shape[-1].value % 16:\n"
           "        raise ValueError('requires aligned input depth')\n"
           "    for v in (*ctx.inputs.values(), *ctx.outputs):\n"
           "        if v.dtype != 'fp32' or (v.strides and v.strides != _contiguous_strides(v.shape)):\n"
           "            raise ValueError('requires contiguous FP32 operands')\n"
           "    params = dict(rows=_product(x.shape[:-1]), width=x.shape[-1], biases=len(ctx.inputs) - 4)\n"
           "    for name, out in zip(('a', 'b', 'c'), ctx.outputs, strict=True):\n"
           "        w = ctx.inputs[name]\n"
           "        if len(w.shape) != 2 or w.shape[1] != x.shape[-1] or not w.shape[0].value or w.shape[0].value % 16:\n"
           "            raise ValueError('requires aligned weights')\n"
           "        if w.shape[0].value > 32768 or out.shape != x.shape[:-1] + w.shape[:1]:\n"
           "            raise ValueError('invalid projection output')\n"
           "        if 'b' + name in ctx.inputs and ctx.inputs['b' + name].shape != w.shape[:1]:\n"
           "            raise ValueError('requires a bias vector per projection')\n"
           "        params[name] = w.shape[0]\n"
           "    widths = [ctx.inputs[name].shape[0].value for name in 'abc']\n"
           "    if not any(all(n % width == 0 for n in widths) for width in (48, 32)):\n"
           "        raise ValueError('requires compatible aligned projections')\n"
           "    k = x.shape[-1].value\n"
           "    if k > 8192 or not 64 <= (params['rows'].maximum or 0) <= 8192:\n"
           "        raise ValueError('requires aligned FP32 input and a blocked projection')\n"
           "    return params\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_parallel_linear_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Projections, rows), NULL},
        {"width", "size_t", offsetof(Projections, width), NULL},
        {"a", "size_t", offsetof(Projections, a), NULL},
        {"b", "size_t", offsetof(Projections, b), NULL},
        {"c", "size_t", offsetof(Projections, c), NULL},
        {"biases", "size_t", offsetof(Projections, biases), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4, 4}, outputs[] = {4, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Projections), REDWOOD_ALIGNOF(Projections), sizeof(fields) / sizeof(fields[0]),
        fields, 7, 3, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_parallel_linear_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F};
    return &caps;
}
