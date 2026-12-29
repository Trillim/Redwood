#include "common.h"
#include <immintrin.h>

typedef struct {
    size_t rows, columns, width;
} Parameters;

typedef struct {
    const float *input, *weight;
    float *output;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!p->rows) return REDWOOD_OK;
    if (p->rows != 1 || !p->columns || p->columns % 4 || !p->width || p->width % 32 ||
        p->columns > SIZE_MAX / sizeof(float) / p->width) return REDWOOD_ERROR;
    inputs[0] = p->width * sizeof(float);
    inputs[1] = p->columns * inputs[0];
    outputs[0] = p->columns * sizeof(float);
    return REDWOOD_OK;
}

enum { TILE = 32, GROUP = 4 };

__attribute__((target("fma,avx512f")))
static RedwoodStatus project(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t first = tile * TILE;
    size_t end = p->columns - first < TILE ? p->columns : first + TILE;
    for (size_t j = first; j < end; j += GROUP) {
        const float *w = t->weight + j * p->width;
        __m512 sums[GROUP][2] = {0};
        for (size_t k = 0; k < p->width; k += 32) {
            if (!(k % 8192) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            for (size_t z = 0; z < 2; ++z) {
                __m512 x = _mm512_loadu_ps(t->input + k + z * 16);
                for (size_t i = 0; i < GROUP; ++i) {
                    __m512 b = _mm512_loadu_ps(w + i * p->width + k + z * 16);
                    sums[i][z] = _mm512_fmadd_ps(x, b, sums[i][z]);
                }
            }
        }
        for (size_t i = 0; i < GROUP; ++i) {
            t->output[j + i] = _mm512_reduce_add_ps(_mm512_add_ps(sums[i][0], sums[i][1]));
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_decode_fp32_avx512(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[2], bytes, workspace;
    RedwoodStatus status = requirements(p, sizes, &bytes, &workspace);
    if (status != REDWOOD_OK || !bytes) return status;
    Task task = {inputs[0], inputs[1], outputs[0], p, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, (p->columns + TILE - 1) / TILE, project, &task);
}

REDWOOD_KERNEL const char *redwood_x86_decode_fp32_avx512_rdl(void) {
    return "from redwood.rdl import Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n"
           "def bind(context):\n"
           "    x, w, y = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if any(t.dtype != 'fp32' for t in (x, w, y)):\n"
           "        raise ValueError('requires FP32 activations, weights and output')\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous output')\n"
           "    for t in (x, w):\n"
           "        if (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape) or _storage_shape(t) != t.shape:\n"
           "            raise ValueError('requires contiguous complete operands')\n"
           "    n, k = (dim.value for dim in w.shape)\n"
           "    if len(x.shape) != 2 or x.maximum_shape[0] != 1 or n is None or k is None:\n"
           "        raise ValueError('requires one input row and fixed weights')\n"
           "    if n < 64 or n % 4 or k < 64 or k % 32:\n"
           "        raise ValueError('requires aligned projections')\n"
           "    p = _linear(context)\n"
           "    return dict(rows=p['m'], columns=p['n'], width=p['k'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_decode_fp32_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {REDWOOD_ALIGNOF(float), REDWOOD_ALIGNOF(float)};
    static const size_t outputs[] = {REDWOOD_ALIGNOF(float)};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 2, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_decode_fp32_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F
    };
    return &caps;
}
