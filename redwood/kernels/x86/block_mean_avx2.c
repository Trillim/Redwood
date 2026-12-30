#include "common.h"
#include <immintrin.h>

enum { ROWS_PER_TILE = 8 };

typedef struct {
    size_t length, width, block;
    uint32_t dtype;
} Parameters;

typedef struct {
    const void *x;
    float *y;
    size_t rows;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static size_t output_rows(const Parameters *p) {
    return p->length / p->block + (p->length % p->block != 0);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->block || p->block > 256 || !redwood_float(p->dtype)) return REDWOOD_ERROR;
    size_t bytes = redwood_itemsize(p->dtype);
    size_t rows = output_rows(p);
    if (p->width && (p->length > SIZE_MAX / p->width / bytes || rows > SIZE_MAX / p->width / sizeof(float))) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->length * p->width * bytes;
    outputs[0] = rows * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

__attribute__((target("avx2,f16c"))) static inline __m256 load8(const void *x, size_t offset, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) return _mm256_loadu_ps((const float *)x + offset);
    __m128i bits = _mm_loadu_si128((const __m128i *)((const uint16_t *)x + offset));
    if (dtype == REDWOOD_FP16) return _mm256_cvtph_ps(bits);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

__attribute__((target("avx2,f16c"))) static RedwoodStatus compute(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    size_t first = tile * ROWS_PER_TILE;
    size_t end = task->rows - first < ROWS_PER_TILE ? task->rows : first + ROWS_PER_TILE;
    __m256 divisor = _mm256_set1_ps((float)p->block);
    for (size_t row = first; row < end; ++row) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t start = row * p->block;
        size_t remaining = p->length - start;
        float *out = task->y + row * p->width;
        size_t col = 0;
        for (; p->width - col >= 8;) {
            if (col && col % 64 == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t vectors = p->width - col >= 32 ? 4 : 1;
            __m256 sum[4] = {0};
            for (size_t i = 0; i < p->block; ++i) {
                // Repeat the last row to complete a partial block.
                size_t offset = (i < remaining ? start + i : p->length - 1) * p->width + col;
                for (size_t j = 0; j < vectors; ++j) {
                    sum[j] = _mm256_add_ps(sum[j], load8(task->x, offset + 8 * j, p->dtype));
                }
            }
            for (size_t j = 0; j < vectors; ++j) {
                _mm256_storeu_ps(out + col + 8 * j, _mm256_div_ps(sum[j], divisor));
            }
            col += vectors * 8;
        }
        for (; col < p->width; ++col) {
            float sum = 0.0f;
            for (size_t i = 0; i < p->block; ++i) {
                size_t offset = (i < remaining ? start + i : p->length - 1) * p->width + col;
                sum += redwood_load(task->x, offset, p->dtype).f;
            }
            out[col] = sum / (float)p->block;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_block_mean_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t input, output, workspace;
    RedwoodStatus status = requirements(p, &input, &output, &workspace);
    if (status != REDWOOD_OK || !output) {
        return status;
    }
    size_t rows = output_rows(p);
    Task task = {inputs[0], outputs[0], rows, p, context};
    if (rows <= ROWS_PER_TILE) return compute(&task, 0, 0);
    size_t tiles = rows / ROWS_PER_TILE + (rows % ROWS_PER_TILE != 0);
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, tiles, compute, &task);
}

REDWOOD_KERNEL const char *redwood_x86_block_mean_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype\n"
           "def pattern(x: Tensor, *, block: int) -> tuple[Tensor, ...]:\n"
           "    length = Dim(x, 0)\n"
           "    count = FloorDiv(Add(length, block - 1), block)\n"
           "    starts = Mul(Iota(count), block)\n"
           "    ids = Add(Reshape(starts, (-1, 1)), Iota(block))\n"
           "    clamped = Minimum(ids, Sub(length, 1))\n"
           "    rows = Gather(x, indices=Reshape(clamped, (-1, block, 1)))\n"
           "    return (Mean(Cast(rows, 'fp32'), axes=(1,), keepdims=True),)\n"
           "def bind(ctx):\n"
           "    x, y = ctx.inputs['x'], ctx.outputs[0]\n"
           "    block = ctx.attrs['block']\n"
           "    if len(x.shape) != 2 or x.dtype not in ('fp16', 'bf16', 'fp32') or not 1 <= block <= 256:\n"
           "        raise ValueError('requires floating rows and a pooling block of 1 to 256')\n"
           "    if len(y.shape) != 3 or y.dtype != 'fp32' or y.shape[1].value != 1 or y.shape[2] != x.shape[1]:\n"
           "        raise ValueError('requires FP32 output with a singleton pooling axis')\n"
           "    if any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, y)):\n"
           "        raise ValueError('requires contiguous input and output')\n"
           "    return dict(length=x.shape[0], width=x.shape[1], block=block, dtype=_native_dtype(x.dtype))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_block_mean_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"length", "size_t", offsetof(Parameters, length), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"block", "size_t", offsetof(Parameters, block), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL}
    };
    static const size_t inputs[] = {REDWOOD_ALIGNOF(uint16_t)}, outputs[] = {REDWOOD_ALIGNOF(float)};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 1, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_block_mean_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_F16C};
    return &caps;
}
