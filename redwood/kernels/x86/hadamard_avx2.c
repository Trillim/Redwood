#include "common.h"
#include <immintrin.h>

#define REDWOOD_AVX2 __attribute__((target("avx2")))

/* Every butterfly stage is a separate rounded primitive operation. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

typedef struct {
    size_t rows, width, row_stride, storage_rows, storage_columns, block_size;
    float scale;
} Parameters;

typedef struct {
    float *output;
    const void *x, *signs;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!p->block_size || (p->block_size & (p->block_size - 1)) ||
        p->width % p->block_size) {
        return REDWOOD_ERROR;
    }
    if (!p->rows || !p->width) {
        return REDWOOD_OK;
    }
    if (p->width > SIZE_MAX / sizeof(float) ||
        p->rows > SIZE_MAX / sizeof(float) / p->width ||
        p->storage_rows > SIZE_MAX / (p->storage_columns ? p->storage_columns : 1) ||
        (p->row_stride && p->rows - 1 > (SIZE_MAX - p->width) / p->row_stride)) {
        return REDWOOD_ERROR;
    }
    size_t span = (p->rows - 1) * p->row_stride + p->width;
    if (span > SIZE_MAX / sizeof(float) || span > p->storage_rows * p->storage_columns) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[1] = p->width * sizeof(float);
    outputs[0] = p->rows * p->width * sizeof(float);
    return REDWOOD_OK;
}

REDWOOD_AVX2 static bool cancelled(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}


REDWOOD_AVX2 static RedwoodStatus transform(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t blocks = p->width / p->block_size;
    size_t row = index / blocks, column = index % blocks * p->block_size;
    size_t source = row * p->row_stride + column;
    float *y = task->output + row * p->width + column;
    if (cancelled(task)) {
        return REDWOOD_CANCELLED;
    }
    size_t initial = 0;
    for (; p->block_size - initial >= 8; initial += 8) {
        if ((initial & 255) == 0 && cancelled(task)) return REDWOOD_CANCELLED;
        __m256 x = _mm256_loadu_ps((const float *)task->x + source + initial);
        __m256 signs = _mm256_loadu_ps((const float *)task->signs + column + initial);
        // Complete the first three butterfly stages while each block is in registers.
        __m256 v = _mm256_mul_ps(x, signs);
        __m256 swap = _mm256_permute_ps(v, 0xb1);
        v = _mm256_blend_ps(_mm256_add_ps(v, swap), _mm256_sub_ps(swap, v), 0xaa);
        swap = _mm256_permute_ps(v, 0x4e);
        v = _mm256_blend_ps(_mm256_add_ps(v, swap), _mm256_sub_ps(swap, v), 0xcc);
        swap = _mm256_permute2f128_ps(v, v, 0x01);
        v = _mm256_blend_ps(_mm256_add_ps(v, swap), _mm256_sub_ps(swap, v), 0xf0);
        _mm256_storeu_ps(y + initial, v);
    }
    for (size_t lane = initial; lane < p->block_size; ++lane) {
        if ((lane & 255) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        float x = redwood_load(task->x, source + lane, REDWOOD_FP32).f;
        float sign = redwood_load(task->signs, column + lane, REDWOOD_FP32).f;
        y[lane] = x * sign;
    }
    for (size_t half = p->block_size >= 8 ? 8 : 1; half < p->block_size; half *= 2) {
        for (size_t group = 0; group < p->block_size; group += 2 * half) {
            size_t lane = 0;

            for (; half - lane >= 8; lane += 8) {
                if (((group / 2 + lane) & 255) == 0 && cancelled(task)) return REDWOOD_CANCELLED;
                __m256 a = _mm256_loadu_ps(y + group + lane);
                __m256 b = _mm256_loadu_ps(y + group + half + lane);
                _mm256_storeu_ps(y + group + lane, _mm256_add_ps(a,b));
                _mm256_storeu_ps(y + group + half + lane, _mm256_sub_ps(a,b));
            }
            for (; lane < half; ++lane) {
                if (((group / 2 + lane) & 255) == 0 && cancelled(task)) {
                    return REDWOOD_CANCELLED;
                }
                float a = y[group + lane], b = y[group + half + lane];
                y[group + lane] = a + b;
                y[group + half + lane] = a - b;
            }
        }
    }
    size_t lane = 0;

    for (; p->block_size - lane >= 8; lane += 8) {
        if ((lane & 255) == 0 && cancelled(task)) return REDWOOD_CANCELLED;
        _mm256_storeu_ps(y + lane, _mm256_mul_ps(_mm256_loadu_ps(y + lane), _mm256_set1_ps(p->scale)));
    }
    for (; lane < p->block_size; ++lane) {
        if ((lane & 255) == 0 && cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        y[lane] *= p->scale;
    }
    return REDWOOD_OK;
}

REDWOOD_AVX2 REDWOOD_KERNEL RedwoodStatus redwood_x86_hadamard(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->rows || !p->width) {
        return REDWOOD_OK;
    }
    Task task = {outputs[0], inputs[0], inputs[1], p, context};
    size_t count = p->rows * (p->width / p->block_size);
    return count == 1 ? transform(&task, 0, 0) :
        context->thread_pool->run(context->thread_pool->context, count, transform, &task);
}

REDWOOD_KERNEL const char *redwood_x86_hadamard_rdl(void) {
    return "\"\"\"Faithful signed normalized Sylvester transform for kernel replay.\"\"\"\n"
           "from __future__ import annotations\n"
           "import math\n"
           "from redwood.rdl import Add, Constant, Construct, Mul, Reshape, Dim, Stack, Sub, Take, Tensor\n"
           "\n"
           "@Construct\n"
           "def SignedHadamard(x, signs, *, block_size):\n"
           "    if block_size <= 0 or block_size & (block_size - 1):\n"
           "        raise ValueError(\"Hadamard block size must be a positive power of two\")\n"
           "    value = Reshape(Mul(x, signs), (-1, block_size))\n"
           "    half = 1\n"
           "    while half < block_size:\n"
           "        pairs = Reshape(value, (-1, 2, half))\n"
           "        left = Take(pairs, Constant(0), axis=1, rank=3, index_rank=0)\n"
           "        right = Take(pairs, Constant(1), axis=1, rank=3, index_rank=0)\n"
           "        value = Reshape(Stack((Add(left, right), Sub(left, right)), axis=1, rank=2), (-1, block_size))\n"
           "        half *= 2\n"
           "    return Mul(Reshape(value, (Dim(x, 0), Dim(x, 1))), 1.0 / math.sqrt(block_size))\n"
           "\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _storage_shape\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "\n"
           "def bind(context):\n"
           "    x, signs, output = context.inputs['x'], context.inputs['signs'], context.outputs[0]\n"
           "    block = context.attrs.get('block_size')\n"
           "    if not isinstance(block, int) or isinstance(block, bool) or block <= 0 or block & (block - 1):\n"
           "        raise ValueError('Hadamard requires a positive power-of-two block')\n"
           "    if len(x.shape) != 2 or x.dtype != 'fp32' or signs.dtype != 'fp32' or output.dtype != 'fp32' or output.shape != x.shape:\n"
           "        raise ValueError('Hadamard requires matching FP32 activations and output')\n"
           "    if signs.shape != x.shape[-1:]:\n"
           "        raise ValueError('Hadamard requires a full-channel sign vector')\n"
           "    one = _constant_expression(1)\n"
           "    if (signs.strides or (one,)) != (one,):\n"
           "        raise ValueError('Hadamard signs must be contiguous')\n"
           "    rows, width = x.shape\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    if strides[-1] != one and width != one:\n"
           "        raise ValueError('Hadamard requires contiguous channels')\n"
           "    storage_rows, storage_columns = _storage_shape(x)\n"
           "    return {'rows': rows, 'width': width, 'row_stride': strides[0], 'storage_rows': storage_rows, 'storage_columns': storage_columns, 'block_size': block, 'scale': 1.0 / math.sqrt(block)}\n"
           "\n"
           "def pattern(x: Tensor, signs: Tensor, *, block_size: int) -> tuple[Tensor, ...]:\n"
           "    return (SignedHadamard(x, signs, block_size=block_size),)\n";
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    const Parameters *p = parameters;
    return output == 0 && input == 0 &&
        (!p || p->rows <= 1 || p->row_stride == p->width);
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_hadamard_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"row_stride", "size_t", offsetof(Parameters, row_stride), NULL},
        {"storage_rows", "size_t", offsetof(Parameters, storage_rows), NULL},
        {"storage_columns", "size_t", offsetof(Parameters, storage_columns), NULL},
        {"block_size", "size_t", offsetof(Parameters, block_size), NULL},
        {"scale", "float", offsetof(Parameters, scale), NULL},
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 2, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_hadamard_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2};
    return &capabilities;
}
