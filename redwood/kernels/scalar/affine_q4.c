#include "common.h"

typedef struct {
    size_t tokens, routes, experts, n, k, x_routes, x_stride;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    size_t banks = p->experts ? p->experts : 1;
    const size_t shape[] = {p->tokens, p->x_routes, p->k};
    const size_t strides[] = {p->x_stride, p->k, 1};
    size_t span;
    if (!p->k || p->k % 64 || !p->n || !p->routes || (!p->experts && p->routes != 1) ||
        (p->x_routes != 1 && p->x_routes != p->routes) ||
        !redwood_span(3, shape, strides, &span) || span > SIZE_MAX / sizeof(float) ||
        banks > SIZE_MAX / p->n / (p->k / 2) ||
        p->tokens > SIZE_MAX / p->routes / p->n / sizeof(float) ||
        p->tokens > SIZE_MAX / p->routes / sizeof(int64_t)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    inputs[1] = banks * p->n * (p->k / 2);
    inputs[2] = inputs[3] = banks * p->n * (p->k / 64) * sizeof(uint16_t);
    inputs[4] = p->experts ? p->tokens * p->routes * sizeof(int64_t) : inputs[0];
    outputs[0] = p->tokens * p->routes * p->n * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *x;
    const uint32_t *weight;
    const uint16_t *scales, *biases;
    const void *indices;
    float *output;
} Task;

static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = (p->n + 31) / 32;
    size_t item = tile / tiles;
    size_t begin = tile % tiles * 32;
    size_t expert = 0;
    if (p->experts) {
        int64_t index = redwood_load(task->indices, item, REDWOOD_INT64).i;
        if (index < 0 || (uint64_t)index >= p->experts) {
            return REDWOOD_ERROR;
        }
        expert = (size_t)index;
    }
    const float *x = task->x + item / p->routes * p->x_stride + item % p->x_routes * p->k;
    for (size_t col = begin; col < begin + 32 && col < p->n; ++col) {
        size_t row = expert * p->n + col;
        float sum = 0;
        for (size_t i = 0; i < p->k; i += 64) {
            if (i % 4096 == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t group = row * (p->k / 64) + i / 64;
            float scale = redwood_bf16(task->scales[group]);
            float bias = redwood_bf16(task->biases[group]);
            for (size_t j = 0; j < 64; j += 8) {
                uint32_t word = task->weight[group * 8 + j / 8];
                for (size_t bit = 0; bit < 8; ++bit) {
                    sum += x[i + j + bit] * ((word & 15) * scale + bias);
                    word >>= 4;
                }
            }
        }
        task->output[item * p->n + col] = sum;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_affine_q4(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t sizes[5], output, temporary;
    RedwoodStatus status = requirements(p, sizes, &output, &temporary);
    if (status != REDWOOD_OK || !output) {
        return status;
    }
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], outputs[0]};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->tokens * p->routes * ((p->n + 31) / 32), project, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_affine_q4_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def unpack(weight, scales, biases):\n"
           "    powers = Stack(tuple(Constant(16**i) for i in range(8)), rank=0)\n"
           "    codes = Mod(FloorDiv(Reshape(Cast(weight, 'int64'), (-1, 1)), powers), 16)\n"
           "    groups = Reshape(Cast(codes, 'fp32'), (-1, 64))\n"
           "    return Add(Mul(groups, Reshape(Cast(scales, 'fp32'), (-1, 1))),\n"
           "               Reshape(Cast(biases, 'fp32'), (-1, 1)))\n"
           "\n"
           "def pattern(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor):\n"
           "    matrix = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Mul(Dim(weight, 1), 8)))\n"
           "    return (Matmul(x, Permute(matrix, (1, 0))),)\n"
           "\n"
           "def routed(x: Tensor, weight: Tensor, scales: Tensor, biases: Tensor, indices: Tensor):\n"
           "    bank = Reshape(unpack(weight, scales, biases), (Dim(weight, 0), Dim(weight, 1), Mul(Dim(weight, 2), 8)))\n"
           "    selected = Gather(bank, indices=indices)\n"
           "    a = Reshape(x, (Dim(x, 0), Dim(x, 1), 1, Dim(x, 2)))\n"
           "    product = Matmul(a, Permute(selected, (0, 1, 3, 2)))\n"
           "    return (Reshape(product, (Dim(indices, 0), Dim(indices, 1), Dim(weight, 1))),)\n"
           "\n"
           "operands = ('x', 'weight', 'scales', 'biases')\n"
           "physical_inputs = (*operands, 'x')\n"
           "pattern_variants = {routed: (*operands, 'indices')}\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[name] for name in operands)\n"
           "    y, = c.outputs\n"
           "    ids = c.inputs.get('indices')\n"
           "    rank = 2 if ids is None else 3\n"
           "    if len(x.shape) != rank or len(w.shape) != rank or len(s.shape) != rank:\n"
           "        raise ValueError('requires matrices or routed matrices')\n"
           "    if w.dtype != 'uint32' or s.dtype != 'bf16' or b.dtype != 'bf16' or x.dtype != 'fp32' or y.dtype != 'fp32':\n"
           "        raise ValueError('requires uint32 weights, BF16 scales and biases, FP32 activations')\n"
           "    k, n = x.shape[-1], w.shape[-2]\n"
           "    if not k.value or k.value % 64 or not n.value or w.shape[-1].value != k.value // 8:\n"
           "        raise ValueError('requires 64-value groups and fixed feature sizes')\n"
           "    if b.shape != s.shape or s.shape[:-1] != w.shape[:-1] or s.shape[-1].value != k.value // 64:\n"
           "        raise ValueError('invalid affine parameters')\n"
           "    stride = x.strides or _contiguous_strides(x.shape)\n"
           "    if stride[-1].value != 1 or y.shape[0] != x.shape[0] or y.shape[-1] != n:\n"
           "        raise ValueError('requires contiguous activation rows and matching output shape')\n"
           "    for v in (w, s, b, y) if ids is None else (w, s, b, y, x, ids):\n"
           "        if v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    routes, experts, x_routes = 1, 0, 1\n"
           "    if ids is not None:\n"
           "        if ids.dtype != 'int64' or len(ids.shape) != 3 or ids.shape[-1].value != 1 or y.shape[:2] != ids.shape[:2]:\n"
           "            raise ValueError('requires one int64 index per route')\n"
           "        routes, experts, x_routes = ids.shape[1], w.shape[0], x.shape[1]\n"
           "        if not experts.value or not routes.value or x_routes.value not in (1, routes.value):\n"
           "            raise ValueError('requires static expert and route counts')\n"
           "    return dict(tokens=x.shape[0], routes=routes, experts=experts, n=n, k=k, x_routes=x_routes, x_stride=stride[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_affine_q4_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"x_routes", "size_t", offsetof(Parameters, x_routes), NULL},
        {"x_stride", "size_t", offsetof(Parameters, x_stride), NULL}
    };
    static const size_t inputs[] = {4, 4, 2, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 5, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_affine_q4_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
