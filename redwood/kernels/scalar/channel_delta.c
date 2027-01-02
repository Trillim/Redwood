#include "common.h"

typedef struct {
    unsigned int rows, heads, keys, values;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || !p->values || p->values > 512 || p->values % 4 ||
        (p->keys != 32 && p->keys != 64 && p->keys != 128 && p->keys != 256) ||
        p->heads > UINT32_MAX / p->keys / p->values ||
        p->rows > UINT32_MAX / p->heads / p->keys || p->rows > UINT32_MAX / p->heads / p->values)
        return REDWOOD_ERROR;
    size_t tokens = p->rows * p->heads;
    inputs[0] = inputs[1] = inputs[4] = tokens * p->keys * sizeof(float);
    inputs[2] = outputs[2] = tokens * p->values * sizeof(float);
    inputs[3] = tokens * sizeof(float);
    inputs[5] = outputs[1] = p->heads * p->keys * p->values * sizeof(float);
    outputs[0] = sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 5;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *q, *k, *v, *beta, *decay, *initial;
    float *state, *output;
} Task;

static RedwoodStatus update_head(void *opaque, size_t head, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodKernelContext *context = task->context;
    size_t offset = head * p->keys * p->values;
    float *state = task->state + offset;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (task->initial != task->state) {
        memcpy(state, task->initial + offset, p->keys * p->values * sizeof(float));
    }
    for (size_t row = 0; row < p->rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t token = row * p->heads + head;
        const float *q = task->q + token * p->keys;
        const float *k = task->k + token * p->keys;
        const float *v = task->v + token * p->values;
        float *out = task->output + token * p->values;
        float delta[512] = {0};
        float qq = 0, kk = 0;
        for (size_t i = 0; i < p->keys; ++i) {
            float *memory = state + i * p->values;
            float decay = expf(task->decay[token * p->keys + i]);
            qq += q[i] * q[i];
            kk += k[i] * k[i];
            for (size_t j = 0; j < p->values; ++j) {
                memory[j] *= decay;
                delta[j] += k[i] * memory[j];
            }
        }
        float ks = 1.0f / sqrtf(kk + 1e-6f);
        float qs = 1.0f / sqrtf(qq + 1e-6f) / sqrtf((float)p->keys);
        for (size_t j = 0; j < p->values; ++j) {
            delta[j] = (v[j] - delta[j] * ks) * task->beta[token] * ks;
            out[j] = 0;
        }
        for (size_t i = 0; i < p->keys; ++i) {
            float *memory = state + i * p->values;
            for (size_t j = 0; j < p->values; ++j) {
                memory[j] += k[i] * delta[j];
                out[j] += q[i] * memory[j];
            }
        }
        for (size_t j = 0; j < p->values; ++j) out[j] *= qs;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_channel_delta(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[6], result[3], temporary;
    RedwoodStatus status = requirements(p, sizes, result, &temporary);
    if (status != REDWOOD_OK) return status;
    *(int64_t *)outputs[0] = p->rows;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], outputs[1], outputs[2]};
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, p->heads, update_head, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_channel_delta_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "physical_inputs = ('q', 'k', 'v', 'beta', 'log_decay', 'initial.1')\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k, v, beta, decay, memory = (ctx.inputs[name] for name in physical_inputs)\n"
           "    counter, state, output = ctx.outputs\n"
           "    rows, heads, keys = q.shape\n"
           "    values = v.shape[2]\n"
           "    if (k.shape != q.shape or decay.shape != q.shape or v.shape != (rows, heads, values) or\n"
           "        beta.shape != (rows, heads) or memory.shape != (heads, keys, values) or\n"
           "        state.shape != memory.shape or output.shape != v.shape or counter.shape or counter.dtype != 'int64'):\n"
           "        raise ValueError('incompatible channel delta shapes')\n"
           "    if keys.value not in (32, 64, 128, 256) or not values.value or values.value > 512 or values.value % 4:\n"
           "        raise ValueError('unsupported channel delta tile')\n"
           "    for x in (q, k, v, beta, decay, memory, state, output):\n"
           "        if x.dtype != 'fp32' or x.strides != _contiguous_strides(x.shape):\n"
           "            raise ValueError('expected contiguous FP32 recurrence tensors')\n"
           "    return dict(rows=rows, heads=heads, keys=keys, values=values)\n"
           "\n"
           "def pattern(initial: tuple, v: Tensor, q: Tensor, k: Tensor, beta: Tensor, log_decay: Tensor) -> tuple[Tensor, ...]:\n"
           "    queries = Div(L2Norm(q), Sqrt(Dim(q, -1)))\n"
           "    keys = L2Norm(k)\n"
           "    def step(carry):\n"
           "        index, memory, result = carry\n"
           "        qt = Take(queries, index, rank=3, index_rank=0)\n"
           "        kt = Take(keys, index, rank=3, index_rank=0)\n"
           "        vt = Take(v, index, rank=3, index_rank=0)\n"
           "        bt = Take(beta, index, rank=2, index_rank=0)\n"
           "        gt = Take(log_decay, index, rank=3, index_rank=0)\n"
           "        memory = Mul(memory, Reshape(Exp(gt), (Dim(gt, 0), Dim(gt, 1), 1)))\n"
           "        key = Reshape(kt, (Dim(kt, 0), Dim(kt, 1), 1))\n"
           "        residual = Sub(vt, Sum(Mul(memory, key), axes=(-2,)))\n"
           "        update = Mul(residual, Reshape(bt, (-1, 1)))\n"
           "        memory = Add(memory, Mul(key, Reshape(update, (Dim(update, 0), 1, Dim(update, 1)))))\n"
           "        token = Sum(Mul(memory, Reshape(qt, (Dim(qt, 0), Dim(qt, 1), 1))), axes=(-2,))\n"
           "        result = Scatter(result, indices=Reshape(index, (1,)), values=token)\n"
           "        return Add(index, 1), memory, result\n"
           "    return While((Constant(0), initial[1], initial[2]),\n"
           "                 condition=lambda s: Compare(s[0], Dim(v, 0), predicate='lt'), body=step)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_channel_delta_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {FIELD(rows), FIELD(heads), FIELD(keys), FIELD(values)};
#undef FIELD
    static const size_t inputs[] = {4, 4, 4, 4, 4, 4}, outputs[] = {8, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 6, 3, requirements, can_alias, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_channel_delta_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
