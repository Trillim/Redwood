#include "common.h"
#include <math.h>

static inline float redwood_read_float(const void *data, size_t index, uint32_t dtype) {
    RedwoodValue value = redwood_load(data, index, dtype);
    return redwood_float(dtype) ? value.f :
        (redwood_unsigned(dtype) ? (float)value.u : (float)value.i);
}

typedef struct {
    size_t tokens, heads, dim, rotary_dim;
    float frequency_step;
} RedwoodRotaryParameters;

typedef struct {
    void *output;
    const void *input;
    const void *positions;
    const RedwoodRotaryParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodRotaryTask;

static inline RedwoodStatus redwood_rotary_requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodRotaryParameters *p = (const RedwoodRotaryParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    outputs[0] = 0;
    *scratch = 0;
    size_t position_bytes = redwood_itemsize(REDWOOD_INT64);
    if (3 != 3 || p->rotary_dim == 0 || p->rotary_dim % 2 != 0 ||
        p->rotary_dim > p->dim || position_bytes == 0 ||
        !redwood_float(REDWOOD_BF16) || !redwood_float(REDWOOD_BF16) || 0 > 1) {
        return REDWOOD_ERROR;
    }
    if (p->heads == 0 || p->tokens == 0) {
        return REDWOOD_OK;
    }
    size_t shape[] = {p->heads, p->tokens, p->dim};
    if (!p->dim || p->heads > SIZE_MAX / p->dim) return REDWOOD_ERROR;
    size_t strides[] = {p->dim, p->heads * p->dim, 1};
    size_t span;
    if (!redwood_span(3, shape, strides, &span) || span > SIZE_MAX / redwood_itemsize(REDWOOD_BF16) ||
        p->heads > SIZE_MAX / p->tokens || p->heads * p->tokens > SIZE_MAX / redwood_itemsize(REDWOOD_BF16) / p->dim ||
        (1 != 0 && p->tokens - 1 > (SIZE_MAX - 1) / 1)) {
        return REDWOOD_ERROR;
    }
    size_t positions = (p->tokens - 1) * 1 + 1;
    if (positions > SIZE_MAX / position_bytes) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * redwood_itemsize(REDWOOD_BF16);
    inputs[1] = positions * position_bytes;
    outputs[0] = p->heads * p->tokens * p->dim * redwood_itemsize(REDWOOD_BF16);
    return REDWOOD_OK;
}

static void store(const RedwoodRotaryTask *task, size_t index, float result) {
    RedwoodValue value;
    value.f = result;
    redwood_store(task->output, index, REDWOOD_BF16, value);
}

static inline void redwood_rotate_pair(const RedwoodRotaryTask *task, size_t base, size_t output, float position, size_t pair) {
    const RedwoodRotaryParameters *p = task->parameters;
    size_t a = 0 ? pair * 2 : pair;
    size_t b = 0 ? a + 1 : pair + p->rotary_dim / 2;
    float frequency = expf((float)pair * p->frequency_step);
    float angle = position * frequency;
    float cosine = cosf(angle) * 1.0f;
    float sine = sinf(angle) * 1.0f;
    float first = redwood_read_float(task->input, base + a * 1, REDWOOD_BF16);
    float second = redwood_read_float(task->input, base + b * 1, REDWOOD_BF16);
    store(task, output + a, first * cosine - second * sine);
    store(task, output + b, second * cosine + first * sine);
}

static inline RedwoodStatus redwood_rotary_task(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodRotaryTask *task = (const RedwoodRotaryTask *)opaque;
    const RedwoodRotaryParameters *p = task->parameters;
    size_t head = index / p->tokens;
    size_t token = index % p->tokens;
    size_t base = head * p->dim + token * (p->heads * p->dim);
    size_t output = (token * p->heads + head) * p->dim;
    for (size_t column = p->rotary_dim; column < p->dim; ++column) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        store(task, output + column, redwood_read_float(task->input, base + column * 1, REDWOOD_BF16));
    }
    float position = redwood_read_float(task->positions, token * 1, REDWOOD_INT64);
    for (size_t pair = 0; pair < p->rotary_dim / 2; ++pair) {
        if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        redwood_rotate_pair(task, base, output, position, pair);
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_bf16_rotary(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodRotaryParameters *p = (const RedwoodRotaryParameters *)parameters;
    RedwoodRotaryTask task = {outputs[0], inputs[0], inputs[1], p, context};
    return context->thread_pool->run(context->thread_pool->context, p->heads * p->tokens, redwood_rotary_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_bf16_rotary_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _avx2_rotary, _contiguous_strides\n"
           "def bind(c):\n"
           "    x, positions, output = c.inputs['x'], c.inputs['positions'], c.outputs[0]\n"
           "    if x.dtype != 'bf16' or output.dtype != 'bf16' or positions.dtype != 'int64':\n"
           "        raise ValueError('requires BF16 activations and INT64 positions')\n"
           "    if output.shape != x.shape or positions.shape != x.shape[:1]:\n"
           "        raise ValueError('requires one position per token and unchanged activation shape')\n"
           "    for tensor in (x, positions, output):\n"
           "        stride = _contiguous_strides(tensor.shape)\n"
           "        if (tensor.strides or stride) != stride:\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    p = _avx2_rotary(c)\n"
           "    if p['interleaved'] or p['amplitude'] != 1.0:\n"
           "        raise ValueError('requires split-half rotary with unit amplitude')\n"
           "    return {name: p[name] for name in ('tokens', 'heads', 'dim', 'rotary_dim', 'frequency_step')}\n"
           "def pattern(x: Tensor, positions: Tensor, *, dim: int, theta: float = 10000.0, interleaved: bool = False, "
           "amplitude: float = 1.0, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Rotary(x, positions, dim=dim, theta=theta, interleaved=interleaved, amplitude=amplitude, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_bf16_rotary_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(RedwoodRotaryParameters, tokens), NULL},
        {"heads", "size_t", offsetof(RedwoodRotaryParameters, heads), NULL},
        {"dim", "size_t", offsetof(RedwoodRotaryParameters, dim), NULL},
        {"rotary_dim", "size_t", offsetof(RedwoodRotaryParameters, rotary_dim), NULL},
        {"frequency_step", "float", offsetof(RedwoodRotaryParameters, frequency_step), NULL},
    };
    static const size_t inputs[] = {2, 1}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodRotaryParameters), REDWOOD_ALIGNOF(RedwoodRotaryParameters), 5, fields, 2, 1,
        redwood_rotary_requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_bf16_rotary_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
