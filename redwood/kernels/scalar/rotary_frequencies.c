#include "common.h"
#include <math.h>


static inline float redwood_read_float(const void *data, size_t index, uint32_t dtype) {
    RedwoodValue value = redwood_load(data, index, dtype);
    return redwood_float(dtype) ? value.f : (redwood_unsigned(dtype) ? (float)value.u : (float)value.i);
}

typedef struct {
    size_t heads;
    size_t tokens;
    size_t dim;
    size_t rotary_dim;
    size_t rank;
    const size_t *strides;
    size_t position_stride;
    uint32_t position_dtype;
    uint32_t input_dtype;
    uint32_t output_dtype;
    uint32_t interleaved;
    float amplitude;
} RedwoodRotaryParameters;

typedef struct {
    void *output;
    const void *input;
    const void *positions;
    const float *frequencies;
    float *angles;
    const RedwoodRotaryParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodRotaryTask;

static inline RedwoodStatus redwood_rotary_requirements(const void *parameters, size_t *inputs, size_t *outputs,
                                                        size_t *scratch) {
    const RedwoodRotaryParameters *p = (const RedwoodRotaryParameters *)parameters;
    inputs[0] = 0;
    inputs[1] = 0;
    inputs[2] = 0;
    outputs[0] = 0;
    *scratch = 0;
    size_t position_bytes = redwood_itemsize(p->position_dtype);
    if (p->rank != 3 || p->rotary_dim == 0 || p->rotary_dim % 2 != 0 || p->rotary_dim > p->dim || position_bytes == 0 ||
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) || p->interleaved > 1 || p->strides[2] != 1) {
        return REDWOOD_ERROR;
    }
    if (p->heads == 0 || p->tokens == 0) {
        return REDWOOD_OK;
    }
    size_t shape[] = {p->heads, p->tokens, p->dim};
    size_t span;
    if (!redwood_span(3, shape, p->strides, &span) || span > SIZE_MAX / redwood_itemsize(p->input_dtype) ||
        p->heads > SIZE_MAX / p->tokens ||
        p->heads * p->tokens > SIZE_MAX / redwood_itemsize(p->output_dtype) / p->dim ||
        (p->position_stride != 0 && p->tokens - 1 > (SIZE_MAX - 1) / p->position_stride)) {
        return REDWOOD_ERROR;
    }
    size_t positions = (p->tokens - 1) * p->position_stride + 1;
    if (positions > SIZE_MAX / position_bytes) {
        return REDWOOD_ERROR;
    }
    if (p->rotary_dim / 2 > SIZE_MAX / sizeof(float)) return REDWOOD_ERROR;
    inputs[2] = p->rotary_dim / 2 * sizeof(float);
    inputs[0] = span * redwood_itemsize(p->input_dtype);
    inputs[1] = positions * position_bytes;
    outputs[0] = p->heads * p->tokens * p->dim * redwood_itemsize(p->output_dtype);
    if (p->tokens > SIZE_MAX / sizeof(float) / p->rotary_dim) return REDWOOD_ERROR;
    *scratch = p->tokens * p->rotary_dim * sizeof(float);
    return REDWOOD_OK;
}

static void store(const RedwoodRotaryTask *task, size_t index, float result) {
    RedwoodValue value;
    value.f = result;
    redwood_store(task->output, index, task->parameters->output_dtype, value);
}

static inline void redwood_rotate_pair(const RedwoodRotaryTask *task, size_t base, size_t output, const float *angles,
                                       size_t pair) {
    const RedwoodRotaryParameters *p = task->parameters;
    size_t a = p->interleaved ? pair * 2 : pair;
    size_t b = p->interleaved ? a + 1 : pair + p->rotary_dim / 2;
    float cosine = angles[pair], sine = angles[pair + p->rotary_dim / 2];
    float first = redwood_read_float(task->input, base + a * p->strides[2], p->input_dtype);
    float second = redwood_read_float(task->input, base + b * p->strides[2], p->input_dtype);
    store(task, output + a, first * cosine - second * sine);
    store(task, output + b, second * cosine + first * sine);
}

static RedwoodStatus redwood_rotary_task(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const RedwoodRotaryTask *task = opaque;
    const RedwoodRotaryParameters *p = task->parameters;
    size_t head = index % p->heads;
    size_t token = index / p->heads;
    size_t base = head * p->strides[0] + token * p->strides[1];
    size_t output = (token * p->heads + head) * p->dim;
    for (size_t column = p->rotary_dim; column < p->dim; ++column) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        store(task, output + column, redwood_read_float(task->input, base + column, p->input_dtype));
    }
    const float *angles = task->angles + token * p->rotary_dim;
    for (size_t pair = 0; pair < p->rotary_dim / 2; ++pair) {
        if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        redwood_rotate_pair(task, base, output, angles, pair);
    }
    return REDWOOD_OK;
}

static RedwoodStatus prepare_angles(void *opaque, size_t token, size_t worker) {
    (void)worker;
    const RedwoodRotaryTask *task = opaque;
    const RedwoodRotaryParameters *p = task->parameters;
    float position = redwood_read_float(task->positions, token * p->position_stride, p->position_dtype);
    float *angles = task->angles + token * p->rotary_dim;
    size_t pairs = p->rotary_dim / 2;
    for (size_t pair = 0; pair < pairs; ++pair) {
        if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context))
            return REDWOOD_CANCELLED;
        float angle = position * task->frequencies[pair];
        angles[pair] = cosf(angle) * p->amplitude;
        angles[pairs + pair] = sinf(angle) * p->amplitude;
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (parameters == NULL) {
        return output == 0 && input == 0;
    }
    const RedwoodRotaryParameters *p = parameters;
    return output == 0 && input == 0 && p->input_dtype == p->output_dtype && p->strides[2] == 1 &&
           (p->heads <= 1 || p->strides[0] == p->dim) && (p->tokens <= 1 || p->strides[1] == p->heads * p->dim);
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_rotary_frequencies(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodRotaryParameters *p = (const RedwoodRotaryParameters *)parameters;
    if (!p->heads || !p->tokens) return REDWOOD_OK;
    RedwoodRotaryTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context};
    RedwoodStatus status =
        p->tokens == 1 ? prepare_angles(&task, 0, 0)
                       : context->thread_pool->run(context->thread_pool->context, p->tokens, prepare_angles, &task);
    if (status != REDWOOD_OK) return status;
    return context->thread_pool->run(context->thread_pool->context, p->heads * p->tokens,
                                     redwood_rotary_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_rotary_frequencies_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _avx2_rotary, "
           "_contiguous_strides\n"
           "physical_inputs = ('x', 'positions', 'frequencies')\n"
           "def bind(c):\n"
           "    p = _avx2_rotary(c)\n"
           "    f = c.inputs['frequencies']\n"
           "    if f.dtype != 'fp32' or len(f.shape) != 1 or f.maximum_shape[0] "
           "!= c.attrs['dim'] // 2: raise ValueError('Rotary needs one FP32 "
           "frequency per pair')\n"
           "    if (f.strides or _contiguous_strides(f.shape)) != "
           "_contiguous_strides(f.shape): raise ValueError('frequencies must be "
           "contiguous')\n"
           "    del p['frequency_step']\n"
           "    return p\n"
           "def pattern(x: Tensor, positions: Tensor, frequencies: Tensor, *, "
           "dim: int, theta: float = 10000.0, interleaved: bool = False, "
           "amplitude: float = 1.0, dtype: DType = 'fp32') -> tuple[Tensor, "
           "...]:\n"
           "    return (Rotary(x, positions, dim=dim, theta=theta, "
           "frequencies=frequencies, interleaved=interleaved, "
           "amplitude=amplitude, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_rotary_frequencies_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"heads", "size_t", offsetof(RedwoodRotaryParameters, heads), NULL},
        {"tokens", "size_t", offsetof(RedwoodRotaryParameters, tokens), NULL},
        {"dim", "size_t", offsetof(RedwoodRotaryParameters, dim), NULL},
        {"rotary_dim", "size_t", offsetof(RedwoodRotaryParameters, rotary_dim), NULL},
        {"rank", "size_t", offsetof(RedwoodRotaryParameters, rank), NULL},
        {"strides", "size_t", offsetof(RedwoodRotaryParameters, strides), "rank"},
        {"position_stride", "size_t", offsetof(RedwoodRotaryParameters, position_stride), NULL},
        {"position_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, position_dtype), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodRotaryParameters, output_dtype), NULL},
        {"interleaved", "uint32_t", offsetof(RedwoodRotaryParameters, interleaved), NULL},
        {"amplitude", "float", offsetof(RedwoodRotaryParameters, amplitude), NULL}};
    static const size_t inputs[] = {1, 1, 4};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(RedwoodRotaryParameters),
                                                  REDWOOD_ALIGNOF(RedwoodRotaryParameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  redwood_rotary_requirements,
                                                  can_alias,
                                                  inputs,
                                                  outputs,
                                                  REDWOOD_ALIGNOF(float)};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_rotary_frequencies_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_LIBM};
    return &capabilities;
}
