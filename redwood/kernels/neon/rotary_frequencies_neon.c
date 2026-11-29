#include "common.h"
#include <arm_neon.h>
#include <math.h>

#if defined(__APPLE__) && defined(__aarch64__)
/* AArch64 NEON is baseline; the macOS catalog does not read CPU feature flags. */
#define REDWOOD_NEON_REQUIRED UINT64_C(0)
#else
#define REDWOOD_NEON_REQUIRED REDWOOD_CAP_NEON
#endif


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
        !redwood_float(p->input_dtype) || !redwood_float(p->output_dtype) || p->interleaved > 1 || p->strides == NULL || p->strides[2] != 1) {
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

static inline float32x4_t load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline void store4(void *data, size_t index, uint32_t dtype, float32x4_t value) {
    if (dtype == REDWOOD_FP32) {
        vst1q_f32((float *)data + index, value);
        return;
    }
    if (dtype == REDWOOD_FP16) {
        vst1_u16((uint16_t *)data + index, vreinterpret_u16_f16(vcvt_f16_f32(value)));
        return;
    }
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
    uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
    uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    rounded = vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded);
    vst1_u16((uint16_t *)data + index, vmovn_u32(rounded));
}

static inline __attribute__((always_inline)) RedwoodStatus rotate_row(
    const RedwoodRotaryTask *task, size_t head, size_t token
) {
    const RedwoodRotaryParameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
    size_t base = head * p->strides[0] + token * p->strides[1];
    size_t output = (token * p->heads + head) * p->dim;
    size_t column = p->rotary_dim;
    for (; p->dim - column >= 4; column += 4) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        store4(task->output, output + column, p->output_dtype,
            load4(task->input, base + column, p->input_dtype));
    }
    for (; column < p->dim; ++column) {
        store(task, output + column, redwood_read_float(task->input, base + column, p->input_dtype));
    }
    const float *angles = task->angles + token * p->rotary_dim;
    size_t pairs = p->rotary_dim / 2;
    size_t pair = 0;
    for (; pairs - pair >= 4; pair += 4) {
        if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        float32x4_t a, b;
        if (p->interleaved) {
            float32x4_t low = load4(task->input, base + pair * 2, p->input_dtype);
            float32x4_t high = load4(task->input, base + pair * 2 + 4, p->input_dtype);
            a = vuzp1q_f32(low, high);
            b = vuzp2q_f32(low, high);
        } else {
            a = load4(task->input, base + pair, p->input_dtype);
            b = load4(task->input, base + pair + pairs, p->input_dtype);
        }
        float32x4_t c = vld1q_f32(angles + pair);
        float32x4_t s = vld1q_f32(angles + pairs + pair);
        float32x4_t first = vfmaq_f32(vnegq_f32(vmulq_f32(b, s)), a, c);
        float32x4_t second = vfmaq_f32(vmulq_f32(a, s), b, c);
        if (p->interleaved) {
            store4(task->output, output + pair * 2, p->output_dtype, vzip1q_f32(first, second));
            store4(task->output, output + pair * 2 + 4, p->output_dtype, vzip2q_f32(first, second));
        } else {
            store4(task->output, output + pair, p->output_dtype, first);
            store4(task->output, output + pair + pairs, p->output_dtype, second);
        }
    }
    for (; pair < pairs; ++pair) {
        redwood_rotate_pair(task, base, output, angles, pair);
    }
    return REDWOOD_OK;
}

static RedwoodStatus redwood_rotary_task_neon(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const RedwoodRotaryTask *task = opaque;
    const RedwoodRotaryParameters *p = task->parameters;
    size_t rows = p->heads * p->tokens;
    size_t block = rows >= 128 ? 8 : 1;
    size_t first = tile * block;
    size_t last = rows - first < block ? rows : first + block;
    for (size_t index = first; index < last; ++index) {
        const RedwoodStatus status = rotate_row(task, index % p->heads, index / p->heads);
        if (status != REDWOOD_OK) return status;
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

static RedwoodStatus rotate_token(void *opaque, size_t token, size_t worker) {
    const RedwoodRotaryTask *task = opaque;
    const RedwoodStatus status = prepare_angles(opaque, token, worker);
    if (status != REDWOOD_OK) return status;
    const size_t heads = task->parameters->heads;
    for (size_t head = 0; head < heads; ++head) {
        const RedwoodStatus applied = rotate_row(task, head, token);
        if (applied != REDWOOD_OK) return applied;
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

REDWOOD_KERNEL RedwoodStatus redwood_neon_rotary_frequencies(void *const *outputs, const void *const *inputs,
                                                                 void *scratch, const void *parameters,
                                                                 const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodRotaryParameters *p = (const RedwoodRotaryParameters *)parameters;
    if (!p->heads || !p->tokens) return REDWOOD_OK;
    RedwoodRotaryTask task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context};
    if (p->tokens >= 16 && p->tokens <= 128 && p->heads <= 32 && p->dim <= 256 &&
        p->tokens >= context->thread_pool->worker_count &&
        p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 && !p->interleaved &&
        p->strides[0] == p->dim && p->strides[1] == p->heads * p->dim && p->strides[2] == 1) {
        return context->thread_pool->run(context->thread_pool->context, p->tokens, rotate_token, &task);
    }
    RedwoodStatus status =
        p->tokens == 1 ? prepare_angles(&task, 0, 0)
                       : context->thread_pool->run(context->thread_pool->context, p->tokens, prepare_angles, &task);
    if (status != REDWOOD_OK) return status;
    size_t rows = p->heads * p->tokens, block = rows >= 128 ? 8 : 1;
    size_t tiles = rows / block + (rows % block != 0);
    if (p->tokens == 1) {
        for (size_t tile = 0; tile < tiles; ++tile) {
            RedwoodStatus result = redwood_rotary_task_neon(&task, tile, 0);
            if (result != REDWOOD_OK) return result;
        }
        return REDWOOD_OK;
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, redwood_rotary_task_neon, &task);
}

REDWOOD_KERNEL const char *redwood_neon_rotary_frequencies_rdl(void) {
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

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_rotary_frequencies_parameters(void) {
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
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_rotary_frequencies_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_NEON_REQUIRED | REDWOOD_CAP_LIBM};
    return &capabilities;
}
