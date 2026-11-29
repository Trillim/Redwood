#include "common.h"
#include <arm_neon.h>
#include <math.h>

#if defined(__APPLE__) && defined(__aarch64__)
/* AArch64 NEON is baseline; the macOS catalog does not read CPU feature flags. */
#define REDWOOD_NEON_REQUIRED UINT64_C(0)
#else
#define REDWOOD_NEON_REQUIRED REDWOOD_CAP_NEON
#endif

typedef struct {
    size_t tokens, heads, dim, rotary_dim;
    float amplitude;
} Parameters;

typedef struct {
    void *output;
    const void *input;
    const void *positions;
    const float *frequencies;
    float *angles;
    const Parameters *parameters;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (p->dim == 0 || p->heads > SIZE_MAX / p->dim) {
        return REDWOOD_ERROR;
    }
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    inputs[2] = 0;
    if (p->rotary_dim == 0 || p->rotary_dim % 2 != 0 || p->rotary_dim > p->dim) {
        return REDWOOD_ERROR;
    }
    if (p->heads == 0 || p->tokens == 0) {
        return REDWOOD_OK;
    }
    if (p->heads > SIZE_MAX / p->tokens ||
        p->heads * p->tokens > SIZE_MAX / sizeof(uint16_t) / p->dim ||
        p->tokens > SIZE_MAX / sizeof(int64_t)) {
        return REDWOOD_ERROR;
    }
    if (p->rotary_dim / 2 > SIZE_MAX / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = p->rotary_dim / 2 * sizeof(float);
    inputs[0] = outputs[0] = p->heads * p->tokens * p->dim * sizeof(uint16_t);
    inputs[1] = p->tokens * sizeof(int64_t);
    if (p->tokens > SIZE_MAX / sizeof(float) / p->rotary_dim) {
        return REDWOOD_ERROR;
    }
    *scratch = p->tokens * p->rotary_dim * sizeof(float);
    return REDWOOD_OK;
}

static inline float32x4_t load4(const void *data, size_t index) {
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline void store4(void *data, size_t index, float32x4_t value) {
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
    uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
    uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    rounded = vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded);
    vst1_u16((uint16_t *)data + index, vmovn_u32(rounded));
}

static inline __attribute__((always_inline)) RedwoodStatus rotate_row(
    const Task *task, size_t head, size_t token
) {
    const Parameters *p = task->parameters;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t base = (token * p->heads + head) * p->dim;
    size_t column = p->rotary_dim;
    for (; p->dim - column >= 4; column += 4) {
        if ((column & 1023) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        store4(task->output, base + column, load4(task->input, base + column));
    }
    for (; column < p->dim; ++column) {
        RedwoodValue value = redwood_load(task->input, base + column, REDWOOD_BF16);
        redwood_store(task->output, base + column, REDWOOD_BF16, value);
    }
    const float *angles = task->angles + token * p->rotary_dim;
    size_t pairs = p->rotary_dim / 2;
    size_t pair = 0;
    for (; pairs - pair >= 4; pair += 4) {
        if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t a = load4(task->input, base + pair);
        float32x4_t b = load4(task->input, base + pair + pairs);
        float32x4_t c = vld1q_f32(angles + pair);
        float32x4_t s = vld1q_f32(angles + pairs + pair);
        float32x4_t first = vfmaq_f32(vnegq_f32(vmulq_f32(b, s)), a, c);
        float32x4_t second = vfmaq_f32(vmulq_f32(a, s), b, c);
        store4(task->output, base + pair, first);
        store4(task->output, base + pair + pairs, second);
    }
    for (; pair < pairs; ++pair) {
        float cosine = angles[pair], sine = angles[pair + pairs];
        size_t a = base + pair, b = a + pairs;
        float first = redwood_load(task->input, a, REDWOOD_BF16).f;
        float second = redwood_load(task->input, b, REDWOOD_BF16).f;
        redwood_store(task->output, a, REDWOOD_BF16, (RedwoodValue){.f = first * cosine - second * sine});
        redwood_store(task->output, b, REDWOOD_BF16, (RedwoodValue){.f = second * cosine + first * sine});
    }
    return REDWOOD_OK;
}

static RedwoodStatus rotate_rows(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->parameters;
    size_t rows = p->heads * p->tokens;
    size_t block = rows >= 128 ? 8 : 1;
    size_t first = tile * block;
    size_t last = rows - first < block ? rows : first + block;
    for (size_t index = first; index < last; ++index) {
        const RedwoodStatus status = rotate_row(task, index % p->heads, index / p->heads);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus prepare_angles(void *opaque, size_t token, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->parameters;
    float position = (float)redwood_load(task->positions, token, REDWOOD_INT64).i;
    float *angles = task->angles + token * p->rotary_dim;
    size_t pairs = p->rotary_dim / 2;
    for (size_t pair = 0; pair < pairs; ++pair) {
        if ((pair & 127) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float angle = position * task->frequencies[pair];
        angles[pair] = cosf(angle) * p->amplitude;
        angles[pairs + pair] = sinf(angle) * p->amplitude;
    }
    return REDWOOD_OK;
}

static RedwoodStatus rotate_token(void *opaque, size_t token, size_t worker) {
    const Task *task = opaque;
    const RedwoodStatus status = prepare_angles(opaque, token, worker);
    if (status != REDWOOD_OK) {
        return status;
    }
    const size_t heads = task->parameters->heads;
    for (size_t head = 0; head < heads; ++head) {
        const RedwoodStatus applied = rotate_row(task, head, token);
        if (applied != REDWOOD_OK) {
            return applied;
        }
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 0 && input == 0;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_bf16_rotary_frequencies(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->heads || !p->tokens) {
        return REDWOOD_OK;
    }
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], scratch, p, context};
    if (p->tokens >= 16 && p->tokens <= 128 && p->heads <= 32 && p->dim <= 256 &&
        p->tokens >= context->thread_pool->worker_count) {
        return context->thread_pool->run(context->thread_pool->context, p->tokens, rotate_token, &task);
    }
    RedwoodStatus status =
        p->tokens == 1 ? prepare_angles(&task, 0, 0)
                       : context->thread_pool->run(context->thread_pool->context, p->tokens, prepare_angles, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    size_t rows = p->heads * p->tokens, block = rows >= 128 ? 8 : 1;
    size_t tiles = rows / block + (rows % block != 0);
    if (p->tokens == 1) {
        for (size_t tile = 0; tile < tiles; ++tile) {
            RedwoodStatus result = rotate_rows(&task, tile, 0);
            if (result != REDWOOD_OK) {
                return result;
            }
        }
        return REDWOOD_OK;
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, rotate_rows, &task);
}

REDWOOD_KERNEL const char *redwood_neon_bf16_rotary_frequencies_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _avx2_rotary, _contiguous_strides\n"
           "from redwood.compiler.passes.infer import _constant_expression\n"
           "physical_inputs = ('x', 'positions', 'frequencies')\n"
           "def bind(c):\n"
           "    x, positions, f = (c.inputs[name] for name in physical_inputs)\n"
           "    output = c.outputs[0]\n"
           "    if x.dtype != 'bf16' or output.dtype != 'bf16' or positions.dtype != 'int64':\n"
           "        raise ValueError('requires BF16 activations and INT64 positions')\n"
           "    if output.shape != x.shape or positions.shape != x.shape[:1]:\n"
           "        raise ValueError('requires one position per token and unchanged activation shape')\n"
           "    for tensor in (x, positions, f, output):\n"
           "        stride = _contiguous_strides(tensor.shape)\n"
           "        if (tensor.strides or stride) != stride:\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    p = _avx2_rotary(c)\n"
           "    if p['interleaved']:\n"
           "        raise ValueError('requires split-half rotary')\n"
           "    if f.dtype != 'fp32' or f.shape != (_constant_expression(c.attrs['dim'] // 2),):\n"
           "        raise ValueError('requires one FP32 frequency per pair')\n"
           "    return {name: p[name] for name in ('tokens', 'heads', 'dim', 'rotary_dim', 'amplitude')}\n"
           "def pattern(x: Tensor, positions: Tensor, frequencies: Tensor, *, "
           "dim: int, theta: float = 10000.0, interleaved: bool = False, "
           "amplitude: float = 1.0, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (Rotary(x, positions, dim=dim, theta=theta, frequencies=frequencies, "
           "interleaved=interleaved, amplitude=amplitude, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_bf16_rotary_frequencies_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"dim", "size_t", offsetof(Parameters, dim), NULL},
        {"rotary_dim", "size_t", offsetof(Parameters, rotary_dim), NULL},
        {"amplitude", "float", offsetof(Parameters, amplitude), NULL},
    };
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_bf16_rotary_frequencies_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_NEON_REQUIRED | REDWOOD_CAP_LIBM};
    return &capabilities;
}
