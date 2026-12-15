#include "common.h"
#include <arm_neon.h>

#if defined(__apple_build_version__) && __clang_major__ <= 17
/* Apple's older assembly printer drops operands on optional ARM instructions. */
__asm__(
    ".irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
    ".set redwood_asm_v\\reg,\\reg\n"
    ".endr\n"
);
#define DOTPROD
static inline int32x4_t dot_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    __asm__(".inst 0x4e809400 | redwood_asm_%0 | (redwood_asm_%1 << 5) | (redwood_asm_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
#else
/* Assembly is rebuilt with baseline flags after function target attributes vanish. */
__asm__(".arch_extension dotprod");
#if defined(__clang__)
#define DOTPROD __attribute__((target("dotprod")))
#else
#define DOTPROD __attribute__((target("+dotprod")))
#endif
DOTPROD static inline int32x4_t dot_product(int32x4_t sum, int8x16_t a, int8x16_t b) {
    return vdotq_s32(sum, a, b);
}
#endif

typedef struct {
    size_t tokens, width, outputs;
    uint32_t output_dtype;
} Parameters;

typedef struct {
    void *output;
    const int8_t *input, *weight;
    const float *scales;
    const Parameters *p;
    size_t columns;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    size_t bytes = redwood_itemsize(p->output_dtype);
    if (!redwood_float(p->output_dtype) || !p->width || p->width % 32 || p->outputs % 32 || p->width > INT32_MAX / (128 * 128) ||
        p->width > SIZE_MAX - 2 || p->outputs > SIZE_MAX / (p->width + 2) ||
        p->tokens > SIZE_MAX / p->width || p->tokens > SIZE_MAX / sizeof(float) ||
        (p->outputs && p->tokens > SIZE_MAX / bytes / p->outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->outputs * (p->width + 2);
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * bytes;
    return REDWOOD_OK;
}

static inline __attribute__((always_inline)) void store(const Task *task, size_t row, size_t column, int32_t sum) {
    uint16_t bits;
    memcpy(&bits, (const uint8_t *)task->weight + task->p->outputs * task->p->width + column * 2, sizeof(bits));
    RedwoodValue value = {.f = (float)sum * (redwood_bf16(bits) * (1.0f / task->scales[row]))};
    size_t index = row * task->p->outputs + column;
    if (task->p->output_dtype == REDWOOD_FP32) {
        memcpy((uint8_t *)task->output + index * 4, &value.f, sizeof(value.f));
    } else {
        uint16_t encoded = task->p->output_dtype == REDWOOD_BF16 ?
            redwood_to_bf16(value.f) : redwood_to_fp16(value.f);
        memcpy((uint8_t *)task->output + index * 2, &encoded, sizeof(encoded));
    }
}

DOTPROD static RedwoodStatus project_decode(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t first = tile * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    for (size_t column = first; column < end; column += 16) {
        const int8_t *w = task->weight + (column / 32) * 32 * p->width + (column % 32) * 32;
        int32x4_t sums[16] = {0};
        for (size_t k = 0; k < p->width; k += 32) {
            if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            int8x16_t a = vld1q_s8(task->input + k);
            int8x16_t b = vld1q_s8(task->input + k + 16);
            for (size_t c = 0; c < 16; ++c) {
                const int8_t *weight = w + (k / 32) * 1024 + c * 32;
                sums[c] = dot_product(sums[c], a, vld1q_s8(weight));
                sums[c] = dot_product(sums[c], b, vld1q_s8(weight + 16));
            }
        }
        for (size_t c = 0; c < 16; ++c) {
            store(task, 0, column + c, vaddvq_s32(sums[c]));
        }
    }
    return REDWOOD_OK;
}

DOTPROD static RedwoodStatus project_dotprod(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = (p->outputs + task->columns - 1) / task->columns;
    size_t row = tile / tiles * 4;
    size_t rows = p->tokens - row < 4 ? p->tokens - row : 4;
    size_t first = tile % tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    const int8_t *x0 = task->input + row * p->width;
    const int8_t *x1 = rows > 1 ? x0 + p->width : x0;
    const int8_t *x2 = rows > 2 ? x1 + p->width : x0;
    const int8_t *x3 = rows > 3 ? x2 + p->width : x0;
    for (size_t column = first; column < end; column += 4) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t count = end - column < 4 ? end - column : 4;
        const int8_t *w0 = task->weight + (column / 32) * 32 * p->width + (column % 32) * 32;
        const int8_t *w1 = count > 1 ? w0 + 32 : w0;
        const int8_t *w2 = count > 2 ? w1 + 32 : w0;
        const int8_t *w3 = count > 3 ? w2 + 32 : w0;
        int32x4_t s00 = vdupq_n_s32(0), s01 = vdupq_n_s32(0), s02 = vdupq_n_s32(0), s03 = vdupq_n_s32(0);
        int32x4_t s10 = vdupq_n_s32(0), s11 = vdupq_n_s32(0), s12 = vdupq_n_s32(0), s13 = vdupq_n_s32(0);
        int32x4_t s20 = vdupq_n_s32(0), s21 = vdupq_n_s32(0), s22 = vdupq_n_s32(0), s23 = vdupq_n_s32(0);
        int32x4_t s30 = vdupq_n_s32(0), s31 = vdupq_n_s32(0), s32 = vdupq_n_s32(0), s33 = vdupq_n_s32(0);
        size_t k = 0;
        for (; k + 16 <= p->width; k += 16) {
            if ((k & 4095) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            int8x16_t b0 = vld1q_s8(w0 + (k / 32) * 1024 + k % 32);
            int8x16_t b1 = vld1q_s8(w1 + (k / 32) * 1024 + k % 32);
            int8x16_t b2 = vld1q_s8(w2 + (k / 32) * 1024 + k % 32);
            int8x16_t b3 = vld1q_s8(w3 + (k / 32) * 1024 + k % 32);
            int8x16_t a0 = vld1q_s8(x0 + k);
            s00 = dot_product(s00, a0, b0);
            s01 = dot_product(s01, a0, b1);
            s02 = dot_product(s02, a0, b2);
            s03 = dot_product(s03, a0, b3);
            if (rows > 1) {
                int8x16_t a1 = vld1q_s8(x1 + k);
                s10 = dot_product(s10, a1, b0);
                s11 = dot_product(s11, a1, b1);
                s12 = dot_product(s12, a1, b2);
                s13 = dot_product(s13, a1, b3);
            }
            if (rows > 2) {
                int8x16_t a2 = vld1q_s8(x2 + k);
                s20 = dot_product(s20, a2, b0);
                s21 = dot_product(s21, a2, b1);
                s22 = dot_product(s22, a2, b2);
                s23 = dot_product(s23, a2, b3);
            }
            if (rows > 3) {
                int8x16_t a3 = vld1q_s8(x3 + k);
                s30 = dot_product(s30, a3, b0);
                s31 = dot_product(s31, a3, b1);
                s32 = dot_product(s32, a3, b2);
                s33 = dot_product(s33, a3, b3);
            }
        }
        if (count > 0) {
            int32_t sum = vaddvq_s32(s00);
            for (size_t j = k; j < p->width; ++j) {
                sum += (int32_t)x0[j] * w0[(j / 32) * 1024 + j % 32];
            }
            store(task, row + 0, column + 0, sum);
        }
        if (count > 1) {
            int32_t sum = vaddvq_s32(s01);
            for (size_t j = k; j < p->width; ++j) {
                sum += (int32_t)x0[j] * w1[(j / 32) * 1024 + j % 32];
            }
            store(task, row + 0, column + 1, sum);
        }
        if (count > 2) {
            int32_t sum = vaddvq_s32(s02);
            for (size_t j = k; j < p->width; ++j) {
                sum += (int32_t)x0[j] * w2[(j / 32) * 1024 + j % 32];
            }
            store(task, row + 0, column + 2, sum);
        }
        if (count > 3) {
            int32_t sum = vaddvq_s32(s03);
            for (size_t j = k; j < p->width; ++j) {
                sum += (int32_t)x0[j] * w3[(j / 32) * 1024 + j % 32];
            }
            store(task, row + 0, column + 3, sum);
        }
        if (rows > 1) {
            if (count > 0) {
                int32_t sum = vaddvq_s32(s10);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x1[j] * w0[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 1, column + 0, sum);
            }
            if (count > 1) {
                int32_t sum = vaddvq_s32(s11);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x1[j] * w1[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 1, column + 1, sum);
            }
            if (count > 2) {
                int32_t sum = vaddvq_s32(s12);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x1[j] * w2[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 1, column + 2, sum);
            }
            if (count > 3) {
                int32_t sum = vaddvq_s32(s13);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x1[j] * w3[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 1, column + 3, sum);
            }
        }
        if (rows > 2) {
            if (count > 0) {
                int32_t sum = vaddvq_s32(s20);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x2[j] * w0[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 2, column + 0, sum);
            }
            if (count > 1) {
                int32_t sum = vaddvq_s32(s21);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x2[j] * w1[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 2, column + 1, sum);
            }
            if (count > 2) {
                int32_t sum = vaddvq_s32(s22);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x2[j] * w2[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 2, column + 2, sum);
            }
            if (count > 3) {
                int32_t sum = vaddvq_s32(s23);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x2[j] * w3[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 2, column + 3, sum);
            }
        }
        if (rows > 3) {
            if (count > 0) {
                int32_t sum = vaddvq_s32(s30);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x3[j] * w0[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 3, column + 0, sum);
            }
            if (count > 1) {
                int32_t sum = vaddvq_s32(s31);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x3[j] * w1[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 3, column + 1, sum);
            }
            if (count > 2) {
                int32_t sum = vaddvq_s32(s32);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x3[j] * w2[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 3, column + 2, sum);
            }
            if (count > 3) {
                int32_t sum = vaddvq_s32(s33);
                for (size_t j = k; j < p->width; ++j) {
                    sum += (int32_t)x3[j] * w3[(j / 32) * 1024 + j % 32];
                }
                store(task, row + 3, column + 3, sum);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_row_int8_blocked_dotprod(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    size_t workers = context->thread_pool->worker_count;
    if (!workers) {
        return REDWOOD_ERROR;
    }
    size_t columns = p->outputs / workers;
    columns = columns / 32 * 32;
    if (columns < 32) {
        columns = 32;
    }
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, columns, context};
    size_t row_tile = 4;
    size_t tiles = p->outputs / columns + (p->outputs % columns != 0);
    RedwoodTask project = p->tokens == 1 ? project_decode : project_dotprod;
    size_t rows = p->tokens / row_tile + (p->tokens % row_tile != 0);
    if (p->width <= 65536 / (p->tokens * p->outputs)) {
        task.columns = p->outputs;
        for (size_t tile = 0; tile < rows; ++tile) {
            RedwoodStatus status = project(&task, tile, 0);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return REDWOOD_OK;
    }
    return context->thread_pool->run(context->thread_pool->context, rows * tiles, project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_row_int8_blocked_dotprod_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _row_int8_blocked as _bind, _storage_shape\n"
           "def bind(context):\n"
           "    weight = context.inputs['weight']\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('projection requires a complete packed weight matrix')\n"
           "    return _bind(context)\n"
           "packings = {'weight': 'row_int8_block32'}\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_row_int8_blocked_dotprod_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL}
    };
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 3, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_row_int8_blocked_dotprod_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_DOTPROD
    };
    return &capabilities;
}
