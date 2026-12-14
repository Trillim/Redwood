#include "common.h"
#include <immintrin.h>
#include <math.h>

/* Keep the multiplication and addition rounding of the unfused loop. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

enum { TILE = 32, LANES = 8, MAX_TILE_KEYS = 128, PREFETCH_KEYS = 32 };

typedef struct {
    size_t rows, heads, keys, values;
    uint32_t decay_dtype;
} Parameters;

typedef struct {
    const float *q, *k, *v, *beta;
    const void *log_decay;
    const float *initial;
    float *state, *output;
    const Parameters *parameters;
    const RedwoodKernelContext *context;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!redwood_float(p->decay_dtype) || !p->heads || !p->keys || !p->values || p->values % TILE ||
        p->heads > SIZE_MAX / sizeof(float) / p->keys / p->values) {
        return REDWOOD_ERROR;
    }
    size_t head_bytes = p->heads * sizeof(float);
    if (p->rows > SIZE_MAX / head_bytes / p->keys ||
        p->rows > SIZE_MAX / head_bytes / p->values) {
        return REDWOOD_ERROR;
    }
    size_t scalar_bytes = p->rows * head_bytes;
    inputs[0] = inputs[1] = scalar_bytes * p->keys;
    inputs[2] = outputs[2] = scalar_bytes * p->values;
    inputs[3] = scalar_bytes;
    inputs[4] = scalar_bytes / sizeof(float) * redwood_itemsize(p->decay_dtype);
    inputs[5] = outputs[1] = head_bytes * p->keys * p->values;
    outputs[0] = sizeof(int64_t);
    *scratch = 0;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    return output == 1 && input == 5;
}

static float decay_value(const Task *task, size_t element) {
    uint32_t dtype = task->parameters->decay_dtype;
    float value = expf(redwood_load(task->log_decay, element, dtype).f);
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    return value;
}

static inline __attribute__((always_inline, target("avx2"))) RedwoodStatus recurrence(
    const Task *task, size_t index, float *packed, bool single_row
) {
    const Parameters *p = task->parameters;
    const RedwoodKernelContext *context = task->context;
    size_t rows = single_row ? 1 : p->rows;
    bool bounded_keys = single_row || packed != NULL;
    size_t tiles = p->values / TILE;
    size_t head = index / tiles;
    size_t column = index % tiles * TILE;
    size_t state_offset = head * p->keys * p->values + column;
    float *state = task->state + state_offset;
    const float *source = task->initial + state_offset;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!rows) {
        if (state == source) {
            return context->is_cancelled(context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
        }
        for (size_t i = 0; i < p->keys; ++i) {
            if (i && (i & 127) == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            memcpy(state + i * p->values, source + i * p->values, TILE * sizeof(float));
        }
        return REDWOOD_OK;
    }

    float *working = packed ? packed : state;
    size_t working_stride = packed ? TILE : p->values;
    size_t source_stride = p->values;
    for (size_t row = 0; row < rows; ++row) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        bool final_row = row + 1 == rows;
        float *target = final_row ? state : working;
        size_t target_stride = final_row ? p->values : working_stride;
        size_t element = row * p->heads + head;
        const float *query = task->q + element * p->keys;
        const float *key = task->k + element * p->keys;
        const float *value = task->v + element * p->values + column;
        __m256 decay = _mm256_set1_ps(decay_value(task, element));
        __m256 predicted[TILE / LANES] = {0}, update[TILE / LANES];
        for (size_t i = 0; i < p->keys; ++i) {
            if (!bounded_keys && i && (i & 127) == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const float *input = source + i * source_stride;
            if (single_row && i + PREFETCH_KEYS < p->keys) {
                _mm_prefetch((const char *)(input + PREFETCH_KEYS * source_stride), _MM_HINT_T0);
                _mm_prefetch((const char *)(input + PREFETCH_KEYS * source_stride + 16), _MM_HINT_T0);
            }
            float *destination = working + i * working_stride;
            __m256 k = _mm256_set1_ps(key[i]);
            for (size_t lane = 0; lane < TILE / LANES; ++lane) {
                size_t offset = lane * LANES;
                __m256 memory = _mm256_mul_ps(_mm256_loadu_ps(input + offset), decay);
                /* Decode recomputes the decay to avoid writing an intermediate state. */
                if (!single_row) {
                    _mm256_storeu_ps(destination + offset, memory);
                }
                predicted[lane] = _mm256_add_ps(predicted[lane], _mm256_mul_ps(memory, k));
            }
        }
        __m256 result[TILE / LANES] = {0};
        for (size_t lane = 0; lane < TILE / LANES; ++lane) {
            __m256 residual = _mm256_sub_ps(_mm256_loadu_ps(value + lane * LANES), predicted[lane]);
            update[lane] = _mm256_mul_ps(residual, _mm256_set1_ps(task->beta[element]));
        }
        for (size_t i = 0; i < p->keys; ++i) {
            if (!bounded_keys && i && (i & 127) == 0 && context->is_cancelled(context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const float *input = single_row ? source + i * source_stride : working + i * working_stride;
            float *destination = target + i * target_stride;
            __m256 k = _mm256_set1_ps(key[i]), q = _mm256_set1_ps(query[i]);
            for (size_t lane = 0; lane < TILE / LANES; ++lane) {
                size_t offset = lane * LANES;
                __m256 memory = _mm256_loadu_ps(input + offset);
                if (single_row) {
                    memory = _mm256_mul_ps(memory, decay);
                }
                memory = _mm256_add_ps(memory, _mm256_mul_ps(k, update[lane]));
                _mm256_storeu_ps(destination + offset, memory);
                result[lane] = _mm256_add_ps(result[lane], _mm256_mul_ps(memory, q));
            }
        }
        float *output = task->output + element * p->values + column;
        for (size_t lane = 0; lane < TILE / LANES; ++lane) {
            _mm256_storeu_ps(output + lane * LANES, result[lane]);
        }
        source = working;
        source_stride = working_stride;
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2")))
static RedwoodStatus recurrence_strided(void *opaque, size_t index, size_t worker) {
    (void)worker;
    return recurrence(opaque, index, NULL, false);
}

__attribute__((target("avx2")))
static RedwoodStatus recurrence_packed(void *opaque, size_t index, size_t worker) {
    (void)worker;
    /* Keep both per-token passes in a dense, cache-resident tile. */
    _Alignas(128) float packed[MAX_TILE_KEYS * TILE];
    return recurrence(opaque, index, packed, false);
}

__attribute__((target("avx2")))
static RedwoodStatus recurrence_decode(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    /* Keep a head on one core, with four AVX2 vectors per tile to avoid register spills. */
    size_t tiles = task->parameters->values / TILE;
    for (size_t i = 0; i < tiles; ++i) {
        RedwoodStatus status = recurrence(task, index * tiles + i, NULL, true);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_gated_delta_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    Task task = {
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        outputs[1], outputs[2], p, context
    };
    size_t tiles = p->heads * (p->values / TILE);
    RedwoodTask compute = recurrence_strided;
    if (p->rows == 1 && p->keys <= MAX_TILE_KEYS && p->heads >= context->thread_pool->worker_count) {
        tiles = p->heads;
        compute = recurrence_decode;
    } else if (p->rows > 1 && p->keys <= MAX_TILE_KEYS && p->values > TILE) {
        compute = recurrence_packed;
    }
    RedwoodStatus status = context->thread_pool->run(
        context->thread_pool->context, tiles, compute, &task);
    if (status == REDWOOD_OK) {
        *(int64_t *)outputs[0] = (int64_t)p->rows;
    }
    return status;
}

REDWOOD_KERNEL const char *redwood_x86_gated_delta_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "physical_inputs = ('q', 'k', 'v', 'beta', 'log_decay', 'initial.1')\n"
           "\n"
           "def bind(context):\n"
           "    q, k, v, beta, log_decay, memory = (context.inputs[name] for name in physical_inputs)\n"
           "    counter, state, output = context.outputs\n"
           "    for tensor in (q, k, v, beta, memory, state, output):\n"
           "        if tensor.dtype != 'fp32' or tensor.strides != _contiguous_strides(tensor.shape):\n"
           "            raise ValueError('GatedDelta requires contiguous FP32 tensors')\n"
           "    if log_decay.dtype not in {'fp16', 'bf16', 'fp32'} or log_decay.strides != _contiguous_strides(log_decay.shape):\n"
           "        raise ValueError('GatedDelta requires contiguous floating decay values')\n"
           "    rows, heads, keys = q.shape\n"
           "    values = v.shape[2]\n"
           "    # The loop replaces every row in the initial output buffer.\n"
           "    if (k.shape != q.shape or v.shape != (rows, heads, values) or\n"
           "        context.inputs['initial.2'].shape != v.shape or\n"
           "        beta.shape != (rows, heads) or log_decay.shape != beta.shape or\n"
           "        memory.shape != (heads, keys, values) or state.shape != memory.shape or\n"
           "        output.shape[1:] != v.shape[1:] or counter.shape or counter.dtype != 'int64'):\n"
           "        raise ValueError('GatedDelta requires matching sequence and state dimensions')\n"
           "    return {'rows': rows, 'heads': heads, 'keys': keys, 'values': values, 'decay_dtype': {'fp16': 9, 'bf16': 10, 'fp32': 11}[log_decay.dtype]}\n"
           "\n"
           "def pattern(initial: tuple, v: Tensor, q: Tensor, k: Tensor, beta: Tensor, log_decay: Tensor) -> tuple[Tensor, ...]:\n"
           "    def step(carry):\n"
           "        index, memory, result = carry\n"
           "        qt = Take(q, index, rank=3, index_rank=0)\n"
           "        kt = Take(k, index, rank=3, index_rank=0)\n"
           "        vt = Take(v, index, rank=3, index_rank=0)\n"
           "        bt = Take(beta, index, rank=2, index_rank=0)\n"
           "        gt = Take(log_decay, index, rank=2, index_rank=0)\n"
           "        memory = Mul(memory, Reshape(Exp(gt), (-1, 1, 1)))\n"
           "        key = Reshape(kt, (Dim(kt, 0), Dim(kt, 1), 1))\n"
           "        residual = Sub(vt, Sum(Mul(memory, key), axes=(-2,)))\n"
           "        update = Mul(residual, Reshape(bt, (-1, 1)))\n"
           "        memory = Add(memory, Mul(key, Reshape(update, (Dim(update, 0), 1, Dim(update, 1)))))\n"
           "        token = Sum(Mul(memory, Reshape(qt, (Dim(qt, 0), Dim(qt, 1), 1))), axes=(-2,))\n"
           "        result = Scatter(result, indices=Reshape(index, (1,)), values=token)\n"
           "        return Add(index, 1), memory, result\n"
           "\n"
           "    return While((Constant(0), initial[1], initial[2]),\n"
           "                 condition=lambda s: Compare(s[0], Dim(v, 0), predicate='lt'), body=step)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_gated_delta_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"heads", "size_t", offsetof(Parameters, heads), NULL},
        {"keys", "size_t", offsetof(Parameters, keys), NULL},
        {"values", "size_t", offsetof(Parameters, values), NULL},
        {"decay_dtype", "uint32_t", offsetof(Parameters, decay_dtype), NULL}
    };
    static const size_t inputs[] = {4, 4, 4, 4, 2, 4};
    static const size_t outputs[] = {8, 4, 4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 6, 3,
        requirements, can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_gated_delta_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM
    };
    return &capabilities;
}
