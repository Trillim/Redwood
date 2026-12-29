#include "common.h"
#include <immintrin.h>
#include <math.h>

#define SIMD __attribute__((target("avx2,fma")))

typedef struct {
    unsigned int queries, length, values, heads, kv, window, full;
} Parameters;

enum { CHANNELS = 128, BLOCK = 64, QUERIES = 4 };

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->kv || !p->heads || p->heads % p->kv || !p->window || p->full > 1 ||
        p->length < p->queries || p->values != p->length ||
        p->length > SIZE_MAX / p->kv / CHANNELS / 2 ||
        p->queries > SIZE_MAX / p->heads / CHANNELS / 2 ||
        p->queries > SIZE_MAX / p->heads / p->window / 2) {
        return REDWOOD_ERROR;
    }
    size_t rows = (size_t)p->queries * p->heads;
    inputs[0] = inputs[5] = outputs[0] = rows * CHANNELS * sizeof(uint16_t);
    inputs[1] = inputs[2] = (size_t)p->length * p->kv * CHANNELS * sizeof(uint16_t);
    inputs[3] = rows * p->window * sizeof(uint16_t);
    inputs[4] = rows * sizeof(uint16_t);
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *q, *k, *v, *rel, *sinks, *gate;
    uint16_t *out;
} Task;

SIMD static inline __m256 load8(const uint16_t *p) {
    __m128i bf = _mm_loadu_si128((const __m128i *)p);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16));
}

SIMD static inline void scores(const uint16_t *q, size_t stride, const uint16_t *key, float *dots) {
    __m256 sums[QUERIES] = {0};
    for (size_t d = 0; d < CHANNELS; d += 8) {
        __m256 k = load8(key + d);
        for (size_t i = 0; i < QUERIES; ++i) {
            sums[i] = _mm256_fmadd_ps(k, load8(q + i * stride + d), sums[i]);
        }
    }
    for (size_t i = 0; i < QUERIES; ++i) {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(sums[i]), _mm256_extractf128_ps(sums[i], 1));
        s = _mm_hadd_ps(s, s);
        dots[i] = _mm_cvtss_f32(_mm_hadd_ps(s, s));
    }
}

SIMD static RedwoodStatus attention(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const size_t head = tile % p->heads;
    const size_t first = tile / p->heads * QUERIES;
    const size_t count = p->queries - first < QUERIES ? p->queries - first : QUERIES;
    const size_t end = p->length - p->queries + first + count;
    const size_t start = !p->full && end - count + 1 > p->window ? end - count + 1 - p->window : 0;
    const size_t stride = (size_t)p->kv * CHANNELS;
    const size_t offset = head / (p->heads / p->kv) * CHANNELS;
    const size_t row = first * p->heads + head;
    float high[QUERIES], total[QUERIES], result[QUERIES][CHANNELS] = {0};
    for (size_t i = 0; i < count; ++i) {
        high[i] = redwood_bf16(task->sinks[row + i * p->heads]);
        total[i] = 1;
    }
    // The sink contributes to the denominator, with an implicit zero value.
    for (size_t base = start; base < end; base += BLOCK) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t n = end - base < BLOCK ? end - base : BLOCK;
        float weights[QUERIES][BLOCK], next[QUERIES];
        for (size_t i = 0; i < count; ++i) next[i] = high[i];
        for (size_t j = 0; j < n; ++j) {
            float dots[QUERIES];
            const uint16_t *key = task->k + (base + j) * stride + offset;
            const uint16_t *query = task->q + row * CHANNELS;
            if (count == QUERIES) {
                scores(query, (size_t)p->heads * CHANNELS, key, dots);
            } else {
                for (size_t i = 0; i < count; ++i) {
                    float one[QUERIES];
                    scores(query + i * p->heads * CHANNELS, 0, key, one);
                    dots[i] = one[0];
                }
            }
            for (size_t i = 0; i < count; ++i) {
                size_t position = end - count + i;
                size_t distance = position - (base + j);
                float s = -INFINITY;
                if (base + j <= position && (p->full || distance < p->window)) {
                    size_t index = (row + i * p->heads) * p->window;
                    float bias = distance < p->window ? redwood_bf16(task->rel[index + distance]) : 0;
                    s = dots[i] * 0.08838834764831845f + bias;
                }
                weights[i][j] = s;
                if (s > next[i]) next[i] = s;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (next[i] == -INFINITY) continue;
            float rescale = expf(high[i] - next[i]);
            high[i] = next[i];
            total[i] *= rescale;
            for (size_t j = 0; j < n; ++j) {
                weights[i][j] = expf(weights[i][j] - next[i]);
                total[i] += weights[i][j];
            }
            enum { LANES = 8, VECTORS = 8 };
            for (size_t d = 0; d < CHANNELS; d += LANES * VECTORS) {
                __m256 acc[VECTORS];
                for (size_t u = 0; u < VECTORS; ++u) {
                    __m256 previous = _mm256_loadu_ps(result[i] + d + u * LANES);
                    acc[u] = _mm256_mul_ps(previous, _mm256_set1_ps(rescale));
                }
                for (size_t j = 0; j < n; ++j) {
                    const uint16_t *value = task->v + (base + j) * stride + offset + d;
                    __m256 w = _mm256_set1_ps(weights[i][j]);
                    for (size_t u = 0; u < VECTORS; ++u) {
                        acc[u] = _mm256_fmadd_ps(load8(value + u * LANES), w, acc[u]);
                    }
                }
                for (size_t u = 0; u < VECTORS; ++u) {
                    _mm256_storeu_ps(result[i] + d + u * LANES, acc[u]);
                }
            }
        }
    }
    for (size_t i = 0; i < count; ++i) {
        for (size_t d = 0; d < CHANNELS; ++d) {
            size_t index = (row + i * p->heads) * CHANNELS + d;
            float gate = redwood_bf16(task->gate[index]);
            float e = expf(-fabsf(gate));
            float multiplier = (gate >= 0 ? 1.0f : e) / (1.0f + e);
            task->out[index] = redwood_to_bf16(result[i][d] / total[i] * multiplier);
        }
    }
    return REDWOOD_OK;
}

// Reuse each key and value across all query heads sharing a cache row.
SIMD static inline __attribute__((always_inline)) RedwoodStatus decode_group(
    const Task *task, size_t tile, size_t count
) {
    const Parameters *p = task->p;
    const size_t head = tile * count;
    const size_t stride = (size_t)p->kv * CHANNELS;
    const size_t offset = tile * CHANNELS;
    const size_t start = !p->full && p->length > p->window ? p->length - p->window : 0;
    enum { GROUP = 4, VECTORS = 4 };
    float high[GROUP], total[GROUP], result[GROUP][CHANNELS] = {0};
    __m256 queries[GROUP][CHANNELS / 8];
    for (size_t i = 0; i < count; ++i) {
        for (size_t d = 0; d < CHANNELS; d += 8) {
            queries[i][d / 8] = load8(task->q + (head + i) * CHANNELS + d);
        }
        high[i] = redwood_bf16(task->sinks[head + i]);
        total[i] = 1;
    }
    for (size_t base = start; base < p->length; base += BLOCK) {
        if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t n = p->length - base < BLOCK ? p->length - base : BLOCK;
        float weights[GROUP][BLOCK], next[GROUP], rescale[GROUP];
        for (size_t i = 0; i < count; ++i) next[i] = high[i];
        for (size_t j = 0; j < n; ++j) {
            const uint16_t *key = task->k + (base + j) * stride + offset;
            if (base + j + 8 < p->length) {
                for (size_t d = 0; d < CHANNELS; d += 32) {
                    _mm_prefetch((const char *)(key + stride * 8 + d), _MM_HINT_T0);
                }
            }
            // Stage the value block while scoring its keys.
            const uint16_t *value = task->v + (base + j) * stride + offset;
            for (size_t d = 0; d < CHANNELS; d += 32) {
                _mm_prefetch((const char *)(value + d), _MM_HINT_T0);
            }
            __m256 sums[GROUP] = {0};
            for (size_t d = 0; d < CHANNELS; d += 8) {
                __m256 k = load8(key + d);
                for (size_t i = 0; i < count; ++i) {
                    __m256 q = queries[i][d / 8];
                    sums[i] = _mm256_fmadd_ps(k, q, sums[i]);
                }
            }
            size_t distance = p->length - 1 - (base + j);
            for (size_t i = 0; i < count; ++i) {
                size_t index = (head + i) * p->window + distance;
                float bias = distance < p->window ? redwood_bf16(task->rel[index]) : 0;
                __m128 s = _mm_add_ps(_mm256_castps256_ps128(sums[i]), _mm256_extractf128_ps(sums[i], 1));
                s = _mm_hadd_ps(s, s);
                float dot = _mm_cvtss_f32(_mm_hadd_ps(s, s));
                float score = dot * 0.08838834764831845f + bias;
                weights[i][j] = score;
                if (score > next[i]) next[i] = score;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (next[i] == -INFINITY) {
                for (size_t j = 0; j < n; ++j) weights[i][j] = 0;
                rescale[i] = 1;
                continue;
            }
            rescale[i] = expf(high[i] - next[i]);
            high[i] = next[i];
            total[i] *= rescale[i];
            for (size_t j = 0; j < n; ++j) {
                weights[i][j] = expf(weights[i][j] - next[i]);
                total[i] += weights[i][j];
            }
        }
        for (size_t d = 0; d < CHANNELS; d += VECTORS * 8) {
            __m256 acc[GROUP][VECTORS];
            for (size_t i = 0; i < count; ++i) {
                for (size_t u = 0; u < VECTORS; ++u) {
                    __m256 row = _mm256_loadu_ps(result[i] + d + u * 8);
                    acc[i][u] = _mm256_mul_ps(row, _mm256_set1_ps(rescale[i]));
                }
            }
            for (size_t j = 0; j < n; ++j) {
                const uint16_t *value = task->v + (base + j) * stride + offset + d;
                for (size_t u = 0; u < VECTORS; ++u) {
                    __m256 v = load8(value + u * 8);
                    for (size_t i = 0; i < count; ++i) {
                        acc[i][u] = _mm256_fmadd_ps(v, _mm256_set1_ps(weights[i][j]), acc[i][u]);
                    }
                }
            }
            for (size_t i = 0; i < count; ++i) {
                for (size_t u = 0; u < VECTORS; ++u) {
                    _mm256_storeu_ps(result[i] + d + u * 8, acc[i][u]);
                }
            }
        }
    }
    for (size_t i = 0; i < count; ++i) {
        for (size_t d = 0; d < CHANNELS; ++d) {
            size_t index = (head + i) * CHANNELS + d;
            float gate = redwood_bf16(task->gate[index]);
            float e = expf(-fabsf(gate));
            float multiplier = (gate >= 0 ? 1.0f : e) / (1.0f + e);
            task->out[index] = redwood_to_bf16(result[i][d] / total[i] * multiplier);
        }
    }
    return REDWOOD_OK;
}

SIMD static RedwoodStatus decode(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    switch (task->p->heads / task->p->kv) {
        case 2: return decode_group(task, tile, 2);
        case 3: return decode_group(task, tile, 3);
        default: return decode_group(task, tile, 4);
    }
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_gated_relative_attention_avx2(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->queries) return REDWOOD_OK;
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], outputs[0]};
    size_t tiles = ((size_t)p->queries + QUERIES - 1) / QUERIES * p->heads;
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t group = p->heads / p->kv;
    if (p->queries == 1 && group >= 2 && group <= 4 && p->kv >= pool->worker_count) {
        return pool->run(pool->context, p->kv, decode, &task);
    }
    return pool->run(pool->context, tiles, attention, &task);
}

REDWOOD_KERNEL const char *redwood_x86_gated_relative_attention_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('q', 'k', 'v', 'rel', 'sinks', 'gate')\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, rel: Tensor, sinks: Tensor, gate: Tensor,\n"
           "            *, heads: int, kv: int, dim: int, window: int, full: bool) -> tuple[Tensor, ...]:\n"
           "    length, count = Dim(k, 0), Dim(q, 0)\n"
           "    position = Add(Iota(count), Sub(length, count))\n"
           "    distance = Sub(Reshape(position, (-1, 1)), Iota(length))\n"
           "    near = Compare(distance, window, predicate=\"lt\")\n"
           "    causal = Compare(distance, 0, predicate=\"ge\")\n"
           "    local = Select(near, causal, False)\n"
           "    offsets = Add(distance, Reshape(Mul(Iota(count), window), (-1, 1)))\n"
           "    profiles = Reshape(Permute(rel, (0, 2, 1)), (-1, heads))\n"
           "    bias = Gather(profiles, indices=Reshape(offsets, (count, length, 1)), mask=local)\n"
           "    bias = Permute(bias, (2, 0, 1))\n"
           "    grouped = Permute(Reshape(q, (count, kv, heads // kv, dim)), (1, 2, 0, 3))\n"
           "    kt = Reshape(Permute(k, (1, 2, 0)), (kv, 1, dim, length))\n"
           "    scores = Reshape(Matmul(Cast(grouped, \"fp32\"), kt), (heads, count, length))\n"
           "    scores = Add(Mul(scores, dim ** -0.5), bias)\n"
           "    scores = Select(causal if full else local, scores, float(\"-inf\"))\n"
           "    sinks = Permute(sinks, (1, 0))\n"
           "    probs = Softmax(scores, sinks=Reshape(sinks, (heads, count, 1)))\n"
           "    probs = Reshape(probs, (kv, heads // kv, count, length))\n"
           "    vt = Reshape(Permute(v, (1, 0, 2)), (kv, 1, length, dim))\n"
           "    context = Permute(Matmul(probs, vt), (2, 0, 1, 3))\n"
           "    gated = Mul(Reshape(context, (count, heads * dim)), Sigmoid(Cast(gate, \"fp32\")))\n"
           "    return (Cast(gated, 'bf16'),)\n"
           "\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    q, k, v, rel, sinks, gate = inputs\n"
           "    heads, kv, dim, window = (c.attrs[name] for name in ('heads', 'kv', 'dim', 'window'))\n"
           "    if dim != 128 or not kv or not heads or heads % kv or not window:\n"
           "        raise ValueError('expected grouped attention with 128 channels')\n"
           "    if any(t.dtype != 'bf16' or t.strides and t.strides != _contiguous_strides(t.shape)\n"
           "           for t in (*inputs, c.outputs[0])):\n"
           "        raise ValueError('expected contiguous BF16 inputs and output')\n"
           "    if tuple(len(t.shape) for t in inputs) != (3, 3, 3, 3, 2, 2):\n"
           "        raise ValueError('expected token-major attention inputs')\n"
           "    if any(tuple(d.value for d in t.shape[1:]) != shape for t, shape in zip(\n"
           "            inputs, ((heads, dim), (kv, dim), (kv, dim), (heads, window), (heads,), (heads * dim,)))):\n"
           "        raise ValueError('inconsistent head shapes')\n"
           "    if any(t.shape[0] != q.shape[0] for t in (rel, sinks, gate)) or c.outputs[0].shape != gate.shape:\n"
           "        raise ValueError('inconsistent query lengths')\n"
           "    return dict(queries=q.shape[0], length=k.shape[0], values=v.shape[0],\n"
           "                heads=heads, kv=kv, window=window, full=int(c.attrs['full']))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_gated_relative_attention_avx2_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(queries), FIELD(length), FIELD(values), FIELD(heads), FIELD(kv), FIELD(window), FIELD(full)
    };
#undef FIELD
    static const size_t inputs[] = {2, 2, 2, 2, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 16
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_gated_relative_attention_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM};
    return &caps;
}
