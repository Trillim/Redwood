#include "common.h"
#include <arm_neon.h>
#include <limits.h>

typedef struct {
    uint32_t queries, length, heads, kv_heads, width, keep, blocks, rows, values, q_token, q_head, q_channel;
} Parameters;

enum { ROWS = 48, LANES = 1024 / ROWS, TILE = 256, SEGMENT = 160 };

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->kv_heads || !p->heads || p->heads > 1024 || p->heads % p->kv_heads ||
        !p->keep || p->keep > 2048 || p->length > 131072 || p->queries > p->length ||
        p->queries != p->rows || p->values != p->length || p->blocks != (p->length + 3) / 4 ||
        (p->width != 64 && p->width != 128 && p->width != 256)) {
        return REDWOOD_ERROR;
    }
    const size_t shape[] = {p->queries, p->heads, p->width};
    const size_t stride[] = {p->q_token, p->q_head, p->q_channel};
    size_t span;
    if (!redwood_span(3, shape, stride, &span) || span > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = span * sizeof(float);
    outputs[0] = (size_t)p->queries * p->heads * p->width * sizeof(float);
    inputs[1] = inputs[2] = (size_t)p->length * p->kv_heads * p->width * sizeof(float);
    inputs[3] = (size_t)p->rows * p->blocks * sizeof(float);
    *scratch = ((size_t)p->queries * p->blocks + LANES * ROWS * p->length) * sizeof(float);
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *q, *k, *v, *scores;
    float *output, *mask, *scratch;
    size_t lanes;
} Task;

static inline bool cancelled(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}

/* Find the cutoff one byte at a time. Keep ties in cache order. */
static RedwoodStatus select_blocks(void *data, size_t row, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    if (cancelled(task)) {
        return REDWOOD_CANCELLED;
    }
    size_t end = p->length - p->queries + row + 1, count = end / 4;
    const float *scores = task->scores + row * p->blocks;
    float *mask = task->mask + row * p->blocks;
    /* Reuse this row's mask storage until the cutoff is known. */
    uint32_t *keys = (uint32_t *)mask;
    size_t first = 0;
    for (size_t i = 0; i < count; ++i) {
        float x = scores[i];
        uint32_t bits;
        memcpy(&bits, &x, sizeof(bits));
        if (isnan(x)) {
            /* Argmax resets at NaN. Padded -infinities fill any remaining ranks. */
            first = i + 1;
        }
        if (x == 0) {
            bits = 0;
        }
        keys[i] = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    }
    size_t rank = p->keep;
    uint32_t cutoff = 0, prefix = 0;
    if (count - first > rank) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            size_t bins[256] = {0};
            for (size_t i = first; i < count; ++i) {
                if ((keys[i] & prefix) == cutoff) {
                    ++bins[(keys[i] >> shift) & 255];
                }
            }
            unsigned bin = 255;
            while (rank > bins[bin]) {
                rank -= bins[bin--];
            }
            cutoff |= (uint32_t)bin << shift;
            prefix |= 255u << shift;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        bool tied = i >= first && keys[i] == cutoff && rank;
        mask[i] = i >= first && (keys[i] > cutoff || tied) ? 0.0f : -INFINITY;
        rank -= tied;
    }
    if (end % 4) {
        mask[count] = 0;
    }
    return REDWOOD_OK;
}

static inline float32x4_t exp_negative(float32x4_t original) {
    float32x4_t x = vmaxq_f32(vdupq_n_f32(-104.0f), vminq_f32(original, vdupq_n_f32(0.0f)));
    float32x4_t exponent = vrndmq_f32(vfmaq_n_f32(vdupq_n_f32(0.5f), x, 1.4426950408889634f));
    float32x4_t r = vfmsq_n_f32(x, exponent, 0.693359375f);
    r = vfmaq_n_f32(r, exponent, 0.00021219444005469058f);
    /* Range reduction keeps |r| <= ln(2)/2 for the degree-seven polynomial. */
    float32x4_t value = vdupq_n_f32(1.0f / 5040.0f);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(0.5f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    int32x4_t n = vcvtq_s32_f32(exponent);
    int32x4_t low = vminq_s32(vaddq_s32(n, vdupq_n_s32(126)), vdupq_n_s32(0));
    int32x4_t high = vsubq_s32(n, low);
    float32x4_t main_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(high, vdupq_n_s32(127)), 23));
    float32x4_t tail_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(low, vdupq_n_s32(127)), 23));
    value = vmulq_f32(vmulq_f32(value, main_scale), tail_scale);
    return vbslq_f32(vceqq_f32(original, original), value, original);
}

static void normalize(float *scores, const float *mask, float scale, size_t length, float *stats) {
    float32x4_t peak = vdupq_n_f32(-INFINITY);
    size_t i = 0;
    for (; length - i >= 4; i += 4) {
        float32x4_t value = vfmaq_n_f32(vdupq_n_f32(mask[i / 4]), vld1q_f32(scores + i), scale);
        vst1q_f32(scores + i, value);
        peak = vmaxnmq_f32(peak, value);
    }
    float maximum = vmaxnmvq_f32(peak);
    for (; i < length; ++i) {
        scores[i] *= scale;
        maximum = fmaxf(maximum, scores[i]);
    }
    if (maximum == -INFINITY) {
        maximum = 0;
    }
    float32x4_t sum = vdupq_n_f32(0);
    size_t key = 0;
    for (; length - key >= 4; key += 4) {
        float32x4_t weight = exp_negative(vsubq_f32(vld1q_f32(scores + key), vdupq_n_f32(maximum)));
        vst1q_f32(scores + key, weight);
        sum = vaddq_f32(sum, weight);
    }
    float total = vaddvq_f32(sum);
    for (; key < length; ++key) {
        scores[key] = expf(scores[key] - maximum);
        total += scores[key];
    }
    if (stats) {
        stats[0] = maximum;
        stats[1] = total;
        return;
    }
    if (total > 0) {
        float inverse = 1.0f / total;
        key = 0;
        for (; length - key >= 4; key += 4) {
            vst1q_f32(scores + key, vmulq_n_f32(vld1q_f32(scores + key), inverse));
        }
        for (; key < length; ++key) {
            scores[key] *= inverse;
        }
    }
}

typedef struct {
    const Task *task;
    const uint16_t *indices;
    float *keys, *values;
    size_t count;
} Gather;

static RedwoodStatus gather(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Gather *job = data;
    const Task *task = job->task;
    const Parameters *p = task->p;
    size_t stride = p->kv_heads * p->width;
    size_t first = tile * 16;
    for (size_t i = first; i < first + 16 && i < job->count; ++i) {
        if (cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        size_t source = job->indices[i] * 4;
        size_t rows = p->length - source < 4 ? p->length - source : 4;
        memcpy(job->keys + 4 * i * stride, task->k + source * stride, rows * stride * sizeof(float));
        memcpy(job->values + 4 * i * stride, task->v + source * stride, rows * stride * sizeof(float));
    }
    return REDWOOD_OK;
}

static size_t select_indices(const float *mask, size_t end, uint16_t *indices) {
    size_t count = 0;
    for (size_t i = 0; i < end / 4; ++i) {
        if (mask[i] == 0) {
            indices[count++] = (uint16_t)i;
        }
    }
    if (end % 4) {
        indices[count] = (uint16_t)(end / 4);
    }
    return count * 4 + end % 4;
}

static void gather_tile(
    float *tile, const float *src, const uint16_t *indices, size_t start, size_t n, size_t stride
) {
    for (size_t i = 0; i < n; i += 4) {
        /* Hide the latency of upcoming scattered block loads. */
        if (i + 12 <= n) {
            size_t next = indices[(start + i + 8) / 4] * 4;
            for (size_t c = 0; c < 4 * stride; c += 32) {
                __builtin_prefetch(src + next * stride + c);
            }
        }
        size_t source = indices[(start + i) / 4] * 4;
        size_t rows = n - i < 4 ? n - i : 4;
        memcpy(tile + i * stride, src + source * stride, rows * stride * sizeof(float));
    }
}

/* At low density, gather one tile of selected KV blocks at a time and share
   it across the query heads. Consecutive queries may select different blocks. */
static RedwoodStatus attend_sparse(void *data, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    size_t group = p->heads / p->kv_heads;
    size_t stride = p->kv_heads * p->width;
    float scale = 1.0f / sqrtf((float)p->width);
    float *scores = task->scratch + lane * ROWS * p->length;
    float *tile = scores + p->heads * (p->keep + 1) * 4;
    for (size_t row = lane; row < p->queries; row += task->lanes) {
        if (cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = p->length - p->queries + row + 1;
        float *mask = task->mask + row * p->blocks;
        uint16_t indices[2049];
        size_t length = select_indices(mask, end, indices);
        float *out = task->output + row * p->heads * p->width;
        if (!length) {
            memset(out, 0, p->heads * p->width * sizeof(float));
            continue;
        }
        memset(mask, 0, (length / 4) * sizeof(float));
        for (size_t pass = 0; pass < 2; ++pass) {
            const float *src = pass ? task->v : task->k;
            for (size_t start = 0; start < length; start += TILE) {
                size_t n = length - start < TILE ? length - start : TILE;
                gather_tile(tile, src, indices, start, n, stride);
                for (size_t kv = 0; kv < p->kv_heads; ++kv) {
                    if (cancelled(task)) {
                        return REDWOOD_CANCELLED;
                    }
                    size_t head = kv * group;
                    float *a = scores + head * length + start;
                    const float *b = tile + kv * p->width;
                    if (!pass) {
                        const float *q = task->q + row * p->q_token + head * p->q_head;
                        blas->sgemm(101, 111, 112, (int)group, (int)n, (int)p->width, 1, q, (int)p->q_head,
                                    b, (int)stride, 0, a, (int)length);
                    } else {
                        blas->sgemm(101, 111, 111, (int)group, (int)p->width, (int)n, 1, a, (int)length,
                                    b, (int)stride, start ? 1 : 0, out + head * p->width, (int)p->width);
                    }
                }
            }
            if (!pass) {
                for (size_t head = 0; head < p->heads; ++head) {
                    if (cancelled(task)) {
                        return REDWOOD_CANCELLED;
                    }
                    normalize(scores + head * length, mask, scale, length, NULL);
                }
            }
        }
    }
    return REDWOOD_OK;
}

typedef struct {
    const Task *task;
    const uint16_t *indices;
    size_t length, tiles;
} Decode;

/* Split a single query along the selected keys. Each task computes the maximum,
   sum of exponentials and unnormalized result for its own interval. */
static RedwoodStatus decode_tile(void *data, size_t tile, size_t worker) {
    (void)worker;
    const Decode *job = data;
    const Task *task = job->task;
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    size_t stride = p->width * p->kv_heads;
    size_t group = p->heads / p->kv_heads;
    size_t first = tile * SEGMENT;
    size_t n = job->length - first < SEGMENT ? job->length - first : SEGMENT;
    size_t span = (p->width + 2) * p->heads;
    float *partial = task->scratch + tile * span;
    float *scores = task->scratch + job->tiles * span + first * (stride + p->heads);
    float *panel = scores + n * p->heads;
    float scale = 1.0f / sqrtf((float)p->width);
    for (size_t pass = 0; pass < 2; ++pass) {
        if (cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        gather_tile(panel, pass ? task->v : task->k, job->indices, first, n, stride);
        for (size_t kv = 0; kv < p->kv_heads; ++kv) {
            size_t head = kv * group;
            float *a = scores + head * n;
            float *b = panel + kv * p->width;
            if (!pass) {
                blas->sgemm(101, 111, 112, (int)group, (int)n, (int)p->width, 1,
                            task->q + head * p->q_head, (int)p->q_head, b, (int)stride, 0, a, (int)n);
                for (size_t i = head; i < head + group; ++i) {
                    normalize(scores + i * n, task->mask, scale, n, partial + i * 2);
                }
            } else {
                blas->sgemm(101, 111, 111, (int)group, (int)p->width, (int)n, 1, a, (int)n,
                            b, (int)stride, 0, partial + p->heads * 2 + head * p->width, (int)p->width);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus merge_tiles(void *data, size_t head, size_t worker) {
    (void)worker;
    const Decode *job = data;
    const Task *task = job->task;
    const Parameters *p = task->p;
    size_t span = (p->width + 2) * p->heads;
    float peak = -INFINITY;
    for (size_t tile = 0; tile < job->tiles; ++tile) {
        peak = fmaxf(peak, task->scratch[tile * span + 2 * head]);
    }
    float total = 0;
    float *out = task->output + head * p->width;
    memset(out, 0, p->width * sizeof(float));
    for (size_t tile = 0; tile < job->tiles; ++tile) {
        if (cancelled(task)) {
            return REDWOOD_CANCELLED;
        }
        const float *partial = task->scratch + tile * span;
        float factor = expf(partial[2 * head] - peak);
        total += partial[2 * head + 1] * factor;
        const float *values = partial + 2 * p->heads + head * p->width;
        for (size_t i = 0; i < p->width; i += 4) {
            float32x4_t sum = vfmaq_n_f32(vld1q_f32(out + i), vld1q_f32(values + i), factor);
            vst1q_f32(out + i, sum);
        }
    }
    if (total > 0) {
        float inverse = 1.0f / total;
        for (size_t i = 0; i < p->width; i += 4) {
            vst1q_f32(out + i, vmulq_n_f32(vld1q_f32(out + i), inverse));
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus attend(void *data, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = data;
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    size_t tiles = (p->queries + ROWS - 1) / ROWS;
    size_t stride = p->kv_heads * p->width;
    size_t out_stride = p->heads * p->width;
    float *scores = task->scratch + lane * (p->queries == 1 ? 1 : ROWS) * p->length;
    float scale = 1.0f / sqrtf((float)p->width);
    size_t step = (1 << 20) / p->width;
    for (size_t tile = lane; tile < p->heads * tiles; tile += task->lanes) {
        size_t head = tile / tiles;
        size_t kv = head / (p->heads / p->kv_heads);
        size_t first = tile % tiles * ROWS;
        size_t rows = p->queries - first < ROWS ? p->queries - first : ROWS;
        size_t length = p->length - p->queries + first + rows;
        const float *q = task->q + head * p->q_head + first * p->q_token;
        float packed[ROWS * 256];
        size_t q_stride = p->q_token;
        if (p->q_channel != 1 || q_stride < p->width || q_stride > INT_MAX) {
            for (size_t row = 0; row < rows; ++row) {
                for (size_t c = 0; c < p->width; ++c) {
                    packed[row * p->width + c] = q[row * q_stride + c * p->q_channel];
                }
            }
            q = packed;
            q_stride = p->width;
        }
        const float *k = task->k + kv * p->width;
        const float *v = task->v + kv * p->width;
        float *out = task->output + first * out_stride + head * p->width;
        for (size_t i = 0; i < length; i += step) {
            if (cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            int n = (int)(length - i < step ? length - i : step);
            blas->sgemm(101, 111, 112, (int)rows, n, (int)p->width, 1, q, (int)q_stride,
                        k + i * stride, (int)stride, 0, scores + i, (int)length);
        }
        for (size_t row = 0; row < rows; ++row) {
            if (cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            size_t visible = length - rows + row + 1;
            float *line = scores + row * length;
            normalize(line, task->mask + (first + row) * p->blocks, scale, visible, NULL);
            memset(line + visible, 0, (length - visible) * sizeof(float));
        }
        for (size_t i = 0; i < length; i += step) {
            if (cancelled(task)) {
                return REDWOOD_CANCELLED;
            }
            int n = (int)(length - i < step ? length - i : step);
            blas->sgemm(101, 111, 111, (int)rows, (int)p->width, n, 1, scores + i, (int)length,
                        v + i * stride, (int)stride, i ? 1 : 0, out, (int)out_stride);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_block_attention(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (!p->queries) {
        return REDWOOD_OK;
    }
    Task task = {p, context, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0],
                 scratch, (float *)scratch + (size_t)p->queries * p->blocks, LANES};
    const RedwoodThreadPool *pool = context->thread_pool;
    RedwoodStatus status = p->queries == 1 ? select_blocks(&task, 0, 0) :
        pool->run(pool->context, p->queries, select_blocks, &task);
    if (status != REDWOOD_OK) {
        return status;
    }
    /* During decode, share compacted keys and values across query heads.
       Fall back to the masked product when they would exceed the prefill workspace. */
    Parameters compact = *p;
    if (p->queries == 1 && p->length / 4 > p->keep) {
        uint16_t indices[2049];
        size_t length = select_indices(task.mask, p->length, indices);
        size_t count = (length + 3) / 4;
        size_t tiles = (length + SEGMENT - 1) / SEGMENT;
        size_t group = p->heads / p->kv_heads;
        size_t needed = tiles * p->heads * (p->width + 2) + length * (p->kv_heads * p->width + p->heads);
        if (group >= 8 && group <= 32 && p->kv_heads <= 8 && tiles >= 2 &&
            p->q_channel == 1 && p->q_head >= p->width && p->q_head <= INT_MAX &&
            needed <= LANES * ROWS * p->length && p->length - length >= SEGMENT) {
            memset(task.mask, 0, count * sizeof(float));
            Decode split = {&task, indices, length, tiles};
            status = redwood_run_blas(context, tiles, decode_tile, &split);
            if (status != REDWOOD_OK) {
                return status;
            }
            return pool->run(pool->context, p->heads, merge_tiles, &split);
        }
        size_t span = length * p->kv_heads * p->width;
        if (length && 2 * span + LANES * length <= LANES * ROWS * p->length) {
            Gather job = {&task, indices, task.scratch, task.scratch + span, count};
            status = pool->run(pool->context, (count + 15) / 16, gather, &job);
            if (status != REDWOOD_OK) {
                return status;
            }
            compact.length = (uint32_t)length;
            compact.blocks = (uint32_t)count;
            task.p = &compact;
            task.k = job.keys;
            task.v = job.values;
            task.scratch += 2 * span;
            memset(task.mask, 0, count * sizeof(float));
        }
    }
    size_t jobs = p->heads * ((p->queries + ROWS - 1) / ROWS);
    if (pool->worker_count && pool->worker_count < task.lanes) {
        task.lanes = pool->worker_count;
    }
    size_t stride = p->kv_heads * p->width;
    size_t group = p->heads / p->kv_heads;
    size_t capacity = (p->keep + 1) * 4;
    /* Dense BLAS wins until gathering skips most of the prefix. */
    if (p->queries > 1 && p->queries >= task.lanes && p->length / 4 >= 8 * p->keep &&
        group >= 8 && group <= 32 && p->q_channel == 1 && p->q_head >= p->width &&
        p->q_head <= INT_MAX && p->heads * capacity + TILE * stride <= ROWS * p->length) {
        return redwood_run_blas(context, task.lanes, attend_sparse, &task);
    }
    return redwood_run_blas(context, jobs < task.lanes ? jobs : task.lanes, attend, &task);
}

REDWOOD_KERNEL const char *redwood_neon_block_attention_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "@Construct\n"
           "def helper(q: Tensor, k: Tensor, v: Tensor, scores: Tensor, *, block: int, keep: int) -> tuple[Tensor, ...]:\n"
           "    rows, length = Dim(q, 0), Dim(k, 0)\n"
           "    end = Add(Iota(rows), Add(Sub(length, rows), 1))\n"
           "    complete = Reshape(FloorDiv(end, block), (-1, 1))\n"
           "    visible = Compare(Iota(Dim(scores, 1)), complete, predicate=\"lt\")\n"
           "    ranked = Select(visible, scores, float(\"-inf\"))\n"
           "    padded = Concat((ranked, Broadcast(Constant(float(\"-inf\")), (rows, keep))), axis=1, rank=2)\n"
           "    _, winners = TopK(padded, k=keep, rank=2)\n"
           "    offsets = Reshape(Mul(Iota(rows), Dim(padded, 1)), (-1, 1))\n"
           "    indices = Reshape(Add(winners, offsets), (-1, 1))\n"
           "    mask = Select(visible, float(\"-inf\"), 0.0)\n"
           "    mask = Concat((mask, Broadcast(Constant(0.0), (rows, keep))), axis=1, rank=2)\n"
           "    zeros = Broadcast(Constant(0.0), (Mul(rows, keep),))\n"
           "    flat = Scatter(Reshape(mask, (-1,)), indices=indices, values=zeros)\n"
           "    mask = Take(Reshape(flat, (rows, -1)), FloorDiv(Iota(length), block), axis=1, rank=2)\n"
           "    return (Attention(q, k, v, mask=mask),)\n"
           "\n"
           "\n"
           "def pattern(q: Tensor, k: Tensor, v: Tensor, scores: Tensor, *, block: int, keep: int) -> tuple[Tensor, ...]:\n"
           "    return helper(q, k, v, scores, block=block, keep=keep)\n"
           "\n"
           "def bind(ctx):\n"
           "    q, k, v, scores = (ctx.inputs[name] for name in ('q', 'k', 'v', 'scores'))\n"
           "    block, keep = ctx.attrs['block'], ctx.attrs['keep']\n"
           "    if any(x.dtype != 'fp32' for x in (q, k, v, scores, ctx.outputs[0])):\n"
           "        raise ValueError('expected FP32 attention tensors')\n"
           "    if any(x.strides and x.strides != _contiguous_strides(x.shape) for x in (k, v, scores, ctx.outputs[0])):\n"
           "        raise ValueError('expected contiguous KV tensors, block scores and output')\n"
           "    if (len(q.shape) != 3 or len(k.shape) != 3 or len(scores.shape) != 2 or\n"
           "        k.shape[1:] != v.shape[1:] or q.shape[2] != k.shape[2] or\n"
           "        q.shape[2].value not in (64, 128, 256) or block != 4 or not 1 <= keep <= 2048 or\n"
           "        any(x.maximum_shape[0] is None or x.maximum_shape[0] > 131072 for x in (q, k))):\n"
           "        raise ValueError('expected four-token blocks and equal head widths')\n"
           "    strides = q.strides or _contiguous_strides(q.shape)\n"
           "    return dict(q_token=strides[0], q_head=strides[1], q_channel=strides[2], queries=q.shape[0], length=k.shape[0], heads=q.shape[1], kv_heads=k.shape[1],\n"
           "                width=q.shape[2], keep=keep, blocks=scores.shape[1], rows=scores.shape[0], values=v.shape[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_block_attention_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(queries), FIELD(length), FIELD(heads), FIELD(kv_heads), FIELD(width),
        FIELD(keep), FIELD(blocks), FIELD(rows), FIELD(values), FIELD(q_token), FIELD(q_head), FIELD(q_channel)
    };
#undef FIELD
    static const size_t inputs[] = {4, 4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_block_attention_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_PLATFORM_BLAS | REDWOOD_CAP_LIBM};
    return &caps;
}
