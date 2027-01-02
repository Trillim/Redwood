#include "common.h"

typedef struct {
    unsigned int queries, length, heads, dim, width, keep, shift, blocks, rows, bf16, completed;
} Parameters;

enum { LANES = 16 };

static size_t workspace(const Parameters *p) {
    size_t tokens = (p->keep + 1) << p->shift;
    size_t attention = p->blocks + tokens * (p->width + p->heads);
    size_t projection = p->dim * p->width;
    return attention > projection ? attention : projection;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->heads || p->heads > 128 || !p->dim || p->dim > 512 || p->dim % 32 ||
        !p->keep || p->keep > 2048 || p->bf16 > 1 || p->shift > 4 || p->queries > p->length ||
        p->length > (262144u << p->shift) || p->completed > 1 || ((p->keep + 1) << p->shift) > 4096 ||
        p->blocks != (p->length + (p->completed ? 0u : (1u << p->shift) - 1)) >> p->shift ||
        p->queries != p->rows || p->queries > UINT32_MAX / p->heads / 512 ||
        (p->width != 64 && p->width != 128 && p->width != 256 && p->width != 512))
        return REDWOOD_ERROR;
    inputs[0] = outputs[0] = p->queries * p->heads * p->dim * sizeof(float);
    inputs[1] = (size_t)p->length * p->width * sizeof(uint16_t);
    inputs[2] = p->heads * 2 * p->dim * p->width * (p->bf16 ? sizeof(uint16_t) : sizeof(float));
    inputs[3] = (size_t)p->rows * p->blocks * sizeof(float);
    *scratch = ((size_t)p->queries * p->heads * p->width + LANES * workspace(p)) * sizeof(float);
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const float *q, *scores;
    const uint16_t *latent;
    const void *weight;
    float *output, *projected, *work;
    bool value;
} Task;

static bool cancelled(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}

// Project all query rows of one head together. Reuse the projected query
// storage for its context after the attention scores are computed.
static RedwoodStatus project(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    float *tile = task->work + lane * workspace(p);
    size_t size = p->dim * p->width;
    size_t ds = p->heads * p->dim, ws = p->heads * p->width;
    for (size_t h = lane; h < p->heads; h += LANES) {
        if (cancelled(task)) return REDWOOD_CANCELLED;
        size_t offset = (2 * h + task->value) * size;
        const float *w;
        if (p->bf16) {
            const uint16_t *src = task->weight;
            for (size_t i = 0; i < size; ++i) tile[i] = redwood_bf16(src[offset + i]);
            w = tile;
        } else {
            w = (const float *)task->weight + offset;
        }
        for (size_t i = 0; i < p->queries; i += 64) {
            if (cancelled(task)) return REDWOOD_CANCELLED;
            int rows = p->queries - i < 64 ? (int)(p->queries - i) : 64;
            float *x = task->projected + i * ws + h * p->width;
            if (task->value) {
                blas->sgemm(101, 111, 112, rows, (int)p->dim, (int)p->width, 1,
                            x, (int)ws, w, (int)p->width, 0, task->output + i * ds + h * p->dim, (int)ds);
            } else {
                blas->sgemm(101, 111, 111, rows, (int)p->width, (int)p->dim, 1,
                            task->q + i * ds + h * p->dim, (int)ds, w, (int)p->width, 0, x, (int)ws);
            }
        }
    }
    return REDWOOD_OK;
}

// Find the cutoff by radix selection, then gather the selected blocks
// in cache order. Always include the visible part of an incomplete block.
static RedwoodStatus gather(const Task *task, size_t row, uint32_t *keys, float *bank, size_t *length) {
    const Parameters *p = task->p;
    size_t end = p->length - p->queries + row + 1;
    size_t block = 1u << p->shift;
    size_t count = end / block;
    const float *scores = p->blocks ? task->scores + row * p->blocks : NULL;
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
    size_t n = 0;
    for (size_t i = first; i < count + (end % block != 0); ++i) {
        if (i < count) {
            if (keys[i] < cutoff || (keys[i] == cutoff && !rank)) continue;
            if (keys[i] == cutoff) --rank;
        }
        if (cancelled(task)) return REDWOOD_CANCELLED;
        size_t rows = i == count ? end % block : block;
        const uint16_t *src = task->latent + i * block * p->width;
        for (size_t j = 0; j < rows * p->width; ++j) bank[n * p->width + j] = redwood_fp16(src[j]);
        n += rows;
    }
    *length = n;
    return REDWOOD_OK;
}

static RedwoodStatus attend(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const RedwoodBlas *blas = redwood_blas(task->context);
    float *work = task->work + lane * workspace(p);
    float *bank = work + p->blocks;
    float *scores = bank + ((p->keep + 1) << p->shift) * p->width;
    int width = (int)p->width;
    for (size_t row = lane; row < p->queries; row += LANES) {
        if (cancelled(task)) return REDWOOD_CANCELLED;
        size_t n;
        RedwoodStatus status = gather(task, row, (uint32_t *)work, bank, &n);
        if (status != REDWOOD_OK) return status;
        float *x = task->projected + row * p->heads * p->width;
        if (!n) {
            for (size_t i = 0; i < p->heads * p->width; ++i) x[i] = NAN;
            continue;
        }
        float scale = 1.0f / sqrtf((float)p->dim);
        blas->sgemm(101, 111, 112, (int)p->heads, (int)n, width, scale,
                    x, width, bank, width, 0, scores, (int)n);
        for (size_t h = 0; h < p->heads; ++h) {
            if (cancelled(task)) return REDWOOD_CANCELLED;
            float *s = scores + h * n;
            float maximum = s[0], sum = 0;
            for (size_t i = 1; i < n; ++i) maximum = fmaxf(maximum, s[i]);
            for (size_t i = 0; i < n; ++i) {
                s[i] = expf(s[i] - maximum);
                sum += s[i];
            }
            for (size_t i = 0; i < n; ++i) s[i] /= sum;
        }
        blas->sgemm(101, 111, 111, (int)p->heads, width, (int)n, 1,
                    scores, (int)n, bank, width, 0, x, width);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_latent_attention_blas(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[4], result, temporary;
    RedwoodStatus status = requirements(p, sizes, &result, &temporary);
    if (status != REDWOOD_OK || !result) return status;
    float *work = (float *)scratch + (size_t)p->queries * p->heads * p->width;
    Task task = {p, context, inputs[0], inputs[3], inputs[1], inputs[2], outputs[0], scratch, work, false};
    size_t lanes = p->heads < LANES ? p->heads : LANES;
    status = redwood_run_blas(context, lanes, project, &task);
    if (status != REDWOOD_OK) return status;
    status = redwood_run_blas(context, p->queries < LANES ? p->queries : LANES, attend, &task);
    if (status != REDWOOD_OK) return status;
    task.value = true;
    return redwood_run_blas(context, lanes, project, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_latent_attention_blas_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "@Construct\n"
           "def body(q: Tensor, latent: Tensor, weight: Tensor, scores: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    wk = Slice(weight, axis=1, stop=dim, rank=3)\n"
           "    wv = Slice(weight, axis=1, start=dim, rank=3)\n"
           "    query = Matmul(Permute(q, (1, 0, 2)), wk)\n"
           "    query = Mul(Permute(query, (1, 0, 2)), (width / dim) ** 0.5)\n"
           "    y = BlockSparseAttention(query, latent, latent, scores, block=block, keep=keep)\n"
           "    y = Matmul(Permute(y, (1, 0, 2)), Permute(wv, (0, 2, 1)))\n"
           "    return (Permute(y, (1, 0, 2)),)\n"
           "\n"
           "def pattern(q: Tensor, latent: Tensor, weight: Tensor, scores: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    return body(q, latent, weight, scores, block=block, keep=keep, dim=dim, width=width)\n"
           "\n"
           "@Construct\n"
           "def completed_body(q: Tensor, latent: Tensor, weight: Tensor, complete: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    # All keys in the incomplete block are visible, independent of its score.\n"
           "    tail = Broadcast(Constant(0.0), (Dim(complete, 0), 1))\n"
           "    padded = Concat((complete, tail), axis=1, rank=2)\n"
           "    total = FloorDiv(Add(Dim(latent, 0), block - 1), block)\n"
           "    scores = Slice(padded, axis=1, stop=total, rank=2)\n"
           "    wk = Slice(weight, axis=1, stop=dim, rank=3)\n"
           "    wv = Slice(weight, axis=1, start=dim, rank=3)\n"
           "    query = Matmul(Permute(q, (1, 0, 2)), wk)\n"
           "    query = Mul(Permute(query, (1, 0, 2)), (width / dim) ** 0.5)\n"
           "    y = BlockSparseAttention(query, latent, latent, scores, block=block, keep=keep)\n"
           "    y = Matmul(Permute(y, (1, 0, 2)), Permute(wv, (0, 2, 1)))\n"
           "    return (Permute(y, (1, 0, 2)),)\n"
           "\n"
           "def ranked(q: Tensor, latent: Tensor, weight: Tensor, complete: Tensor, *, block: int, keep: int, dim: int, width: int) -> tuple[Tensor, ...]:\n"
           "    return completed_body(q, latent, weight, complete, block=block, keep=keep, dim=dim, width=width)\n"
           "\n"
           "pattern_variants = {ranked: ('q', 'latent', 'weight', 'complete')}\n"
           "def bind(ctx):\n"
           "    q, latent, weight = (ctx.inputs[n] for n in ('q', 'latent', 'weight'))\n"
           "    completed = 'complete' in ctx.inputs\n"
           "    scores = ctx.inputs['complete' if completed else 'scores']\n"
           "    out, = ctx.outputs\n"
           "    block, keep = ctx.attrs['block'], ctx.attrs['keep']\n"
           "    d, width = ctx.attrs['dim'], ctx.attrs['width']\n"
           "    if (d <= 0 or d > 512 or d % 32 or width not in (64, 128, 256, 512) or\n"
           "        not 1 <= block <= 16 or block & (block - 1) or not 1 <= keep <= 2048 or (keep + 1) * block > 4096):\n"
           "        raise ValueError('unsupported latent attention dimensions')\n"
           "    if (len(q.shape) != 3 or not q.shape[1].value or q.shape[1].value > 128 or q.shape[2].value != d or out.shape != q.shape or\n"
           "        len(latent.shape) != 3 or tuple(x.value for x in latent.shape[1:]) != (1, width) or\n"
           "        len(weight.shape) != 3 or weight.shape[0] != q.shape[1] or\n"
           "        tuple(x.value for x in weight.shape[1:]) != (2*d, width) or len(scores.shape) != 2):\n"
           "        raise ValueError('incompatible latent projection or attention shape')\n"
           "    if (q.dtype != 'fp32' or scores.dtype != 'fp32' or out.dtype != 'fp32' or\n"
           "        latent.dtype != 'fp16' or weight.dtype not in ('bf16', 'fp32')):\n"
           "        raise ValueError('expected FP32 queries and scores, FP16 cache and BF16 or FP32 weights')\n"
           "    if any(x.strides != _contiguous_strides(x.shape) for x in (q, latent, weight, scores, out)):\n"
           "        raise ValueError('expected contiguous latent attention tensors')\n"
           "    return dict(queries=q.shape[0], length=latent.shape[0], heads=q.shape[1], dim=d,\n"
           "                width=width, keep=keep, shift=block.bit_length()-1, blocks=scores.shape[1],\n"
           "                rows=scores.shape[0], bf16=int(weight.dtype == 'bf16'), completed=int(completed))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_latent_attention_blas_parameters(void) {
#define FIELD(name) {#name, "uint32_t", offsetof(Parameters, name), NULL}
    static const RedwoodParameter fields[] = {
        FIELD(queries), FIELD(length), FIELD(heads), FIELD(dim), FIELD(width),
        FIELD(keep), FIELD(shift), FIELD(blocks), FIELD(rows), FIELD(bf16), FIELD(completed)
    };
#undef FIELD
    static const size_t inputs[] = {4, 2, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_latent_attention_blas_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM | REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
