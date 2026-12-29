#include "common.h"
#include <arm_neon.h>

typedef struct {
    size_t tokens, routes, experts, rows, k, pack, shared;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if ((p->pack != 1 && p->pack != 2) || !p->k || p->k % (32 / p->pack) || !p->experts || !p->rows ||
        p->experts > SIZE_MAX / p->rows / p->k || p->shared > 1 ||
        (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    size_t bank = p->experts * p->rows;
    if (items > SIZE_MAX / sizeof(int64_t) || items > SIZE_MAX / p->k / sizeof(uint16_t) ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = (p->shared && items ? p->tokens : items) * p->k * sizeof(uint16_t);
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / p->pack);
    inputs[3] = bank * (p->k / (32 / p->pack));
    inputs[4] = 256 * p->pack * sizeof(float);
    inputs[5] = 256 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

enum { TILE = 32, BLOCK = 512, BUCKETS = 256, MAX_BATCH = 8 };

typedef struct {
    uint16_t ids[MAX_BATCH];
    uint16_t size;
} Batch;

typedef struct {
    const Parameters *p;
    const RedwoodKernelContext *context;
    const uint16_t *x;
    const int64_t *indices;
    const uint8_t *codes, *scales;
    const float *values, *factors;
    float *out;
    size_t tiles;
    const Batch *batches;
    size_t start;
    uint8x16x2_t pairs[256];
    uint8x16_t fp8_lo, fp8_hi;
} Task;

// Normal E4M3 magnitudes shift by four mantissa bits and add 120 to
// the exponent. Wrap code 127 next to the low codes for the exceptions.
static inline uint16x8x2_t unpack_fp8(const Task *task, uint8x16_t ids) {
    uint8x16_t mask = vdupq_n_u8(127);
    uint8x16_t pos = vandq_u8(vaddq_u8(ids, vdupq_n_u8(1)), mask);
    uint8x16_t lo = vshlq_n_u8(ids, 4);
    uint8x16_t hi = vaddq_u8(vdupq_n_u8(60), vshrq_n_u8(vandq_u8(ids, mask), 4));
    lo = vqtbx1q_u8(lo, task->fp8_lo, pos);
    hi = vqtbx1q_u8(hi, task->fp8_hi, pos);
    hi = veorq_u8(hi, vbicq_u8(ids, mask));
    return (uint16x8x2_t){{vreinterpretq_u16_u8(vzip1q_u8(lo, hi)),
                           vreinterpretq_u16_u8(vzip2q_u8(lo, hi))}};
}

static bool single_table(Task *task) {
    uint8_t lo[16], hi[16], ids[16];
    for (size_t i = 0; i < 16; ++i) {
        uint32_t bits;
        memcpy(&bits, task->values + (i + 127) % 128, sizeof(bits));
        lo[i] = bits >> 16;
        hi[i] = bits >> 24;
        ids[i] = i;
    }
    task->fp8_lo = vld1q_u8(lo);
    task->fp8_hi = vld1q_u8(hi);
    for (size_t i = 0; i < 256; i += 16) {
        uint16_t words[16];
        vst1q_u16_x2(words, unpack_fp8(task, vaddq_u8(vld1q_u8(ids), vdupq_n_u8(i))));
        for (size_t j = 0; j < 16; ++j) {
            uint32_t original;
            memcpy(&original, task->values + i + j, sizeof(original));
            uint32_t decoded = (uint32_t)words[j] << 16;
            if (original != decoded && !((original ^ decoded) == 0x80000000u &&
                    isnan(task->values[i + j]))) return false;
        }
    }
    return true;
}

// Check that each nibble selects one independent value and that every
// scaled weight fits exactly in the high two bytes of an FP32 word.
static bool pair_tables(Task *task) {
    const float *v = task->values;
    for (size_t i = 0; i < 256; i++) {
        if (memcmp(v + 2 * i, v + 2 * (i % 16), sizeof(float)) ||
            memcmp(v + 2 * i + 1, v + 2 * (i / 16), sizeof(float))) return false;
    }
    for (size_t i = 0; i < 256; i++) {
        uint8_t lo[16], hi[16];
        for (size_t j = 0; j < 16; j++) {
            float w = task->factors[i] * v[2 * j];
            uint32_t bits;
            memcpy(&bits, &w, sizeof(bits));
            if (bits & 0xffff) return false;
            lo[j] = bits >> 16;
            hi[j] = bits >> 24;
        }
        task->pairs[i].val[0] = vld1q_u8(lo);
        task->pairs[i].val[1] = vld1q_u8(hi);
    }
    return true;
}

static inline float32x4_t widen(uint16x4_t x) {
    return vreinterpretq_f32_u32(vshll_n_u16(x, 16));
}

static inline float32x4x4_t decode(const Task *task, const uint8_t *codes, uint8_t scale, bool packed) {
    uint16x8_t a, b;
    if (packed) {
        uint8x8_t pairs = vld1_u8(codes);
        uint8x8x2_t ids = vzip_u8(vand_u8(pairs, vdup_n_u8(15)), vshr_n_u8(pairs, 4));
        uint8x16_t index = vcombine_u8(ids.val[0], ids.val[1]);
        uint8x16_t lo = vqtbl1q_u8(task->pairs[scale].val[0], index);
        uint8x16_t hi = vqtbl1q_u8(task->pairs[scale].val[1], index);
        a = vreinterpretq_u16_u8(vzip1q_u8(lo, hi));
        b = vreinterpretq_u16_u8(vzip2q_u8(lo, hi));
    } else {
        uint16x8x2_t words = unpack_fp8(task, vld1q_u8(codes));
        a = words.val[0];
        b = words.val[1];
    }
    float32x4x4_t w = {{widen(vget_low_u16(a)), widen(vget_high_u16(a)),
                         widen(vget_low_u16(b)), widen(vget_high_u16(b))}};
    if (!packed) {
        for (size_t j = 0; j < 4; ++j) {
            w.val[j] = vmulq_n_f32(w.val[j], task->factors[scale]);
        }
    }
    return w;
}

static inline __attribute__((always_inline)) RedwoodStatus grouped(
    const Task *task, size_t tile, size_t count, bool packed, size_t rows
) {
    const Parameters *p = task->p;
    const Batch *batch = task->batches + tile / task->tiles;
    size_t first = tile % task->tiles * TILE;
    size_t expert = task->indices[task->start + batch->ids[0]];
    const uint16_t *x[MAX_BATCH];
    float *out[MAX_BATCH];
    for (size_t i = 0; i < count; i++) {
        size_t item = task->start + batch->ids[i];
        x[i] = task->x + (p->shared ? item / p->routes : item) * p->k;
        out[i] = task->out + item * p->rows;
    }
    for (size_t row = first; row < first + TILE && row < p->rows; row += rows) {
        size_t index = expert * p->rows + row;
        const uint8_t *codes = task->codes + index * (p->k / (packed ? 2 : 1));
        const uint8_t *scales = task->scales + index * (p->k / (packed ? 16 : 32));
        float32x4_t sum[MAX_BATCH][4] = {0};
        for (size_t k = 0; k < p->k; k += 16) {
            if (!(k % 1024) && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            for (size_t r = 0; r < rows; ++r) {
                size_t pos = k + r * p->k;
                float32x4x4_t w = decode(task, codes + pos / (packed ? 2 : 1),
                                        scales[pos / (packed ? 16 : 32)], packed);
                for (size_t i = 0; i < count; ++i) {
                    for (size_t j = 0; j < 4; ++j) {
                        float32x4_t a = widen(vld1_u16(x[i] + k + j * 4));
                        sum[i][r] = vfmaq_f32(sum[i][r], a, w.val[j]);
                    }
                }
            }
        }
        for (size_t i = 0; i < count; ++i) {
            for (size_t r = 0; r < rows; ++r) {
                out[i][row + r] = vaddvq_f32(sum[i][r]);
            }
        }
    }
    return REDWOOD_OK;
}

// Keep independent accumulators for several rows and share weights across routes.
static inline __attribute__((always_inline)) RedwoodStatus project(const Task *task, size_t tile, bool packed) {
    switch (task->batches[tile / task->tiles].size) {
        case 1: return grouped(task, tile, 1, packed, 4);
        case 2: return grouped(task, tile, 2, packed, 4);
        case 3: return grouped(task, tile, 3, packed, 2);
        case 4: return grouped(task, tile, 4, packed, 2);
        case 5: return grouped(task, tile, 5, packed, 2);
        case 6: return grouped(task, tile, 6, packed, 2);
        case 7: return grouped(task, tile, 7, packed, 2);
        default: return grouped(task, tile, 8, packed, 2);
    }
}

static RedwoodStatus batch_project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    return task->p->pack == 2 ? project(task, tile, true) : project(task, tile, false);
}

static RedwoodStatus generic(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t item = tile / task->tiles;
    size_t expert = (size_t)task->indices[item];
    if (expert >= p->experts) return REDWOOD_ERROR;
    const uint16_t *x = task->x + (p->shared ? item / p->routes : item) * p->k;
    size_t first = tile % task->tiles * TILE;
    size_t group = 32 / p->pack;
    for (size_t row = first; row < first + TILE && row < p->rows; ++row) {
        size_t index = expert * p->rows + row;
        const uint8_t *codes = task->codes + index * (p->k / p->pack);
        const uint8_t *scales = task->scales + index * (p->k / group);
        float32x4_t sum = vdupq_n_f32(0);
        for (size_t k = 0; k < p->k; k += group) {
            if (!(k % 1024) && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float scale = task->factors[scales[k / group]];
            for (size_t i = k; i < k + group; i += 4) {
                float32x4_t a = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + i), 16));
                const float *table = task->values;
                float32x4_t weights;
                if (p->pack == 2) {
                    const uint8_t *ids = codes + i / 2;
                    weights = vcombine_f32(vld1_f32(table + 2 * ids[0]), vld1_f32(table + 2 * ids[1]));
                } else {
                    const uint8_t *ids = codes + i;
                    weights = (float32x4_t){table[ids[0]], table[ids[1]], table[ids[2]], table[ids[3]]};
                }
                sum = vfmaq_f32(sum, a, vmulq_n_f32(weights, scale));
            }
        }
        task->out[item * p->rows + row] = vaddvq_f32(sum);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_routed_lookup_neon(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;
    size_t tiles = (p->rows + TILE - 1) / TILE;
    Task task = {
        .p = p, .context = context, .x = inputs[0], .indices = inputs[1],
        .codes = inputs[2], .scales = inputs[3], .values = inputs[4], .factors = inputs[5],
        .out = outputs[0], .tiles = tiles
    };
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t items = p->tokens * p->routes;
    if (p->rows % 4 || !(p->pack == 2 ? pair_tables(&task) : single_table(&task))) {
        return pool->run(pool->context, items * tiles, generic, &task);
    }

    // Group a bounded block of routes without scratch. Colliding experts start a fresh batch.
    Batch batches[BLOCK];
    task.batches = batches;
    for (size_t start = 0; start < items; start += BLOCK) {
        task.start = start;
        Batch *current[BUCKETS] = {0};
        size_t count = 0;
        for (size_t i = 0; i < BLOCK && start + i < items; ++i) {
            size_t expert = task.indices[start + i];
            if (expert >= p->experts) return REDWOOD_ERROR;
            Batch *batch = current[expert % BUCKETS];
            if (!batch || batch->size == MAX_BATCH || (size_t)task.indices[start + batch->ids[0]] != expert) {
                batch = batches + count++;
                batch->size = 0;
                current[expert % BUCKETS] = batch;
            }
            batch->ids[batch->size++] = i;
        }
        RedwoodStatus status = pool->run(pool->context, count * tiles, batch_project, &task);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_neon_routed_lookup_neon_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values', 'factors')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor, factors: Tensor) -> tuple[Tensor, ...]:\n"
           "    tokens, routes = Dim(indices, 0), Dim(indices, 1)\n"
           "    rows, groups = Dim(codes, 1), Dim(scales, 2)\n"
           "    selected = Gather(codes, indices=indices)\n"
           "    scale_ids = Gather(scales, indices=indices)\n"
           "    decoded = Gather(values, indices=Reshape(Cast(selected, \"int64\"), (-1, 1)))\n"
           "    scale = Gather(factors, indices=Reshape(Cast(scale_ids, \"int64\"), (-1, 1)))\n"
           "    blocks = Reshape(decoded, (tokens, routes, rows, groups, -1))\n"
           "    scaled = Mul(blocks, Reshape(scale, (tokens, routes, rows, groups, 1)))\n"
           "    weights = Reshape(scaled, (tokens, routes, rows, Dim(x, 3)))\n"
           "    return (Matmul(x, Permute(weights, (0, 1, 3, 2))),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values, factors = inputs\n"
           "    out = c.outputs[0]\n"
           "    if tuple(v.dtype for v in inputs) != ('bf16', 'int64', 'uint8', 'uint8', 'fp32', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 activations, int64 routes, byte codes and FP32 tables and result')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3, 3, 2, 2):\n"
           "        raise ValueError('expected routed vectors, expert banks and lookup tables')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*inputs, out)):\n"
           "        raise ValueError('routed lookup requires contiguous tensors')\n"
           "    tokens, routes, one = indices.shape\n"
           "    if one.value != 1 or x.shape[0] != tokens or x.shape[2].value != 1:\n"
           "        raise ValueError('expected one index and one activation vector per route')\n"
           "    if x.shape[1].value != 1 and x.shape[1] != routes:\n"
           "        raise ValueError('expected shared or per-route activations')\n"
           "    experts, rows, width = codes.shape\n"
           "    k = x.shape[3].value\n"
           "    pack = values.shape[1].value\n"
           "    if values.shape[0].value != 256 or tuple(d.value for d in factors.shape) != (256, 1) or pack not in (1, 2):\n"
           "        raise ValueError('expected a scale and one or two values per byte')\n"
           "    group = 32 // pack\n"
           "    if not k or k % group or width.value != k // pack:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // group:\n"
           "        raise ValueError('expected one scale per 8 pairs or 32 single values')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, pack=pack, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_routed_lookup_neon_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"pack", "size_t", offsetof(Parameters, pack), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
    };
    static const size_t inputs[] = {2, 8, 1, 1, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 6, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_routed_lookup_neon_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON};
    return &caps;
}
