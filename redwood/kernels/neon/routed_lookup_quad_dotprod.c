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
    size_t tokens, routes, experts, rows, k, shared;
} Parameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->k || p->k % 16 || !p->experts || !p->rows ||
        p->experts > SIZE_MAX / p->rows / p->k || p->shared > 1 ||
        (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    size_t bank = p->experts * p->rows;
    if (items > SIZE_MAX / sizeof(int64_t) || items > SIZE_MAX / p->k / sizeof(int8_t) ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = (p->shared && items ? p->tokens : items) * p->k * sizeof(int8_t);
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / 4);
    inputs[3] = bank * (p->k / 16) * sizeof(uint16_t);
    inputs[4] = 256 * 4 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

enum { TILE = 8 };

typedef struct {
    const Parameters *p;
    const int8_t *x;
    const int64_t *indices;
    const uint8_t *codes;
    const float16_t *scales;
    const float *values;
    float *out;
    const RedwoodKernelContext *context;
    size_t tiles;
    int8x16_t low[2], high[2];
    bool split;
} Task;

// An integer table that separates into two independent nibbles fits in four registers.
static bool split_table(Task *t) {
    int8_t low[2][16], high[2][16];
    for (size_t code = 0; code < 256; ++code) {
        for (size_t j = 0; j < 4; ++j) {
            float value = t->values[code * 4 + j];
            if (!(value >= -128 && value <= 127) || (int8_t)value != value) return false;
            int8_t *part = j < 2 ? &low[j][code & 15] : &high[j - 2][code >> 4];
            if ((j < 2 ? code >> 4 : code & 15) && *part != value) return false;
            *part = (int8_t)value;
        }
    }
    for (size_t i = 0; i < 2; ++i) {
        t->low[i] = vld1q_s8(low[i]);
        t->high[i] = vld1q_s8(high[i]);
    }
    return true;
}

DOTPROD static RedwoodStatus project(void *opaque, size_t task, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t item = task / t->tiles, row = task % t->tiles * TILE;
    size_t expert = (size_t)t->indices[item];
    if (expert >= p->experts) return REDWOOD_ERROR;
    size_t count = p->rows - row < TILE ? p->rows - row : TILE;
    const int8_t *x = t->x + (p->shared ? item / p->routes : item) * p->k;
    size_t groups = p->k / 16;
    size_t base = (expert * p->rows + row) * groups;
    float32x4_t sums[TILE] = {0};
    size_t i = 0;
    if (t->split) {
        for (; i + 4 <= groups; i += 4) {
            if (!(i % 64) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            int8x16x4_t a = vld4q_s8(x + i * 16);
            for (size_t j = 0; j < count; ++j) {
                size_t index = base + j * groups + i;
                uint8x16_t ids = vld1q_u8(t->codes + index * 4);
                uint8x16_t lo = vandq_u8(ids, vdupq_n_u8(15)), hi = vshrq_n_u8(ids, 4);
                int32x4_t ab = dot_product(vdupq_n_s32(0), a.val[0], vqtbl1q_s8(t->low[0], lo));
                int32x4_t cd = dot_product(vdupq_n_s32(0), a.val[2], vqtbl1q_s8(t->high[0], hi));
                ab = dot_product(ab, a.val[1], vqtbl1q_s8(t->low[1], lo));
                cd = dot_product(cd, a.val[3], vqtbl1q_s8(t->high[1], hi));
                float32x4_t scale = vcvt_f32_f16(vld1_f16(t->scales + index));
                sums[j] = vfmaq_f32(sums[j], vcvtq_f32_s32(vaddq_s32(ab, cd)), scale);
            }
        }
    }
    // Arbitrary codebooks and the final one to three groups use direct lookup.
    for (; i < groups; ++i) {
        if (!(i % 64) && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        int16x8_t lo = vmovl_s8(vld1_s8(x + i * 16)), hi = vmovl_s8(vld1_s8(x + i * 16 + 8));
        float32x4_t a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
        float32x4_t b = vcvtq_f32_s32(vmovl_high_s16(lo));
        float32x4_t c = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
        float32x4_t d = vcvtq_f32_s32(vmovl_high_s16(hi));
        for (size_t j = 0; j < count; ++j) {
            size_t index = base + j * groups + i;
            const uint8_t *ids = t->codes + index * 4;
            float32x4_t ab = vmulq_f32(a, vld1q_f32(t->values + ids[0] * 4));
            float32x4_t cd = vmulq_f32(c, vld1q_f32(t->values + ids[2] * 4));
            ab = vfmaq_f32(ab, b, vld1q_f32(t->values + ids[1] * 4));
            cd = vfmaq_f32(cd, d, vld1q_f32(t->values + ids[3] * 4));
            sums[j] = vfmaq_n_f32(sums[j], vaddq_f32(ab, cd), t->scales[index]);
        }
    }
    for (size_t j = 0; j < count; ++j) t->out[item * p->rows + row + j] = vaddvq_f32(sums[j]);
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_routed_lookup_quad_dotprod(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;
    size_t tiles = (p->rows + TILE - 1) / TILE;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], outputs[0], context, tiles, {0}, {0}, false};
    task.split = split_table(&task);
    return context->thread_pool->run(context->thread_pool->context, tiles * p->tokens * p->routes, project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_routed_lookup_quad_dotprod_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor) -> tuple[Tensor, ...]:\n"
           "    tokens, routes = Dim(indices, 0), Dim(indices, 1)\n"
           "    rows, groups = Dim(codes, 1), Dim(scales, 2)\n"
           "    selected = Gather(codes, indices=indices)\n"
           "    scale_ids = Gather(scales, indices=indices)\n"
           "    decoded = Gather(values, indices=Reshape(Cast(selected, \"int64\"), (-1, 1)))\n"
           "    scale = Cast(scale_ids, \"fp32\")\n"
           "    blocks = Reshape(decoded, (tokens, routes, rows, groups, -1))\n"
           "    scaled = Mul(blocks, Reshape(scale, (tokens, routes, rows, groups, 1)))\n"
           "    weights = Reshape(scaled, (tokens, routes, rows, Dim(x, 3)))\n"
           "    return (Matmul(x, Permute(weights, (0, 1, 3, 2))),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values = inputs\n"
           "    out = c.outputs[0]\n"
           "    if tuple(v.dtype for v in inputs) != ('int8', 'int64', 'uint8', 'fp16', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected INT8 activations, int64 routes, byte codes, FP16 scales and FP32 table and result')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3, 3, 2):\n"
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
           "    if tuple(d.value for d in values.shape) != (256, 4):\n"
           "        raise ValueError('expected four values per code')\n"
           "    if not k or k % 16 or width.value != k // 4:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // 16:\n"
           "        raise ValueError('expected one scale per 16 weights')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    return dict(tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_routed_lookup_quad_dotprod_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
    };
    static const size_t inputs[] = {1, 8, 1, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 5, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_routed_lookup_quad_dotprod_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_DOTPROD};
    return &caps;
}
