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
} Parameters;

typedef struct {
    int8_t codes[256];
    float inverse;
    int32_t sum;
} Group;

typedef struct {
    const Parameters *p;
    const uint16_t *x;
    const uint8_t *packed;
    const uint16_t *scales, *offsets;
    uint16_t *out;
    Group *groups;
    const RedwoodKernelContext *ctx;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 256 || p->width > UINT32_MAX ||
        p->outputs > UINT32_MAX || p->tokens > UINT32_MAX ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width / 2, REDWOOD_UINT8, inputs + 1) ||
        !redwood_packed_payload_size(p->outputs, p->width / 256, REDWOOD_FP16, inputs + 2) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, REDWOOD_BF16, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = inputs[2];
    *scratch = p->tokens * (p->width / 256) * sizeof(Group);
    return REDWOOD_OK;
}

static inline int16x8_t quantize(const uint16_t *x, float multiplier) {
    uint16x8_t bits = vld1q_u16(x);
    float32x4_t a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16));
    float32x4_t b = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bits), 16));
    return vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a, multiplier))),
                        vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(b, multiplier))));
}

static RedwoodStatus prepare(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t groups = t->p->width / 256;
    for (size_t g = row * groups; g < (row + 1) * groups; ++g) {
        if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
        const uint16_t *x = t->x + g * 256;
        Group *a = t->groups + g;
        uint16x8_t peak = vdupq_n_u16(0);
        for (int k = 0; k < 256; k += 8) {
            peak = vmaxq_u16(peak, vandq_u16(vld1q_u16(x + k), vdupq_n_u16(0x7fff)));
        }
        uint16_t maximum = vmaxvq_u16(peak);
        if (maximum >= 0x7f80) return REDWOOD_ERROR;
        float multiplier = 127.0f / fmaxf(1e-5f, redwood_bf16(maximum));
        a->inverse = 1.0f / multiplier;
        int16x8_t total = vdupq_n_s16(0);
        for (int k = 0; k < 256; k += 32) {
            int8x16_t lo = vcombine_s8(vmovn_s16(quantize(x + k, multiplier)),
                                       vmovn_s16(quantize(x + k + 8, multiplier)));
            int8x16_t hi = vcombine_s8(vmovn_s16(quantize(x + k + 16, multiplier)),
                                       vmovn_s16(quantize(x + k + 24, multiplier)));
            total = vpadalq_s8(vpadalq_s8(total, lo), hi);
            vst1q_s8(a->codes + k, vuzp1q_s8(lo, hi));
            vst1q_s8(a->codes + k + 16, vuzp2q_s8(lo, hi));
        }
        a->sum = vaddlvq_s16(total);
    }
    return REDWOOD_OK;
}

DOTPROD static inline int32_t dot(const uint8_t *weights, const int8_t *x) {
    int32x4_t even = vdupq_n_s32(0), odd = even;
    for (int i = 0; i < 128; i += 16) {
        uint8x16_t bits = vld1q_u8(weights + i);
        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(bits, vdupq_n_u8(15)));
        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(bits, 4));
        even = dot_product(even, lo, vld1q_s8(x + 2 * i));
        odd = dot_product(odd, hi, vld1q_s8(x + 2 * i + 16));
    }
    return vaddvq_s32(vaddq_s32(even, odd));
}

DOTPROD static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t tiles = (p->outputs + 31) / 32, groups = p->width / 256;
    size_t row = tile / tiles, first = tile % tiles * 32;
    const Group *a = t->groups + row * groups;
    for (size_t j = first; j < first + 32 && j < p->outputs; ++j) {
        float result = 0;
        for (size_t i = 0; i < groups; ++i) {
            if ((i & 63) == 0 && t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
            size_t g = j * groups + i;
            int32_t product = dot(t->packed + g * 128, a[i].codes);
            float shifted = fmaf(redwood_fp16(t->offsets[g]), (float)a[i].sum, (float)product);
            result = fmaf(shifted, redwood_fp16(t->scales[g]) * a[i].inverse, result);
        }
        t->out[row * p->outputs + j] = redwood_to_bf16(result);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_affine_q4_i8(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], scratch, context};
    const RedwoodThreadPool *pool = context->thread_pool;
    RedwoodStatus status = p->tokens == 1 ? prepare(&task, 0, 0) : pool->run(pool->context, p->tokens, prepare, &task);
    if (status != REDWOOD_OK) return status;
    return pool->run(pool->context, p->tokens * ((p->outputs + 31) / 32), project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_affine_q4_i8_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "def pattern(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor):\n"
           "    codes, multiplier = QuantizeInt8(Reshape(x, (-1, 256)))\n"
           "    values = Div(Cast(codes, \"fp32\"), multiplier)\n"
           "    pairs = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(pairs, (-1, 256)), \"fp32\")\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), \"fp32\"))\n"
           "    weights = Mul(shifted, Cast(Reshape(scale, (-1, 1)), \"fp32\"))\n"
           "    matrix = Reshape(weights, (Dim(packed, 0), -1))\n"
           "    return (Cast(Linear(Reshape(values, (Dim(x, 0), -1)), matrix), \"bf16\"),)\n"
           "\n"
           "def bind(c):\n"
           "    x, w, s, b = (c.inputs[k] for k in (\"x\", \"packed\", \"scale\", \"offset\"))\n"
           "    y, = c.outputs\n"
           "    if (x.dtype, w.dtype, s.dtype, b.dtype, y.dtype) != (\"bf16\", \"uint8\", \"fp16\", \"fp16\", \"bf16\"):\n"
           "        raise ValueError(\"requires BF16 inputs, packed U8 weights and FP16 affine parameters\")\n"
           "    for t in (x, w, s, b, y):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError(\"requires contiguous matrices\")\n"
           "    n, k = w.shape[0], x.shape[1].value\n"
           "    if not k or k % 256 or w.shape[1].value != k // 2 or y.shape != (x.shape[0], n):\n"
           "        raise ValueError(\"requires complete 256-element groups\")\n"
           "    if s.shape != b.shape or s.shape[0] != n or s.shape[1].value != k // 256:\n"
           "        raise ValueError(\"one scale and offset per group required\")\n"
           "    return dict(tokens=x.shape[0], outputs=n, width=x.shape[1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_affine_q4_i8_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
    };
    static const size_t inputs[] = {2, 1, 2, 2}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields,
        4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_affine_q4_i8_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_DOTPROD | REDWOOD_CAP_LIBM};
    return &caps;
}
