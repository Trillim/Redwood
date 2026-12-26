#include "common.h"
#include <arm_neon.h>

typedef uint8x16_t Bytes;

static inline float32x4_t widen(uint16x4_t bits) {
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline float dot(const uint16_t *x, const uint8_t *p, Bytes lo, Bytes hi, float *out) {
    float32x4_t sa = vdupq_n_f32(0), sb = sa, sc = sa, sd = sa;
    for (int i = 0; i < 256; i += 16) {
        uint8x8_t pair = vld1_u8(p + i / 2);
        uint8x8x2_t codes = vzip_u8(vand_u8(pair, vdup_n_u8(15)), vshr_n_u8(pair, 4));
        uint8x16_t index = vcombine_u8(codes.val[0], codes.val[1]);
        Bytes l = vqtbl1q_u8(lo, index), h = vqtbl1q_u8(hi, index);
        uint16x8_t first = vreinterpretq_u16_u8(vzip1q_u8(l, h));
        uint16x8_t last = vreinterpretq_u16_u8(vzip2q_u8(l, h));
        float32x4_t a = widen(vget_low_u16(first)), b = widen(vget_high_u16(first));
        float32x4_t c = widen(vget_low_u16(last)), d = widen(vget_high_u16(last));
        if (out) {
            vst1q_f32(out + i, a);
            vst1q_f32(out + i + 4, b);
            vst1q_f32(out + i + 8, c);
            vst1q_f32(out + i + 12, d);
        } else {
            sa = vfmaq_f32(sa, a, widen(vld1_u16(x + i)));
            sb = vfmaq_f32(sb, b, widen(vld1_u16(x + i + 4)));
            sc = vfmaq_f32(sc, c, widen(vld1_u16(x + i + 8)));
            sd = vfmaq_f32(sd, d, widen(vld1_u16(x + i + 12)));
        }
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(sa, sb), vaddq_f32(sc, sd)));
}

enum { M = 256, N = 128, K = 512, LANES = 32, SPACE = (M + N) * K + M * N };

typedef struct {
    size_t tokens, width, outputs;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || p->width % 256 || p->width > UINT32_MAX ||
        p->outputs > UINT32_MAX / 32 || p->tokens > UINT32_MAX ||
        !redwood_packed_payload_size(p->tokens, p->width, REDWOOD_BF16, inputs) ||
        !redwood_packed_payload_size(p->outputs, p->width / 2, REDWOOD_UINT8, inputs + 1) ||
        !redwood_packed_payload_size(p->outputs, p->width / 256, REDWOOD_FP16, inputs + 2) ||
        !redwood_packed_payload_size(p->tokens, p->outputs, REDWOOD_BF16, outputs)) {
        return REDWOOD_ERROR;
    }
    inputs[3] = inputs[2];
    *scratch = p->tokens >= 8 ? LANES * SPACE * sizeof(float) : 0;
    return REDWOOD_OK;
}

typedef struct {
    const Parameters *p;
    const uint16_t *x;
    const uint8_t *packed;
    const uint16_t *scales, *offsets;
    uint16_t *out;
    const RedwoodKernelContext *ctx;
    float *scratch;
} Task;

// Reuse the 16 rounded BF16 values across each group, in register byte tables.
static inline float group(const Task *t, size_t g, const uint16_t *x, float *dest) {
    float offset = redwood_fp16(t->offsets[g]), scale = redwood_fp16(t->scales[g]);
    uint8_t low[16], high[16];
    for (int i = 0; i < 16; ++i) {
        uint16_t bits = redwood_to_bf16((i + offset) * scale);
        low[i] = (uint8_t)bits;
        high[i] = (uint8_t)(bits >> 8);
    }
    Bytes lo, hi;
    memcpy(&lo, low, 16);
    memcpy(&hi, high, 16);
    return dot(x, t->packed + g * 128, lo, hi, dest);
}

enum { BLOCK = 16 };

static RedwoodStatus project(void *data, size_t index, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t blocks = (p->outputs + BLOCK - 1) / BLOCK;
    size_t row = index / blocks, first = index % blocks * BLOCK;
    size_t groups = p->width / 256;
    for (size_t col = first; col < first + BLOCK && col < p->outputs; ++col) {
        float sum = 0;
        for (size_t g = 0; g < groups; ++g) {
            if (!(g % 16) && t->ctx->is_cancelled(t->ctx->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            sum += group(t, col * groups + g, t->x + row * p->width + g * 256, NULL);
        }
        t->out[row * p->outputs + col] = redwood_to_bf16(sum);
    }
    return REDWOOD_OK;
}

static RedwoodStatus tile(void *data, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t columns = (p->outputs + N - 1) / N, rows = (p->tokens + M - 1) / M;
    float *a = t->scratch + lane * SPACE, *b = a + M * K, *out = b + N * K;
    const RedwoodBlas *blas = redwood_blas(t->ctx);
    for (size_t id = lane; id < rows * columns; id += LANES) {
        size_t r = id / columns * M, c = id % columns * N;
        size_t m = p->tokens - r < M ? p->tokens - r : M;
        size_t n = p->outputs - c < N ? p->outputs - c : N;
        for (size_t start = 0; start < p->width; start += K) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
            size_t k = p->width - start < K ? p->width - start : K;
            for (size_t i = 0; i < m; ++i) {
                const uint16_t *x = t->x + (r + i) * p->width + start;
                for (size_t j = 0; j < k; ++j) a[i * k + j] = redwood_bf16(x[j]);
            }
            for (size_t i = 0; i < n; ++i) {
                size_t g = (c + i) * (p->width / 256) + start / 256;
                for (size_t j = 0; j < k; j += 256) {
                    group(t, g + j / 256, NULL, b + i * k + j);
                }
            }
            blas->sgemm(101, 111, 112, (int)m, (int)n, (int)k, 1.0f, a, (int)k,
                        b, (int)k, start ? 1.0f : 0.0f, out, (int)n);
        }
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < n; ++j) {
                t->out[(r + i) * p->outputs + c + j] = redwood_to_bf16(out[i * n + j]);
            }
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_affine_q4_linear(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], context, scratch};
    if (p->tokens >= 8) return redwood_run_blas(context, LANES, tile, &task);
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t blocks = (p->outputs + BLOCK - 1) / BLOCK;
    return pool->run(pool->context, p->tokens * blocks, project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_affine_q4_linear_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "def pattern(x: Tensor, packed: Tensor, scale: Tensor, offset: Tensor) -> tuple[Tensor, ...]:\n"
           "    codes = Stack((Mod(packed, 16), FloorDiv(packed, 16)), axis=2, rank=2)\n"
           "    groups = Cast(Reshape(codes, (-1, 256)), 'fp32')\n"
           "    shifted = Add(groups, Cast(Reshape(offset, (-1, 1)), 'fp32'))\n"
           "    values = Mul(shifted, Cast(Reshape(scale, (-1, 1)), 'fp32'))\n"
           "    weight = Cast(Reshape(values, (Dim(packed, 0), -1)), 'bf16')\n"
           "    return (Linear(x, weight),)\n"
           "def bind(c):\n"
           "    x, packed, scale, offset = (c.inputs[k] for k in ('x', 'packed', 'scale', 'offset'))\n"
           "    out = c.outputs[0]\n"
           "    if (x.dtype, packed.dtype, scale.dtype, offset.dtype) != ('bf16', 'uint8', 'fp16', 'fp16') or out.dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 input and U8 codes with FP16 scales and offsets')\n"
           "    for t in (x, packed, scale, offset, out):\n"
           "        if len(t.shape) != 2 or (t.strides and t.strides != _contiguous_strides(t.shape)):\n"
           "            raise ValueError('requires contiguous matrices')\n"
           "    width, rows = x.shape[1].value, packed.shape[0]\n"
           "    if not width or width % 256 or packed.shape[1].value != width // 2 or out.shape != (x.shape[0], rows):\n"
           "        raise ValueError('requires complete groups of 256 weights per row')\n"
           "    if offset.shape != scale.shape or scale.shape[0] != rows or scale.shape[1].value != width // 256:\n"
           "        raise ValueError('requires matching group parameters')\n"
           "    return dict(tokens=x.shape[0], outputs=rows, width=width)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_affine_q4_linear_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_affine_q4_linear_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
