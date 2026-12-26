#include "common.h"
#include <arm_neon.h>
#include <stdatomic.h>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>

typedef ssize_t (*MatmulWorkspace)(bool, bool, float, const BNNSNDArrayDescriptor *,
    const BNNSNDArrayDescriptor *, const BNNSNDArrayDescriptor *, const BNNSFilterParameters *);
typedef int (*Matmul)(bool, bool, float, const BNNSNDArrayDescriptor *,
    const BNNSNDArrayDescriptor *, const BNNSNDArrayDescriptor *, void *, const BNNSFilterParameters *);
#endif

typedef uint8x16_t Bytes;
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
    _Atomic size_t next;
    size_t block;
} Task;

#if defined(__apple_build_version__) && __clang_major__ <= 17
// Older Apple assemblers lose the function target across the builder's assembly step.
__asm__(
    ".irp reg,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n"
    ".set redwood_bf_v\\reg,\\reg\n"
    ".endr\n"
);
#define BF16
static inline uint16x4_t rounded(float32x4_t values) {
    uint16x4_t out;
    __asm__(".inst 0xea16800 | redwood_bf_%0 | (redwood_bf_%1 << 5)" : "=w"(out) : "w"(values));
    return out;
}
static inline float32x4_t bottom(float32x4_t sum, uint16x8_t a, uint16x8_t b) {
    __asm__(".inst 0x2ec0fc00 | redwood_bf_%0 | (redwood_bf_%1 << 5) | (redwood_bf_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
static inline float32x4_t top(float32x4_t sum, uint16x8_t a, uint16x8_t b) {
    __asm__(".inst 0x6ec0fc00 | redwood_bf_%0 | (redwood_bf_%1 << 5) | (redwood_bf_%2 << 16)"
        : "+w"(sum) : "w"(a), "w"(b));
    return sum;
}
#else
__asm__(".arch armv8.6-a+bf16");
#if defined(__clang__)
#define BF16 __attribute__((target("bf16")))
#else
#define BF16 __attribute__((target("+bf16")))
#endif
BF16 static inline uint16x4_t rounded(float32x4_t values) {
    return vreinterpret_u16_bf16(vcvt_bf16_f32(values));
}
BF16 static inline float32x4_t bottom(float32x4_t sum, uint16x8_t a, uint16x8_t b) {
    return vbfmlalbq_f32(sum, vreinterpretq_bf16_u16(a), vreinterpretq_bf16_u16(b));
}
BF16 static inline float32x4_t top(float32x4_t sum, uint16x8_t a, uint16x8_t b) {
    return vbfmlaltq_f32(sum, vreinterpretq_bf16_u16(a), vreinterpretq_bf16_u16(b));
}
#endif

// Build the 16 rounded BF16 values once per group, in register byte tables.
BF16 static inline float group(const Task *t, size_t g, const uint16_t *x, uint16_t *dest) {
    float32x4_t offset = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(t->offsets[g])));
    float32x4_t scale = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(t->scales[g])));
    uint16x4_t values[4];
    for (int i = 0; i < 4; ++i) {
        float32x4_t codes = vaddq_f32((float32x4_t){0, 1, 2, 3}, vdupq_n_f32(4 * i));
        values[i] = rounded(vmulq_f32(vaddq_f32(codes, offset), scale));
    }
    Bytes a = vreinterpretq_u8_u16(vcombine_u16(values[0], values[1]));
    Bytes b = vreinterpretq_u8_u16(vcombine_u16(values[2], values[3]));
    Bytes lo = vuzp1q_u8(a, b), hi = vuzp2q_u8(a, b);
    float32x4_t sa = vdupq_n_f32(0), sb = sa, sc = sa, sd = sa;
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
    for (int i = 0; i < 256; i += 32) {
        Bytes bytes = vld1q_u8(t->packed + g * 128 + i / 2);
        Bytes even = vandq_u8(bytes, vdupq_n_u8(15)), odd = vshrq_n_u8(bytes, 4);
        Bytes indices[] = {vzip1q_u8(even, odd), vzip2q_u8(even, odd)};
        for (int half = 0; half < 2; ++half) {
            int j = i + 16 * half;
            Bytes low = vqtbl1q_u8(lo, indices[half]), high = vqtbl1q_u8(hi, indices[half]);
            uint16x8_t first = vreinterpretq_u16_u8(vzip1q_u8(low, high));
            uint16x8_t last = vreinterpretq_u16_u8(vzip2q_u8(low, high));
            if (dest) {
                vst1q_u16(dest + j, first);
                vst1q_u16(dest + j + 8, last);
            } else {
                uint16x8_t u = vld1q_u16(x + j), v = vld1q_u16(x + j + 8);
                sa = bottom(sa, u, first);
                sb = top(sb, u, first);
                sc = bottom(sc, v, last);
                sd = top(sd, v, last);
            }
        }
    }
    // Interleave even and odd lanes to preserve the original FP32 reduction order.
    float32x4_t lhs = vaddq_f32(vzip1q_f32(sa, sb), vzip2q_f32(sa, sb));
    float32x4_t rhs = vaddq_f32(vzip1q_f32(sc, sd), vzip2q_f32(sc, sd));
    return vaddvq_f32(vaddq_f32(lhs, rhs));
}

BF16 static RedwoodStatus project(void *data, size_t index, size_t worker) {
    (void)worker;
    const Task *t = data;
    const Parameters *p = t->p;
    size_t block = t->block;
    size_t blocks = (p->outputs + block - 1) / block;
    size_t row = index / blocks, first = index % blocks * block;
    size_t groups = p->width / 256;
    for (size_t col = first; col < first + block && col < p->outputs; ++col) {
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

BF16 static RedwoodStatus tile(void *data, size_t lane, size_t worker) {
    (void)worker;
    Task *t = data;
    const Parameters *p = t->p;
    size_t columns = (p->outputs + N - 1) / N, rows = (p->tokens + M - 1) / M;
    float *a = t->scratch + lane * SPACE, *b = a + M * K, *out = b + N * K;
    uint16_t *weights = (uint16_t *)a;
    const RedwoodBlas *blas = redwood_blas(t->ctx);
    for (;;) {
        size_t id = atomic_fetch_add_explicit(&t->next, 1, memory_order_relaxed);
        if (id >= rows * columns) break;
        size_t r = id / columns * M, c = id % columns * N;
        size_t m = p->tokens - r < M ? p->tokens - r : M;
        size_t n = p->outputs - c < N ? p->outputs - c : N;
        for (size_t start = 0; start < p->width; start += K) {
            if (t->ctx->is_cancelled(t->ctx->cancellation_context)) return REDWOOD_CANCELLED;
            size_t k = p->width - start < K ? p->width - start : K;
            for (size_t i = 0; i < n; ++i) {
                size_t g = (c + i) * (p->width / 256) + start / 256;
                for (size_t j = 0; j < k; j += 256) {
                    group(t, g + j / 256, NULL, weights + i * k + j);
                }
            }
#if defined(__APPLE__)
            if (blas->matmul && blas->matmul_workspace) {
                float *partial = a + N * K / 2;
                float *work = partial + M * N;
                BNNSFilterParameters options = {.n_threads = 1};
                BNNSNDArrayDescriptor x = {.layout = BNNSDataLayoutRowMajorMatrix,
                    .size = {k, m}, .stride = {1, p->width}, .data_type = BNNSDataTypeBFloat16,
                    .data = (uint16_t *)t->x + r * p->width + start};
                BNNSNDArrayDescriptor w = {.layout = BNNSDataLayoutRowMajorMatrix,
                    .size = {k, n}, .data_type = BNNSDataTypeBFloat16, .data = weights};
                BNNSNDArrayDescriptor y = {.layout = BNNSDataLayoutRowMajorMatrix,
                    .size = {n, m}, .data_type = BNNSDataTypeFloat32, .data = start ? partial : out};
                MatmulWorkspace workspace = (MatmulWorkspace)blas->matmul_workspace;
                Matmul matmul = (Matmul)blas->matmul;
                ssize_t needed = workspace(false, true, 1.0f, &x, &w, &y, &options);
                if (needed >= 0 && (size_t)needed <= (size_t)(out - work) * sizeof(float)) {
                    if (matmul(false, true, 1.0f, &x, &w, &y, work, &options)) {
                        return REDWOOD_ERROR;
                    }
                    if (start) {
                        for (size_t i = 0; i < m * n; ++i) out[i] += partial[i];
                    }
                    continue;
                }
            }
#endif
            // SGEMM can reuse the BF16 tile's space for activations after widening the weights.
            for (size_t i = 0; i < n * k; ++i) b[i] = redwood_bf16(weights[i]);
            for (size_t i = 0; i < m; ++i) {
                const uint16_t *x = t->x + (r + i) * p->width + start;
                for (size_t j = 0; j < k; ++j) a[i * k + j] = redwood_bf16(x[j]);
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

REDWOOD_KERNEL RedwoodStatus redwood_neon_affine_q4_linear_bf16(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    if (!p->tokens || !p->outputs) return REDWOOD_OK;
    Task task = {p, inputs[0], inputs[1], inputs[2], inputs[3], outputs[0], context, scratch, 0, 0};
    if (p->tokens >= 8) return redwood_run_blas(context, LANES, tile, &task);
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t block = 16;
    // Split underfilled batches more finely and amortize task overhead on wide projections.
    if (p->tokens * p->outputs < 16 * pool->worker_count) block = 8;
    if (p->outputs >= 256 * pool->worker_count) block = 24;
    if (p->outputs >= 512 * pool->worker_count) block = 32;
    task.block = block;
    size_t blocks = (p->outputs + block - 1) / block;
    return pool->run(pool->context, p->tokens * blocks, project, &task);
}

REDWOOD_KERNEL const char *redwood_neon_affine_q4_linear_bf16_rdl(void) {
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

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_affine_q4_linear_bf16_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_affine_q4_linear_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON_BF16 | REDWOOD_CAP_NEON | REDWOOD_CAP_PLATFORM_BLAS};
    return &caps;
}
