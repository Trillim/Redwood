#include "common.h"
#include <math.h>
#include <arm_neon.h>
#if defined(__APPLE__) && defined(__aarch64__)
/* AArch64 NEON is baseline; the macOS catalog does not read CPU feature flags. */
#define REDWOOD_NEON_REQUIRED UINT64_C(0)
#else
#define REDWOOD_NEON_REQUIRED REDWOOD_CAP_NEON
#endif

typedef struct {
    size_t count;
    uint32_t input_dtype;
    uint32_t output_dtype;
} Parameters;
typedef struct {
    void *output;
    const void *input;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static inline float32x4_t load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline void store4(void *data, size_t index, uint32_t dtype, float32x4_t value) {
    if (dtype == REDWOOD_FP32) {
        vst1q_f32((float *)data + index, value);
        return;
    }
    if (dtype == REDWOOD_FP16) {
        vst1_u16((uint16_t *)data + index, vreinterpret_u16_f16(vcvt_f16_f32(value)));
        return;
    }
    uint32x4_t bits = vreinterpretq_u32_f32(value);
    uint32x4_t upper = vshrq_n_u32(bits, 16);
    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
    uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
    uint32x4_t nan = vcgtq_u32(vandq_u32(bits, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
    rounded = vbslq_u32(nan, vorrq_u32(upper, vdupq_n_u32(0x40)), rounded);
    vst1_u16((uint16_t *)data + index, vmovn_u32(rounded));
}

static inline float32x4_t erf_scaled(float32x4_t x) {
    /* Fit -log2(w) / z with w = erfc(z / sqrt(2)) on 29,999 evenly spaced points
       in (0, 6], weighting residuals by w * z^0.8. Above 6, erf rounds to one. */
    float32x4_t z = vminq_f32(vabsq_f32(x), vdupq_n_f32(6.0f));
    float32x4_t p = vdupq_n_f32(-5.2531981482e-07f);
    p = vfmaq_f32(vdupq_n_f32(9.7160392145e-06f), p, z);
    p = vfmaq_f32(vdupq_n_f32(-7.5757813607e-05f), p, z);
    p = vfmaq_f32(vdupq_n_f32(2.8639250817e-04f), p, z);
    p = vfmaq_f32(vdupq_n_f32(-1.7958528813e-05f), p, z);
    p = vfmaq_f32(vdupq_n_f32(-6.9287319801e-03f), p, z);
    p = vfmaq_f32(vdupq_n_f32(5.2433769809e-02f), p, z);
    p = vfmaq_f32(vdupq_n_f32(4.5922163116e-01f), p, z);
    p = vfmaq_f32(vdupq_n_f32(1.1511042589e+00f), p, z);
    float32x4_t power = vnegq_f32(vmulq_f32(z, p));
    float32x4_t n = vrndnq_f32(power);
    float32x4_t r = vsubq_f32(power, n);
    /* Chebyshev interpolation of 2^r on [-0.5, 0.5]. */
    float32x4_t fraction = vdupq_n_f32(1.5461444738e-04f);
    fraction = vfmaq_f32(vdupq_n_f32(1.3400428178e-03f), fraction, r);
    fraction = vfmaq_f32(vdupq_n_f32(9.6180566784e-03f), fraction, r);
    fraction = vfmaq_f32(vdupq_n_f32(5.5503272267e-02f), fraction, r);
    fraction = vfmaq_f32(vdupq_n_f32(2.4022650922e-01f), fraction, r);
    fraction = vfmaq_f32(vdupq_n_f32(6.9314720670e-01f), fraction, r);
    fraction = vfmaq_f32(vdupq_n_f32(1.0000000000e+00f), fraction, r);
    int32x4_t scale = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    float32x4_t value = vfmsq_f32(vdupq_n_f32(1), fraction, vreinterpretq_f32_s32(scale));
    uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000));
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(value), sign));
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype))
        return REDWOOD_ERROR;
    if (p->count > SIZE_MAX / 4) return REDWOOD_ERROR;
    inputs[0] = p->count * redwood_itemsize(p->input_dtype);
    outputs[0] = p->count * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
}

/* Cover magnitudes [2^-12, 16) for both signs. Uncommon values use the same scalar expression. */
#define BF16_FIRST 0x3980
#define BF16_RANGE 2048

static inline uint16_t gelu_bf16(uint16_t bits) {
    float x = redwood_bf16(bits);
    return redwood_to_bf16(0.5f * x * (1.0f + erff(x * 0.7071067811865476f)));
}

static RedwoodStatus apply_bf16(const Task *t) {
    uint16_t table[2 * BF16_RANGE];
    for (size_t i = 0; i < BF16_RANGE; ++i) {
        table[i] = gelu_bf16(BF16_FIRST + i);
        table[i + BF16_RANGE] = gelu_bf16(BF16_FIRST + i + 0x8000);
    }
    const uint16_t *input = t->input;
    uint16_t *output = t->output;
    size_t count = t->p->count;
    for (size_t start = 0; start < count; start += 4096) {
        if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        size_t end = count - start < 4096 ? count : start + 4096;
        for (size_t i = start; i < end; ++i) {
            uint16_t bits = input[i];
            unsigned index = (bits & 0x7fffU) - BF16_FIRST;
            unsigned sign = (bits >> 15) * BF16_RANGE;
            output[i] = index < BF16_RANGE ? table[index + sign] : gelu_bf16(bits);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus apply(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
    size_t begin = tile * 4096, end = p->count - begin < 4096 ? p->count : begin + 4096;
    size_t i = begin;
    if (p->input_dtype == REDWOOD_FP16) {
        for (; i < end; ++i) {
            float x = redwood_load(t->input, i, p->input_dtype).f;
            float z = redwood_fp16(redwood_to_fp16(x * 0.70703125f));
            float cdf = redwood_fp16(redwood_to_fp16(erff(z)));
            float sum = redwood_fp16(redwood_to_fp16(cdf + 1.0f));
            float half = redwood_fp16(redwood_to_fp16(x * 0.5f));
            RedwoodValue value = {.f = redwood_fp16(redwood_to_fp16(half * sum))};
            redwood_store(t->output, i, p->output_dtype, value);
        }
        return REDWOOD_OK;
    }
    if (p->output_dtype != REDWOOD_FP32) {
        for (; end - i >= 4; i += 4) {
            float lanes[4];
            vst1q_f32(lanes, load4(t->input, i, p->input_dtype));
            for (size_t lane = 0; lane < 4; ++lane) {
                float x = lanes[lane];
                lanes[lane] = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
                if (p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_FP16) {
                    lanes[lane] = redwood_bf16(redwood_to_bf16(lanes[lane]));
                }
            }
            store4(t->output, i, p->output_dtype, vld1q_f32(lanes));
        }
        for (; i < end; ++i) {
            float x = redwood_load(t->input, i, p->input_dtype).f;
            RedwoodValue value = {.f = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f))};
            if (p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_FP16) {
                value.f = redwood_bf16(redwood_to_bf16(value.f));
            }
            redwood_store(t->output, i, p->output_dtype, value);
        }
        return REDWOOD_OK;
    }
    for (; end - i >= 4; i += 4) {
        float32x4_t x = load4(t->input, i, p->input_dtype);
        float32x4_t value = vaddq_f32(vdupq_n_f32(1), erf_scaled(x));
        store4(t->output, i, REDWOOD_FP32, vmulq_f32(vmulq_n_f32(x, 0.5f), value));
    }
    for (; i < end; ++i) {
        float x = redwood_load(t->input, i, p->input_dtype).f;
        RedwoodValue value = {.f = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f))};
        redwood_store(t->output, i, p->output_dtype, value);
    }
    return REDWOOD_OK;
}
static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (!parameters) return false;
    const Parameters *p = parameters;
    return output == 0 && input == 0 && p->input_dtype == p->output_dtype;
}
REDWOOD_KERNEL RedwoodStatus redwood_neon_gelu(void *const *outputs, const void *const *inputs, void *scratch,
                                                   const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    const Parameters *p = parameters;
    Task task = {outputs[0], inputs[0], p, context};
    if (p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 &&
        p->count >= 65536 && context->thread_pool->worker_count == 1 &&
        (((uintptr_t)inputs[0] | (uintptr_t)outputs[0]) & 1) == 0) {
        if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
        return apply_bf16(&task);
    }
    size_t tiles = p->count / 4096 + (p->count % 4096 != 0);
    size_t serial_limit = p->output_dtype == REDWOOD_FP32 ? 16384 : 4096;
    if (p->count <= serial_limit) {
        for (size_t tile = 0; tile < tiles; ++tile) {
            RedwoodStatus status = apply(&task, tile, 0);
            if (status != REDWOOD_OK) return status;
        }
        return REDWOOD_OK;
    }
    return context->thread_pool->run(context->thread_pool->context, tiles, apply, &task);
}
REDWOOD_KERNEL const char *redwood_neon_gelu_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _product, _contiguous_strides, _DTYPE_IDS\n"
           "def floating(*values):\n"
           "    for v in values:\n"
           "        if v.dtype not in ('fp16', 'bf16', 'fp32') or (v.strides or _contiguous_strides(v.shape)) != _contiguous_strides(v.shape):\n"
           "            raise ValueError('kernel requires contiguous floating tensors')\n"
           "def bind(c):\n"
           "    x,o=c.inputs['x'],c.outputs[0]\n"
           "    floating(x,o)\n"
           "    if x.shape != o.shape or c.attrs.get('approximate','none') != 'none':\n"
           "        raise ValueError('GELU requires matching shapes and the erf definition')\n"
           "    return dict(count=_product(o.shape),input_dtype=_DTYPE_IDS[x.dtype],output_dtype=_DTYPE_IDS[o.dtype])\n"
           "def pattern(x: Tensor,*,approximate: str = 'none',dtype: DType | None = None) -> tuple[Tensor,...]:\n"
           "    return (Gelu(x,approximate=approximate) if dtype is None else Cast(Gelu(x,approximate=approximate),dtype),)\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_gelu_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(Parameters, count), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 1, requirements, can_alias, inputs, outputs, 1};
    return &schema;
}
REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_gelu_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_NEON_REQUIRED | REDWOOD_CAP_LIBM};
    return &caps;
}
