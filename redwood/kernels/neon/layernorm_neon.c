#include "common.h"
#include <arm_neon.h>
#include <math.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
typedef struct {
    size_t rows, width;
    uint32_t input_dtype, weight_dtype, bias_dtype, output_dtype;
    float eps;
} Parameters;
typedef struct {
    void *output;
    const void *input, *weight, *bias;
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

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    uint32_t types[] = {p->input_dtype, p->weight_dtype, p->bias_dtype, p->output_dtype};
    for (size_t i = 0; i < 4; ++i)
        if (!redwood_float(types[i])) return REDWOOD_ERROR;
    if (!p->width || p->width > SIZE_MAX / 4 || p->rows > SIZE_MAX / 4 / p->width || !isfinite(p->eps) || p->eps < 0)
        return REDWOOD_ERROR;
    inputs[0] = p->rows * p->width * redwood_itemsize(p->input_dtype);
    inputs[1] = p->width * redwood_itemsize(p->weight_dtype);
    inputs[2] = p->width * redwood_itemsize(p->bias_dtype);
    outputs[0] = p->rows * p->width * redwood_itemsize(p->output_dtype);
    return REDWOOD_OK;
}
static inline uint16x4x4_t columns4(const uint16_t *x, size_t width) {
    uint16x4x2_t a = vtrn_u16(vld1_u16(x), vld1_u16(x + width));
    uint16x4x2_t b = vtrn_u16(vld1_u16(x + 2 * width), vld1_u16(x + 3 * width));
    uint32x2x2_t even = vtrn_u32(vreinterpret_u32_u16(a.val[0]), vreinterpret_u32_u16(b.val[0]));
    uint32x2x2_t odd = vtrn_u32(vreinterpret_u32_u16(a.val[1]), vreinterpret_u32_u16(b.val[1]));
    return (uint16x4x4_t){{vreinterpret_u16_u32(even.val[0]), vreinterpret_u16_u32(odd.val[0]),
                           vreinterpret_u16_u32(even.val[1]), vreinterpret_u16_u32(odd.val[1])}};
}

static RedwoodStatus normalize(void *opaque, size_t row, size_t worker);

/* Reduce independent rows together to keep the scalar BF16 rounding order. */
static RedwoodStatus normalize_bf16(void *opaque, size_t tile, size_t worker) {
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t groups = p->rows / 4;
    if (tile >= groups) return normalize(opaque, 4 * groups + (tile - groups), worker);
    size_t width = p->width;
    size_t offset = tile * 4 * width;
    const uint16_t *x = (const uint16_t *)t->input + offset;
    float32x4_t sum = vdupq_n_f32(0);
    for (size_t i = 0; i < width; i += 4) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        uint16x4x4_t columns = columns4(x + i, width);
        for (size_t j = 0; j < 4; ++j) {
            sum = vaddq_f32(sum, vreinterpretq_f32_u32(vshll_n_u16(columns.val[j], 16)));
        }
    }
    uint16_t rounded[4];
    store4(rounded, 0, REDWOOD_BF16, sum);
    float32x4_t count = vdupq_n_f32((float)width);
    float32x4_t center = vdivq_f32(load4(rounded, 0, REDWOOD_BF16), count);
    float32x4_t variance = vdupq_n_f32(0);
    for (size_t i = 0; i < width; i += 4) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        uint16x4x4_t columns = columns4(x + i, width);
        for (size_t j = 0; j < 4; ++j) {
            float32x4_t v = vsubq_f32(vreinterpretq_f32_u32(vshll_n_u16(columns.val[j], 16)), center);
            variance = vaddq_f32(variance, vmulq_f32(v, v));
        }
    }
    float32x4_t denominator = vsqrtq_f32(vaddq_f32(vdivq_f32(variance, count), vdupq_n_f32(p->eps)));
    for (size_t i = 0; i < width; i += 4) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        float32x4_t weight = load4(t->weight, i, p->weight_dtype);
        float32x4_t bias = load4(t->bias, i, p->bias_dtype);
        for (size_t r = 0; r < 4; ++r) {
            size_t index = r * width + i;
            float32x4_t v = vsubq_f32(load4(x, index, REDWOOD_BF16), vdupq_n_f32(center[r]));
            v = vdivq_f32(v, vdupq_n_f32(denominator[r]));
            store4(t->output, offset + index, REDWOOD_BF16, vaddq_f32(vmulq_f32(v, weight), bias));
        }
    }
    return REDWOOD_OK;
}
static RedwoodStatus normalize(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    if (t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
    size_t offset = row * p->width;
    /* Vectorize loads and squares, keeping both reductions in scalar order. */
    float mean = 0.0f;
    size_t i = 0;
    for (; p->width - i >= 4; i += 4) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        float32x4_t v = load4(t->input, offset + i, p->input_dtype);
        for (size_t j = 0; j < 4; ++j) mean += v[j];
    }
    for (; i < p->width; ++i) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        mean += redwood_load(t->input, offset + i, p->input_dtype).f;
    }
    /* Sum retains the input dtype before Mean promotes the division to FP32. */
    if (p->input_dtype == REDWOOD_BF16) mean = redwood_bf16(redwood_to_bf16(mean));
    if (p->input_dtype == REDWOOD_FP16) mean = redwood_fp16(redwood_to_fp16(mean));
    mean /= (float)p->width;
    float32x4_t center = vdupq_n_f32(mean);
    float variance = 0.0f;
    i = 0;
    if (p->output_dtype != REDWOOD_FP32) {
        for (; p->width - i >= 4; i += 4) {
            if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            float32x4_t v = vsubq_f32(load4(t->input, offset + i, p->input_dtype), center);
            float32x4_t squared = vmulq_f32(v, v);
            for (size_t j = 0; j < 4; ++j) variance += squared[j];
        }
        for (; i < p->width; ++i) {
            if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            float value = redwood_load(t->input, offset + i, p->input_dtype).f - mean;
            variance += value * value;
        }
    } else {
        float32x4_t total = vdupq_n_f32(0);
        for (; p->width - i >= 4; i += 4) {
            if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            float32x4_t v = vsubq_f32(load4(t->input, offset + i, p->input_dtype), center);
            total = vaddq_f32(total, vmulq_f32(v, v));
        }
        variance = vaddvq_f32(total);
        for (; i < p->width; ++i) {
            float v = redwood_load(t->input, offset + i, p->input_dtype).f - mean;
            variance += v * v;
        }
    }
    float denominator = sqrtf(variance / (float)p->width + p->eps);
    float32x4_t divisor = vdupq_n_f32(denominator);
    i = 0;
    for (; p->width - i >= 4; i += 4) {
        if ((i & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
        float32x4_t v = vdivq_f32(vsubq_f32(load4(t->input, offset + i, p->input_dtype), center), divisor);
        v = vaddq_f32(vmulq_f32(v, load4(t->weight, i, p->weight_dtype)), load4(t->bias, i, p->bias_dtype));
        store4(t->output, offset + i, p->output_dtype, v);
    }
    for (; i < p->width; ++i) {
        RedwoodValue v = {.f = (redwood_load(t->input, offset + i, p->input_dtype).f - mean) / denominator *
                                   redwood_load(t->weight, i, p->weight_dtype).f +
                               redwood_load(t->bias, i, p->bias_dtype).f};
        redwood_store(t->output, offset + i, p->output_dtype, v);
    }
    return REDWOOD_OK;
}

static RedwoodStatus normalize_rows(void *opaque, size_t block, size_t worker) {
    const Task *task = opaque;
    size_t first = block * 16;
    size_t end = task->p->rows - first < 16 ? task->p->rows : first + 16;
    for (size_t row = first; row < end; ++row) {
        RedwoodStatus status = normalize(opaque, row, worker);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (!parameters) return false;
    const Parameters *p = parameters;
    return output == 0 && input == 0 && p->input_dtype == p->output_dtype;
}
REDWOOD_KERNEL RedwoodStatus redwood_neon_layernorm(void *const *outputs, const void *const *inputs, void *scratch,
                                                        const void *parameters, const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    (void)scratch;
    const Parameters *p = parameters;
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context};
    if (p->input_dtype == REDWOOD_BF16 && p->output_dtype == REDWOOD_BF16 &&
        p->width % 4 == 0 && p->rows >= 4) {
        size_t tiles = p->rows / 4 + p->rows % 4;
        return context->thread_pool->run(context->thread_pool->context, tiles, normalize_bf16, &task);
    }
    if (p->rows >= 128 && p->width <= 1024) {
        return context->thread_pool->run(context->thread_pool->context, (p->rows + 15) / 16, normalize_rows, &task);
    }
    return p->rows == 1 ? normalize(&task, 0, 0)
                        : context->thread_pool->run(context->thread_pool->context, p->rows, normalize, &task);
}
REDWOOD_KERNEL const char *redwood_neon_layernorm_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _product, _contiguous_strides, _DTYPE_IDS\n"
           "def floating(*values):\n"
           "    for v in values:\n"
           "        if v.dtype not in ('fp16', 'bf16', 'fp32') or (v.strides or _contiguous_strides(v.shape)) != _contiguous_strides(v.shape):\n"
           "            raise ValueError('kernel requires contiguous floating tensors')\n"
           "from redwood.compiler.kernels.bindings import _rmsnorm\n"
           "def bind(c):\n"
           "    x,w,b,o=c.inputs['x'],c.inputs['weight'],c.inputs['bias'],c.outputs[0]\n"
           "    floating(x,w,b,o)\n"
           "    if c.attrs.get('axes',(-1,)) != (-1,) or not x.shape or b.shape != x.shape[-1:] or o.shape != x.shape:\n"
           "        raise ValueError('LayerNorm requires a final channel axis and matching affine vectors')\n"
           "    p=_rmsnorm(c)\n"
           "    return {k:v for k,v in p.items() if k not in ('storage_rows','storage_columns','weight_offset')} | dict(bias_dtype=_DTYPE_IDS[b.dtype])\n"
           "def pattern(x: Tensor,weight: Tensor,bias: Tensor,*,axes: tuple[int,...] = (-1,),eps: float = 1e-5,dtype: DType | None = None) -> tuple[Tensor,...]:\n"
           "    return (LayerNorm(x,weight=weight,bias=bias,axes=axes,eps=eps) if dtype is None else Cast(LayerNorm(x,weight=weight,bias=bias,axes=axes,eps=eps),dtype),)\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_layernorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"eps", "float", offsetof(Parameters, eps), NULL},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 7, fields, 3, 1, requirements, can_alias, inputs, outputs, 1};
    return &schema;
}
REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_layernorm_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM};
    return &capabilities;
}
