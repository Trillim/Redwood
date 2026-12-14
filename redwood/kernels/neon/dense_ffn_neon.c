#include "common.h"
#include <arm_neon.h>
#include <math.h>

/* Gated projection. */

typedef struct {
    size_t batches;
    size_t m;
    size_t n;
    size_t k;
    size_t rank;
    const size_t *batch_shape;
    const size_t *a_batch_strides;
    const size_t *b_batch_strides;
    size_t a_row_stride;
    size_t a_col_stride;
    size_t b_row_stride;
    size_t b_col_stride;
    uint32_t a_dtype;
    uint32_t b_dtype;
    uint32_t out_dtype;
    size_t a_storage_rows;
    size_t a_storage_columns;
    size_t b_storage_rows;
    size_t b_storage_columns;
} DenseGluParameters;

typedef struct {
    void *output;
    const void *a;
    const void *b;
    const void *up;
    const DenseGluParameters *p;
    const RedwoodKernelContext *context;
} DenseGluTask;

static bool dense_glu_precise(const DenseGluParameters *p) {
    return p->out_dtype != REDWOOD_FP32;
}

static size_t dense_glu_tile_rows(const DenseGluParameters *p) {
    return !dense_glu_precise(p) && p->m >= 12 && p->a_col_stride == 1 && p->b_row_stride == 1 ? 6 : 4;
}

static bool dense_glu_matrix_span(size_t base, size_t rows, size_t columns,
                        size_t row_stride, size_t col_stride, size_t capacity) {
    if (rows == 0 || columns == 0) {
        return true;
    }
    if (base >= capacity || (row_stride != 0 && rows - 1 > (capacity - 1 - base) / row_stride)) {
        return false;
    }
    base += (rows - 1) * row_stride;
    return col_stride == 0 || columns - 1 <= (capacity - 1 - base) / col_stride;
}

static RedwoodStatus dense_glu_requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const DenseGluParameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) ||
        p->out_dtype != REDWOOD_FP32 || p->rank != 0 || p->batches != 1 ||
        p->a_col_stride != 1 || p->b_row_stride != 1 || p->b_col_stride != p->k ||
        (p->a_dtype == p->b_dtype && p->a_dtype != REDWOOD_FP32)) {
        return REDWOOD_ERROR;
    }
    if (p->batches == 0 || p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    size_t a_span, b_span;
    if (!redwood_span(p->rank, p->batch_shape, p->a_batch_strides, &a_span) ||
        !redwood_span(p->rank, p->batch_shape, p->b_batch_strides, &b_span) ||
        p->m > SIZE_MAX / p->n || p->batches > SIZE_MAX / (p->m * p->n) ||
        p->batches * p->m * p->n > SIZE_MAX / redwood_itemsize(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t batches = 1;
    for (size_t axis = 0; axis < p->rank; ++axis) {
        if (p->batch_shape[axis] != 0 && batches > SIZE_MAX / p->batch_shape[axis]) {
            return REDWOOD_ERROR;
        }
        batches *= p->batch_shape[axis];
    }
    if (batches != p->batches) {
        return REDWOOD_ERROR;
    }
    if (p->k != 0) {
        if ((p->a_storage_columns != 0 && p->a_storage_rows > SIZE_MAX / redwood_itemsize(p->a_dtype) / p->a_storage_columns) ||
            (p->b_storage_columns != 0 && p->b_storage_rows > SIZE_MAX / redwood_itemsize(p->b_dtype) / p->b_storage_columns)) {
            return REDWOOD_ERROR;
        }
        size_t a_count = p->a_storage_rows * p->a_storage_columns;
        size_t b_count = p->b_storage_rows * p->b_storage_columns;
        if (!dense_glu_matrix_span(a_span ? a_span - 1 : 0, p->m, p->k, p->a_row_stride, p->a_col_stride, a_count) ||
            !dense_glu_matrix_span(b_span ? b_span - 1 : 0, p->k, p->n, p->b_row_stride, p->b_col_stride, b_count)) {
            return REDWOOD_ERROR;
        }
        inputs[0] = a_count * redwood_itemsize(p->a_dtype);
        inputs[1] = b_count * redwood_itemsize(p->b_dtype);
    }
    inputs[2] = inputs[1];
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    return REDWOOD_OK;
}

static inline float32x4_t dense_glu_load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline float activate(float gate, float up) {
    float e = expf(-fabsf(gate));
    float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    return (gate * sigmoid) * up;
}

static inline float32x4_t exp_negative(float32x4_t x) {
    float32x4_t original = x;
    x = vmaxq_f32(vdupq_n_f32(-104.0f), vminq_f32(x, vdupq_n_f32(0)));
    float32x4_t n = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmaq_f32(r, n, vdupq_n_f32(0.00021219444005469058f));
    /* Range reduction bounds |r| by ln(2)/2 for the degree-seven polynomial. */
    float32x4_t value = vdupq_n_f32(1.0f / 5040.0f);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(0.5f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    int32x4_t exponent = vcvtq_s32_f32(n);
    int32x4_t low = vminq_s32(vaddq_s32(exponent, vdupq_n_s32(126)), vdupq_n_s32(0));
    int32x4_t high = vsubq_s32(exponent, low);
    float32x4_t main_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(high, vdupq_n_s32(127)), 23));
    float32x4_t tail_scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(low, vdupq_n_s32(127)), 23));
    value = vmulq_f32(vmulq_f32(value, main_scale), tail_scale);
    return vbslq_f32(vceqq_f32(original, original), value, original);
}

static inline float32x4_t activate4(float32x4_t gate, float32x4_t up) {
    float32x4_t e = exp_negative(vnegq_f32(vabsq_f32(gate)));
    float32x4_t denominator = vaddq_f32(vdupq_n_f32(1), e);
    float32x4_t positive = vdivq_f32(vdupq_n_f32(1), denominator);
    float32x4_t negative = vdivq_f32(e, denominator);
    float32x4_t probability = vbslq_f32(vcgeq_f32(gate, vdupq_n_f32(0)), positive, negative);
    float32x4_t value = vmulq_f32(vmulq_f32(gate, probability), up);
    uint32x4_t sensitive = vorrq_u32(vcgtq_f32(vabsq_f32(gate), vdupq_n_f32(80)),
                                    vcgtq_f32(vabsq_f32(up), vdupq_n_f32(1e30f)));
    sensitive = vorrq_u32(sensitive, vmvnq_u32(vandq_u32(vceqq_f32(gate, gate), vceqq_f32(up, up))));
    if (vmaxvq_u32(sensitive) != 0) {
        uint32_t mask[4];
        float gates[4], ups[4], values[4];
        vst1q_u32(mask, sensitive);
        vst1q_f32(gates, gate);
        vst1q_f32(ups, up);
        vst1q_f32(values, value);
        for (size_t lane = 0; lane < 4; ++lane) {
            if (mask[lane]) {
                values[lane] = activate(gates[lane], ups[lane]);
            }
        }
        value = vld1q_f32(values);
    }
    return value;
}

static inline void dense_glu_store(const DenseGluTask *t, size_t index, float gate, float up) {
    ((float *)t->output)[index] = activate(gate, up);
}

typedef struct {
    float32x4_t low;
    float32x4_t high;
} DenseGluVectorPair;

static inline DenseGluVectorPair dense_glu_load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        const float *p = (const float *)data + index;
        DenseGluVectorPair value = {vld1q_f32(p), vld1q_f32(p + 4)};
        return value;
    }
    uint16x8_t bits = vld1q_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        DenseGluVectorPair value = {vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(bits))),
                            vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(bits)))};
        return value;
    }
    DenseGluVectorPair value = {vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16)),
                        vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bits), 16))};
    return value;
}

static inline __attribute__((always_inline)) RedwoodStatus dense_glu_decode_typed_tile(const DenseGluTask *t, size_t a_base, size_t b_base,
                                 size_t output, size_t first, size_t last, uint32_t a_dtype, uint32_t b_dtype) {
    const DenseGluParameters *p = t->p;
    float gates[4], ups[4];
    size_t buffered = 0;
    for (size_t column = first; column < last; ++column) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t weight = b_base + column * p->b_col_stride;
        float32x4_t g0 = vdupq_n_f32(0), g1 = g0, g2 = g0, g3 = g0;
        float32x4_t u0 = g0, u1 = g0, u2 = g0, u3 = g0;
        size_t k = 0;
        for (; p->k - k >= 16; k += 16) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            DenseGluVectorPair x0 = dense_glu_load8(t->a, a_base + k, a_dtype);
            DenseGluVectorPair x1 = dense_glu_load8(t->a, a_base + k + 8, a_dtype);
            DenseGluVectorPair gate = dense_glu_load8(t->b, weight + k, b_dtype);
            DenseGluVectorPair up = dense_glu_load8(t->up, weight + k, b_dtype);
            g0 = vfmaq_f32(g0, x0.low, gate.low);
            g1 = vfmaq_f32(g1, x0.high, gate.high);
            u0 = vfmaq_f32(u0, x0.low, up.low);
            u1 = vfmaq_f32(u1, x0.high, up.high);
            gate = dense_glu_load8(t->b, weight + k + 8, b_dtype);
            up = dense_glu_load8(t->up, weight + k + 8, b_dtype);
            g2 = vfmaq_f32(g2, x1.low, gate.low);
            g3 = vfmaq_f32(g3, x1.high, gate.high);
            u2 = vfmaq_f32(u2, x1.low, up.low);
            u3 = vfmaq_f32(u3, x1.high, up.high);
        }
        for (; p->k - k >= 4; k += 4) {
            float32x4_t x = dense_glu_load4(t->a, a_base + k, a_dtype);
            g0 = vfmaq_f32(g0, x, dense_glu_load4(t->b, weight + k, b_dtype));
            u0 = vfmaq_f32(u0, x, dense_glu_load4(t->up, weight + k, b_dtype));
        }
        float gate = vaddvq_f32(vaddq_f32(vaddq_f32(g0, g1), vaddq_f32(g2, g3)));
        float up = vaddvq_f32(vaddq_f32(vaddq_f32(u0, u1), vaddq_f32(u2, u3)));
        for (; k < p->k; ++k) {
            float x = redwood_load(t->a, a_base + k, a_dtype).f;
            gate = fmaf(x, redwood_load(t->b, weight + k, b_dtype).f, gate);
            up = fmaf(x, redwood_load(t->up, weight + k, b_dtype).f, up);
        }
        gates[buffered] = gate;
        ups[buffered] = up;
        if (++buffered == 4) {
            vst1q_f32((float *)t->output + output + column - 3,
                      activate4(vld1q_f32(gates), vld1q_f32(ups)));
            buffered = 0;
        }
    }
    for (size_t lane = 0; lane < buffered; ++lane) {
        dense_glu_store(t, output + last - buffered + lane, gates[lane], ups[lane]);
    }
    return REDWOOD_OK;
}

static RedwoodStatus dense_glu_decode_tile(const DenseGluTask *t, size_t a_base, size_t b_base,
                                 size_t output, size_t first, size_t last) {
    const DenseGluParameters *p = t->p;
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_BF16) {
        return dense_glu_decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_FP32, REDWOOD_BF16);
    }
    return dense_glu_decode_typed_tile(t, a_base, b_base, output, first, last, p->a_dtype, p->b_dtype);
}

static RedwoodStatus project_tile(const DenseGluTask *t, size_t a_base, size_t b_base,
                                  size_t output, size_t rows, size_t first, size_t last) {
    const DenseGluParameters *p = t->p;
    for (size_t column = first; column < last; column += 2) {
        size_t columns = last - column < 2 ? last - column : 2;
        float32x4_t g00 = vdupq_n_f32(0);
        float32x4_t g01 = vdupq_n_f32(0);
        float32x4_t g10 = vdupq_n_f32(0);
        float32x4_t g11 = vdupq_n_f32(0);
        float32x4_t g20 = vdupq_n_f32(0);
        float32x4_t g21 = vdupq_n_f32(0);
        float32x4_t g30 = vdupq_n_f32(0);
        float32x4_t g31 = vdupq_n_f32(0);
        float32x4_t g40 = vdupq_n_f32(0);
        float32x4_t g41 = vdupq_n_f32(0);
        float32x4_t g50 = vdupq_n_f32(0);
        float32x4_t g51 = vdupq_n_f32(0);
        float32x4_t u00 = vdupq_n_f32(0);
        float32x4_t u01 = vdupq_n_f32(0);
        float32x4_t u10 = vdupq_n_f32(0);
        float32x4_t u11 = vdupq_n_f32(0);
        float32x4_t u20 = vdupq_n_f32(0);
        float32x4_t u21 = vdupq_n_f32(0);
        float32x4_t u30 = vdupq_n_f32(0);
        float32x4_t u31 = vdupq_n_f32(0);
        float32x4_t u40 = vdupq_n_f32(0);
        float32x4_t u41 = vdupq_n_f32(0);
        float32x4_t u50 = vdupq_n_f32(0);
        float32x4_t u51 = vdupq_n_f32(0);
        size_t k = 0;
        for (; p->k - k >= 4; k += 4) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t index0 = b_base + (column + (columns > 0 ? 0 : 0)) * p->b_col_stride + k;
            float32x4_t gw0 = dense_glu_load4(t->b, index0, p->b_dtype);
            float32x4_t uw0 = dense_glu_load4(t->up, index0, p->b_dtype);
            size_t index1 = b_base + (column + (columns > 1 ? 1 : 0)) * p->b_col_stride + k;
            float32x4_t gw1 = dense_glu_load4(t->b, index1, p->b_dtype);
            float32x4_t uw1 = dense_glu_load4(t->up, index1, p->b_dtype);
            float32x4_t x0 = dense_glu_load4(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype);
            g00 = vfmaq_f32(g00, x0, gw0);
            g01 = vfmaq_f32(g01, x0, gw1);
            u00 = vfmaq_f32(u00, x0, uw0);
            u01 = vfmaq_f32(u01, x0, uw1);
            if (rows > 1) {
                float32x4_t x1 = dense_glu_load4(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype);
                g10 = vfmaq_f32(g10, x1, gw0);
                g11 = vfmaq_f32(g11, x1, gw1);
                u10 = vfmaq_f32(u10, x1, uw0);
                u11 = vfmaq_f32(u11, x1, uw1);
            }
            if (rows > 2) {
                float32x4_t x2 = dense_glu_load4(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                g20 = vfmaq_f32(g20, x2, gw0);
                g21 = vfmaq_f32(g21, x2, gw1);
                u20 = vfmaq_f32(u20, x2, uw0);
                u21 = vfmaq_f32(u21, x2, uw1);
            }
            if (rows > 3) {
                float32x4_t x3 = dense_glu_load4(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                g30 = vfmaq_f32(g30, x3, gw0);
                g31 = vfmaq_f32(g31, x3, gw1);
                u30 = vfmaq_f32(u30, x3, uw0);
                u31 = vfmaq_f32(u31, x3, uw1);
            }
            if (rows > 4) {
                float32x4_t x4 = dense_glu_load4(t->a, a_base + 4 * p->a_row_stride + k, p->a_dtype);
                g40 = vfmaq_f32(g40, x4, gw0);
                g41 = vfmaq_f32(g41, x4, gw1);
                u40 = vfmaq_f32(u40, x4, uw0);
                u41 = vfmaq_f32(u41, x4, uw1);
            }
            if (rows > 5) {
                float32x4_t x5 = dense_glu_load4(t->a, a_base + 5 * p->a_row_stride + k, p->a_dtype);
                g50 = vfmaq_f32(g50, x5, gw0);
                g51 = vfmaq_f32(g51, x5, gw1);
                u50 = vfmaq_f32(u50, x5, uw0);
                u51 = vfmaq_f32(u51, x5, uw1);
            }
        }
        float gsums[12] = {vaddvq_f32(g00), vaddvq_f32(g01), vaddvq_f32(g10), vaddvq_f32(g11), vaddvq_f32(g20), vaddvq_f32(g21), vaddvq_f32(g30), vaddvq_f32(g31), vaddvq_f32(g40), vaddvq_f32(g41), vaddvq_f32(g50), vaddvq_f32(g51)};
        float usums[12] = {vaddvq_f32(u00), vaddvq_f32(u01), vaddvq_f32(u10), vaddvq_f32(u11), vaddvq_f32(u20), vaddvq_f32(u21), vaddvq_f32(u30), vaddvq_f32(u31), vaddvq_f32(u40), vaddvq_f32(u41), vaddvq_f32(u50), vaddvq_f32(u51)};
        for (; k < p->k; ++k) {
            for (size_t row = 0; row < rows; ++row) {
                float x = redwood_load(t->a, a_base + row * p->a_row_stride + k, p->a_dtype).f;
                for (size_t c = 0; c < columns; ++c) {
                    size_t index = b_base + (column + c) * p->b_col_stride + k;
                    gsums[row * 2 + c] = fmaf(x, redwood_load(t->b, index, p->b_dtype).f, gsums[row * 2 + c]);
                    usums[row * 2 + c] = fmaf(x, redwood_load(t->up, index, p->b_dtype).f, usums[row * 2 + c]);
                }
            }
        }
        size_t row = 0;
        if (columns == 2) {
            for (; rows - row >= 2; row += 2) {
                float32x4_t value = activate4(vld1q_f32(gsums + row * 2), vld1q_f32(usums + row * 2));
                vst1_f32((float *)t->output + output + row * p->n + column, vget_low_f32(value));
                vst1_f32((float *)t->output + output + (row + 1) * p->n + column, vget_high_f32(value));
            }
        }
        for (; row < rows; ++row) {
            for (size_t c = 0; c < columns; ++c) {
                dense_glu_store(t, output + row * p->n + column + c, gsums[row * 2 + c], usums[row * 2 + c]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus dense_glu_project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const DenseGluTask *t = opaque;
    const DenseGluParameters *p = t->p;
    size_t columns = p->n / 64 + (p->n % 64 != 0);
    size_t height = dense_glu_tile_rows(p);
    size_t row = index / columns * height;
    size_t first = index % columns * 64;
    size_t last = p->n - first < 64 ? p->n : first + 64;
    size_t rows = p->m - row < height ? p->m - row : height;
    size_t a_base = row * p->a_row_stride;
    size_t output = row * p->n;
    return rows == 1 ? dense_glu_decode_tile(t, a_base, 0, output, first, last) :
        project_tile(t, a_base, 0, output, rows, first, last);
}

static RedwoodStatus dense_glu_project_columns(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const DenseGluTask *t = opaque;
    const DenseGluParameters *p = t->p;
    size_t first = index * 16;
    size_t last = p->n - first < 16 ? p->n : first + 16;
    size_t height = dense_glu_tile_rows(p);
    /* Reuse this weight tile in one worker before advancing to other columns. */
    for (size_t row = 0; row < p->m;) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t rows = p->m - row < height ? p->m - row : height;
        size_t a_base = row * p->a_row_stride;
        size_t output = row * p->n;
        RedwoodStatus status = rows == 1 ? dense_glu_decode_tile(t, a_base, 0, output, first, last) :
            project_tile(t, a_base, 0, output, rows, first, last);
        if (status != REDWOOD_OK) {
            return status;
        }
        row += rows;
    }
    return REDWOOD_OK;
}

static RedwoodStatus dense_glu_run(void *const *outputs, const void *const *inputs,
                                    void *scratch, const void *parameters,
                                    const RedwoodKernelContext *context) {
    (void)scratch;
    const DenseGluParameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    DenseGluTask task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context};
    size_t height = dense_glu_tile_rows(p);
    size_t rows = p->m / height + (p->m % height != 0);
    size_t columns = p->n / 64 + (p->n % 64 != 0);
    if (p->m >= 12 && p->m <= 32 && columns / 2 >= context->thread_pool->worker_count &&
        p->a_col_stride == 1 && p->b_row_stride == 1) {
        size_t tiles = p->n / 16 + (p->n % 16 != 0);
        return context->thread_pool->run(context->thread_pool->context, tiles, dense_glu_project_columns, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, rows * columns, dense_glu_project, &task);
}

/* Dense projection. */

typedef struct {
    size_t batches;
    size_t m;
    size_t n;
    size_t k;
    size_t rank;
    const size_t *batch_shape;
    const size_t *a_batch_strides;
    const size_t *b_batch_strides;
    size_t a_row_stride;
    size_t a_col_stride;
    size_t b_row_stride;
    size_t b_col_stride;
    uint32_t a_dtype;
    uint32_t b_dtype;
    uint32_t out_dtype;
    size_t a_storage_rows;
    size_t a_storage_columns;
    size_t b_storage_rows;
    size_t b_storage_columns;
} DenseParameters;

typedef struct {
    void *output;
    const void *a;
    const void *b;
    const DenseParameters *p;
    const RedwoodKernelContext *context;
} DenseTask;

static bool dense_precise(const DenseParameters *p) {
    return p->out_dtype != REDWOOD_FP32;
}

static bool dense_matrix_span(size_t base, size_t rows, size_t columns,
                        size_t row_stride, size_t col_stride, size_t capacity) {
    if (rows == 0 || columns == 0) {
        return true;
    }
    if (base >= capacity || (row_stride != 0 && rows - 1 > (capacity - 1 - base) / row_stride)) {
        return false;
    }
    base += (rows - 1) * row_stride;
    return col_stride == 0 || columns - 1 <= (capacity - 1 - base) / col_stride;
}

static RedwoodStatus dense_requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const DenseParameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) ||
        !redwood_float(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    if (p->batches == 0 || p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    size_t a_span, b_span;
    if (!redwood_span(p->rank, p->batch_shape, p->a_batch_strides, &a_span) ||
        !redwood_span(p->rank, p->batch_shape, p->b_batch_strides, &b_span) ||
        p->m > SIZE_MAX / p->n || p->batches > SIZE_MAX / (p->m * p->n) ||
        p->batches * p->m * p->n > SIZE_MAX / redwood_itemsize(p->out_dtype)) {
        return REDWOOD_ERROR;
    }
    size_t batches = 1;
    for (size_t axis = 0; axis < p->rank; ++axis) {
        if (p->batch_shape[axis] != 0 && batches > SIZE_MAX / p->batch_shape[axis]) {
            return REDWOOD_ERROR;
        }
        batches *= p->batch_shape[axis];
    }
    if (batches != p->batches) {
        return REDWOOD_ERROR;
    }
    if (p->k != 0) {
        if ((p->a_storage_columns != 0 && p->a_storage_rows > SIZE_MAX / redwood_itemsize(p->a_dtype) / p->a_storage_columns) ||
            (p->b_storage_columns != 0 && p->b_storage_rows > SIZE_MAX / redwood_itemsize(p->b_dtype) / p->b_storage_columns)) {
            return REDWOOD_ERROR;
        }
        size_t a_count = p->a_storage_rows * p->a_storage_columns;
        size_t b_count = p->b_storage_rows * p->b_storage_columns;
        if (!dense_matrix_span(a_span ? a_span - 1 : 0, p->m, p->k, p->a_row_stride, p->a_col_stride, a_count) ||
            !dense_matrix_span(b_span ? b_span - 1 : 0, p->k, p->n, p->b_row_stride, p->b_col_stride, b_count)) {
            return REDWOOD_ERROR;
        }
        inputs[0] = a_count * redwood_itemsize(p->a_dtype);
        inputs[1] = b_count * redwood_itemsize(p->b_dtype);
    }
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    return REDWOOD_OK;
}

static inline float32x4_t dense_load4(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return vld1q_f32((const float *)data + index);
    }
    uint16x4_t bits = vld1_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(bits));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

static inline void dense_store(const DenseTask *t, size_t index, float value) {
    RedwoodValue result = {.f = value};
    redwood_store(t->output, index, t->p->out_dtype, result);
}

static inline bool ordered_narrow_shape(const DenseParameters *p) {
    return p->a_col_stride == 1 && p->b_row_stride == 1 &&
        p->a_dtype == p->b_dtype && p->a_dtype != REDWOOD_FP32 &&
        p->n % 8 == 0 && p->k >= 4 && p->k % 4 == 0;
}

static size_t dense_tile_rows(const DenseParameters *p, size_t workers) {
    if (dense_precise(p)) {
        size_t columns = p->n / 64 + (p->n % 64 != 0);
        size_t tiles = p->batches * (p->m / 8) * columns;
        return p->m >= 8 && tiles >= workers && ordered_narrow_shape(p) ? 8 : 4;
    }
    return p->m >= 12 && p->a_col_stride == 1 && p->b_row_stride == 1 ? 6 : 4;
}

static size_t tile_columns(const DenseParameters *p, size_t workers) {
    if (p->m == 1 && dense_precise(p) && p->a_col_stride == 1 && p->b_row_stride == 1 &&
        p->k >= 256 && p->n >= 256 && p->batches * (p->n / 64) < workers) {
        return p->batches * (p->n / 32) >= workers ? 32 : 16;
    }
    return 64;
}

static inline float32x4_t ordered_widen(uint16x4_t value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(value));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(value, 16));
}

static inline __attribute__((always_inline)) float32x4x4_t ordered_narrow_weights(
    const uint16_t *weights, size_t stride, uint32_t dtype
) {
    uint16x4x2_t first = vzip_u16(vld1_u16(weights), vld1_u16(weights + stride));
    uint16x4x2_t second = vzip_u16(vld1_u16(weights + 2 * stride), vld1_u16(weights + 3 * stride));
    uint32x2x2_t low = vzip_u32(vreinterpret_u32_u16(first.val[0]), vreinterpret_u32_u16(second.val[0]));
    uint32x2x2_t high = vzip_u32(vreinterpret_u32_u16(first.val[1]), vreinterpret_u32_u16(second.val[1]));
    return (float32x4x4_t){{
        ordered_widen(vreinterpret_u16_u32(low.val[0]), dtype),
        ordered_widen(vreinterpret_u16_u32(low.val[1]), dtype),
        ordered_widen(vreinterpret_u16_u32(high.val[0]), dtype),
        ordered_widen(vreinterpret_u16_u32(high.val[1]), dtype),
    }};
}

static inline __attribute__((always_inline)) RedwoodStatus ordered_narrow_block(
    const DenseTask *t, size_t a_base, size_t b_base, size_t output,
    size_t first, size_t last, uint32_t dtype, size_t rows
) {
    const DenseParameters *p = t->p;
    const uint16_t *input = (const uint16_t *)t->a + a_base;
    const uint16_t *weights = (const uint16_t *)t->b + b_base;
    size_t input_stride = p->a_row_stride;
    size_t weight_stride = p->b_col_stride;
    size_t depth = p->k;
    for (size_t column = first; column < last; column += 8) {
        float32x4_t sums[8][2] = {0};
        const uint16_t *left = weights + column * weight_stride;
        const uint16_t *right = left + 4 * weight_stride;
        /* Each lane accumulates its dot product in depth order. */
        for (size_t k = 0; k < depth; k += 4) {
            if ((k & 255) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4x4_t w0 = ordered_narrow_weights(left + k, weight_stride, dtype);
            float32x4x4_t w1 = ordered_narrow_weights(right + k, weight_stride, dtype);
            for (size_t row = 0; row < rows; ++row) {
                float32x4_t x = ordered_widen(vld1_u16(input + row * input_stride + k), dtype);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[0], x, 0);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[0], x, 0);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[1], x, 1);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[1], x, 1);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[2], x, 2);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[2], x, 2);
                sums[row][0] = vfmaq_laneq_f32(sums[row][0], w0.val[3], x, 3);
                sums[row][1] = vfmaq_laneq_f32(sums[row][1], w1.val[3], x, 3);
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            float values[8];
            vst1q_f32(values, sums[row][0]);
            vst1q_f32(values + 4, sums[row][1]);
            size_t index = output + row * p->n + column;
            for (size_t lane = 0; lane < 8; ++lane) {
                dense_store(t, index + lane, values[lane]);
            }
        }
    }
    return REDWOOD_OK;
}

static inline RedwoodStatus ordered_narrow_tile(
    const DenseTask *t, size_t a_base, size_t b_base, size_t output,
    size_t first, size_t last, size_t rows
) {
    if (t->p->a_dtype == REDWOOD_BF16) {
        return rows == 8 ?
            ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_BF16, 8) :
            ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_BF16, 4);
    }
    return rows == 8 ?
        ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_FP16, 8) :
        ordered_narrow_block(t, a_base, b_base, output, first, last, REDWOOD_FP16, 4);
}

typedef struct {
    float32x4_t low;
    float32x4_t high;
} DenseVectorPair;

static inline DenseVectorPair dense_load8(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        const float *p = (const float *)data + index;
        DenseVectorPair value = {vld1q_f32(p), vld1q_f32(p + 4)};
        return value;
    }
    uint16x8_t bits = vld1q_u16((const uint16_t *)data + index);
    if (dtype == REDWOOD_FP16) {
        DenseVectorPair value = {vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(bits))),
                            vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(bits)))};
        return value;
    }
    DenseVectorPair value = {vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bits), 16)),
                        vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bits), 16))};
    return value;
}

static inline __attribute__((always_inline)) RedwoodStatus dense_decode_typed_tile(const DenseTask *t, size_t a_base, size_t b_base,
                                 size_t output, size_t first, size_t last, uint32_t a_dtype, uint32_t b_dtype) {
    const DenseParameters *p = t->p;
    const void *activation = t->a;
    const void *weights = t->b;
    size_t depth = p->k;
    size_t stride = p->b_col_stride;
    for (size_t column = first; column < last; column += 2) {
        size_t columns = last - column < 2 ? last - column : 2;
        size_t w0 = b_base + column * stride;
        size_t w1 = columns == 2 ? w0 + stride : w0;
        float32x4_t s00 = vdupq_n_f32(0);
        float32x4_t s01 = vdupq_n_f32(0);
        float32x4_t s02 = vdupq_n_f32(0);
        float32x4_t s03 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0);
        float32x4_t s11 = vdupq_n_f32(0);
        float32x4_t s12 = vdupq_n_f32(0);
        float32x4_t s13 = vdupq_n_f32(0);
        size_t k = 0;
        for (; depth - k >= 16; k += 16) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            DenseVectorPair x0 = dense_load8(activation, a_base + k, a_dtype);
            DenseVectorPair x1 = dense_load8(activation, a_base + k + 8, a_dtype);
            DenseVectorPair w0_0 = dense_load8(weights, w0 + k, b_dtype);
            s00 = vfmaq_f32(s00, x0.low, w0_0.low);
            s01 = vfmaq_f32(s01, x0.high, w0_0.high);
            DenseVectorPair w0_1 = dense_load8(weights, w0 + k + 8, b_dtype);
            s02 = vfmaq_f32(s02, x1.low, w0_1.low);
            s03 = vfmaq_f32(s03, x1.high, w0_1.high);
            DenseVectorPair w1_0 = dense_load8(weights, w1 + k, b_dtype);
            s10 = vfmaq_f32(s10, x0.low, w1_0.low);
            s11 = vfmaq_f32(s11, x0.high, w1_0.high);
            DenseVectorPair w1_1 = dense_load8(weights, w1 + k + 8, b_dtype);
            s12 = vfmaq_f32(s12, x1.low, w1_1.low);
            s13 = vfmaq_f32(s13, x1.high, w1_1.high);
        }
        float sums[2] = {vaddvq_f32(vaddq_f32(vaddq_f32(s00, s01), vaddq_f32(s02, s03))), vaddvq_f32(vaddq_f32(vaddq_f32(s10, s11), vaddq_f32(s12, s13)))};
        for (; k < depth; ++k) {
            float x = redwood_load(activation, a_base + k, a_dtype).f;
            for (size_t c = 0; c < columns; ++c) {
                float w = redwood_load(weights, w0 + c * stride + k, b_dtype).f;
                sums[c] = fmaf(x, w, sums[c]);
            }
        }
        for (size_t c = 0; c < columns; ++c) {
            dense_store(t, output + column + c, sums[c]);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus dense_decode_tile(const DenseTask *t, size_t a_base, size_t b_base,
                                 size_t output, size_t first, size_t last) {
    const DenseParameters *p = t->p;
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_BF16) {
        return dense_decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_FP32, REDWOOD_BF16);
    }
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32) {
        return dense_decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_FP32, REDWOOD_FP32);
    }
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP16) {
        return dense_decode_typed_tile(t, a_base, b_base, output, first, last, REDWOOD_FP32, REDWOOD_FP16);
    }
    return dense_decode_typed_tile(t, a_base, b_base, output, first, last, p->a_dtype, p->b_dtype);
}

static inline __attribute__((always_inline)) float32x4x4_t ordered_weights(const DenseTask *t, size_t base, size_t column, size_t k, uint32_t dtype) {
    size_t stride = t->p->b_col_stride;
    float32x4_t w0 = dense_load4(t->b, base + column * stride + k, dtype);
    float32x4_t w1 = dense_load4(t->b, base + (column + 1) * stride + k, dtype);
    float32x4_t w2 = dense_load4(t->b, base + (column + 2) * stride + k, dtype);
    float32x4_t w3 = dense_load4(t->b, base + (column + 3) * stride + k, dtype);
    float32x4x2_t even = vtrnq_f32(w0, w1);
    float32x4x2_t odd = vtrnq_f32(w2, w3);
    float32x4x4_t result = {{
        vcombine_f32(vget_low_f32(even.val[0]), vget_low_f32(odd.val[0])),
        vcombine_f32(vget_low_f32(even.val[1]), vget_low_f32(odd.val[1])),
        vcombine_f32(vget_high_f32(even.val[0]), vget_high_f32(odd.val[0])),
        vcombine_f32(vget_high_f32(even.val[1]), vget_high_f32(odd.val[1]))
    }};
    return result;
}

static inline __attribute__((always_inline)) RedwoodStatus ordered_decode16_typed(const DenseTask *t, size_t a_base, size_t b_base, size_t output, size_t column, uint32_t a_dtype, uint32_t b_dtype) {
    const DenseParameters *p = t->p;
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t k = 0;
    for (; p->k - k >= 4; k += 4) {
        if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t x = dense_load4(t->a, a_base + k, a_dtype);
        float32x4x4_t w0 = ordered_weights(t, b_base, column + 0, k, b_dtype);
        float32x4x4_t w1 = ordered_weights(t, b_base, column + 4, k, b_dtype);
        float32x4x4_t w2 = ordered_weights(t, b_base, column + 8, k, b_dtype);
        float32x4x4_t w3 = ordered_weights(t, b_base, column + 12, k, b_dtype);
        s0 = vfmaq_laneq_f32(s0, w0.val[0], x, 0);
        s1 = vfmaq_laneq_f32(s1, w1.val[0], x, 0);
        s2 = vfmaq_laneq_f32(s2, w2.val[0], x, 0);
        s3 = vfmaq_laneq_f32(s3, w3.val[0], x, 0);
        s0 = vfmaq_laneq_f32(s0, w0.val[1], x, 1);
        s1 = vfmaq_laneq_f32(s1, w1.val[1], x, 1);
        s2 = vfmaq_laneq_f32(s2, w2.val[1], x, 1);
        s3 = vfmaq_laneq_f32(s3, w3.val[1], x, 1);
        s0 = vfmaq_laneq_f32(s0, w0.val[2], x, 2);
        s1 = vfmaq_laneq_f32(s1, w1.val[2], x, 2);
        s2 = vfmaq_laneq_f32(s2, w2.val[2], x, 2);
        s3 = vfmaq_laneq_f32(s3, w3.val[2], x, 2);
        s0 = vfmaq_laneq_f32(s0, w0.val[3], x, 3);
        s1 = vfmaq_laneq_f32(s1, w1.val[3], x, 3);
        s2 = vfmaq_laneq_f32(s2, w2.val[3], x, 3);
        s3 = vfmaq_laneq_f32(s3, w3.val[3], x, 3);
    }
    float32x4_t sums[4] = {s0, s1, s2, s3};
    for (; k < p->k; ++k) {
        float x = redwood_load(t->a, a_base + k, a_dtype).f;
        for (size_t group = 0; group < 4; ++group) {
            float weights[4];
            for (size_t lane = 0; lane < 4; ++lane) {
                weights[lane] = redwood_load(t->b, b_base + (column + group * 4 + lane) * p->b_col_stride + k, b_dtype).f;
            }
            sums[group] = vfmaq_n_f32(sums[group], vld1q_f32(weights), x);
        }
    }
    for (size_t group = 0; group < 4; ++group) {
        float values[4];
        vst1q_f32(values, sums[group]);
        for (size_t lane = 0; lane < 4; ++lane) {
            dense_store(t, output + column + group * 4 + lane, values[lane]);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus ordered_decode16(const DenseTask *t, size_t a_base, size_t b_base, size_t output, size_t column) {
    const DenseParameters *p = t->p;
    if (p->a_dtype == REDWOOD_FP16 && p->b_dtype == REDWOOD_FP16) {
        return ordered_decode16_typed(t, a_base, b_base, output, column, REDWOOD_FP16, REDWOOD_FP16);
    }
    if (p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16) {
        return ordered_decode16_typed(t, a_base, b_base, output, column, REDWOOD_BF16, REDWOOD_BF16);
    }
    return ordered_decode16_typed(t, a_base, b_base, output, column, p->a_dtype, p->b_dtype);
}

static RedwoodStatus ordered_dot_tile(const DenseTask *t, size_t a_base, size_t b_base,
                                      size_t output, size_t rows, size_t first, size_t last) {
    const DenseParameters *p = t->p;
    if (rows >= 4 && ordered_narrow_shape(p)) {
        size_t full_rows = rows == 8 ? 8 : 4;
        RedwoodStatus status = ordered_narrow_tile(t, a_base, b_base, output, first, last, full_rows);
        if (status != REDWOOD_OK || rows == full_rows) {
            return status;
        }
        a_base += full_rows * p->a_row_stride;
        output += full_rows * p->n;
        rows -= full_rows;
    }
    if (rows == 1) {
        for (; last - first >= 16; first += 16) {
            RedwoodStatus status = ordered_decode16(t, a_base, b_base, output, first);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
    }
    for (size_t column = first; column < last; column += 4) {
        size_t columns = last - column < 4 ? last - column : 4;
        size_t b0 = b_base + column * p->b_col_stride;
        size_t b1 = columns > 1 ? b0 + p->b_col_stride : b0;
        size_t b2 = columns > 2 ? b1 + p->b_col_stride : b0;
        size_t b3 = columns > 3 ? b2 + p->b_col_stride : b0;
        float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
        size_t k = 0;
        for (; p->k - k >= 4; k += 4) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t w0 = dense_load4(t->b, b0 + k, p->b_dtype);
            float32x4_t w1 = dense_load4(t->b, b1 + k, p->b_dtype);
            float32x4_t w2 = dense_load4(t->b, b2 + k, p->b_dtype);
            float32x4_t w3 = dense_load4(t->b, b3 + k, p->b_dtype);
            float32x4x2_t even = vtrnq_f32(w0, w1);
            float32x4x2_t odd = vtrnq_f32(w2, w3);
            float32x4_t c0 = vcombine_f32(vget_low_f32(even.val[0]), vget_low_f32(odd.val[0]));
            float32x4_t c1 = vcombine_f32(vget_low_f32(even.val[1]), vget_low_f32(odd.val[1]));
            float32x4_t c2 = vcombine_f32(vget_high_f32(even.val[0]), vget_high_f32(odd.val[0]));
            float32x4_t c3 = vcombine_f32(vget_high_f32(even.val[1]), vget_high_f32(odd.val[1]));
            float32x4_t x0 = dense_load4(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype);
            s0 = vfmaq_laneq_f32(s0, c0, x0, 0);
            s0 = vfmaq_laneq_f32(s0, c1, x0, 1);
            s0 = vfmaq_laneq_f32(s0, c2, x0, 2);
            s0 = vfmaq_laneq_f32(s0, c3, x0, 3);
            if (rows > 1) {
                float32x4_t x1 = dense_load4(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype);
                s1 = vfmaq_laneq_f32(s1, c0, x1, 0);
                s1 = vfmaq_laneq_f32(s1, c1, x1, 1);
                s1 = vfmaq_laneq_f32(s1, c2, x1, 2);
                s1 = vfmaq_laneq_f32(s1, c3, x1, 3);
            }
            if (rows > 2) {
                float32x4_t x2 = dense_load4(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                s2 = vfmaq_laneq_f32(s2, c0, x2, 0);
                s2 = vfmaq_laneq_f32(s2, c1, x2, 1);
                s2 = vfmaq_laneq_f32(s2, c2, x2, 2);
                s2 = vfmaq_laneq_f32(s2, c3, x2, 3);
            }
            if (rows > 3) {
                float32x4_t x3 = dense_load4(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                s3 = vfmaq_laneq_f32(s3, c0, x3, 0);
                s3 = vfmaq_laneq_f32(s3, c1, x3, 1);
                s3 = vfmaq_laneq_f32(s3, c2, x3, 2);
                s3 = vfmaq_laneq_f32(s3, c3, x3, 3);
            }
        }
        for (; k < p->k; ++k) {
            float weights[4] = {0};
            for (size_t c = 0; c < columns; ++c) {
                weights[c] = redwood_load(t->b, b_base + (column + c) * p->b_col_stride + k, p->b_dtype).f;
            }
            float32x4_t w = vld1q_f32(weights);
            float x0 = redwood_load(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype).f;
            s0 = vfmaq_n_f32(s0, w, x0);
            if (rows > 1) {
                float x1 = redwood_load(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype).f;
                s1 = vfmaq_n_f32(s1, w, x1);
            }
            if (rows > 2) {
                float x2 = redwood_load(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype).f;
                s2 = vfmaq_n_f32(s2, w, x2);
            }
            if (rows > 3) {
                float x3 = redwood_load(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype).f;
                s3 = vfmaq_n_f32(s3, w, x3);
            }
        }
        float sums[4][4];
        vst1q_f32(sums[0], s0);
        vst1q_f32(sums[1], s1);
        vst1q_f32(sums[2], s2);
        vst1q_f32(sums[3], s3);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t c = 0; c < columns; ++c) {
                dense_store(t, output + row * p->n + column + c, sums[row][c]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus dot_tile(const DenseTask *t, size_t a_base, size_t b_base,
                              size_t output, size_t rows, size_t first, size_t last) {
    const DenseParameters *p = t->p;
    for (size_t column = first; column < last; column += 4) {
        size_t columns = last - column < 4 ? last - column : 4;
        size_t b0 = b_base + column * p->b_col_stride;
        size_t b1 = columns > 1 ? b0 + p->b_col_stride : b0;
        size_t b2 = columns > 2 ? b1 + p->b_col_stride : b0;
        size_t b3 = columns > 3 ? b2 + p->b_col_stride : b0;
        float32x4_t s00 = vdupq_n_f32(0), s01 = vdupq_n_f32(0), s02 = vdupq_n_f32(0), s03 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0), s11 = vdupq_n_f32(0), s12 = vdupq_n_f32(0), s13 = vdupq_n_f32(0);
        float32x4_t s20 = vdupq_n_f32(0), s21 = vdupq_n_f32(0), s22 = vdupq_n_f32(0), s23 = vdupq_n_f32(0);
        float32x4_t s30 = vdupq_n_f32(0), s31 = vdupq_n_f32(0), s32 = vdupq_n_f32(0), s33 = vdupq_n_f32(0);
        size_t k = 0;
        for (; p->k - k >= 4; k += 4) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t w0 = dense_load4(t->b, b0 + k, p->b_dtype);
            float32x4_t w1 = dense_load4(t->b, b1 + k, p->b_dtype);
            float32x4_t w2 = dense_load4(t->b, b2 + k, p->b_dtype);
            float32x4_t w3 = dense_load4(t->b, b3 + k, p->b_dtype);
            float32x4_t x0 = dense_load4(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype);
            s00 = vfmaq_f32(s00, x0, w0);
            s01 = vfmaq_f32(s01, x0, w1);
            s02 = vfmaq_f32(s02, x0, w2);
            s03 = vfmaq_f32(s03, x0, w3);
            if (rows > 1) {
                float32x4_t x1 = dense_load4(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype);
                s10 = vfmaq_f32(s10, x1, w0);
                s11 = vfmaq_f32(s11, x1, w1);
                s12 = vfmaq_f32(s12, x1, w2);
                s13 = vfmaq_f32(s13, x1, w3);
            }
            if (rows > 2) {
                float32x4_t x2 = dense_load4(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                s20 = vfmaq_f32(s20, x2, w0);
                s21 = vfmaq_f32(s21, x2, w1);
                s22 = vfmaq_f32(s22, x2, w2);
                s23 = vfmaq_f32(s23, x2, w3);
            }
            if (rows > 3) {
                float32x4_t x3 = dense_load4(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                s30 = vfmaq_f32(s30, x3, w0);
                s31 = vfmaq_f32(s31, x3, w1);
                s32 = vfmaq_f32(s32, x3, w2);
                s33 = vfmaq_f32(s33, x3, w3);
            }
        }
        float sums[4][4] = {
            {vaddvq_f32(s00), vaddvq_f32(s01), vaddvq_f32(s02), vaddvq_f32(s03)},
            {vaddvq_f32(s10), vaddvq_f32(s11), vaddvq_f32(s12), vaddvq_f32(s13)},
            {vaddvq_f32(s20), vaddvq_f32(s21), vaddvq_f32(s22), vaddvq_f32(s23)},
            {vaddvq_f32(s30), vaddvq_f32(s31), vaddvq_f32(s32), vaddvq_f32(s33)},
        };
        for (; k < p->k; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                float a = redwood_load(t->a, a_base + r * p->a_row_stride + k, p->a_dtype).f;
                for (size_t c = 0; c < columns; ++c) {
                    float b = redwood_load(t->b, b_base + (column + c) * p->b_col_stride + k, p->b_dtype).f;
                    sums[r][c] = fmaf(a, b, sums[r][c]);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < columns; ++c) {
                dense_store(t, output + r * p->n + column + c, sums[r][c]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus dot_tile6(const DenseTask *t, size_t a_base, size_t b_base,
                              size_t output, size_t rows, size_t first, size_t last) {
    const DenseParameters *p = t->p;
    for (size_t column = first; column < last; column += 4) {
        size_t columns = last - column < 4 ? last - column : 4;
        float32x4_t s0_0 = vdupq_n_f32(0);
        float32x4_t s0_1 = vdupq_n_f32(0);
        float32x4_t s0_2 = vdupq_n_f32(0);
        float32x4_t s0_3 = vdupq_n_f32(0);
        float32x4_t s1_0 = vdupq_n_f32(0);
        float32x4_t s1_1 = vdupq_n_f32(0);
        float32x4_t s1_2 = vdupq_n_f32(0);
        float32x4_t s1_3 = vdupq_n_f32(0);
        float32x4_t s2_0 = vdupq_n_f32(0);
        float32x4_t s2_1 = vdupq_n_f32(0);
        float32x4_t s2_2 = vdupq_n_f32(0);
        float32x4_t s2_3 = vdupq_n_f32(0);
        float32x4_t s3_0 = vdupq_n_f32(0);
        float32x4_t s3_1 = vdupq_n_f32(0);
        float32x4_t s3_2 = vdupq_n_f32(0);
        float32x4_t s3_3 = vdupq_n_f32(0);
        float32x4_t s4_0 = vdupq_n_f32(0);
        float32x4_t s4_1 = vdupq_n_f32(0);
        float32x4_t s4_2 = vdupq_n_f32(0);
        float32x4_t s4_3 = vdupq_n_f32(0);
        float32x4_t s5_0 = vdupq_n_f32(0);
        float32x4_t s5_1 = vdupq_n_f32(0);
        float32x4_t s5_2 = vdupq_n_f32(0);
        float32x4_t s5_3 = vdupq_n_f32(0);
        size_t k = 0;
        for (; p->k - k >= 4; k += 4) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t w0 = dense_load4(t->b, b_base + (column + (columns > 0 ? 0 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t w1 = dense_load4(t->b, b_base + (column + (columns > 1 ? 1 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t w2 = dense_load4(t->b, b_base + (column + (columns > 2 ? 2 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t w3 = dense_load4(t->b, b_base + (column + (columns > 3 ? 3 : 0)) * p->b_col_stride + k, p->b_dtype);
            float32x4_t x0 = dense_load4(t->a, a_base + 0 * p->a_row_stride + k, p->a_dtype);
            s0_0 = vfmaq_f32(s0_0, x0, w0);
            s0_1 = vfmaq_f32(s0_1, x0, w1);
            s0_2 = vfmaq_f32(s0_2, x0, w2);
            s0_3 = vfmaq_f32(s0_3, x0, w3);
            if (rows > 1) {
                float32x4_t x1 = dense_load4(t->a, a_base + 1 * p->a_row_stride + k, p->a_dtype);
                s1_0 = vfmaq_f32(s1_0, x1, w0);
                s1_1 = vfmaq_f32(s1_1, x1, w1);
                s1_2 = vfmaq_f32(s1_2, x1, w2);
                s1_3 = vfmaq_f32(s1_3, x1, w3);
            }
            if (rows > 2) {
                float32x4_t x2 = dense_load4(t->a, a_base + 2 * p->a_row_stride + k, p->a_dtype);
                s2_0 = vfmaq_f32(s2_0, x2, w0);
                s2_1 = vfmaq_f32(s2_1, x2, w1);
                s2_2 = vfmaq_f32(s2_2, x2, w2);
                s2_3 = vfmaq_f32(s2_3, x2, w3);
            }
            if (rows > 3) {
                float32x4_t x3 = dense_load4(t->a, a_base + 3 * p->a_row_stride + k, p->a_dtype);
                s3_0 = vfmaq_f32(s3_0, x3, w0);
                s3_1 = vfmaq_f32(s3_1, x3, w1);
                s3_2 = vfmaq_f32(s3_2, x3, w2);
                s3_3 = vfmaq_f32(s3_3, x3, w3);
            }
            if (rows > 4) {
                float32x4_t x4 = dense_load4(t->a, a_base + 4 * p->a_row_stride + k, p->a_dtype);
                s4_0 = vfmaq_f32(s4_0, x4, w0);
                s4_1 = vfmaq_f32(s4_1, x4, w1);
                s4_2 = vfmaq_f32(s4_2, x4, w2);
                s4_3 = vfmaq_f32(s4_3, x4, w3);
            }
            if (rows > 5) {
                float32x4_t x5 = dense_load4(t->a, a_base + 5 * p->a_row_stride + k, p->a_dtype);
                s5_0 = vfmaq_f32(s5_0, x5, w0);
                s5_1 = vfmaq_f32(s5_1, x5, w1);
                s5_2 = vfmaq_f32(s5_2, x5, w2);
                s5_3 = vfmaq_f32(s5_3, x5, w3);
            }
        }
        float sums[6][4] = {
            {vaddvq_f32(s0_0), vaddvq_f32(s0_1), vaddvq_f32(s0_2), vaddvq_f32(s0_3)},
            {vaddvq_f32(s1_0), vaddvq_f32(s1_1), vaddvq_f32(s1_2), vaddvq_f32(s1_3)},
            {vaddvq_f32(s2_0), vaddvq_f32(s2_1), vaddvq_f32(s2_2), vaddvq_f32(s2_3)},
            {vaddvq_f32(s3_0), vaddvq_f32(s3_1), vaddvq_f32(s3_2), vaddvq_f32(s3_3)},
            {vaddvq_f32(s4_0), vaddvq_f32(s4_1), vaddvq_f32(s4_2), vaddvq_f32(s4_3)},
            {vaddvq_f32(s5_0), vaddvq_f32(s5_1), vaddvq_f32(s5_2), vaddvq_f32(s5_3)},
        };
        for (; k < p->k; ++k) {
            for (size_t r = 0; r < rows; ++r) {
                float a = redwood_load(t->a, a_base + r * p->a_row_stride + k, p->a_dtype).f;
                for (size_t c = 0; c < columns; ++c) {
                    float b = redwood_load(t->b, b_base + (column + c) * p->b_col_stride + k, p->b_dtype).f;
                    sums[r][c] = fmaf(a, b, sums[r][c]);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < columns; ++c) {
                dense_store(t, output + r * p->n + column + c, sums[r][c]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus outer_tile(const DenseTask *t, size_t a_base, size_t b_base,
                                size_t output, size_t rows, size_t first, size_t last) {
    const DenseParameters *p = t->p;
    size_t column = first;
    for (; last - column >= 8; column += 8) {
        float32x4_t s00 = vdupq_n_f32(0), s01 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0), s11 = vdupq_n_f32(0);
        float32x4_t s20 = vdupq_n_f32(0), s21 = vdupq_n_f32(0);
        float32x4_t s30 = vdupq_n_f32(0), s31 = vdupq_n_f32(0);
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 255) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t b_index = b_base + k * p->b_row_stride + column;
            float32x4_t w0 = dense_load4(t->b, b_index, p->b_dtype);
            float32x4_t w1 = dense_load4(t->b, b_index + 4, p->b_dtype);
            float x0 = redwood_load(t->a, a_base + 0 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
            s00 = vfmaq_n_f32(s00, w0, x0);
            s01 = vfmaq_n_f32(s01, w1, x0);
            if (rows > 1) {
                float x1 = redwood_load(t->a, a_base + 1 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                s10 = vfmaq_n_f32(s10, w0, x1);
                s11 = vfmaq_n_f32(s11, w1, x1);
            }
            if (rows > 2) {
                float x2 = redwood_load(t->a, a_base + 2 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                s20 = vfmaq_n_f32(s20, w0, x2);
                s21 = vfmaq_n_f32(s21, w1, x2);
            }
            if (rows > 3) {
                float x3 = redwood_load(t->a, a_base + 3 * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                s30 = vfmaq_n_f32(s30, w0, x3);
                s31 = vfmaq_n_f32(s31, w1, x3);
            }
        }
        float sums[4][8];
        vst1q_f32(sums[0] + 0, s00);
        vst1q_f32(sums[0] + 4, s01);
        vst1q_f32(sums[1] + 0, s10);
        vst1q_f32(sums[1] + 4, s11);
        vst1q_f32(sums[2] + 0, s20);
        vst1q_f32(sums[2] + 4, s21);
        vst1q_f32(sums[3] + 0, s30);
        vst1q_f32(sums[3] + 4, s31);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < 8; ++c) {
                dense_store(t, output + r * p->n + column + c, sums[r][c]);
            }
        }
    }
    for (; column < last; ++column) {
        float sums[4] = {0};
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float b = redwood_load(t->b, b_base + k * p->b_row_stride + column * p->b_col_stride, p->b_dtype).f;
            for (size_t r = 0; r < rows; ++r) {
                float a = redwood_load(t->a, a_base + r * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f;
                sums[r] = fmaf(a, b, sums[r]);
            }
        }
        for (size_t r = 0; r < rows; ++r) {
            dense_store(t, output + r * p->n + column, sums[r]);
        }
    }
    return REDWOOD_OK;
}

static inline __attribute__((always_inline)) RedwoodStatus row_vector_typed_tile(
    const DenseTask *t, size_t a_base, size_t b_base, size_t output, size_t rows,
    size_t first, size_t last, uint32_t a_dtype, uint32_t b_dtype) {
    const DenseParameters *p = t->p;
    for (size_t column = first; column < last; column += 16) {
        size_t columns = last - column < 16 ? last - column : 16;
        float32x4_t s0 = vdupq_n_f32(0);
        float32x4_t s1 = vdupq_n_f32(0);
        float32x4_t s2 = vdupq_n_f32(0);
        float32x4_t s3 = vdupq_n_f32(0);
        float32x4_t s4 = vdupq_n_f32(0);
        float32x4_t s5 = vdupq_n_f32(0);
        float32x4_t s6 = vdupq_n_f32(0);
        float32x4_t s7 = vdupq_n_f32(0);
        float32x4_t s8 = vdupq_n_f32(0);
        float32x4_t s9 = vdupq_n_f32(0);
        float32x4_t s10 = vdupq_n_f32(0);
        float32x4_t s11 = vdupq_n_f32(0);
        float32x4_t s12 = vdupq_n_f32(0);
        float32x4_t s13 = vdupq_n_f32(0);
        float32x4_t s14 = vdupq_n_f32(0);
        float32x4_t s15 = vdupq_n_f32(0);
        size_t k = 0;
        if (p->b_row_stride == 1) {
            for (; p->k - k >= 4; k += 4) {
                if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                float32x4_t x0;
                if (rows == 4) {
                    x0 = dense_load4(t->a, a_base + (k + 0) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 0) * p->a_col_stride + r, a_dtype).f;
                    }
                    x0 = vld1q_f32(values);
                }
                float32x4_t x1;
                if (rows == 4) {
                    x1 = dense_load4(t->a, a_base + (k + 1) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 1) * p->a_col_stride + r, a_dtype).f;
                    }
                    x1 = vld1q_f32(values);
                }
                float32x4_t x2;
                if (rows == 4) {
                    x2 = dense_load4(t->a, a_base + (k + 2) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 2) * p->a_col_stride + r, a_dtype).f;
                    }
                    x2 = vld1q_f32(values);
                }
                float32x4_t x3;
                if (rows == 4) {
                    x3 = dense_load4(t->a, a_base + (k + 3) * p->a_col_stride, a_dtype);
                } else {
                    float values[4] = {0};
                    for (size_t r = 0; r < rows; ++r) {
                        values[r] = redwood_load(t->a, a_base + (k + 3) * p->a_col_stride + r, a_dtype).f;
                    }
                    x3 = vld1q_f32(values);
                }
                {
                    float32x4_t w0 = dense_load4(t->b, b_base + k + (column + (columns > 0 ? 0 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w1 = dense_load4(t->b, b_base + k + (column + (columns > 1 ? 1 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w2 = dense_load4(t->b, b_base + k + (column + (columns > 2 ? 2 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w3 = dense_load4(t->b, b_base + k + (column + (columns > 3 ? 3 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w4 = dense_load4(t->b, b_base + k + (column + (columns > 4 ? 4 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w5 = dense_load4(t->b, b_base + k + (column + (columns > 5 ? 5 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w6 = dense_load4(t->b, b_base + k + (column + (columns > 6 ? 6 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w7 = dense_load4(t->b, b_base + k + (column + (columns > 7 ? 7 : 0)) * p->b_col_stride, b_dtype);
                    s0 = vfmaq_laneq_f32(s0, x0, w0, 0);
                    s1 = vfmaq_laneq_f32(s1, x0, w1, 0);
                    s2 = vfmaq_laneq_f32(s2, x0, w2, 0);
                    s3 = vfmaq_laneq_f32(s3, x0, w3, 0);
                    s4 = vfmaq_laneq_f32(s4, x0, w4, 0);
                    s5 = vfmaq_laneq_f32(s5, x0, w5, 0);
                    s6 = vfmaq_laneq_f32(s6, x0, w6, 0);
                    s7 = vfmaq_laneq_f32(s7, x0, w7, 0);
                    s0 = vfmaq_laneq_f32(s0, x1, w0, 1);
                    s1 = vfmaq_laneq_f32(s1, x1, w1, 1);
                    s2 = vfmaq_laneq_f32(s2, x1, w2, 1);
                    s3 = vfmaq_laneq_f32(s3, x1, w3, 1);
                    s4 = vfmaq_laneq_f32(s4, x1, w4, 1);
                    s5 = vfmaq_laneq_f32(s5, x1, w5, 1);
                    s6 = vfmaq_laneq_f32(s6, x1, w6, 1);
                    s7 = vfmaq_laneq_f32(s7, x1, w7, 1);
                    s0 = vfmaq_laneq_f32(s0, x2, w0, 2);
                    s1 = vfmaq_laneq_f32(s1, x2, w1, 2);
                    s2 = vfmaq_laneq_f32(s2, x2, w2, 2);
                    s3 = vfmaq_laneq_f32(s3, x2, w3, 2);
                    s4 = vfmaq_laneq_f32(s4, x2, w4, 2);
                    s5 = vfmaq_laneq_f32(s5, x2, w5, 2);
                    s6 = vfmaq_laneq_f32(s6, x2, w6, 2);
                    s7 = vfmaq_laneq_f32(s7, x2, w7, 2);
                    s0 = vfmaq_laneq_f32(s0, x3, w0, 3);
                    s1 = vfmaq_laneq_f32(s1, x3, w1, 3);
                    s2 = vfmaq_laneq_f32(s2, x3, w2, 3);
                    s3 = vfmaq_laneq_f32(s3, x3, w3, 3);
                    s4 = vfmaq_laneq_f32(s4, x3, w4, 3);
                    s5 = vfmaq_laneq_f32(s5, x3, w5, 3);
                    s6 = vfmaq_laneq_f32(s6, x3, w6, 3);
                    s7 = vfmaq_laneq_f32(s7, x3, w7, 3);
                }
                {
                    float32x4_t w0 = dense_load4(t->b, b_base + k + (column + (columns > 8 ? 8 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w1 = dense_load4(t->b, b_base + k + (column + (columns > 9 ? 9 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w2 = dense_load4(t->b, b_base + k + (column + (columns > 10 ? 10 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w3 = dense_load4(t->b, b_base + k + (column + (columns > 11 ? 11 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w4 = dense_load4(t->b, b_base + k + (column + (columns > 12 ? 12 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w5 = dense_load4(t->b, b_base + k + (column + (columns > 13 ? 13 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w6 = dense_load4(t->b, b_base + k + (column + (columns > 14 ? 14 : 0)) * p->b_col_stride, b_dtype);
                    float32x4_t w7 = dense_load4(t->b, b_base + k + (column + (columns > 15 ? 15 : 0)) * p->b_col_stride, b_dtype);
                    s8 = vfmaq_laneq_f32(s8, x0, w0, 0);
                    s9 = vfmaq_laneq_f32(s9, x0, w1, 0);
                    s10 = vfmaq_laneq_f32(s10, x0, w2, 0);
                    s11 = vfmaq_laneq_f32(s11, x0, w3, 0);
                    s12 = vfmaq_laneq_f32(s12, x0, w4, 0);
                    s13 = vfmaq_laneq_f32(s13, x0, w5, 0);
                    s14 = vfmaq_laneq_f32(s14, x0, w6, 0);
                    s15 = vfmaq_laneq_f32(s15, x0, w7, 0);
                    s8 = vfmaq_laneq_f32(s8, x1, w0, 1);
                    s9 = vfmaq_laneq_f32(s9, x1, w1, 1);
                    s10 = vfmaq_laneq_f32(s10, x1, w2, 1);
                    s11 = vfmaq_laneq_f32(s11, x1, w3, 1);
                    s12 = vfmaq_laneq_f32(s12, x1, w4, 1);
                    s13 = vfmaq_laneq_f32(s13, x1, w5, 1);
                    s14 = vfmaq_laneq_f32(s14, x1, w6, 1);
                    s15 = vfmaq_laneq_f32(s15, x1, w7, 1);
                    s8 = vfmaq_laneq_f32(s8, x2, w0, 2);
                    s9 = vfmaq_laneq_f32(s9, x2, w1, 2);
                    s10 = vfmaq_laneq_f32(s10, x2, w2, 2);
                    s11 = vfmaq_laneq_f32(s11, x2, w3, 2);
                    s12 = vfmaq_laneq_f32(s12, x2, w4, 2);
                    s13 = vfmaq_laneq_f32(s13, x2, w5, 2);
                    s14 = vfmaq_laneq_f32(s14, x2, w6, 2);
                    s15 = vfmaq_laneq_f32(s15, x2, w7, 2);
                    s8 = vfmaq_laneq_f32(s8, x3, w0, 3);
                    s9 = vfmaq_laneq_f32(s9, x3, w1, 3);
                    s10 = vfmaq_laneq_f32(s10, x3, w2, 3);
                    s11 = vfmaq_laneq_f32(s11, x3, w3, 3);
                    s12 = vfmaq_laneq_f32(s12, x3, w4, 3);
                    s13 = vfmaq_laneq_f32(s13, x3, w5, 3);
                    s14 = vfmaq_laneq_f32(s14, x3, w6, 3);
                    s15 = vfmaq_laneq_f32(s15, x3, w7, 3);
                }
            }
        }
        for (; k < p->k; ++k) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float32x4_t x;
            if (rows == 4) {
                x = dense_load4(t->a, a_base + k * p->a_col_stride, a_dtype);
            } else {
                float values[4] = {0};
                for (size_t r = 0; r < rows; ++r) {
                    values[r] = redwood_load(t->a, a_base + k * p->a_col_stride + r, a_dtype).f;
                }
                x = vld1q_f32(values);
            }
            if (columns > 0) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 0) * p->b_col_stride, b_dtype).f;
                s0 = vfmaq_n_f32(s0, x, w);
            }
            if (columns > 1) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 1) * p->b_col_stride, b_dtype).f;
                s1 = vfmaq_n_f32(s1, x, w);
            }
            if (columns > 2) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 2) * p->b_col_stride, b_dtype).f;
                s2 = vfmaq_n_f32(s2, x, w);
            }
            if (columns > 3) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 3) * p->b_col_stride, b_dtype).f;
                s3 = vfmaq_n_f32(s3, x, w);
            }
            if (columns > 4) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 4) * p->b_col_stride, b_dtype).f;
                s4 = vfmaq_n_f32(s4, x, w);
            }
            if (columns > 5) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 5) * p->b_col_stride, b_dtype).f;
                s5 = vfmaq_n_f32(s5, x, w);
            }
            if (columns > 6) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 6) * p->b_col_stride, b_dtype).f;
                s6 = vfmaq_n_f32(s6, x, w);
            }
            if (columns > 7) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 7) * p->b_col_stride, b_dtype).f;
                s7 = vfmaq_n_f32(s7, x, w);
            }
            if (columns > 8) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 8) * p->b_col_stride, b_dtype).f;
                s8 = vfmaq_n_f32(s8, x, w);
            }
            if (columns > 9) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 9) * p->b_col_stride, b_dtype).f;
                s9 = vfmaq_n_f32(s9, x, w);
            }
            if (columns > 10) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 10) * p->b_col_stride, b_dtype).f;
                s10 = vfmaq_n_f32(s10, x, w);
            }
            if (columns > 11) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 11) * p->b_col_stride, b_dtype).f;
                s11 = vfmaq_n_f32(s11, x, w);
            }
            if (columns > 12) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 12) * p->b_col_stride, b_dtype).f;
                s12 = vfmaq_n_f32(s12, x, w);
            }
            if (columns > 13) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 13) * p->b_col_stride, b_dtype).f;
                s13 = vfmaq_n_f32(s13, x, w);
            }
            if (columns > 14) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 14) * p->b_col_stride, b_dtype).f;
                s14 = vfmaq_n_f32(s14, x, w);
            }
            if (columns > 15) {
                float w = redwood_load(t->b, b_base + k * p->b_row_stride + (column + 15) * p->b_col_stride, b_dtype).f;
                s15 = vfmaq_n_f32(s15, x, w);
            }
        }
        float values[16][4];
        vst1q_f32(values[0], s0);
        vst1q_f32(values[1], s1);
        vst1q_f32(values[2], s2);
        vst1q_f32(values[3], s3);
        vst1q_f32(values[4], s4);
        vst1q_f32(values[5], s5);
        vst1q_f32(values[6], s6);
        vst1q_f32(values[7], s7);
        vst1q_f32(values[8], s8);
        vst1q_f32(values[9], s9);
        vst1q_f32(values[10], s10);
        vst1q_f32(values[11], s11);
        vst1q_f32(values[12], s12);
        vst1q_f32(values[13], s13);
        vst1q_f32(values[14], s14);
        vst1q_f32(values[15], s15);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < columns; ++c) {
                dense_store(t, output + r * p->n + column + c, values[c][r]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus row_vector_tile(const DenseTask *t, size_t a_base, size_t b_base,
                              size_t output, size_t rows, size_t first, size_t last) {
    const DenseParameters *p = t->p;
    if (p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32) {
        return row_vector_typed_tile(t, a_base, b_base, output, rows, first, last, REDWOOD_FP32, REDWOOD_FP32);
    }
    return row_vector_typed_tile(t, a_base, b_base, output, rows, first, last, p->a_dtype, p->b_dtype);
}

static RedwoodStatus dense_project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const DenseTask *t = opaque;
    const DenseParameters *p = t->p;
    size_t width = tile_columns(p, t->context->thread_pool->worker_count);
    size_t columns = p->n / width + (p->n % width != 0);
    size_t height = dense_tile_rows(p, t->context->thread_pool->worker_count);
    size_t row_tiles = p->m / height + (p->m % height != 0);
    size_t batch = index / columns / row_tiles;
    size_t row = index / columns % row_tiles * height;
    size_t first = index % columns * width;
    size_t last = p->n - first < width ? p->n : first + width;
    size_t rows = p->m - row < height ? p->m - row : height;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    size_t output = (batch * p->m + row) * p->n;
    if (p->a_col_stride == 1 && p->b_row_stride == 1) {
        if (dense_precise(p)) {
            return ordered_dot_tile(t, a_base, b_base, output, rows, first, last);
        }
        if (height == 6) {
            return dot_tile6(t, a_base, b_base, output, rows, first, last);
        }
        return rows == 1 && p->k >= 64 ?
            dense_decode_tile(t, a_base, b_base, output, first, last) :
            dot_tile(t, a_base, b_base, output, rows, first, last);
    }
    if (p->b_col_stride == 1) {
        return outer_tile(t, a_base, b_base, output, rows, first, last);
    }
    if (p->a_row_stride == 1 && rows <= 4) {
        return row_vector_tile(t, a_base, b_base, output, rows, first, last);
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = first; c < last; ++c) {
            float sum = 0.0f;
            for (size_t k = 0; k < p->k; ++k) {
                if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                sum += redwood_load(t->a, a_base + r * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f *
                       redwood_load(t->b, b_base + k * p->b_row_stride + c * p->b_col_stride, p->b_dtype).f;
            }
            dense_store(t, output + r * p->n + c, sum);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus dense_project_columns(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const DenseTask *t = opaque;
    const DenseParameters *p = t->p;
    size_t columns = p->n / 16 + (p->n % 16 != 0);
    size_t batch = index / columns;
    size_t first = index % columns * 16;
    size_t last = p->n - first < 16 ? p->n : first + 16;
    size_t height = dense_tile_rows(p, t->context->thread_pool->worker_count);
    size_t a_batch = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides);
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    /* Reuse this weight tile in one worker before advancing to other columns. */
    for (size_t row = 0; row < p->m;) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t rows = p->m - row < height ? p->m - row : height;
        RedwoodStatus status = dot_tile6(t, a_batch + row * p->a_row_stride, b_base,
                                        (batch * p->m + row) * p->n, rows, first, last);
        if (status != REDWOOD_OK) {
            return status;
        }
        row += rows;
    }
    return REDWOOD_OK;
}

static RedwoodStatus dense_run(void *const *outputs, const void *const *inputs,
                                  void *scratch, const void *parameters,
                                  const RedwoodKernelContext *context) {
    (void)scratch;
    const DenseParameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (p->batches == 0 || p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    DenseTask task = {outputs[0], inputs[0], inputs[1], p, context};
    size_t height = dense_tile_rows(p, context->thread_pool->worker_count);
    size_t rows = p->m / height + (p->m % height != 0);
    size_t width = tile_columns(p, context->thread_pool->worker_count);
    size_t columns = p->n / width + (p->n % width != 0);
    if (p->m >= 12 && p->m <= 32 && columns / 2 >= context->thread_pool->worker_count &&
        height == 6 && p->a_col_stride == 1 && p->b_row_stride == 1) {
        size_t tiles = p->n / 16 + (p->n % 16 != 0);
        return context->thread_pool->run(context->thread_pool->context, p->batches * tiles, dense_project_columns, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, p->batches * rows * columns, dense_project, &task);
}

/* Feed-forward network. */

typedef struct {
    size_t rows;
    size_t input_width;
    size_t hidden_width;
    size_t output_width;
    size_t x_row_stride;
    size_t x_storage_rows;
    size_t x_storage_columns;
    uint32_t x_dtype;
    uint32_t gate_dtype;
    uint32_t down_dtype;
} Parameters;

typedef struct {
    size_t inputs[4];
    size_t output;
    size_t hidden_span;
    size_t scratch;
} Layout;

static RedwoodStatus prepare(const Parameters *p, DenseGluParameters *glu, DenseParameters *dense, Layout *layout) {
    if (p->rows == 0 || p->output_width == 0) {
        memset(layout, 0, sizeof(*layout));
        return REDWOOD_OK;
    }
    *glu = (DenseGluParameters){
        .batches = 1, .m = p->rows, .n = p->hidden_width, .k = p->input_width,
        .a_row_stride = p->x_row_stride, .a_col_stride = 1,
        .b_row_stride = 1, .b_col_stride = p->input_width,
        .a_dtype = p->x_dtype, .b_dtype = p->gate_dtype, .out_dtype = REDWOOD_FP32,
        .a_storage_rows = p->x_storage_rows, .a_storage_columns = p->x_storage_columns,
        .b_storage_rows = p->hidden_width, .b_storage_columns = p->input_width
    };
    *dense = (DenseParameters){
        .batches = 1, .m = p->rows, .n = p->output_width, .k = p->hidden_width,
        .a_row_stride = p->hidden_width, .a_col_stride = 1,
        .b_row_stride = 1, .b_col_stride = p->hidden_width,
        .a_dtype = REDWOOD_FP32, .b_dtype = p->down_dtype, .out_dtype = REDWOOD_FP32,
        .a_storage_rows = p->rows, .a_storage_columns = p->hidden_width,
        .b_storage_rows = p->output_width, .b_storage_columns = p->hidden_width
    };
    size_t glu_inputs[3], glu_outputs[1], glu_scratch;
    size_t dense_inputs[2], dense_outputs[1], dense_scratch;
    RedwoodStatus status = dense_glu_requirements(glu, glu_inputs, glu_outputs, &glu_scratch);
    if (status != REDWOOD_OK) {
        return status;
    }
    status = dense_requirements(dense, dense_inputs, dense_outputs, &dense_scratch);
    if (status != REDWOOD_OK) {
        return status;
    }
    if (glu_outputs[0] != dense_inputs[0] || glu_outputs[0] > SIZE_MAX - 63) {
        return REDWOOD_ERROR;
    }
    layout->hidden_span = (glu_outputs[0] + 63) / 64 * 64;
    size_t workspace = glu_scratch > dense_scratch ? glu_scratch : dense_scratch;
    if (workspace > SIZE_MAX - layout->hidden_span) {
        return REDWOOD_ERROR;
    }
    for (size_t i = 0; i < 3; ++i) {
        layout->inputs[i] = glu_inputs[i];
    }
    layout->inputs[3] = dense_inputs[1];
    layout->output = dense_outputs[0];
    layout->scratch = layout->hidden_span + workspace;
    return REDWOOD_OK;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    for (size_t i = 0; i < 4; ++i) {
        inputs[i] = 0;
    }
    outputs[0] = *scratch = 0;
    DenseGluParameters glu;
    DenseParameters dense;
    Layout layout;
    RedwoodStatus status = prepare(parameters, &glu, &dense, &layout);
    if (status != REDWOOD_OK) {
        return status;
    }
    memcpy(inputs, layout.inputs, sizeof(layout.inputs));
    outputs[0] = layout.output;
    *scratch = layout.scratch;
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    (void)parameters;
    /* The projections finish reading x before the down projection writes output. */
    return output == 0 && input == 0;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_dense_ffn(void *const *outputs, const void *const *inputs, void *scratch,
                                    const void *parameters, const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    if (p->rows == 0 || p->output_width == 0) {
        return REDWOOD_OK;
    }
    DenseGluParameters glu;
    DenseParameters dense;
    Layout layout;
    RedwoodStatus status = prepare(p, &glu, &dense, &layout);
    if (status != REDWOOD_OK) {
        return status;
    }
    void *hidden = scratch;
    void *workspace = layout.hidden_span != 0 ? (uint8_t *)scratch + layout.hidden_span : scratch;
    void *glu_outputs[] = {hidden};
    const void *glu_inputs[] = {inputs[0], inputs[1], inputs[2]};
    status = dense_glu_run(glu_outputs, glu_inputs, workspace, &glu, context);
    if (status != REDWOOD_OK) {
        return status;
    }
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const void *dense_inputs[] = {hidden, inputs[3]};
    return dense_run(outputs, dense_inputs, workspace, &dense, context);
}

REDWOOD_KERNEL const char *redwood_neon_dense_ffn_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _constant_expression, _DTYPE_IDS\n"
           "from redwood.compiler.kernels.kernel_dataclasses import _KernelBindingContext\n"
           "from redwood.compiler.passes.infer import _promote\n"
           "def bind(c):\n"
           "    x, gate, up, down = (c.inputs[name] for name in ('x', 'gate', 'up', 'down'))\n"
           "    if x.dtype not in {'fp16', 'bf16', 'fp32'} or gate.dtype != up.dtype or gate.shape != up.shape or len(gate.shape) != 2 or len(down.shape) != 2 or down.shape[1] != gate.shape[0] or _promote(x.dtype, gate.dtype) != 'fp32' or c.outputs[0].dtype != 'fp32':\n"
           "        raise ValueError('fused FFN requires compatible floating projections to FP32')\n"
           "    for weight in (gate, up, down):\n"
           "        if weight.dtype not in {'fp16', 'bf16', 'fp32'} or (weight.strides or _contiguous_strides(weight.shape)) != _contiguous_strides(weight.shape):\n"
           "            raise ValueError('fused FFN requires canonical floating weights')\n"
           "    base = _linear(_KernelBindingContext({'x': x, 'weight': gate}, c.outputs, c.attrs))\n"
           "    if base['a_col_stride'] != _constant_expression(1):\n"
           "        raise ValueError('fused FFN requires contiguous input channels')\n"
           "    return {'rows': base['m'], 'input_width': base['k'], 'hidden_width': base['n'], 'output_width': down.shape[0], 'x_row_stride': base['a_row_stride'], 'x_storage_rows': base['a_storage_rows'], 'x_storage_columns': base['a_storage_columns'], 'x_dtype': base['a_dtype'], 'gate_dtype': base['b_dtype'], 'down_dtype': _DTYPE_IDS[down.dtype]}\n"
           "def pattern(x: Tensor, gate: Tensor, up: Tensor, down: Tensor, *, up_bias=None, down_bias=None, gate_bias=None, activation=Silu) -> tuple[Tensor, ...]:\n"
           "    if gate is None or up_bias is not None or down_bias is not None or gate_bias is not None or activation is not Silu:\n"
           "        raise ValueError('fused FFN requires an unbiased SiLU gate')\n"
           "    return (FFN(x, up=up, down=down, gate=gate, activation=activation),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_dense_ffn_parameters(void) {
    static const size_t input_alignments[] = {1, 1, 1, 1};
    static const size_t output_alignments[] = {1};
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"input_width", "size_t", offsetof(Parameters, input_width), NULL},
        {"hidden_width", "size_t", offsetof(Parameters, hidden_width), NULL},
        {"output_width", "size_t", offsetof(Parameters, output_width), NULL},
        {"x_row_stride", "size_t", offsetof(Parameters, x_row_stride), NULL},
        {"x_storage_rows", "size_t", offsetof(Parameters, x_storage_rows), NULL},
        {"x_storage_columns", "size_t", offsetof(Parameters, x_storage_columns), NULL},
        {"x_dtype", "uint32_t", offsetof(Parameters, x_dtype), NULL},
        {"gate_dtype", "uint32_t", offsetof(Parameters, gate_dtype), NULL},
        {"down_dtype", "uint32_t", offsetof(Parameters, down_dtype), NULL},
    };
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 4, 1, requirements, can_alias, input_alignments, output_alignments, 64
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_dense_ffn_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_LIBM
    };
    return &capabilities;
}
