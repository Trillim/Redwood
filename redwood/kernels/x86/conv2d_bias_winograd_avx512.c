#include "common.h"
#include <immintrin.h>
#include <limits.h>

typedef struct {
    size_t channels, outputs, height, width;
    uint32_t weight_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const Parameters *p;
    size_t output_volume;
    const RedwoodKernelContext *context;
} Task;

static bool product(size_t a, size_t b, size_t *result) {
    if (b && a > SIZE_MAX / b) {
        return false;
    }
    *result = a * b;
    return true;
}

typedef struct {
    size_t tile_rows, tile_columns, tiles, tile_capacity;
    size_t input_channels, output_channels, padded_height, padded_width;
    size_t weights, inputs, products, padded, count;
} WinogradLayout;

typedef struct {
    const Task *task;
    WinogradLayout layout;
    float *weights, *inputs, *products, *padded;
    size_t first_tile;
} WinogradTask;

static bool winograd_layout(const Parameters *p, WinogradLayout *w) {
    if ((p->weight_dtype != REDWOOD_FP32 && p->weight_dtype != REDWOOD_BF16) || !p->height || !p->width ||
        p->height > INT_MAX || p->width > INT_MAX || p->outputs > SIZE_MAX - 11 || p->channels > 4096 ||
        p->channels < 16 || p->outputs < 16) {
        return false;
    }
    w->tile_rows = (p->height + 3) / 4;
    w->tile_columns = (p->width + 3) / 4;
    if (!product(w->tile_rows, w->tile_columns, &w->tiles) || w->tiles > SIZE_MAX - 63) {
        return false;
    }
    w->tile_capacity = (w->tiles + 31) / 32 * 32;
    // Keep scratch monotonic so the maximum shape covers every smaller image.
    enum { TILE_BATCH = 512 };
    if (w->tile_capacity > TILE_BATCH) {
        w->tile_capacity = TILE_BATCH;
    }
    w->input_channels = (p->channels + 7) / 8 * 8;
    w->output_channels = (p->outputs + 11) / 12 * 12;
    w->padded_height = w->tile_rows * 4 + 2;
    w->padded_width = w->tile_columns * 4 + 2;
    size_t padded_image;
    if (!product(w->input_channels, w->output_channels, &w->weights) || !product(w->weights, 36, &w->weights) ||
        !product(w->input_channels, w->tile_capacity, &w->inputs) || !product(w->inputs, 36, &w->inputs) ||
        !product(w->output_channels, w->tile_capacity, &w->products) || !product(w->products, 36, &w->products) ||
        !product(w->padded_height, w->padded_width, &padded_image) || padded_image > INT32_MAX ||
        !product(p->channels, padded_image, &w->padded)) {
        return false;
    }
    w->count = w->weights;
    const size_t pieces[] = {w->inputs, w->products, w->padded};
    for (size_t i = 0; i < 3; ++i) {
        if (pieces[i] > SIZE_MAX - w->count) {
            return false;
        }
        w->count += pieces[i];
    }
    return w->count <= SIZE_MAX / sizeof(float);
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    WinogradLayout layout;
    if (!winograd_layout(p, &layout)) {
        return REDWOOD_ERROR;
    }
    size_t image = p->height * p->width;
    size_t item = redwood_itemsize(p->weight_dtype);
    if (!product(p->channels, image * sizeof(float), &inputs[0]) ||
        !product(p->outputs, 9 * p->channels * item, &inputs[1]) || !product(p->outputs, item, &inputs[2]) ||
        !product(p->outputs, image * sizeof(float), &outputs[0])) {
        return REDWOOD_ERROR;
    }
    *scratch = layout.count * sizeof(float);
    return REDWOOD_OK;
}

static float parameter(const void *base, size_t i, uint32_t dtype) {
    return dtype == REDWOOD_FP32 ? ((const float *)base)[i] : redwood_bf16(((const uint16_t *)base)[i]);
}

static RedwoodStatus winograd_pad(void *opaque, size_t channel, size_t worker) {
    (void)worker;
    const WinogradTask *w = opaque;
    const Parameters *p = w->task->p;
    size_t width = w->layout.padded_width, count = w->layout.padded_height * width;
    float *destination = w->padded + channel * count;
    for (size_t position = 0; position < count;) {
        if (w->task->context->is_cancelled(w->task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t chunk = count - position < 16384 ? count - position : 16384;
        memset(destination + position, 0, chunk * sizeof(float));
        position += chunk;
    }
    const float *source = (const float *)w->task->input + channel * p->height * p->width;
    size_t copied = 0;
    for (size_t row = 0; row < p->height; ++row) {
        for (size_t column = 0; column < p->width;) {
            if (!copied && w->task->context->is_cancelled(w->task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t chunk = p->width - column;
            if (chunk > 16384 - copied) {
                chunk = 16384 - copied;
            }
            memcpy(destination + (row + 1) * width + 1 + column, source + row * p->width + column,
                   chunk * sizeof(float));
            column += chunk;
            copied = (copied + chunk) % 16384;
        }
    }
    return REDWOOD_OK;
}

// F(4,3) at 0, ±3/4, ±3/2 and infinity keeps the transform coefficients small.
static const float U = 0.75f, V = 1.5f;

static void winograd_weight_line(float a, float b, float c, float out[6]) {
    float u2 = U * U, v2 = V * V;
    float scale_u = 1 / (2 * u2 * (u2 - v2)), scale_v = 1 / (2 * v2 * (v2 - u2));
    out[0] = a * (1 / (u2 * v2));
    out[1] = (a + u2 * c + U * b) * scale_u;
    out[2] = (a + u2 * c - U * b) * scale_u;
    out[3] = (a + v2 * c + V * b) * scale_v;
    out[4] = (a + v2 * c - V * b) * scale_v;
    out[5] = c;
}

static RedwoodStatus winograd_weights(void *opaque, size_t block, size_t worker) {
    (void)worker;
    const WinogradTask *w = opaque;
    const Parameters *p = w->task->p;
    size_t stride = w->layout.input_channels * w->layout.output_channels;
    for (size_t input = 0; input < w->layout.input_channels; ++input) {
        if ((input & 31) == 0 && w->task->context->is_cancelled(w->task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t lane = 0; lane < 12; ++lane) {
            size_t output = block * 12 + lane;
            float *destination = w->weights + block * w->layout.input_channels * 12 + input * 12 + lane;
            if (output >= p->outputs || input >= p->channels) {
                for (size_t plane = 0; plane < 36; ++plane) {
                    destination[plane * stride] = 0;
                }
                continue;
            }
            float source[9];
            for (size_t j = 0; j < 9; ++j) {
                source[j] = parameter(w->task->weight, (output * p->channels + input) * 9 + j, p->weight_dtype);
            }
            float rows[3][6];
            for (size_t row = 0; row < 3; ++row) {
                winograd_weight_line(source[row * 3], source[row * 3 + 1], source[row * 3 + 2], rows[row]);
            }
            for (size_t column = 0; column < 6; ++column) {
                float values[6];
                winograd_weight_line(rows[0][column], rows[1][column], rows[2][column], values);
                for (size_t row = 0; row < 6; ++row) {
                    destination[(row * 6 + column) * stride] = values[row];
                }
            }
        }
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma"))) static inline void winograd_input_line(const __m256 d[6], __m256 out[6]) {
    __m256 u = _mm256_set1_ps(U), v = _mm256_set1_ps(V);
    __m256 u2 = _mm256_set1_ps(U * U), v2 = _mm256_set1_ps(V * V);
    __m256 sum = _mm256_set1_ps(U * U + V * V), product = _mm256_set1_ps(U * U * V * V);
    __m256 a = _mm256_fnmadd_ps(v2, d[2], d[4]), b = _mm256_fnmadd_ps(v2, d[1], d[3]);
    __m256 c = _mm256_fnmadd_ps(u2, d[2], d[4]), e = _mm256_fnmadd_ps(u2, d[1], d[3]);
    out[0] = _mm256_fmadd_ps(product, d[0], _mm256_fnmadd_ps(sum, d[2], d[4]));
    out[1] = _mm256_fmadd_ps(u, b, a);
    out[2] = _mm256_fnmadd_ps(u, b, a);
    out[3] = _mm256_fmadd_ps(v, e, c);
    out[4] = _mm256_fnmadd_ps(v, e, c);
    out[5] = _mm256_fmadd_ps(product, d[1], _mm256_fnmadd_ps(sum, d[3], d[5]));
}

// Transpose eight four-pixel tiles, four in each 128-bit lane.
__attribute__((target("avx2,fma"))) static inline void transpose_tiles(__m256 row[4]) {
    __m256 a = _mm256_unpacklo_ps(row[0], row[1]), b = _mm256_unpackhi_ps(row[0], row[1]);
    __m256 c = _mm256_unpacklo_ps(row[2], row[3]), d = _mm256_unpackhi_ps(row[2], row[3]);
    row[0] = _mm256_shuffle_ps(a, c, 0x44);
    row[1] = _mm256_shuffle_ps(a, c, 0xee);
    row[2] = _mm256_shuffle_ps(b, d, 0x44);
    row[3] = _mm256_shuffle_ps(b, d, 0xee);
}

__attribute__((target("avx2,fma"))) static RedwoodStatus winograd_inputs(void *opaque, size_t job, size_t worker) {
    (void)worker;
    const WinogradTask *w = opaque;
    const WinogradLayout *l = &w->layout;
    const Parameters *p = w->task->p;
    size_t blocks = (l->tile_capacity + 63) / 64;
    size_t channel = job / blocks, first = job % blocks * 64;
    size_t end = l->tile_capacity - first < 64 ? l->tile_capacity : first + 64;
    size_t stride = l->input_channels * l->tile_capacity;
    if (w->task->context->is_cancelled(w->task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (channel >= p->channels) {
        for (size_t tile = first; tile < end; tile += 32) {
            float *destination = w->inputs + tile / 32 * l->input_channels * 32 + channel * 32;
            for (size_t plane = 0; plane < 36; ++plane) {
                memset(destination + plane * stride, 0, 32 * sizeof(float));
            }
        }
        return REDWOOD_OK;
    }
    const float *source = w->padded + channel * l->padded_height * l->padded_width;
    for (size_t tile = first; tile < end; tile += 8) {
        size_t t = w->first_tile + tile;
        size_t x = t % l->tile_columns, y = t / l->tile_columns;
        __m256 rows[6][6];
        if (tile + 8 <= l->tiles && x + 8 <= l->tile_columns) {
            const float *start = source + (y * l->padded_width + x) * 4;
            __m256i next = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
            for (size_t row = 0; row < 6; ++row) {
                const float *src = start + row * l->padded_width;
                __m256 values[6];
                for (size_t i = 0; i < 4; ++i) {
                    values[i] = _mm256_loadu2_m128(src + 16 + i * 4, src + i * 4);
                }
                transpose_tiles(values);
                for (size_t i = 0; i < 2; ++i) {
                    __m256 shifted = _mm256_permutevar8x32_ps(values[i], next);
                    values[4 + i] = _mm256_blend_ps(shifted, _mm256_set1_ps(src[32 + i]), 0x80);
                }
                winograd_input_line(values, rows[row]);
            }
        } else {
            int32_t indices[8];
            for (size_t lane = 0; lane < 8; ++lane) {
                size_t id = tile + lane < l->tiles ? t + lane : 0;
                indices[lane] = (int32_t)((id / l->tile_columns * l->padded_width + id % l->tile_columns) * 4);
            }
            __m256i index = _mm256_loadu_si256((const __m256i *)indices);
            for (size_t row = 0; row < 6; ++row) {
                __m256 values[6];
                for (size_t column = 0; column < 6; ++column) {
                    values[column] = _mm256_i32gather_ps(source + row * l->padded_width + column, index, 4);
                }
                winograd_input_line(values, rows[row]);
            }
        }
        float *destination = w->inputs + tile / 32 * l->input_channels * 32 + channel * 32 + tile % 32;
        for (size_t column = 0; column < 6; ++column) {
            __m256 values[6], result[6];
            for (size_t row = 0; row < 6; ++row) {
                values[row] = rows[row][column];
            }
            winograd_input_line(values, result);
            for (size_t row = 0; row < 6; ++row) {
                _mm256_storeu_ps(destination + (row * 6 + column) * stride, result[row]);
            }
        }
    }
    return REDWOOD_OK;
}

__attribute__((target("avx512f,fma"))) static inline void winograd_multiply(const float *u, const float *v,
                                                                            float *m, size_t channels) {
    __m512 a[12] = {0}, b[12] = {0};
    for (size_t c = 0; c < channels; ++c) {
        __m512 x = _mm512_loadu_ps(v), y = _mm512_loadu_ps(v + 16);
#pragma GCC unroll 12
        for (int i = 0; i < 12; ++i) {
            __m512 weight = _mm512_set1_ps(u[i]);
            a[i] = _mm512_fmadd_ps(x, weight, a[i]);
            b[i] = _mm512_fmadd_ps(y, weight, b[i]);
        }
        u += 12;
        v += 32;
    }
#pragma GCC unroll 12
    for (int i = 0; i < 12; ++i) {
        _mm512_storeu_ps(m + 32 * i, a[i]);
        _mm512_storeu_ps(m + 32 * i + 16, b[i]);
    }
}

__attribute__((target("avx2,fma,avx512f"))) static RedwoodStatus winograd_products(void *opaque, size_t job,
                                                                                   size_t worker) {
    (void)worker;
    const WinogradTask *w = opaque;
    const WinogradLayout *l = &w->layout;
    size_t blocks = (l->tile_capacity + 63) / 64;
    size_t plane = job / blocks, first = job % blocks * 64;
    size_t end = l->tile_capacity - first < 64 ? l->tile_capacity : first + 64;
    if (w->task->context->is_cancelled(w->task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    for (size_t tile = first; tile < end; tile += 32) {
        const float *input =
            w->inputs + plane * l->input_channels * l->tile_capacity + tile / 32 * l->input_channels * 32;
        for (size_t output = 0; output < l->output_channels; output += 12) {
            if (output % 48 == 0 && w->task->context->is_cancelled(w->task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const float *weight =
                w->weights + plane * l->output_channels * l->input_channels + output * l->input_channels;
            float *product = w->products + plane * l->output_channels * l->tile_capacity +
                             tile / 32 * l->output_channels * 32 + output * 32;
            winograd_multiply(weight, input, product, l->input_channels);
        }
    }
    return REDWOOD_OK;
}

__attribute__((target("avx2,fma"))) static inline void winograd_output_line(const __m256 d[6], __m256 out[4]) {
    __m256 a = _mm256_add_ps(d[1], d[2]), b = _mm256_sub_ps(d[1], d[2]);
    __m256 c = _mm256_add_ps(d[3], d[4]), e = _mm256_sub_ps(d[3], d[4]);
    out[0] = _mm256_add_ps(d[0], _mm256_add_ps(a, c));
    out[1] = _mm256_fmadd_ps(e, _mm256_set1_ps(V), _mm256_mul_ps(b, _mm256_set1_ps(U)));
    out[2] = _mm256_fmadd_ps(c, _mm256_set1_ps(V * V), _mm256_mul_ps(a, _mm256_set1_ps(U * U)));
    out[3] = _mm256_fmadd_ps(e, _mm256_set1_ps(V * V * V), _mm256_fmadd_ps(b, _mm256_set1_ps(U * U * U), d[5]));
}

__attribute__((target("avx2,fma"))) static RedwoodStatus winograd_outputs(void *opaque, size_t job,
                                                                          size_t worker) {
    (void)worker;
    const WinogradTask *w = opaque;
    const WinogradLayout *l = &w->layout;
    const Parameters *p = w->task->p;
    size_t blocks = (l->tiles + 63) / 64;
    size_t output = job / blocks, first = job % blocks * 64;
    size_t end = l->tiles - first < 64 ? l->tiles : first + 64;
    size_t stride = l->output_channels * l->tile_capacity;
    if (w->task->context->is_cancelled(w->task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    float bias = parameter(w->task->bias, output, p->weight_dtype);
    float *destination = (float *)w->task->output + output * w->task->output_volume;
    for (size_t tile = first; tile < end; tile += 8) {
        __m256 rows[6][4];
        const float *source = w->products + tile / 32 * l->output_channels * 32 + output * 32 + tile % 32;
        for (size_t row = 0; row < 6; ++row) {
            __m256 values[6];
            for (size_t column = 0; column < 6; ++column) {
                values[column] = _mm256_loadu_ps(source + (row * 6 + column) * stride);
            }
            winograd_output_line(values, rows[row]);
        }
        __m256 values[4][4];
        for (size_t column = 0; column < 4; ++column) {
            __m256 input[6], result[4];
            for (size_t row = 0; row < 6; ++row) {
                input[row] = rows[row][column];
            }
            winograd_output_line(input, result);
            for (size_t row = 0; row < 4; ++row) {
                values[row][column] = _mm256_add_ps(result[row], _mm256_set1_ps(bias));
            }
        }
        size_t t = w->first_tile + tile;
        size_t x0 = t % l->tile_columns * 4, y0 = t / l->tile_columns * 4;
        if (tile + 8 <= end && x0 + 32 <= p->width && y0 + 4 <= p->height) {
            for (size_t row = 0; row < 4; ++row) {
                float *dst = destination + (y0 + row) * p->width + x0;
                transpose_tiles(values[row]);
                for (size_t i = 0; i < 4; ++i) {
                    _mm256_storeu2_m128(dst + 16 + i * 4, dst + i * 4, values[row][i]);
                }
            }
            continue;
        }
        size_t lanes = end - tile < 8 ? end - tile : 8;
        for (size_t lane = 0; lane < lanes; ++lane) {
            size_t image_tile = w->first_tile + tile + lane;
            size_t y = image_tile / l->tile_columns * 4, x = image_tile % l->tile_columns * 4;
            for (size_t row = 0; row < 4 && y + row < p->height; ++row) {
                for (size_t column = 0; column < 4 && x + column < p->width; ++column) {
                    destination[(y + row) * p->width + x + column] = values[row][column][lane];
                }
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus winograd(const Task *task, void *scratch, const WinogradLayout *layout) {
    WinogradTask w = {task, *layout, scratch, NULL, NULL, NULL, 0};
    w.inputs = w.weights + layout->weights;
    w.products = w.inputs + layout->inputs;
    w.padded = w.products + layout->products;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    RedwoodStatus status = pool->run(pool->context, task->p->channels, winograd_pad, &w);
    if (status == REDWOOD_OK) {
        status = pool->run(pool->context, layout->output_channels / 12, winograd_weights, &w);
    }
    // Reuse the transformed panels across tile batches, keeping the padded image and filters.
    for (; status == REDWOOD_OK && w.first_tile < layout->tiles; w.first_tile += layout->tile_capacity) {
        size_t remaining = layout->tiles - w.first_tile;
        w.layout.tiles = remaining < layout->tile_capacity ? remaining : layout->tile_capacity;
        w.layout.tile_capacity = (w.layout.tiles + 31) / 32 * 32;
        size_t blocks = (w.layout.tile_capacity + 63) / 64;
        status = pool->run(pool->context, layout->input_channels * blocks, winograd_inputs, &w);
        if (status == REDWOOD_OK) {
            status = pool->run(pool->context, 36 * blocks, winograd_products, &w);
        }
        if (status == REDWOOD_OK) {
            status = pool->run(pool->context, task->p->outputs * blocks, winograd_outputs, &w);
        }
    }
    return status;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_conv2d_bias_winograd_avx512(void *const *outputs,
                                                                     const void *const *inputs, void *scratch,
                                                                     const void *parameters,
                                                                     const RedwoodKernelContext *context) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    WinogradLayout layout;
    if (!winograd_layout(p, &layout)) {
        return REDWOOD_ERROR;
    }
    Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, p->height * p->width, context};
    return winograd(&task, scratch, &layout);
}

REDWOOD_KERNEL const char *redwood_x86_conv2d_bias_winograd_avx512_rdl(void) {
    return "from redwood.rdl import Cast, Conv, DType, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    x: Tensor,\n"
           "    weight: Tensor,\n"
           "    bias: Tensor,\n"
           "    *,\n"
           "    kernel: tuple[int, ...] = (3,),\n"
           "    stride=1,\n"
           "    padding=0,\n"
           "    dilation=1,\n"
           "    groups: int = 1,\n"
           "    dtype: DType | None = None,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    result = Conv(\n"
           "        x,\n"
           "        weight,\n"
           "        kernel=kernel,\n"
           "        stride=stride,\n"
           "        padding=padding,\n"
           "        dilation=dilation,\n"
           "        groups=groups,\n"
           "        bias=bias,\n"
           "    )\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, w, o = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    bias = c.inputs['bias']\n"
           "    for t in (x, w, bias, o):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous tensors')\n"
           "    if len(x.shape) != 3 or len(w.shape) != 4 or len(o.shape) != 3 or any(\n"
           "        not v.value for v in (x.shape[0], *w.shape)\n"
           "    ):\n"
           "        raise ValueError('requires fixed channels and filter dimensions')\n"
           "    out = w.shape[0]\n"
           "    k = c.attrs.get('kernel', (3,))\n"
           "    if (w.shape[1] != x.shape[0] or o.shape[0] != out or bias.shape != (out,)\n"
           "        or tuple(v.value for v in w.shape[2:]) != k):\n"
           "        raise ValueError('invalid filter or bias shape')\n"
           "\n"
           "    def pair(name, default):\n"
           "        v = c.attrs.get(name, default)\n"
           "        return (v, v) if isinstance(v, int) else v\n"
           "\n"
           "    s, p, d = pair('stride', 1), pair('padding', 0), pair('dilation', 1)\n"
           "    g = c.attrs.get('groups', 1)\n"
           "    if (\n"
           "        g != 1\n"
           "        or k != (3, 3)\n"
           "        or s != p\n"
           "        or s != d\n"
           "        or s != (1, 1)\n"
           "        or x.dtype != 'fp32'\n"
           "        or o.dtype != 'fp32'\n"
           "        or w.dtype not in ('fp32', 'bf16')\n"
           "        or w.dtype != c.inputs['bias'].dtype\n"
           "    ):\n"
           "        raise ValueError('requires same-size dense 3x3')\n"
           "    if (\n"
           "        not 16 <= x.shape[0].value <= 4096\n"
           "        or out.value < 16\n"
           "        or (x.maximum_shape[1] or 0) * (x.maximum_shape[2] or 0) < 64\n"
           "    ):\n"
           "        raise ValueError('requires a bounded dense image')\n"
           "    return dict(channels=x.shape[0], outputs=out, height=x.shape[1], width=x.shape[2],\n"
           "                weight_dtype=_DTYPE_IDS[w.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_conv2d_bias_winograd_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"height", "size_t", offsetof(Parameters, height), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  32};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_conv2d_bias_winograd_avx512_capabilities(void) {

    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AVX512F};
    return &caps;
}
