#include "common.h"
#include <limits.h>
#include <math.h>

#define TRANSPOSED 0
#define BIASED 1
#define USE_NEON 1

#if USE_NEON
#include <arm_neon.h>
#endif

typedef struct {
    size_t dimensions, channels, outputs, groups;
    const size_t *input_shape, *output_shape, *kernel, *stride, *padding, *dilation, *output_padding;
    uint32_t input_dtype, weight_dtype, bias_dtype, output_dtype;
    size_t channel_stride;
    const size_t *input_strides;
    size_t output_channel_stride;
    const size_t *output_strides;
} Parameters;

typedef struct {
    void *output;
    const void *input, *weight, *bias;
    const Parameters *p;
    size_t input_volume, output_volume, kernel_volume;
    bool spatial_contiguous;
    const RedwoodKernelContext *context;
    bool output_contiguous;
} Task;

static bool product(size_t a, size_t b, size_t *result) {
    if (b && a > SIZE_MAX / b) {
        return false;
    }
    *result = a * b;
    return true;
}

static bool volume(size_t dimensions, const size_t *shape, size_t *result) {
    *result = 1;
    for (size_t axis = 0; axis < dimensions; ++axis) {
        if (!product(*result, shape[axis], result)) {
            return false;
        }
    }
    return true;
}

/* F(4,3): transform 6x6 input patches, multiply in blocks of six channels,
   and reconstruct 4x4 output tiles. The sixteen tile lanes share each weight. */
typedef struct {
    size_t tile_rows, tile_columns, tiles, tile_capacity;
    size_t input_channels, output_channels, padded_height, padded_width;
    size_t weights, inputs, products, padded, count;
} WinogradLayout;

typedef struct {
    const Task *task;
    WinogradLayout layout;
    float *weights, *inputs, *products, *padded;
} WinogradTask;

static bool winograd_shape(const Parameters *p) {
    return p->dimensions == 2 && p->groups == 1 &&
        p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
        p->bias_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        p->kernel[0] == 3 && p->kernel[1] == 3 &&
        p->stride[0] == 1 && p->stride[1] == 1 &&
        p->padding[0] == 1 && p->padding[1] == 1 &&
        p->dilation[0] == 1 && p->dilation[1] == 1 &&
        p->channels >= 3 && p->channels <= 8192 && p->outputs >= 16;
}

static bool winograd_layout(const Parameters *p, WinogradLayout *w) {
    if (p->input_shape[0] > SIZE_MAX - 5 || p->input_shape[1] > SIZE_MAX - 5 ||
        p->outputs > SIZE_MAX - 5) {
        return false;
    }
    w->tile_rows = (p->input_shape[0] + 3) / 4;
    w->tile_columns = (p->input_shape[1] + 3) / 4;
    if (!product(w->tile_rows, w->tile_columns, &w->tiles) || w->tiles > SIZE_MAX - 15) {
        return false;
    }
    w->tile_capacity = (w->tiles + 15) / 16 * 16;
    w->input_channels = (p->channels + 7) / 8 * 8;
    w->output_channels = (p->outputs + 5) / 6 * 6;
    w->padded_height = w->tile_rows * 4 + 2;
    w->padded_width = w->tile_columns * 4 + 2;
    size_t padded_image;
    if (!product(w->input_channels, w->output_channels, &w->weights) ||
        !product(w->weights, 36, &w->weights) ||
        !product(w->input_channels, w->tile_capacity, &w->inputs) ||
        !product(w->inputs, 36, &w->inputs) ||
        !product(w->output_channels, w->tile_capacity, &w->products) ||
        !product(w->products, 36, &w->products) ||
        !product(w->padded_height, w->padded_width, &padded_image) ||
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

#define CONV_POSITIONS 16
#define CONV_OUTPUTS 4
#define CONV_LANES 16

static size_t tiled_lanes(const Parameters *p) {
    if (p->dimensions != 1 || !p->outputs || p->input_dtype != REDWOOD_FP32 ||
        p->output_dtype != REDWOOD_FP32 || !redwood_float(p->weight_dtype) ||
        p->stride[0] != 1 || p->padding[0] != 0 || p->dilation[0] != 1 ||
        !p->groups || p->channels / p->groups < 16 ||
        p->kernel[0] == 0 || p->channels / p->groups > 8192 / p->kernel[0]) {
        return 0;
    }
    size_t positions = p->output_shape[0];
    size_t tiles = positions / CONV_POSITIONS + (positions % CONV_POSITIONS != 0);
    return tiles > CONV_LANES / p->groups ? CONV_LANES : tiles * p->groups;
}

#ifdef __APPLE__
enum { IMAGE_STRIP = 512, IMAGE_LANES = 16 };

static size_t image_capacity(size_t pixels) {
    size_t positions = 64;
    while (positions < pixels && positions < 2048) {
        positions *= 2;
    }
    return positions;
}

static bool image_convolution(const Parameters *p) {
    return p->dimensions == 2 && p->groups == 1 && p->channels >= 16 &&
        p->channels <= 1024 && p->outputs <= 1024 && p->input_dtype == REDWOOD_FP32 &&
        p->output_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_BF16 &&
        (p->kernel[0] == 1 || p->kernel[0] == 3) && p->kernel[1] == p->kernel[0] &&
        p->padding[0] == p->kernel[0] / 2 && p->padding[1] == p->padding[0] &&
        p->stride[0] == 1 && p->stride[1] == 1 && p->dilation[0] == 1 && p->dilation[1] == 1;
}

/* A translated strip is contiguous except where it crosses a row boundary.
   Zero those taps after the copy, so no source reads wrap past the image. */
static void pack_image(const Task *task, size_t channel, size_t first, size_t count, float *packed) {
    const Parameters *p = task->p;
    const float *input = (const float *)task->input + channel * p->channel_stride;
    size_t height = p->input_shape[0], width = p->input_shape[1], pad = p->padding[0];
    size_t x = first % width;
    if (p->input_strides[0] == width && p->input_strides[1] == 1) {
        for (size_t dy = 0; dy < p->kernel[0]; ++dy) {
            for (size_t dx = 0; dx < p->kernel[1]; ++dx) {
                float *target = packed + (dy * p->kernel[1] + dx) * count;
                int64_t start = (int64_t)(first + dy * width + dx) - (int64_t)(pad * (width + 1));
                size_t left = start < 0 ? (size_t)-start : 0;
                if (left >= count || start >= (int64_t)task->input_volume) {
                    memset(target, 0, count * sizeof(float));
                    continue;
                }
                size_t source = start < 0 ? 0 : (size_t)start;
                size_t n = task->input_volume - source;
                if (n > count - left) {
                    n = count - left;
                }
                if (left || left + n < count) {
                    memset(target, 0, count * sizeof(float));
                }
                memcpy(target + left, input + source, n * sizeof(float));
                if (dx != pad) {
                    size_t edge = dx < pad ? (x ? width - x : 0) : width - x - 1;
                    for (size_t j = edge; j < count; j += width) {
                        target[j] = 0;
                    }
                }
            }
        }
        return;
    }
    for (size_t i = 0, y = first / width; i < count; ++y, x = 0) {
        size_t n = width - x < count - i ? width - x : count - i;
        if (p->kernel[0] == 1) {
            for (size_t j = 0; j < n; ++j) {
                packed[i + j] = input[y * p->input_strides[0] + (x + j) * p->input_strides[1]];
            }
        } else {
            // Reuse strided input columns for all three horizontal taps.
            float rows[3][IMAGE_STRIP + 2];
            for (size_t dy = 0; dy < 3; ++dy) {
                rows[dy][0] = rows[dy][n + 1] = 0;
            }
            size_t end = n + 1 + (x + n < width);
            for (size_t j = x ? 0 : 1; j < end; ++j) {
                const float *column = input + (x + j - 1) * p->input_strides[1];
                rows[0][j] = y ? column[(y - 1) * p->input_strides[0]] : 0;
                rows[1][j] = column[y * p->input_strides[0]];
                rows[2][j] = y + 1 < height ? column[(y + 1) * p->input_strides[0]] : 0;
            }
            for (size_t dy = 0; dy < 3; ++dy) {
                for (size_t dx = 0; dx < 3; ++dx) {
                    memcpy(packed + (dy * 3 + dx) * count + i, rows[dy] + dx, n * sizeof(float));
                }
            }
        }
        i += n;
    }
}

typedef struct {
    const Task *task;
    float *weights;
    size_t lanes;
} ImageJob;

static RedwoodStatus image_weights(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const ImageJob *job = opaque;
    const Task *task = job->task;
    const Parameters *p = task->p;
    size_t k = p->channels * task->kernel_volume;
    size_t first = p->outputs * lane / job->lanes;
    size_t end = p->outputs * (lane + 1) / job->lanes;
    for (size_t output = first; output < end; ++output) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t j = output * k; j < (output + 1) * k; ++j) {
            job->weights[j] = redwood_load(task->weight, j, REDWOOD_BF16).f;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus image_tiles(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const ImageJob *job = opaque;
    const Task *task = job->task;
    const Parameters *p = task->p;
    size_t k = p->channels * task->kernel_volume;
    size_t width = image_capacity(task->output_volume) / job->lanes / 64 * 64;
    size_t limit = job->lanes == 1 ? IMAGE_STRIP : IMAGE_STRIP / 2;
    if (width > limit) {
        width = limit;
    }
    float *packed = job->weights + (p->outputs + lane * width) * k;
    const RedwoodBlas *blas = redwood_blas(task->context);
    for (size_t first = lane * width; first < task->output_volume; first += width * job->lanes) {
        size_t n = task->output_volume - first;
        if (n > width) {
            n = width;
        }
        for (size_t c = 0; c < p->channels; ++c) {
            if ((c & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            pack_image(task, c, first, n, packed + c * task->kernel_volume * n);
        }
        for (size_t output = 0; output < p->outputs; output += 128) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t m = p->outputs - output < 128 ? p->outputs - output : 128;
            float *target = (float *)task->output + output * task->output_volume + first;
            blas->sgemm(101, 111, 111, (int)m, (int)n, (int)k, 1.0f, job->weights + output * k, (int)k,
                        packed, (int)n, 0.0f, target, (int)task->output_volume);
            for (size_t i = 0; i < m; ++i) {
                float bias = redwood_load(task->bias, output + i, p->bias_dtype).f;
                for (size_t j = 0; j < n; ++j) {
                    target[i * task->output_volume + j] += bias;
                }
            }
        }
    }
    return REDWOOD_OK;
}

// F(4,3) in planar layout for SGEMM. Bound the transformed images independently
// of image height, and reuse the transformed filters for every strip of tiles.
enum { IMAGE_TILES = 256 };

// Stagger the 36 planes across cache sets even for power-of-two dimensions.
static size_t plane_stride(size_t elements) {
    return ((elements + 127) / 128 | 1) * 128;
}

static size_t image_tiles_count(const Parameters *p) {
    return ((p->input_shape[0] + 3) / 4) * ((p->input_shape[1] + 15) / 16) * 4;
}

static bool image_winograd(const Parameters *p, size_t pixels) {
    return p->kernel[0] == 3 && p->channels >= 64 && p->channels % 4 == 0 &&
        p->outputs >= 64 && p->channels <= 512 && p->outputs <= 512 &&
        p->input_shape[1] >= 16 && pixels >= 768;
}

static RedwoodStatus transform_image(ImageJob *job);

static RedwoodStatus convolve_image(const Task *task, float *scratch) {
    ImageJob job = {.task = task, .weights = scratch};
    if (image_winograd(task->p, task->output_volume)) {
        return transform_image(&job);
    }
    const RedwoodThreadPool *pool = task->context->thread_pool;
    // Share expanded weights and give each task a private strip of the packing buffer.
    size_t lanes = pool->worker_count;
    size_t tiles = (task->output_volume + 63) / 64;
    if (lanes > tiles) {
        lanes = tiles;
    }
    if (lanes > IMAGE_LANES) {
        lanes = IMAGE_LANES;
    }
    job.lanes = lanes;
    RedwoodStatus status = lanes == 1 ? image_weights(&job, 0, 0) :
        pool->run(pool->context, lanes, image_weights, &job);
    if (status != REDWOOD_OK) {
        return status;
    }
    return redwood_run_blas(task->context, lanes, image_tiles, &job);
}
#endif

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
#if BIASED
    inputs[2] = 0;
#endif
    if (!p->dimensions || p->dimensions > 3 || !p->channels || !p->groups ||
        p->channels % p->groups || p->outputs % p->groups ||
        !redwood_float(p->input_dtype) || p->weight_dtype < REDWOOD_FP16 ||
        p->weight_dtype > REDWOOD_MXFP4 ||
        !redwood_float(p->output_dtype)
#if BIASED
        || !redwood_float(p->bias_dtype)
#endif
    ) {
        return REDWOOD_ERROR;
    }
    for (size_t axis = 0; axis < p->dimensions; ++axis) {
        size_t input = p->input_shape[axis], output = p->output_shape[axis];
        size_t kernel = p->kernel[axis], stride = p->stride[axis], padding = p->padding[axis];
        size_t dilation = p->dilation[axis], extra = p->output_padding[axis], effective, spread;
        if (!input || !output || !kernel || !stride || !dilation ||
            input > INT64_MAX || output > INT64_MAX || stride > INT64_MAX || dilation > INT64_MAX ||
            padding > INT64_MAX / 2 ||
            !product(kernel - 1, dilation, &effective) || effective >= INT64_MAX) {
            return REDWOOD_ERROR;
        }
        ++effective;
#if TRANSPOSED
        if (!product(input - 1, stride, &spread) || spread > INT64_MAX - effective ||
            extra > INT64_MAX - spread - effective || spread + effective + extra <= 2 * padding ||
            output != spread + effective + extra - 2 * padding ||
            output - 1 > INT64_MAX - padding) {
            return REDWOOD_ERROR;
        }
#else
        (void)extra;
        if (input > INT64_MAX - 2 * padding || input + 2 * padding < effective ||
            output != (input + 2 * padding - effective) / stride + 1 ||
            !product(output - 1, stride, &spread) || spread > INT64_MAX - effective) {
            return REDWOOD_ERROR;
        }
#endif
    }
    size_t input_volume, output_volume, kernel_volume, count;
    if (!volume(p->dimensions, p->input_shape, &input_volume) ||
        !volume(p->dimensions, p->output_shape, &output_volume) ||
        !volume(p->dimensions, p->kernel, &kernel_volume) ||
#if TRANSPOSED
        !product(p->outputs / p->groups, kernel_volume, &count) ||
        !redwood_packed_payload_size(p->channels, count, p->weight_dtype, &inputs[1]) ||
#else
        !product(p->channels / p->groups, kernel_volume, &count) ||
        !redwood_packed_payload_size(p->outputs, count, p->weight_dtype, &inputs[1]) ||
#endif
        !product(p->outputs, output_volume, &count)) {
        return REDWOOD_ERROR;
    }
    size_t span;
    if (!product(p->channels - 1, p->channel_stride, &span)) {
        return REDWOOD_ERROR;
    }
    for (size_t axis = 0; axis < p->dimensions; ++axis) {
        size_t extent;
        if (!product(p->input_shape[axis] - 1, p->input_strides[axis], &extent) || extent > SIZE_MAX - span) {
            return REDWOOD_ERROR;
        }
        span += extent;
    }
    if (span == SIZE_MAX || !product(span + 1, redwood_itemsize(p->input_dtype), &inputs[0])) {
        return REDWOOD_ERROR;
    }
    size_t output_span = 0;
    if (p->outputs) {
        if (!product(p->outputs - 1, p->output_channel_stride, &output_span)) {
            return REDWOOD_ERROR;
        }
        for (size_t axis = 0; axis < p->dimensions; ++axis) {
            size_t extent;
            if (!product(p->output_shape[axis] - 1, p->output_strides[axis], &extent) || extent > SIZE_MAX - output_span) {
                return REDWOOD_ERROR;
            }
            output_span += extent;
        }
        if (output_span == SIZE_MAX || !product(output_span + 1, redwood_itemsize(p->output_dtype), &outputs[0])) {
            return REDWOOD_ERROR;
        }
    }
#if BIASED
    if (!product(p->outputs, redwood_itemsize(p->bias_dtype), &inputs[2])) {
        return REDWOOD_ERROR;
    }
#endif
#ifdef __APPLE__
    if (image_convolution(p)) {
        *scratch = (p->outputs + image_capacity(output_volume)) * p->channels * kernel_volume * sizeof(float);
        if (image_winograd(p, output_volume)) {
            size_t tiles = image_tiles_count(p);
            size_t count = tiles < IMAGE_TILES ? tiles : IMAGE_TILES;
            size_t floats = 36 * (plane_stride(p->outputs * p->channels) +
                                  plane_stride(count * p->channels) + plane_stride(count * p->outputs));
            if (floats * sizeof(float) > *scratch) {
                *scratch = floats * sizeof(float);
            }
        }
    }
#endif
    // A smaller runtime image can become contiguous even when the bound is strided.
    if (winograd_shape(p) && input_volume >= 64 && p->channel_stride >= 64 && p->output_channel_stride >= 64) {
        WinogradLayout layout;
        if (!winograd_layout(p, &layout)) {
            return REDWOOD_ERROR;
        }
        *scratch = layout.count * sizeof(float);
    }
    size_t lanes = tiled_lanes(p);
    if (lanes) {
        *scratch = lanes * (p->channels / p->groups) * p->kernel[0] * CONV_POSITIONS * sizeof(float);
    }
    return REDWOOD_OK;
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
    const float *source = (const float *)w->task->input + channel * p->channel_stride;
    size_t copied = 0;
    for (size_t row = 0; row < p->input_shape[0]; ++row) {
        for (size_t column = 0; column < p->input_shape[1];) {
            if (!copied && w->task->context->is_cancelled(w->task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t chunk = p->input_shape[1] - column;
            if (chunk > 16384 - copied) {
                chunk = 16384 - copied;
            }
            memcpy(destination + (row + 1) * width + 1 + column,
                   source + row * p->input_shape[1] + column, chunk * sizeof(float));
            column += chunk;
            copied = (copied + chunk) % 16384;
        }
    }
    return REDWOOD_OK;
}

static void winograd_weight_line(float a, float b, float c, float out[6]) {
    out[0] = a * 0.25f;
    out[1] = -(a + b + c) * (1.0f / 6.0f);
    out[2] = (-a + b - c) * (1.0f / 6.0f);
    out[3] = (a + 2.0f * b + 4.0f * c) * (1.0f / 24.0f);
    out[4] = (a - 2.0f * b + 4.0f * c) * (1.0f / 24.0f);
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
        for (size_t lane = 0; lane < 6; ++lane) {
            size_t output = block * 6 + lane;
            float *destination = w->weights + block * w->layout.input_channels * 6 + input * 6 + lane;
            if (output >= p->outputs || input >= p->channels) {
                for (size_t plane = 0; plane < 36; ++plane) {
                    destination[plane * stride] = 0;
                }
                continue;
            }
            const float *source = (const float *)w->task->weight + (output * p->channels + input) * 9;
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

static inline void winograd_input_line(const float32x4_t d[6], float32x4_t out[6]) {
    float32x4_t a = vmulq_f32(d[2], vdupq_n_f32(4));
    float32x4_t b = vmulq_f32(d[1], vdupq_n_f32(4));
    float32x4_t c = vmulq_f32(d[1], vdupq_n_f32(2));
    float32x4_t e = vmulq_f32(d[3], vdupq_n_f32(2));
    out[0] = vaddq_f32(vsubq_f32(vmulq_f32(d[0], vdupq_n_f32(4)), vmulq_f32(d[2], vdupq_n_f32(5))), d[4]);
    out[1] = vaddq_f32(vsubq_f32(d[3], vaddq_f32(a, b)), d[4]);
    out[2] = vaddq_f32(vsubq_f32(vsubq_f32(b, a), d[3]), d[4]);
    out[3] = vaddq_f32(vsubq_f32(e, vaddq_f32(c, d[2])), d[4]);
    out[4] = vaddq_f32(vsubq_f32(vsubq_f32(c, d[2]), e), d[4]);
    out[5] = vaddq_f32(vsubq_f32(b, vmulq_f32(d[3], vdupq_n_f32(5))), d[5]);
}

static RedwoodStatus winograd_inputs(void *opaque, size_t job, size_t worker) {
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
        for (size_t tile = first; tile < end; tile += 16) {
            float *destination = w->inputs + tile / 16 * l->input_channels * 16 + channel * 16;
            for (size_t plane = 0; plane < 36; ++plane) {
                memset(destination + plane * stride, 0, 16 * sizeof(float));
            }
        }
        return REDWOOD_OK;
    }
    const float *source = w->padded + channel * l->padded_height * l->padded_width;
    for (size_t tile = first; tile < end; tile += 4) {
        size_t indices[4];
        for (size_t lane = 0; lane < 4; ++lane) {
            size_t t = tile + lane < l->tiles ? tile + lane : 0;
            indices[lane] = (t / l->tile_columns * l->padded_width + t % l->tile_columns) * 4;
        }
        float32x4_t rows[6][6];
        for (size_t row = 0; row < 6; ++row) {
            float32x4_t values[6];
            for (size_t column = 0; column < 6; ++column) {
                const float *base = source + row * l->padded_width + column;
                float lanes[4] = {base[indices[0]], base[indices[1]], base[indices[2]], base[indices[3]]};
                values[column] = vld1q_f32(lanes);
            }
            winograd_input_line(values, rows[row]);
        }
        float *destination = w->inputs + tile / 16 * l->input_channels * 16 + channel * 16 + tile % 16;
        for (size_t column = 0; column < 6; ++column) {
            float32x4_t values[6], result[6];
            for (size_t row = 0; row < 6; ++row) {
                values[row] = rows[row][column];
            }
            winograd_input_line(values, result);
            for (size_t row = 0; row < 6; ++row) {
                vst1q_f32(destination + (row * 6 + column) * stride, result[row]);
            }
        }
    }
    return REDWOOD_OK;
}

static inline void winograd_multiply(const float *u, const float *v, float *m, size_t channels) {
    for (size_t half = 0; half < 16; half += 8) {
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0;
        float32x4_t d0 = a0, d1 = a0, e0 = a0, e1 = a0, f0 = a0, f1 = a0;
        const float *weights = u, *inputs = v + half;
        for (size_t input = 0; input < channels; ++input) {
            float32x4_t x = vld1q_f32(inputs), y = vld1q_f32(inputs + 4);
            a0 = vfmaq_n_f32(a0, x, weights[0]);
            a1 = vfmaq_n_f32(a1, y, weights[0]);
            b0 = vfmaq_n_f32(b0, x, weights[1]);
            b1 = vfmaq_n_f32(b1, y, weights[1]);
            c0 = vfmaq_n_f32(c0, x, weights[2]);
            c1 = vfmaq_n_f32(c1, y, weights[2]);
            d0 = vfmaq_n_f32(d0, x, weights[3]);
            d1 = vfmaq_n_f32(d1, y, weights[3]);
            e0 = vfmaq_n_f32(e0, x, weights[4]);
            e1 = vfmaq_n_f32(e1, y, weights[4]);
            f0 = vfmaq_n_f32(f0, x, weights[5]);
            f1 = vfmaq_n_f32(f1, y, weights[5]);
            inputs += 16;
            weights += 6;
        }
        vst1q_f32(m + half + 0, a0);
        vst1q_f32(m + half + 4, a1);
        vst1q_f32(m + half + 16, b0);
        vst1q_f32(m + half + 20, b1);
        vst1q_f32(m + half + 32, c0);
        vst1q_f32(m + half + 36, c1);
        vst1q_f32(m + half + 48, d0);
        vst1q_f32(m + half + 52, d1);
        vst1q_f32(m + half + 64, e0);
        vst1q_f32(m + half + 68, e1);
        vst1q_f32(m + half + 80, f0);
        vst1q_f32(m + half + 84, f1);
    }
}

static RedwoodStatus winograd_products(void *opaque, size_t job, size_t worker) {
    (void)worker;
    const WinogradTask *w = opaque;
    const WinogradLayout *l = &w->layout;
    size_t blocks = (l->tile_capacity + 63) / 64;
    size_t plane = job / blocks, first = job % blocks * 64;
    size_t end = l->tile_capacity - first < 64 ? l->tile_capacity : first + 64;
    if (w->task->context->is_cancelled(w->task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    for (size_t tile = first; tile < end; tile += 16) {
        const float *input = w->inputs + plane * l->input_channels * l->tile_capacity + tile / 16 * l->input_channels * 16;
        for (size_t output = 0; output < l->output_channels; output += 6) {
            if ((l->input_channels >= 512 || output % 48 == 0) &&
                w->task->context->is_cancelled(w->task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const float *weight = w->weights + plane * l->output_channels * l->input_channels + output * l->input_channels;
            float *product = w->products + plane * l->output_channels * l->tile_capacity + tile / 16 * l->output_channels * 16 + output * 16;
            winograd_multiply(weight, input, product, l->input_channels);
        }
    }
    return REDWOOD_OK;
}

static inline void winograd_output_line(const float32x4_t d[6], float32x4_t out[4]) {
    float32x4_t a = vaddq_f32(d[1], d[2]), b = vsubq_f32(d[1], d[2]);
    float32x4_t c = vaddq_f32(d[3], d[4]), e = vsubq_f32(d[3], d[4]);
    out[0] = vaddq_f32(vaddq_f32(d[0], a), c);
    out[1] = vfmaq_n_f32(b, e, 2);
    out[2] = vfmaq_n_f32(a, c, 4);
    out[3] = vaddq_f32(vfmaq_n_f32(b, e, 8), d[5]);
}

#ifdef __APPLE__
typedef struct {
    ImageJob *job;
    float *inputs, *products;
    size_t first, tiles;
} ImageTransform;

static inline void filter_line(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t out[6]) {
    float32x4_t sum = a + c, wide = vfmaq_n_f32(a, c, 4);
    out[0] = a * 0.25f;
    out[1] = (sum + b) * (-1.0f / 6.0f);
    out[2] = (b - sum) * (1.0f / 6.0f);
    out[3] = (wide + b * 2.0f) * (1.0f / 24.0f);
    out[4] = (wide - b * 2.0f) * (1.0f / 24.0f);
    out[5] = c;
}

static RedwoodStatus image_filters(void *opaque, size_t output, size_t worker) {
    (void)worker;
    const ImageTransform *t = opaque;
    const Task *task = t->job->task;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t stride = plane_stride(p->outputs * p->channels);
    for (size_t c = 0; c < p->channels; c += 4) {
        size_t base = output * p->channels + c;
        float32x4_t rows[3][6];
        for (size_t row = 0; row < 3; ++row) {
            float32x4_t v[3];
            for (size_t i = 0; i < 3; ++i) {
                uint16_t bits[4];
                for (size_t lane = 0; lane < 4; ++lane) {
                    size_t index = (base + lane) * 9 + row * 3 + i;
                    memcpy(&bits[lane], (const char *)task->weight + index * sizeof(uint16_t), sizeof(uint16_t));
                }
                v[i] = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(bits), 16));
            }
            filter_line(v[0], v[1], v[2], rows[row]);
        }
        for (size_t col = 0; col < 6; ++col) {
            float32x4_t values[6];
            filter_line(rows[0][col], rows[1][col], rows[2][col], values);
            for (size_t row = 0; row < 6; ++row) {
                vst1q_f32(t->job->weights + (row * 6 + col) * stride + base, values[row]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus image_inputs(void *opaque, size_t channel, size_t worker) {
    (void)worker;
    const ImageTransform *t = opaque;
    const Task *task = t->job->task;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const float *input = (const float *)task->input + channel * p->channel_stride;
    size_t height = p->input_shape[0], width = p->input_shape[1], blocks = (width + 15) / 16;
    size_t stride = plane_stride(p->channels * t->tiles);
    for (size_t tile = 0; tile < t->tiles; tile += 4) {
        size_t block = (t->first + tile) / 4;
        size_t y = block / blocks * 4, x = block % blocks * 16;
        float32x4_t rows[6][6];
        for (size_t row = 0; row < 6; ++row) {
            float edge[18];
            const float *line;
            size_t r = y + row - 1;
            if (r < height && x && x + 16 < width && p->input_strides[1] == 1) {
                line = input + r * p->input_strides[0] + x - 1;
            } else {
                memset(edge, 0, sizeof(edge));
                if (r < height) {
                    size_t start = x ? x - 1 : 0, end = x + 17 < width ? x + 17 : width;
                    const float *src = input + r * p->input_strides[0];
                    for (size_t j = start; j < end; ++j) {
                        edge[j + 1 - x] = src[j * p->input_strides[1]];
                    }
                }
                line = edge;
            }
            // Four adjacent tiles share a strip of 18 pixels.
            float32x4x4_t a = vld4q_f32(line), b = vld4q_f32(line + 2);
            float32x4_t v[6] = {a.val[0], a.val[1], a.val[2], a.val[3], b.val[2], b.val[3]};
            winograd_input_line(v, rows[row]);
        }
        float *dst = t->inputs + channel * t->tiles + tile;
        for (size_t col = 0; col < 6; ++col) {
            float32x4_t v[6], result[6];
            for (size_t row = 0; row < 6; ++row) {
                v[row] = rows[row][col];
            }
            winograd_input_line(v, result);
            for (size_t row = 0; row < 6; ++row) {
                vst1q_f32(dst + (row * 6 + col) * stride, result[row]);
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus image_planes(void *opaque, size_t plane, size_t worker) {
    (void)worker;
    const ImageTransform *t = opaque;
    const ImageJob *job = t->job;
    const Task *task = job->task;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodBlas *blas = redwood_blas(task->context);
    size_t m = task->p->outputs, n = t->tiles, k = task->p->channels;
    blas->sgemm(101, 111, 111, (int)m, (int)n, (int)k, 1.0f,
                job->weights + plane * plane_stride(m * k), (int)k,
                t->inputs + plane * plane_stride(k * n), (int)n, 0.0f,
                t->products + plane * plane_stride(m * n), (int)n);
    return REDWOOD_OK;
}

static RedwoodStatus image_outputs(void *opaque, size_t output, size_t worker) {
    (void)worker;
    const ImageTransform *t = opaque;
    const Task *task = t->job->task;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    float *dst = (float *)task->output + output * task->output_volume;
    float32x4_t bias = vdupq_n_f32(redwood_load(task->bias, output, p->bias_dtype).f);
    size_t h = p->output_shape[0], w = p->output_shape[1], blocks = (w + 15) / 16;
    size_t stride = plane_stride(p->outputs * t->tiles);
    for (size_t tile = 0; tile < t->tiles; tile += 4) {
        size_t block = (t->first + tile) / 4;
        size_t y = block / blocks * 4, x = block % blocks * 16;
        float32x4_t rows[6][4];
        const float *src = t->products + output * t->tiles + tile;
        for (size_t row = 0; row < 6; ++row) {
            float32x4_t v[6];
            for (size_t col = 0; col < 6; ++col) {
                v[col] = vld1q_f32(src + (row * 6 + col) * stride);
            }
            winograd_output_line(v, rows[row]);
        }
        float32x4x4_t values[4];
        for (size_t col = 0; col < 4; ++col) {
            float32x4_t v[6], result[4];
            for (size_t row = 0; row < 6; ++row) {
                v[row] = rows[row][col];
            }
            winograd_output_line(v, result);
            for (size_t row = 0; row < 4; ++row) {
                values[row].val[col] = vaddq_f32(result[row], bias);
            }
        }
        for (size_t row = 0; row < 4 && y + row < h; ++row) {
            float *line = dst + (y + row) * w + x;
            if (x + 16 <= w) {
                vst4q_f32(line, values[row]);
            } else {
                float edge[16];
                vst4q_f32(edge, values[row]);
                memcpy(line, edge, (w - x) * sizeof(float));
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus transform_image(ImageJob *job) {
    const Task *task = job->task;
    const Parameters *p = task->p;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    size_t tiles = image_tiles_count(p);
    ImageTransform t = {.job = job};
    t.inputs = job->weights + 36 * plane_stride(p->outputs * p->channels);
    t.products = t.inputs + 36 * plane_stride(p->channels * (tiles < IMAGE_TILES ? tiles : IMAGE_TILES));
    RedwoodStatus status = pool->run(pool->context, p->outputs, image_filters, &t);
    for (t.first = 0; status == REDWOOD_OK && t.first < tiles; t.first += t.tiles) {
        t.tiles = tiles - t.first < IMAGE_TILES ? tiles - t.first : IMAGE_TILES;
        status = pool->run(pool->context, p->channels, image_inputs, &t);
        if (status == REDWOOD_OK) status = redwood_run_blas(task->context, 36, image_planes, &t);
        if (status == REDWOOD_OK) status = pool->run(pool->context, p->outputs, image_outputs, &t);
    }
    return status;
}
#endif

static RedwoodStatus winograd_outputs(void *opaque, size_t job, size_t worker) {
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
    float bias = ((const float *)w->task->bias)[output];
    float *destination = (float *)w->task->output + output * w->task->output_volume;
    for (size_t tile = first; tile < end; tile += 4) {
        float32x4_t rows[6][4];
        const float *source = w->products + tile / 16 * l->output_channels * 16 + output * 16 + tile % 16;
        for (size_t row = 0; row < 6; ++row) {
            float32x4_t values[6];
            for (size_t column = 0; column < 6; ++column) {
                values[column] = vld1q_f32(source + (row * 6 + column) * stride);
            }
            winograd_output_line(values, rows[row]);
        }
        float values[4][4][4];
        for (size_t column = 0; column < 4; ++column) {
            float32x4_t input[6], result[4];
            for (size_t row = 0; row < 6; ++row) {
                input[row] = rows[row][column];
            }
            winograd_output_line(input, result);
            for (size_t row = 0; row < 4; ++row) {
                vst1q_f32(values[row][column], vaddq_f32(result[row], vdupq_n_f32(bias)));
            }
        }
        size_t lanes = end - tile < 4 ? end - tile : 4;
        for (size_t lane = 0; lane < lanes; ++lane) {
            size_t y = (tile + lane) / l->tile_columns * 4, x = (tile + lane) % l->tile_columns * 4;
            for (size_t row = 0; row < 4 && y + row < p->output_shape[0]; ++row) {
                for (size_t column = 0; column < 4 && x + column < p->output_shape[1]; ++column) {
                    destination[(y + row) * p->output_shape[1] + x + column] = values[row][column][lane];
                }
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus winograd(const Task *task, void *scratch, const WinogradLayout *layout) {
    WinogradTask w = {task, *layout, scratch, NULL, NULL, NULL};
    w.inputs = w.weights + layout->weights;
    w.products = w.inputs + layout->inputs;
    w.padded = w.products + layout->products;
    const RedwoodThreadPool *pool = task->context->thread_pool;
    size_t blocks = (layout->tile_capacity + 63) / 64;
    RedwoodStatus status = pool->run(pool->context, task->p->channels, winograd_pad, &w);
    if (status == REDWOOD_OK) status = pool->run(pool->context, layout->output_channels / 6, winograd_weights, &w);
    if (status == REDWOOD_OK) status = pool->run(pool->context, layout->input_channels * blocks, winograd_inputs, &w);
    if (status == REDWOOD_OK) status = pool->run(pool->context, 36 * blocks, winograd_products, &w);
    if (status == REDWOOD_OK) status = pool->run(pool->context, task->p->outputs * ((layout->tiles + 63) / 64), winograd_outputs, &w);
    return status;
}

static float rounded(float value, uint32_t dtype) {
    if (dtype == REDWOOD_FP16) {
        return redwood_fp16(redwood_to_fp16(value));
    }
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(redwood_to_bf16(value));
    }
    return value;
}

static void coordinates(size_t position, size_t dimensions, const size_t *shape, size_t *result) {
    if (dimensions == 1) {
        result[0] = position;
        return;
    }
    for (size_t axis = dimensions; axis-- > 0;) {
        result[axis] = position % shape[axis];
        position /= shape[axis];
    }
}

static bool source_position(const Parameters *p, const size_t *out, const size_t *offset, size_t lane, size_t *position) {
    *position = 0;
    for (size_t axis = 0; axis < p->dimensions; ++axis) {
        size_t coordinate = out[axis] + (axis + 1 == p->dimensions ? lane : 0);
#if TRANSPOSED
        int64_t index = (int64_t)(coordinate + p->padding[axis]) -
            (int64_t)(offset[axis] * p->dilation[axis]);
        if (index < 0 || (uint64_t)index % p->stride[axis]) {
            return false;
        }
        size_t input = (uint64_t)index / p->stride[axis];
#else
        int64_t index = (int64_t)(coordinate * p->stride[axis] + offset[axis] * p->dilation[axis]) -
            (int64_t)p->padding[axis];
        if (index < 0) {
            return false;
        }
        size_t input = (size_t)index;
#endif
        if (input >= p->input_shape[axis]) {
            return false;
        }
        *position += input * p->input_strides[axis];
    }
    return true;
}

static size_t weight_position(const Task *task, size_t output, size_t channel, size_t offset) {
    const Parameters *p = task->p;
#if TRANSPOSED
    size_t input_group = p->channels / p->groups, output_group = p->outputs / p->groups;
    size_t input = output / output_group * input_group + channel;
    return (input * output_group + output % output_group) * task->kernel_volume + offset;
#else
    return (output * (p->channels / p->groups) + channel) * task->kernel_volume + offset;
#endif
}

static inline float weight_value(const Task *task, size_t index) {
    const Parameters *p = task->p;
    if (redwood_float(p->weight_dtype)) {
        return redwood_load(task->weight, index, p->weight_dtype).f;
    }
#if TRANSPOSED
    size_t rows = p->channels, columns = p->outputs / p->groups * task->kernel_volume;
#else
    size_t rows = p->outputs, columns = p->channels / p->groups * task->kernel_volume;
#endif
    return redwood_packed_read_float(task->weight, index, p->weight_dtype, rows, columns);
}

static void store(const Task *task, size_t output, size_t position, float sum) {
    const Parameters *p = task->p;
    uint32_t compute = p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32;
    sum = rounded(sum, compute);
#if BIASED
    sum += redwood_load(task->bias, output, p->bias_dtype).f;
    sum = rounded(sum, compute == p->bias_dtype ? compute : REDWOOD_FP32);
#endif
    RedwoodValue value = {.f = sum};
    size_t index;
    if (task->output_contiguous) {
        index = output * task->output_volume + position;
    } else {
        index = output * p->output_channel_stride;
        for (size_t axis = p->dimensions; axis-- > 0;) {
            index += position % p->output_shape[axis] * p->output_strides[axis];
            position /= p->output_shape[axis];
        }
    }
    redwood_store(task->output, index, p->output_dtype, value);
}

#if USE_NEON
static float32x4_t load4(const void *data, size_t position, uint32_t dtype, size_t step) {
    if (dtype == REDWOOD_FP32) {
        const float *values = (const float *)data + position;
        return step == 1 ? vld1q_f32(values) : vld2q_f32(values).val[0];
    }
    const uint16_t *source = (const uint16_t *)data + position;
    uint16x4_t values = step == 1 ? vld1_u16(source) : vld2_u16(source).val[0];
    if (dtype == REDWOOD_FP16) {
        return vcvt_f32_f16(vreinterpret_f16_u16(values));
    }
    return vreinterpretq_f32_u32(vshll_n_u16(values, 16));
}

#if TRANSPOSED
static float32x4_t round4(float32x4_t values, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        return values;
    }
    float lanes[4];
    vst1q_f32(lanes, values);
    for (size_t lane = 0; lane < 4; ++lane) {
        lanes[lane] = rounded(lanes[lane], dtype);
    }
    return vld1q_f32(lanes);
}

#endif

static RedwoodStatus convolve_vectors(const Task *task, size_t output, size_t position, const size_t *out, size_t step, size_t lanes) {
    const Parameters *p = task->p;
    size_t input_group = p->channels / p->groups, offset[3], indices[16];
    size_t group_base = output / (p->outputs / p->groups) * input_group;
#if TRANSPOSED
    float32x4_t sum = vdupq_n_f32(0);
    uint32_t compute = p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32;
    for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
        if ((kernel & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        coordinates(kernel, p->dimensions, p->kernel, offset);
        uint32_t valid[4];
        for (size_t lane = 0; lane < 4; ++lane) {
            valid[lane] = source_position(p, out, offset, lane * step, &indices[lane]) ? UINT32_MAX : 0;
        }
        if (!(valid[0] | valid[1] | valid[2] | valid[3])) {
            continue;
        }
        float32x4_t partial = vdupq_n_f32(0);
        for (size_t channel = 0; channel < input_group; ++channel) {
            if ((channel & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t base = (group_base + channel) * p->channel_stride;
            float32x4_t input;
            if (valid[0] && valid[1] && valid[2] && valid[3]) {
                input = load4(task->input, base + indices[0], p->input_dtype, 1);
            } else {
                float values[4];
                for (size_t lane = 0; lane < 4; ++lane) {
                    values[lane] = valid[lane] ? redwood_load(task->input, base + indices[lane], p->input_dtype).f : 0;
                }
                input = vld1q_f32(values);
            }
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            partial = vfmaq_n_f32(partial, input, weight);
        }
        partial = vbslq_f32(vld1q_u32(valid), round4(partial, compute), vdupq_n_f32(0));
        sum = round4(vaddq_f32(sum, partial), compute);
    }
#else
    float32x4_t sums[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    size_t cached_indices[64][16];
    unsigned cached_valid[64];
    bool cached = task->kernel_volume <= 64;
    if (cached) {
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            coordinates(kernel, p->dimensions, p->kernel, offset);
            cached_valid[kernel] = 0;
            for (size_t lane = 0; lane < lanes; ++lane) {
                if (source_position(p, out, offset, lane * step, &cached_indices[kernel][lane])) {
                    cached_valid[kernel] |= 1u << lane;
                }
            }
        }
    }
    for (size_t channel = 0; channel < input_group; ++channel) {
        if ((channel & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            unsigned valid;
            const size_t *source;
            if (cached) {
                valid = cached_valid[kernel];
                source = cached_indices[kernel];
            } else {
                if ((kernel & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                coordinates(kernel, p->dimensions, p->kernel, offset);
                valid = 0;
                for (size_t lane = 0; lane < lanes; ++lane) {
                    if (source_position(p, out, offset, lane * step, &indices[lane])) {
                        valid |= 1u << lane;
                    }
                }
                source = indices;
            }
            size_t base = (group_base + channel) * p->channel_stride;
            size_t stride = p->stride[p->dimensions - 1] * p->input_strides[p->dimensions - 1];
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            for (size_t vector = 0; vector < lanes / 4; ++vector) {
                const size_t *indices = source + vector * 4;
                unsigned mask = (valid >> (vector * 4)) & 15;
                float32x4_t values;
                if (mask == 15 && (stride == 1 || (stride == 2 && task->spatial_contiguous && indices[3] + 1 < task->input_volume))) {
                    values = load4(task->input, base + indices[0], p->input_dtype, stride);
                } else {
                    float values4[4];
                    for (size_t lane = 0; lane < 4; ++lane) {
                        values4[lane] = (mask & (1u << lane)) ?
                            redwood_load(task->input, base + indices[lane], p->input_dtype).f : 0;
                    }
                    values = vld1q_f32(values4);
                }
                sums[vector] = vfmaq_n_f32(sums[vector], values, weight);
            }
        }
    }
#endif
    float values[16];
#if TRANSPOSED
    vst1q_f32(values, sum);
#else
    for (size_t vector = 0; vector < lanes / 4; ++vector) {
        vst1q_f32(values + vector * 4, sums[vector]);
    }
#endif
    for (size_t lane = 0; lane < lanes; ++lane) {
        store(task, output, position + lane * step, values[lane]);
    }
    return REDWOOD_OK;
}
#endif

static RedwoodStatus convolve1(const Task *task, size_t output, size_t position, const size_t *out) {
    const Parameters *p = task->p;
    size_t input_group = p->channels / p->groups;
    size_t group_base = output / (p->outputs / p->groups) * input_group;
    uint32_t compute = p->input_dtype == p->weight_dtype ? p->input_dtype : REDWOOD_FP32;
    size_t offset[3];
    float sum = 0;
#if TRANSPOSED
    for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
        coordinates(kernel, p->dimensions, p->kernel, offset);
        size_t index;
        if (!source_position(p, out, offset, 0, &index)) {
            continue;
        }
        float partial = 0;
        for (size_t channel = 0; channel < input_group; ++channel) {
            if ((channel & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            float input = redwood_load(task->input, (group_base + channel) * p->channel_stride + index, p->input_dtype).f;
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            partial += input * weight;
        }
        sum = rounded(sum + rounded(partial, compute), compute);
    }
#else
    (void)compute;
    size_t cached_indices[64];
    bool cached_valid[64];
    bool cached = task->kernel_volume <= 64;
    if (cached) {
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            coordinates(kernel, p->dimensions, p->kernel, offset);
            cached_valid[kernel] = source_position(p, out, offset, 0, &cached_indices[kernel]);
        }
    }
    for (size_t channel = 0; channel < input_group; ++channel) {
        if ((channel & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t kernel = 0; kernel < task->kernel_volume; ++kernel) {
            size_t index;
            bool valid;
            if (cached) {
                valid = cached_valid[kernel];
                index = cached_indices[kernel];
            } else {
                if ((kernel & 255) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                coordinates(kernel, p->dimensions, p->kernel, offset);
                valid = source_position(p, out, offset, 0, &index);
            }
            float input = valid ? redwood_load(task->input, (group_base + channel) * p->channel_stride + index, p->input_dtype).f : 0;
            float weight = weight_value(task, weight_position(task, output, channel, kernel));
            sum += input * weight;
        }
    }
#endif
    store(task, output, position, sum);
    return REDWOOD_OK;
}

/* Short filters with one input per group share a contiguous window across
   the whole tile. Only boundary tiles need a padded copy. */
static RedwoodStatus convolve_window(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t tiles = (task->output_volume + 63) / 64;
    size_t output = tile / tiles, begin = tile % tiles * 64;
    size_t count = task->output_volume - begin < 64 ? task->output_volume - begin : 64;
    size_t channel = output / (p->outputs / p->groups);
    const float *input = (const float *)task->input + channel * p->channel_stride;
    size_t padding = p->padding[0], width = task->kernel_volume;
    float padded[64 + 32] = {0};
    if (begin >= padding && begin - padding + 64 + width - 1 <= task->input_volume) {
        input += begin - padding;
    } else {
        size_t left = padding > begin ? padding - begin : 0;
        size_t start = begin + left - padding;
        if (start < task->input_volume && left < count + width - 1) {
            size_t n = count + width - 1 - left;
            if (n > task->input_volume - start) {
                n = task->input_volume - start;
            }
            memcpy(padded + left, input + start, n * sizeof(float));
        }
        input = padded;
    }
    float32x4_t sums[16] = {0};
    for (size_t tap = 0; tap < width; ++tap) {
        float weight = redwood_load(task->weight, output * width + tap, p->weight_dtype).f;
        for (size_t i = 0; i < 16; ++i) {
            sums[i] = vfmaq_n_f32(sums[i], vld1q_f32(input + tap + 4 * i), weight);
        }
    }
    float *destination = (float *)task->output + output * task->output_volume + begin;
    float32x4_t bias = vdupq_n_f32(redwood_load(task->bias, output, p->bias_dtype).f);
    for (size_t i = 0; 4 * i < count; ++i) {
        float32x4_t value = vaddq_f32(sums[i], bias);
        if (count - 4 * i >= 4) {
            vst1q_f32(destination + 4 * i, value);
        } else {
            memcpy(destination + 4 * i, &value, (count - 4 * i) * sizeof(float));
        }
    }
    return REDWOOD_OK;
}

enum { WINDOW_BATCH = 32 };

static RedwoodStatus convolve_window_batch(void *opaque, size_t batch, size_t worker) {
    const Task *task = opaque;
    size_t tiles = (task->output_volume + 63) / 64 * task->p->outputs;
    size_t start = batch * WINDOW_BATCH;
    size_t end = tiles - start < WINDOW_BATCH ? tiles : start + WINDOW_BATCH;
    for (size_t tile = start; tile < end; ++tile) {
        RedwoodStatus status = convolve_window(opaque, tile, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus convolve(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t tiles = task->output_volume / 64 + (task->output_volume % 64 != 0);
    size_t output = tile / tiles, begin = tile % tiles * 64;
    size_t end = task->output_volume - begin < 64 ? task->output_volume : begin + 64;
#if USE_NEON && TRANSPOSED
    size_t step = p->stride[p->dimensions - 1];
    for (size_t row = begin; row < end;) {
        size_t row_end = row + p->output_shape[p->dimensions - 1] - row % p->output_shape[p->dimensions - 1];
        if (row_end > end) {
            row_end = end;
        }
        size_t residues = row_end - row < step ? row_end - row : step;
        for (size_t residue = 0; residue < residues; ++residue) {
            for (size_t position = row + residue; position < row_end;) {
                if (task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t out[3];
                coordinates(position, p->dimensions, p->output_shape, out);
                RedwoodStatus status;
                if ((row_end - position - 1) / step >= 3) {
                    status = convolve_vectors(task, output, position, out, step, 4);
                    position += 4 * step;
                } else {
                    status = convolve1(task, output, position, out);
                    position += step;
                }
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
        }
        row = row_end;
    }
#else
    for (size_t position = begin; position < end;) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t out[3];
        coordinates(position, p->dimensions, p->output_shape, out);
#if USE_NEON
        if (end - position >= 4 && p->output_shape[p->dimensions - 1] - out[p->dimensions - 1] >= 4) {
            size_t lanes = end - position >= 16 &&
                p->output_shape[p->dimensions - 1] - out[p->dimensions - 1] >= 16 ? 16 : 4;
            RedwoodStatus status = convolve_vectors(task, output, position, out, 1, lanes);
            if (status != REDWOOD_OK) {
                return status;
            }
            position += lanes;
            continue;
        }
#endif
        RedwoodStatus status = convolve1(task, output, position, out);
        if (status != REDWOOD_OK) {
            return status;
        }
        ++position;
    }
#endif
    return REDWOOD_OK;
}

static RedwoodStatus convolve_batch(void *opaque, size_t batch, size_t worker) {
    const Task *task = opaque;
    size_t tiles = task->output_volume / 64 + (task->output_volume % 64 != 0);
    size_t count = task->p->outputs * tiles, first = batch * 32;
    size_t end = count - first < 32 ? count : first + 32;
    for (size_t tile = first; tile < end; ++tile) {
        RedwoodStatus status = convolve(opaque, tile, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

// Each tap contributes to a contiguous run of pixels in a channel plane.
static RedwoodStatus depthwise_plane(void *opaque, size_t channel, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const float *input = (const float *)task->input + channel * p->channel_stride;
    const float *weight = (const float *)task->weight + channel * task->kernel_volume;
    const float bias = ((const float *)task->bias)[channel];
    float *output = (float *)task->output + channel * task->output_volume;
    const size_t height = p->input_shape[0], width = p->input_shape[1];
    const size_t kh = p->kernel[0], kw = p->kernel[1];
    const size_t py = kh / 2, px = kw / 2;
    for (size_t y = 0; y < height; ++y) {
        const size_t top = y < py ? py - y : 0;
        const size_t bottom = height - y <= py ? height - y + py : kh;
        for (size_t x = 0; x < width;) {
            if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            if (x >= px && width - x >= px + 8) {
                float32x4_t a = vdupq_n_f32(0), b = vdupq_n_f32(0);
                for (size_t j = top; j < bottom; ++j) {
                    const float *row = input + (y + j - py) * p->input_strides[0] + (x - px);
                    for (size_t i = 0; i < kw; ++i) {
                        float tap = weight[j * kw + i];
                        a = vfmaq_n_f32(a, vld1q_f32(row + i), tap);
                        b = vfmaq_n_f32(b, vld1q_f32(row + i + 4), tap);
                    }
                }
                vst1q_f32(output + x, vaddq_f32(a, vdupq_n_f32(bias)));
                vst1q_f32(output + x + 4, vaddq_f32(b, vdupq_n_f32(bias)));
                x += 8;
            } else {
                const size_t left = x < px ? px - x : 0;
                const size_t right = width - x <= px ? width - x + px : kw;
                float sum = 0;
                for (size_t j = top; j < bottom; ++j) {
                    const float *row = input + (y + j - py) * p->input_strides[0];
                    for (size_t i = left; i < right; ++i) {
                        sum = fmaf(row[x + i - px], weight[j * kw + i], sum);
                    }
                }
                output[x++] = sum + bias;
            }
        }
        output += width;
    }
    return REDWOOD_OK;
}

// Keep eight neighboring input channels together across the full window.
static RedwoodStatus depthwise_image(void *opaque, size_t block, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    const size_t height = p->input_shape[0], width = p->input_shape[1], channel = block * 8;
    const float *input = (const float *)task->input + channel;
    const float *weight = (const float *)task->weight + channel * 49;
    const float *bias = (const float *)task->bias + channel;
    float *output = (float *)task->output + channel * task->output_volume;
    float taps[49][8];
    for (size_t i = 0; i < 8; ++i) {
        for (size_t k = 0; k < 49; ++k) {
            taps[k][i] = weight[i * 49 + k];
        }
    }
    for (size_t y = 0; y < height; ++y) {
        size_t top = y < 3 ? 3 - y : 0;
        size_t bottom = height - y < 4 ? height - y + 3 : 7;
        for (size_t x = 0; x < width; ++x) {
            if (!(x % 128) && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t left = x < 3 ? 3 - x : 0;
            size_t right = width - x < 4 ? width - x + 3 : 7;
            float32x4_t a = vdupq_n_f32(0), b = vdupq_n_f32(0);
            for (size_t j = top; j < bottom; ++j) {
                const float *row = input + (y + j - 3) * p->input_strides[0];
                for (size_t i = left; i < right; ++i) {
                    const float *pixel = row + (x + i - 3) * p->input_strides[1];
                    const float *w = taps[j * 7 + i];
                    a = vfmaq_f32(a, vld1q_f32(pixel), vld1q_f32(w));
                    b = vfmaq_f32(b, vld1q_f32(pixel + 4), vld1q_f32(w + 4));
                }
            }
            float values[8];
            vst1q_f32(values, vaddq_f32(a, vld1q_f32(bias)));
            vst1q_f32(values + 4, vaddq_f32(b, vld1q_f32(bias + 4)));
            for (size_t i = 0; i < 8; ++i) {
                output[i * task->output_volume + y * width + x] = values[i];
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus depthwise_short(void *opaque, size_t tile, size_t worker) {
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t channel = tile * 32, end = p->outputs - channel < 32 ? p->outputs : channel + 32;
    for (; end - channel >= 4; channel += 4) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float32x4_t weights[4];
        if (p->weight_dtype == REDWOOD_FP32) {
            float32x4x4_t packed = vld4q_f32((const float *)task->weight + channel * 4);
            for (size_t k = 0; k < 4; ++k) {
                weights[k] = packed.val[k];
            }
        } else {
            uint16x4x4_t packed = vld4_u16((const uint16_t *)task->weight + channel * 4);
            for (size_t k = 0; k < 4; ++k) {
                weights[k] = p->weight_dtype == REDWOOD_FP16 ?
                    vcvt_f32_f16(vreinterpret_f16_u16(packed.val[k])) :
                    vreinterpretq_f32_u32(vshll_n_u16(packed.val[k], 16));
            }
        }
        float32x4_t first = vdupq_n_f32(0), second = vdupq_n_f32(0);
        for (size_t k = 0; k < 4; ++k) {
            const float *input = (const float *)task->input + channel + k * p->channels;
            first = vfmaq_f32(first, vld1q_f32(input), weights[k]);
            second = vfmaq_f32(second, vld1q_f32(input + p->channels), weights[k]);
        }
#if BIASED
        float32x4_t bias = load4(task->bias, channel, p->bias_dtype, 1);
        first = vaddq_f32(first, bias);
        second = vaddq_f32(second, bias);
#endif
        float32x4x2_t output = {{first, second}};
        vst2q_f32((float *)task->output + channel * 2, output);
    }
    for (; channel < end; ++channel) {
        RedwoodStatus status = convolve(opaque, channel, worker);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

typedef struct {
    const Task *task;
    float *scratch;
    size_t tiles, lanes, width;
} TiledConvolution;

static void multiply_tile(const Task *task, const float *input, size_t width,
                          size_t output, size_t rows, size_t position, size_t columns,
                          uint32_t weight_dtype) {
#if USE_NEON
    float32x4_t sums[CONV_OUTPUTS][CONV_POSITIONS / 4] = {0};
#else
    float sums[CONV_OUTPUTS][CONV_POSITIONS] = {0};
#endif
    for (size_t k = 0; k < width; ++k) {
#if USE_NEON
        float32x4_t samples[CONV_POSITIONS / 4];
        for (size_t i = 0; i < CONV_POSITIONS / 4; ++i) {
            samples[i] = vld1q_f32(input + k * CONV_POSITIONS + i * 4);
        }
#endif
        for (size_t row = 0; row < rows; ++row) {
            size_t index = (output + row) * width + k;
            float weight = weight_dtype == REDWOOD_FP32 ?
                ((const float *)task->weight)[index] :
                weight_dtype == REDWOOD_BF16 ?
                    redwood_bf16(((const uint16_t *)task->weight)[index]) :
                    redwood_fp16(((const uint16_t *)task->weight)[index]);
#if USE_NEON
            for (size_t i = 0; i < CONV_POSITIONS / 4; ++i) {
                sums[row][i] = vfmaq_n_f32(sums[row][i], samples[i], weight);
            }
#else
            for (size_t i = 0; i < CONV_POSITIONS; ++i) {
                sums[row][i] += input[k * CONV_POSITIONS + i] * weight;
            }
#endif
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        float bias = redwood_load(task->bias, output + row, task->p->bias_dtype).f;
        float *destination = (float *)task->output + (output + row) * task->output_volume + position;
#if USE_NEON
        float values[CONV_POSITIONS];
        for (size_t i = 0; i < CONV_POSITIONS / 4; ++i) {
            vst1q_f32(values + i * 4, vaddq_f32(sums[row][i], vdupq_n_f32(bias)));
        }
#else
        float *values = sums[row];
        for (size_t i = 0; i < columns; ++i) {
            values[i] += bias;
        }
#endif
        memcpy(destination, values, columns * sizeof(float));
    }
}

static RedwoodStatus convolve_tiled(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const TiledConvolution *tile = opaque;
    const Task *task = tile->task;
    const Parameters *p = task->p;
    const float *input = task->input;
    const size_t input_group = p->channels / p->groups, output_group = p->outputs / p->groups;
    float *packed = tile->scratch + lane * tile->width * CONV_POSITIONS;
    size_t jobs = p->groups * tile->tiles;
    for (size_t job = lane; job < jobs; job += tile->lanes) {
        size_t group = job / tile->tiles, first = (job % tile->tiles) * CONV_POSITIONS;
        size_t count = task->output_volume - first;
        if (count > CONV_POSITIONS) {
            count = CONV_POSITIONS;
        }
        /* Reuse the packed input tile across all outputs in the group. */
        for (size_t channel = 0; channel < input_group; ++channel) {
            if ((channel & 63) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            const float *source = input + (group * input_group + channel) * p->channel_stride;
            for (size_t tap = 0; tap < task->kernel_volume; ++tap) {
                float *row = packed + (channel * task->kernel_volume + tap) * CONV_POSITIONS;
                const float *values = source + (first + tap) * p->input_strides[0];
                if (p->input_strides[0] == 1) {
                    memcpy(row, values, count * sizeof(float));
                } else {
                    for (size_t i = 0; i < count; ++i) {
                        row[i] = values[i * p->input_strides[0]];
                    }
                }
                memset(row + count, 0, (CONV_POSITIONS - count) * sizeof(float));
            }
        }
        for (size_t output = 0; output < output_group; output += CONV_OUTPUTS) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t rows = output_group - output < CONV_OUTPUTS ? output_group - output : CONV_OUTPUTS;
            multiply_tile(task, packed, tile->width, group * output_group + output, rows,
                          first, count, p->weight_dtype);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_neon_conv_nd_bias(void *const *outputs, const void *const *inputs, void *scratch,
                                                  const void *parameters, const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    Task task = {
        .output = outputs[0], .input = inputs[0], .weight = inputs[1], .p = p,
        .context = context, .output_contiguous = true
    };
#if BIASED
    task.bias = inputs[2];
#endif
    if (!volume(p->dimensions, p->input_shape, &task.input_volume) ||
        !volume(p->dimensions, p->output_shape, &task.output_volume) ||
        !volume(p->dimensions, p->kernel, &task.kernel_volume)) {
        return REDWOOD_ERROR;
    }
    size_t output_spacing = 1;
    for (size_t axis = p->dimensions; axis-- > 0;) {
        if (p->output_shape[axis] > 1 && p->output_strides[axis] != output_spacing) {
            task.output_contiguous = false;
        }
        output_spacing *= p->output_shape[axis];
    }
    task.output_contiguous = task.output_contiguous &&
        (p->outputs <= 1 || p->output_channel_stride == output_spacing);
#ifdef __APPLE__
    if (context->thread_pool->worker_count && task.output_contiguous && image_convolution(p) &&
        task.output_volume <= INT_MAX && scratch && (uintptr_t)scratch % sizeof(float) == 0 &&
        (uintptr_t)task.input % sizeof(float) == 0 && (uintptr_t)task.output % sizeof(float) == 0) {
        return convolve_image(&task, scratch);
    }
#endif
    task.spatial_contiguous = true;
    size_t spacing = 1;
    for (size_t axis = p->dimensions; axis-- > 0;) {
        if (p->input_shape[axis] > 1 && p->input_strides[axis] != spacing) {
            task.spatial_contiguous = false;
        }
        spacing *= p->input_shape[axis];
    }
    WinogradLayout layout;
    if (winograd_shape(p) && task.input_volume >= 64 && task.spatial_contiguous &&
        p->channel_stride == task.input_volume && task.output_contiguous &&
        ((uintptr_t)task.input | (uintptr_t)task.output | (uintptr_t)task.weight |
         (uintptr_t)task.bias) % sizeof(float) == 0 && winograd_layout(p, &layout)) {
        return winograd(&task, scratch, &layout);
    }
    if (p->dimensions == 2 && p->groups == p->channels && p->outputs == p->channels &&
        p->input_dtype == REDWOOD_FP32 && p->weight_dtype == REDWOOD_FP32 &&
        p->output_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32 &&
        p->stride[0] == 1 && p->stride[1] == 1 && p->dilation[0] == 1 && p->dilation[1] == 1 &&
        p->kernel[0] <= 7 && p->kernel[1] <= 7 && p->kernel[0] % 2 && p->kernel[1] % 2 &&
        p->padding[0] == p->kernel[0] / 2 && p->padding[1] == p->kernel[1] / 2 &&
        task.output_contiguous &&
        ((uintptr_t)task.input | (uintptr_t)task.output | (uintptr_t)task.weight |
         (uintptr_t)task.bias) % sizeof(float) == 0) {
        const RedwoodThreadPool *pool = context->thread_pool;
        if (p->input_strides[1] == 1) {
            return pool->run(pool->context, p->channels, depthwise_plane, &task);
        }
        if (p->kernel[0] == 7 && p->kernel[1] == 7 && p->channel_stride == 1 && p->channels % 8 == 0) {
            return pool->run(pool->context, p->channels / 8, depthwise_image, &task);
        }
    }
    if (p->dimensions == 1 && p->groups == p->channels && p->outputs == p->channels &&
        task.output_contiguous && p->input_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        p->input_shape[0] == 5 && p->output_shape[0] == 2 && p->kernel[0] == 4 &&
        p->stride[0] == 1 && p->padding[0] == 0 && p->dilation[0] == 1 &&
        p->channel_stride == 1 && p->input_strides[0] == p->channels &&
        (uintptr_t)task.input % sizeof(float) == 0 && (uintptr_t)task.output % sizeof(float) == 0 &&
        redwood_float(p->weight_dtype) &&
        (uintptr_t)task.weight % redwood_itemsize(p->weight_dtype) == 0) {
        return context->thread_pool->run(context->thread_pool->context,
            p->outputs / 32 + (p->outputs % 32 != 0), depthwise_short, &task);
    }
    size_t lanes = tiled_lanes(p);
    if (lanes && task.output_contiguous &&
        (uintptr_t)task.input % sizeof(float) == 0 &&
        (uintptr_t)task.weight % redwood_itemsize(p->weight_dtype) == 0 &&
        (uintptr_t)task.output % sizeof(float) == 0) {
        size_t tiles = task.output_volume / CONV_POSITIONS + (task.output_volume % CONV_POSITIONS != 0);
        TiledConvolution tiled = {&task, scratch, tiles, lanes, p->channels / p->groups * task.kernel_volume};
        return context->thread_pool->run(context->thread_pool->context, lanes, convolve_tiled, &tiled);
    }
    size_t tiles = task.output_volume / 64 + (task.output_volume % 64 != 0);
    size_t count = p->outputs * tiles;
    if (p->dimensions == 1 && p->groups == p->channels && task.kernel_volume <= 32 &&
        p->stride[0] == 1 && p->dilation[0] == 1 && p->input_strides[0] == 1 &&
        task.output_volume >= 16 && task.output_contiguous && redwood_float(p->weight_dtype) &&
        p->input_dtype == REDWOOD_FP32 && p->output_dtype == REDWOOD_FP32 &&
        (uintptr_t)task.input % sizeof(float) == 0 && (uintptr_t)task.output % sizeof(float) == 0) {
        if (count / WINDOW_BATCH >= context->thread_pool->worker_count) {
            size_t batches = count / WINDOW_BATCH + (count % WINDOW_BATCH != 0);
            return context->thread_pool->run(context->thread_pool->context, batches, convolve_window_batch, &task);
        }
        return context->thread_pool->run(context->thread_pool->context, count, convolve_window, &task);
    }
    if (task.output_volume <= 4 && p->channels == p->groups) {
        return context->thread_pool->run(context->thread_pool->context,
            count / 32 + (count % 32 != 0), convolve_batch, &task);
    }
    return context->thread_pool->run(context->thread_pool->context, count, convolve, &task);
}

REDWOOD_KERNEL const char *redwood_neon_conv_nd_bias_rdl(void) {
    return            "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _storage_shape, _product\n"
           "from redwood.compiler.passes.infer import _constant_expression, _expression\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor, *, kernel: tuple[int, ...] = (3,), stride=1, padding=0, dilation=1, groups: int=1, dtype: DType | None=None) -> tuple[Tensor, ...]:\n"
           "    result=Conv(x, weight, kernel=kernel, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)\n"
           "    return (result if dtype is None else Cast(result, dtype),)\n"
           "def bind(c):\n"
           "    x,w,o=c.inputs['x'],c.inputs['weight'],c.outputs[0]\n"
           "    k=c.attrs.get('kernel',(3,))\n"
           "    if not isinstance(k,tuple) or not 1<=len(k)<=3 or any(not isinstance(v,int) or v<=0 for v in k):\n"
           "        raise ValueError('convolution requires one to three positive kernel dimensions')\n"
           "    n=len(k)\n"
           "    def axes(name,default):\n"
           "        v=c.attrs.get(name,default)\n"
           "        v=(v,)*n if isinstance(v,int) else v\n"
           "        if not isinstance(v,tuple) or len(v)!=n or any(not isinstance(a,int) or a<(0 if name in ('padding','output_padding') else 1) for a in v):\n"
           "            raise ValueError('invalid convolution '+name)\n"
           "        return v\n"
           "    s,p,d,e=axes('stride',1),axes('padding',0),axes('dilation',1),axes('output_padding',0)\n"
           "    g=c.attrs.get('groups',1)\n"
           "    if not isinstance(g,int) or g<=0 or len(x.shape)!=n+1 or len(w.shape)!=n+2 or len(o.shape)!=n+1:\n"
           "        raise ValueError('convolution ranks or groups differ')\n"
           "    if x.shape[0].op!='const' or x.shape[0].value is None or x.shape[0].value%g:\n"
           "        raise ValueError('convolution requires fixed divisible channels')\n"
           "    if any(a!=_constant_expression(b) for a,b in zip(w.shape[2:],k)):\n"
           "        raise ValueError('convolution weight kernel differs')\n"
           "    out=w.shape[0]\n"
           "    if w.shape[1]!=_constant_expression(x.shape[0].value//g) or o.shape[0]!=out or out.op!='const' or out.value is None or out.value%g:\n"
           "        raise ValueError('convolution channel shapes differ')\n"
           "    if c.inputs['bias'].shape!=(out,):\n"
           "        raise ValueError('convolution bias shape differs')\n"
           "    if x.dtype not in ('fp16','bf16','fp32'):\n"
           "        raise ValueError('convolution requires floating input')\n"
           "    ws=w.strides or _contiguous_strides(w.shape)\n"
           "    if not _DTYPE_IDS['fp16'] <= _DTYPE_IDS[w.dtype] <= _DTYPE_IDS['mxfp4'] or any(size!=_constant_expression(1) and stride!=expected for size,stride,expected in zip(w.shape,ws,_contiguous_strides(w.shape),strict=True)):\n"
           "        raise ValueError('convolution requires contiguous floating or packed weights')\n"
           "    if _DTYPE_IDS[w.dtype]>=_DTYPE_IDS['row_int8'] and _storage_shape(w)!=(w.shape[0],_product(w.shape[1:])):\n"
           "        raise ValueError('convolution requires a complete packed weight tensor')\n"
           "    if o.dtype not in ('fp16','bf16','fp32'):\n"
           "        raise ValueError('convolution requires floating output')\n"
           "    b=c.inputs['bias']\n"
           "    if b.dtype not in ('fp16','bf16','fp32') or (b.strides or _contiguous_strides(b.shape))!=_contiguous_strides(b.shape):\n"
           "        raise ValueError('convolution requires contiguous floating bias')\n"
           "    xs=x.strides or _contiguous_strides(x.shape)\n"
           "    os=o.strides or _contiguous_strides(o.shape)\n"
           "    return dict(output_channel_stride=os[0],output_strides=os[1:],channel_stride=xs[0],input_strides=xs[1:],dimensions=n,channels=x.shape[0],outputs=out,groups=g,input_shape=x.shape[1:],output_shape=o.shape[1:],kernel=k,stride=s,padding=p,dilation=d,output_padding=e,input_dtype=_DTYPE_IDS[x.dtype],weight_dtype=_DTYPE_IDS[w.dtype],output_dtype=_DTYPE_IDS[o.dtype],bias_dtype=_DTYPE_IDS[c.inputs['bias'].dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_neon_conv_nd_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"dimensions", "size_t", offsetof(Parameters, dimensions), NULL},
        {"channels", "size_t", offsetof(Parameters, channels), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"groups", "size_t", offsetof(Parameters, groups), NULL},
        {"input_shape", "size_t", offsetof(Parameters, input_shape), "dimensions"},
        {"output_shape", "size_t", offsetof(Parameters, output_shape), "dimensions"},
        {"kernel", "size_t", offsetof(Parameters, kernel), "dimensions"},
        {"stride", "size_t", offsetof(Parameters, stride), "dimensions"},
        {"padding", "size_t", offsetof(Parameters, padding), "dimensions"},
        {"dilation", "size_t", offsetof(Parameters, dilation), "dimensions"},
        {"output_padding", "size_t", offsetof(Parameters, output_padding), "dimensions"},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"channel_stride", "size_t", offsetof(Parameters, channel_stride), NULL},
        {"input_strides", "size_t", offsetof(Parameters, input_strides), "dimensions"},
        {"output_channel_stride", "size_t", offsetof(Parameters, output_channel_stride), NULL},
        {"output_strides", "size_t", offsetof(Parameters, output_strides), "dimensions"},
    };
    static const size_t inputs[] = {1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        BIASED ? 3 : 2, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_neon_conv_nd_bias_capabilities(void) {
#ifdef __APPLE__
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON | REDWOOD_CAP_ACCELERATE
    };
#else
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_NEON
    };
#endif
    return &capabilities;
}
