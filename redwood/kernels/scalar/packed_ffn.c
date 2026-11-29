#include "common.h"
#include <fenv.h>
#include <math.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

enum { PACKED_ACTIVATION_MAX_BYTES = 32 * 1024 * 1024 };

typedef struct {
    const void *input;
    const RedwoodKernelContext *context;
    float *scales;
    int8_t *codes;
    size_t width;
    size_t groups;
    size_t first_row;
    uint32_t dtype;
} PackedActivation;

static inline size_t packed_activation_group(uint32_t dtype) {
    switch (dtype) {
    case REDWOOD_GRP_INT4:
    case REDWOOD_GRP_INT5:
    case REDWOOD_GRP_INT8:
        return 32;
    case REDWOOD_DUBGRP_INT6:
        return 256;
    default:
        return 0;
    }
}

static inline bool packed_activation_quantize(
    const void *input, uint32_t dtype, size_t start, size_t group, float *scale, int8_t *codes
) {
    float values[256];
    float peak = 0.0f;
    for (size_t i = 0; i < group; ++i) {
        float value = redwood_load(input, start + i, dtype).f;
        if (!isfinite(value)) {
            return false;
        }
        if (fabsf(value) > fabsf(peak)) {
            peak = value;
        }
        values[i] = value;
    }
    if (peak == 0.0f) {
        *scale = 0.0f;
        memset(codes, 0, group);
        return true;
    }
    float inverse;
    if (group == 256) {
        inverse = -127.0f / peak;
        if (!isfinite(inverse) || inverse == 0.0f || fabsf(peak) > 0x1p40f) {
            return false;
        }
        *scale = 1.0f / inverse;
    } else {
        float step = fabsf(peak) / 127.0f;
        if (step > 65504.0f || (*scale = redwood_fp16(redwood_to_fp16(step))) == 0.0f) {
            return false;
        }
        inverse = 1.0f / step;
    }
    for (size_t i = 0; i < group; ++i) {
        /* Bias the significand to round to nearest, ties to even. */
        float rounded = values[i] * inverse + 12582912.0f;
        uint32_t bits;
        memcpy(&bits, &rounded, sizeof(bits));
        codes[i] = (int8_t)((int32_t)(bits & UINT32_C(0x007fffff)) - INT32_C(0x00400000));
    }
    return true;
}

static inline RedwoodStatus packed_activation_row(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const PackedActivation *a = opaque;
    size_t group = a->width / a->groups;
    size_t row_start = (a->first_row + row) * a->width;
    float *scales = a->scales + row * a->groups;
    int8_t *codes = a->codes + row * a->width;
    if (fegetround() != FE_TONEAREST) {
        scales[0] = NAN;
        return REDWOOD_OK;
    }
    for (size_t g = 0; g < a->groups; ++g) {
        if (g % 4 == 0 && a->context->is_cancelled(a->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t start = g * group;
        if (!packed_activation_quantize(a->input, a->dtype, row_start + start,
                group, scales + g, codes + start)) {
            scales[0] = NAN;
            return REDWOOD_OK;
        }
    }
    return REDWOOD_OK;
}

static inline size_t packed_activation_space(uint32_t dtype, size_t rows, size_t width, size_t columns) {
    size_t group = packed_activation_group(dtype);
    if (!group || columns < 16) {
        return 0;
    }
    size_t bounded_width = width < 65536 ? width : 65536;
    size_t row_bytes = (bounded_width / group) * (group + sizeof(float));
    if (!row_bytes) {
        return 0;
    }
    return rows > PACKED_ACTIVATION_MAX_BYTES / row_bytes ? PACKED_ACTIVATION_MAX_BYTES : rows * row_bytes;
}

static inline RedwoodStatus packed_activation_prepare(
    PackedActivation *a, const void *input, uint32_t input_dtype, uint32_t weight_dtype,
    size_t first_row, size_t *rows, size_t width, size_t columns, const RedwoodKernelContext *context, void *scratch
) {
    *a = (PackedActivation){0};
    size_t group = packed_activation_group(weight_dtype);
    if (scratch == NULL || !group || width < group || width > 65536 || width % group || columns < 16 ||
        fegetround() != FE_TONEAREST) {
        return REDWOOD_OK;
    }
    size_t groups = width / group;
    size_t capacity = PACKED_ACTIVATION_MAX_BYTES / (groups * sizeof(float) + width);
    size_t count = *rows < capacity ? *rows : capacity;
    *rows = count;
    float *scales = scratch;
    int8_t *codes = (int8_t *)(scales + count * groups);
    *a = (PackedActivation){input, context, scales, codes, width, groups, first_row, input_dtype};
    const RedwoodThreadPool *pool = context->thread_pool;
    return count == 1 ? packed_activation_row(a, 0, 0)
                      : pool->run(pool->context, count, packed_activation_row, a);
}

static inline int32_t packed_q6_dot(
    const uint8_t *low, const uint8_t *high, const int8_t *subscales, const int8_t *codes
) {
    int32_t total = 0;
    for (size_t region = 0; region < 8; ++region) {
        size_t half = region / 4;
        size_t lane = region % 4;
        const uint8_t *l = low + half * 64 + lane / 2 * 32;
        const uint8_t *h = high + half * 32;
        for (size_t sub = 0; sub < 2; ++sub) {
            int32_t sum = 0;
            size_t first = sub * 16;
            for (size_t i = first; i < first + 16; ++i) {
                int32_t lo = (l[i] >> ((lane % 2) * 4)) & 15;
                int32_t hi = (h[i] >> (lane * 2)) & 3;
                int32_t w = (lo | hi << 4) - 32;
                sum += w * codes[region * 32 + i];
            }
            total += sum * subscales[region * 2 + sub];
        }
    }
    return total;
}

static inline bool packed_activation_ready(const PackedActivation *a, size_t row) {
    return a->scales != NULL && !isnan(a->scales[row * a->groups]);
}

static inline RedwoodStatus packed_activation_dot_one(
    const PackedActivation *a, size_t row, const void *weight,
    uint32_t dtype, size_t outputs, size_t column, float *result, bool *used
) {
    *used = false;
    if (!packed_activation_ready(a, row)) {
        return REDWOOD_OK;
    }
    size_t total = outputs * a->groups;
    size_t block = column * a->groups;
    const uint8_t *bytes = weight;
    bool q6 = dtype == REDWOOD_DUBGRP_INT6;
    size_t low_size = q6 ? 128 : (dtype == REDWOOD_GRP_INT8 ? 32 : 16);
    const uint8_t *low = bytes + block * low_size;
    const uint8_t *scales = bytes + total * low_size + block * 2;
    const uint8_t *high = bytes + total * (low_size + 2);
    const int8_t *subscales = (const int8_t *)(high + (q6 ? total * 64 + block * 16 : 0));
    size_t high_size = q6 ? 64 : (dtype == REDWOOD_GRP_INT5 ? 4 : 0);
    high += block * high_size;
    const int8_t *codes = a->codes + row * a->width;
    const float *activation_scales = a->scales + row * a->groups;
    float output = 0.0f;
    for (size_t g = 0; g < a->groups; ++g) {
        if ((q6 || g % 8 == 0) && a->context->is_cancelled(a->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        uint16_t bits;
        memcpy(&bits, scales + g * 2, sizeof(bits));
        float scale = redwood_bf16(bits);
        if (!isfinite(scale) || fabsf(scale) > 0x1p40f) {
            return REDWOOD_OK;
        }
        const uint8_t *l = low + g * low_size;
        const uint8_t *h = high + g * high_size;
        int32_t dot = 0;
        if (q6) {
            dot = packed_q6_dot(l, h, subscales + g * 16, codes + g * 256);
        } else {
            int8_t decoded[32];
            const int8_t *w = (const int8_t *)l;
            if (dtype != REDWOOD_GRP_INT8) {
                uint32_t fifth = 0;
                int32_t center = 8;
                if (dtype == REDWOOD_GRP_INT5) {
                    fifth = (uint32_t)h[0] | (uint32_t)h[1] << 8 |
                        (uint32_t)h[2] << 16 | (uint32_t)h[3] << 24;
                    center = 16;
                }
                for (size_t i = 0; i < 16; ++i) {
                    decoded[i] = (int8_t)((int32_t)((l[i] & 15) | ((fifth >> i & 1) << 4)) - center);
                    decoded[i + 16] = (int8_t)((int32_t)((l[i] >> 4) | ((fifth >> (i + 16) & 1) << 4)) - center);
                }
                w = decoded;
            }
            const int8_t *x = codes + g * 32;
            for (size_t i = 0; i < 32; ++i) {
                dot += w[i] * x[i];
            }
        }
        float combined_scale = scale * activation_scales[g];
        output += (float)dot * combined_scale;
    }
    *result = output;
    *used = true;
    return REDWOOD_OK;
}

enum { TILE_SIZE = 16 };

typedef struct {
    size_t tokens, width, outputs;
    size_t hidden_width;
    uint32_t input_dtype, output_dtype;
    uint32_t gate_dtype, up_dtype, down_dtype;
} Parameters;

typedef struct {
    void *output;
    const void *const *inputs;
    void *hidden;
    const Parameters *p;
    const RedwoodKernelContext *context;
    PackedActivation activation;
    size_t first_row, rows;
} Task;

static bool packed(uint32_t dtype) {
    return dtype >= REDWOOD_ROW_INT8 && dtype <= REDWOOD_MXFP4;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    *scratch = outputs[0] = 0;
    memset(inputs, 0, 4 * sizeof(*inputs));
    if (!redwood_float(p->input_dtype) ||
        !redwood_float(p->output_dtype) ||
        !packed(p->gate_dtype) ||
        !packed(p->up_dtype) ||
        !packed(p->down_dtype)) {
        return REDWOOD_ERROR;
    }
    if (p->tokens == 0 || p->outputs == 0) {
        return REDWOOD_OK;
    }
    if (!redwood_packed_payload_size(p->tokens, p->outputs, p->output_dtype, outputs) ||
        !redwood_packed_payload_size(p->tokens, p->width, p->input_dtype, inputs)) {
        return REDWOOD_ERROR;
    }
    if (p->width != 0 && p->hidden_width != 0 &&
        !redwood_packed_payload_size(p->hidden_width, p->width, p->up_dtype, inputs + 1)) {
        return REDWOOD_ERROR;
    }
    if (p->width != 0 && p->hidden_width != 0 &&
        !redwood_packed_payload_size(p->hidden_width, p->width, p->gate_dtype, inputs + 2)) {
        return REDWOOD_ERROR;
    }
    if (p->hidden_width != 0 && p->outputs != 0 &&
        !redwood_packed_payload_size(p->outputs, p->hidden_width, p->down_dtype, inputs + 3)) {
        return REDWOOD_ERROR;
    }
    if (!redwood_packed_payload_size(p->tokens, p->hidden_width, REDWOOD_FP32, scratch)) {
        return REDWOOD_ERROR;
    }
    if (p->output_dtype == REDWOOD_FP32) {
        uint32_t dtype = packed_activation_group(p->up_dtype) != 0 ? p->up_dtype : p->gate_dtype;
        size_t up = packed_activation_space(dtype, p->tokens, p->width, p->hidden_width);
        size_t down = packed_activation_space(p->down_dtype, p->tokens, p->hidden_width, p->outputs);
        size_t workspace = up > down ? up : down;
        if (workspace > SIZE_MAX - *scratch) {
            return REDWOOD_ERROR;
        }
        *scratch += workspace;
    }
    return REDWOOD_OK;
}

static RedwoodStatus dot(
    const PackedActivation *activation, const void *input, uint32_t input_dtype, size_t row,
    const void *weight, uint32_t weight_dtype, size_t column,
    size_t width, size_t outputs, const RedwoodKernelContext *context, float *result
) {
    if (activation->scales != NULL && width / activation->groups == packed_activation_group(weight_dtype)) {
        bool used;
        RedwoodStatus status = packed_activation_dot_one(activation, row - activation->first_row, weight, weight_dtype,
            outputs, column, result, &used);
        if (status != REDWOOD_OK || used) {
            return status;
        }
    }
    size_t x_start = row * width;
    size_t w_start = column * width;
    size_t k = 0;
    float sum = 0.0f;
    for (; k < width; ++k) {
        if (k % 256 == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float x = redwood_load(input, x_start + k, input_dtype).f;
        float w = redwood_packed_read_float(weight, w_start + k, weight_dtype, outputs, width);
        sum += x * w;
    }
    *result = sum;
    return REDWOOD_OK;
}

static float silu(float x) {
    float e = expf(-fabsf(x));
    float sigmoid = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    return x * sigmoid;
}

static RedwoodStatus project_hidden(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t end = (task->first_row + task->rows) * p->hidden_width;
    size_t first = task->first_row * p->hidden_width + tile * TILE_SIZE;
    if (end - first > TILE_SIZE) {
        end = first + TILE_SIZE;
    }
    for (size_t index = first; index < end; ++index) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t row = index / p->hidden_width, column = index % p->hidden_width;
        float value;
        RedwoodStatus status = dot(
            &task->activation, task->inputs[0], p->input_dtype, row, task->inputs[1], p->up_dtype,
            column, p->width, p->hidden_width, task->context, &value
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        float gate;
        status = dot(
            &task->activation, task->inputs[0], p->input_dtype, row, task->inputs[2], p->gate_dtype,
            column, p->width, p->hidden_width, task->context, &gate
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        ((float *)task->hidden)[index] = value * silu(gate);
    }
    return task->context->is_cancelled(task->context->cancellation_context)
        ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t end = (task->first_row + task->rows) * p->outputs;
    size_t first = task->first_row * p->outputs + tile * TILE_SIZE;
    if (end - first > TILE_SIZE) {
        end = first + TILE_SIZE;
    }
    for (size_t index = first; index < end; ++index) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t row = index / p->outputs, column = index % p->outputs;
        float value;
        RedwoodStatus status = dot(
            &task->activation, task->hidden, REDWOOD_FP32, row, task->inputs[3], p->down_dtype,
            column, p->hidden_width, p->outputs, task->context, &value
        );
        if (status != REDWOOD_OK) {
            return status;
        }
        redwood_store(task->output, index, p->output_dtype, (RedwoodValue){.f = value});
    }
    return task->context->is_cancelled(task->context->cancellation_context)
        ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static inline RedwoodStatus run_projection(
    Task *task, RedwoodTask project_rows, const void *input,
    uint32_t input_dtype, uint32_t weight_dtype, size_t width, size_t columns, void *workspace
) {
    if (columns == 0) {
        return REDWOOD_OK;
    }
    const RedwoodKernelContext *context = task->context;
    const RedwoodThreadPool *pool = context->thread_pool;
    size_t tokens = task->p->tokens;
    for (size_t row = 0; row < tokens; row += task->rows) {
        task->first_row = row;
        task->rows = tokens - row;
        RedwoodStatus status = packed_activation_prepare(&task->activation, input, input_dtype, weight_dtype,
            row, &task->rows, width, columns, context, workspace);
        if (status != REDWOOD_OK) {
            return status;
        }
        size_t count = task->rows * columns;
        size_t tiles = count / TILE_SIZE + (count % TILE_SIZE != 0);
        status = tiles == 1 ? project_rows(task, 0, 0) : pool->run(pool->context, tiles, project_rows, task);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_packed_ffn(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t input_sizes[4], output_size, scratch_size;
    RedwoodStatus status = requirements(parameters, input_sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || output_size == 0) {
        return status;
    }
    const Parameters *p = parameters;
    size_t hidden_count = p->tokens * p->hidden_width;
    void *workspace = NULL;
    if (scratch != NULL && p->output_dtype == REDWOOD_FP32) {
        workspace = (uint8_t *)scratch + hidden_count * sizeof(float);
    }
    uint32_t activation_dtype = packed_activation_group(p->up_dtype) != 0 ? p->up_dtype : p->gate_dtype;
    Task task = {.output = outputs[0], .inputs = inputs, .hidden = scratch, .p = p, .context = context};
    status = run_projection(&task, project_hidden, inputs[0], p->input_dtype, activation_dtype,
        p->width, p->hidden_width, workspace);
    if (status != REDWOOD_OK) {
        return status;
    }
    return run_projection(&task, project, scratch, REDWOOD_FP32, p->down_dtype, p->hidden_width, p->outputs, workspace);
}

REDWOOD_KERNEL const char *redwood_scalar_packed_ffn_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product, _storage_shape\n"
           "physical_inputs = ('x', 'up', 'gate', 'down')\n"
           "\n"
           "def bind(context):\n"
           "    x, up, gate, down = (context.inputs[name] for name in physical_inputs)\n"
           "    output = context.outputs[0]\n"
           "    floating = {'fp16', 'bf16', 'fp32'}\n"
           "    packed = {'row_int8', 'mat_ternary', 'grp_int8', 'grp_int4', 'grp_int5', 'dubgrp_int6', 'grp_binary', 'grp_ternary', 'mxfp4'}\n"
           "    if not x.shape or x.dtype not in floating or output.dtype not in floating:\n"
           "        raise ValueError('packed fusion requires floating activations and output')\n"
           "    for tensor in (*context.inputs.values(), output):\n"
           "        strides = _contiguous_strides(tensor.shape)\n"
           "        if (tensor.strides or strides) != strides:\n"
           "            raise ValueError('packed fusion requires contiguous tensors')\n"
           "    matrices = up, gate, down\n"
           "    for matrix in matrices:\n"
           "        if len(matrix.shape) != 2 or _storage_shape(matrix) != matrix.shape:\n"
           "            raise ValueError('packed fusion requires complete canonical matrices')\n"
           "    if any(matrix.dtype not in packed for matrix in matrices):\n"
           "        raise ValueError('packed FFN requires compressed weights')\n"
           "    if gate.shape != up.shape or x.shape[-1] != up.shape[1] or down.shape[1] != up.shape[0]:\n"
           "        raise ValueError('incompatible packed FFN dimensions')\n"
           "    if output.shape != (*x.shape[:-1], down.shape[0]):\n"
           "        raise ValueError('incompatible packed fusion output dimensions')\n"
           "    return dict(\n"
           "        tokens=_product(x.shape[:-1]), width=x.shape[-1],\n"
           "        outputs=down.shape[0],\n"
           "        input_dtype=_DTYPE_IDS[x.dtype], output_dtype=_DTYPE_IDS[output.dtype],\n"
           "        hidden_width=up.shape[0],\n"
           "        gate_dtype=_DTYPE_IDS[gate.dtype],\n"
           "        up_dtype=_DTYPE_IDS[up.dtype],\n"
           "        down_dtype=_DTYPE_IDS[down.dtype],\n"
           "    )\n"
           "\n"
           "def pattern(x: Tensor, up: Tensor, gate: Tensor, down: Tensor, *, up_bias=None, gate_bias=None, down_bias=None, activation=Silu, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    if up_bias is not None or gate_bias is not None or down_bias is not None or activation is not Silu:\n"
           "        raise ValueError('packed FFN requires an unbiased SiLU gate')\n"
           "    result = FFN(x, up=up, gate=gate, down=down)\n"
           "    return (result if dtype == 'fp32' else Cast(result, dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_packed_ffn_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"hidden_width", "size_t", offsetof(Parameters, hidden_width), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
        {"gate_dtype", "uint32_t", offsetof(Parameters, gate_dtype), NULL},
        {"up_dtype", "uint32_t", offsetof(Parameters, up_dtype), NULL},
        {"down_dtype", "uint32_t", offsetof(Parameters, down_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        4, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_packed_ffn_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &caps;
}
