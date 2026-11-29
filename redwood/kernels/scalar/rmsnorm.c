#include "common.h"
#include <math.h>
#include <string.h>

static inline bool redwood_payload_size(size_t rows, size_t columns, uint32_t dtype, size_t *bytes) {
    size_t itemsize = redwood_itemsize(dtype);
    if (columns != 0 && rows > SIZE_MAX / columns) {
        return false;
    }
    size_t count = rows * columns;
    if (itemsize != 0) {
        if (count > SIZE_MAX / itemsize) {
            return false;
        }
        *bytes = count * itemsize;
        return true;
    }
    if (dtype == REDWOOD_ROW_INT8) {
        if (rows > (SIZE_MAX - count) / 2) {
            return false;
        }
        *bytes = count + rows * 2;
        return true;
    }
    size_t group;
    size_t record;
    switch (dtype) {
    case REDWOOD_MAT_TERNARY: group = 128; record = 32; break;
    case REDWOOD_GRP_INT8: group = 32; record = 34; break;
    case REDWOOD_GRP_INT4: group = 32; record = 18; break;
    case REDWOOD_GRP_INT5: group = 32; record = 22; break;
    case REDWOOD_DUBGRP_INT6: group = 256; record = 210; break;
    case REDWOOD_GRP_BINARY: group = 128; record = 18; break;
    case REDWOOD_GRP_TERNARY: group = 128; record = 34; break;
    case REDWOOD_MXFP4: group = 32; record = 17; break;
    default: return false;
    }
    size_t groups = columns / group + (columns % group != 0);
    if (rows != 0 && groups > SIZE_MAX / record / rows) {
        return false;
    }
    *bytes = rows * groups * record;
    if (dtype == REDWOOD_MAT_TERNARY) {
        if (*bytes > SIZE_MAX - sizeof(float)) {
            return false;
        }
        *bytes += sizeof(float);
    }
    return true;
}

static inline float redwood_read_float(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    if (redwood_itemsize(dtype) != 0) {
        RedwoodValue value = redwood_load(data, index, dtype);
        if (redwood_float(dtype)) {
            return value.f;
        }
        return redwood_unsigned(dtype) ? (float)value.u : (float)value.i;
    }
    const uint8_t *values = (const uint8_t *)data;
    size_t row = index / columns;
    size_t column = index % columns;
    if (dtype == REDWOOD_ROW_INT8) {
        uint16_t bits;
        int8_t code;
        memcpy(&bits, values + rows * columns + row * 2, 2);
        memcpy(&code, values + index, 1);
        return (float)code * redwood_bf16(bits);
    }
    size_t group = dtype == REDWOOD_DUBGRP_INT6 ? 256 :
        ((dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_BINARY ||
          dtype == REDWOOD_GRP_TERNARY) ? 128 : 32);
    size_t groups = columns / group + (columns % group != 0);
    size_t total = rows * groups;
    size_t block = row * groups + column / group;
    size_t offset = column % group;
    if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        size_t code = (values[block * 32 + offset % 32] >> (6 - (offset / 32) * 2)) & 3;
        float scale;
        if (dtype == REDWOOD_MAT_TERNARY) {
            memcpy(&scale, values + total * 32, sizeof(scale));
        } else {
            uint16_t bits;
            memcpy(&bits, values + total * 32 + block * 2, 2);
            scale = redwood_bf16(bits);
        }
        return code == 3 ? NAN : (float)((int32_t)code - 1) * scale;
    }
    if (dtype == REDWOOD_MXFP4) {
        static const float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        uint8_t code = (values[block * 16 + offset / 2] >> ((offset % 2) * 4)) & 15;
        uint8_t exponent = values[total * 16 + block];
        float value = magnitudes[code & 7];
        if ((code & 8) != 0) {
            value = -value;
        }
        return exponent == 255 ? NAN : ldexpf(value, (int)exponent - 127);
    }
    size_t value_width = dtype == REDWOOD_GRP_INT8 ? 32 :
        (dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16);
    size_t scale_start = total * value_width;
    uint16_t bits;
    memcpy(&bits, values + scale_start + block * 2, 2);
    float scale = redwood_bf16(bits);
    if (dtype == REDWOOD_GRP_INT8) {
        int8_t code;
        memcpy(&code, values + block * 32 + offset, 1);
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_BINARY) {
        int32_t code = ((values[block * 16 + offset / 8] >> (7 - offset % 8)) & 1) ? 1 : -1;
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
        int32_t code = (values[block * 16 + offset % 16] >> ((offset / 16) * 4)) & 15;
        if (dtype == REDWOOD_GRP_INT5) {
            code |= ((values[scale_start + total * 2 + block * 4 + offset / 8] >> (offset % 8)) & 1) << 4;
        }
        return (float)(code - (dtype == REDWOOD_GRP_INT4 ? 8 : 16)) * scale;
    }
    size_t half = offset / 128;
    size_t lane = (offset % 128) / 32;
    size_t low = block * 128 + half * 64 + (lane / 2) * 32 + offset % 32;
    size_t high = scale_start + total * 2 + block * 64 + half * 32 + offset % 32;
    int32_t code = (values[low] >> ((lane % 2) * 4)) & 15;
    code |= ((values[high] >> (lane * 2)) & 3) << 4;
    int8_t subscale;
    memcpy(&subscale, values + scale_start + total * (2 + 64) + block * 16 + offset / 16, 1);
    return (float)((code - 32) * subscale) * scale;
}

typedef struct {
    size_t rows;
    size_t width;
    size_t row_stride;
    size_t column_stride;
    size_t storage_rows;
    size_t storage_columns;
    uint32_t input_dtype;
    uint32_t weight_dtype;
    uint32_t output_dtype;
    float eps;
    float weight_offset;
} RedwoodRMSNormParameters;

typedef struct {
    void *output;
    const void *input;
    const void *weight;
    const RedwoodRMSNormParameters *parameters;
    const RedwoodKernelContext *context;
} RedwoodRMSNormTask;

static inline RedwoodStatus redwood_rms_requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const RedwoodRMSNormParameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->output_dtype)) {
        return REDWOOD_ERROR;
    }
    if (p->rows == 0 || p->width == 0) {
        return REDWOOD_OK;
    }
    if ((p->row_stride != p->width || p->column_stride != 1) &&
        (p->input_dtype != REDWOOD_FP32 || p->weight_dtype != REDWOOD_FP32 ||
         p->output_dtype != REDWOOD_FP32)) {
        return REDWOOD_ERROR;
    }
    size_t bytes = redwood_itemsize(p->output_dtype);
    if (p->rows > SIZE_MAX / p->width || p->rows * p->width > SIZE_MAX / bytes) {
        return REDWOOD_ERROR;
    }
    size_t span = 1;
    if (p->row_stride != 0 && p->rows - 1 > (SIZE_MAX - span) / p->row_stride) {
        return REDWOOD_ERROR;
    }
    span += (p->rows - 1) * p->row_stride;
    if (p->column_stride != 0 && p->width - 1 > (SIZE_MAX - span) / p->column_stride) {
        return REDWOOD_ERROR;
    }
    span += (p->width - 1) * p->column_stride;
    size_t input_bytes = redwood_itemsize(p->input_dtype);
    if (input_bytes != 0) {
        if (span > SIZE_MAX / input_bytes) {
            return REDWOOD_ERROR;
        }
        inputs[0] = span * input_bytes;
    } else {
        if (p->storage_columns == 0 || p->storage_rows > SIZE_MAX / p->storage_columns ||
            span > p->storage_rows * p->storage_columns ||
            !redwood_payload_size(p->storage_rows, p->storage_columns, p->input_dtype, &inputs[0])) {
            return REDWOOD_ERROR;
        }
    }
    if (!redwood_payload_size(1, p->width, p->weight_dtype, &inputs[1])) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->rows * p->width * bytes;
    return REDWOOD_OK;
}

static inline RedwoodStatus redwood_rms_task(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const RedwoodRMSNormTask *task = (const RedwoodRMSNormTask *)opaque;
    const RedwoodRMSNormParameters *p = task->parameters;
    float sum = 0.0f;
    for (size_t begin = 0; begin < p->width; begin += 1024) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = p->width - begin < 1024 ? p->width : begin + 1024;
        for (size_t column = begin; column < end; ++column) {
            float value = redwood_read_float(task->input, row * p->row_stride + column * p->column_stride,
                p->input_dtype, p->storage_rows, p->storage_columns);
            sum += value * value;
        }
    }
    float denominator = sqrtf(sum / (float)p->width + p->eps);
    for (size_t begin = 0; begin < p->width; begin += 1024) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t end = p->width - begin < 1024 ? p->width : begin + 1024;
        for (size_t column = begin; column < end; ++column) {
            RedwoodValue value;
            value.f = redwood_read_float(task->input, row * p->row_stride + column * p->column_stride,
                p->input_dtype, p->storage_rows, p->storage_columns) / denominator;
            float weight = redwood_read_float(task->weight, column, p->weight_dtype, 1, p->width);
            value.f *= weight + p->weight_offset;
            redwood_store(task->output, row * p->width + column, p->output_dtype, value);
        }
    }
    return REDWOOD_OK;
}

static bool can_alias(const void *parameters, size_t output, size_t input) {
    if (parameters == NULL) {
        return output == 0 && input == 0;
    }
    const RedwoodRMSNormParameters *p = parameters;
    return output == 0 && input == 0 && p->input_dtype == p->output_dtype &&
           p->column_stride == 1 && p->row_stride == p->width;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_rmsnorm(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const RedwoodRMSNormParameters *p = (const RedwoodRMSNormParameters *)parameters;
    RedwoodRMSNormTask task = {outputs[0], inputs[0], inputs[1], p, context};
    if (p->rows == 0 || p->width == 0) {
        return REDWOOD_OK;
    }
    if (p->rows == 1) {
        return redwood_rms_task(&task, 0, 0);
    }
    return context->thread_pool->run(context->thread_pool->context, p->rows, redwood_rms_task, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_rmsnorm_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _product, _reshape_strides, _storage_shape, _DTYPE_IDS, _native_dtype\n"
           "from redwood.compiler.passes.infer import _constant_expression, _expression\n"
           "def bind(c):\n"
           "    x, weight, output = c.inputs['x'], c.inputs['weight'], c.outputs[0]\n"
           "    if not x.shape or weight.shape != x.shape[-1:]:\n"
           "        raise ValueError('RMSNorm requires a matching channel vector')\n"
           "    strides = x.strides or _contiguous_strides(x.shape)\n"
           "    rows, width = _product(x.shape[:-1]), x.shape[-1]\n"
           "    matrix = _reshape_strides(x.shape, strides, (rows, width))\n"
           "    if matrix is None:\n"
           "        axes = [(d, s) for d, s in zip(x.shape[:-1], strides[:-1]) if d.op != 'const' or d.value != 1]\n"
           "        row_stride = axes[-1][1] if axes else width\n"
           "        expected = row_stride\n"
           "        for dimension, stride in reversed(axes):\n"
           "            if stride != expected:\n"
           "                raise ValueError('RMSNorm rows must flatten regularly')\n"
           "            expected = _expression('mul', expected, dimension)\n"
           "        matrix = (row_stride, strides[-1])\n"
           "    canonical = matrix == (width, _constant_expression(1))\n"
           "    if not canonical and any(v.dtype != 'fp32' for v in (x, weight, output)):\n"
           "        raise ValueError('strided RMSNorm currently requires FP32 arithmetic')\n"
           "    if (weight.strides or _contiguous_strides(weight.shape)) != _contiguous_strides(weight.shape):\n"
           "        raise ValueError('RMSNorm weight must be contiguous')\n"
           "    eps, offset = c.attrs.get('eps', 1e-6), c.attrs.get('weight_offset', 0.0)\n"
           "    if not isinstance(eps, (int, float)) or not isinstance(offset, (int, float)):\n"
           "        raise TypeError('RMSNorm parameters must be numeric')\n"
           "    storage_rows, storage_columns = _storage_shape(x)\n"
           "    return dict(rows=rows, width=width, row_stride=matrix[0], column_stride=matrix[1],\n"
           "                storage_rows=storage_rows, storage_columns=storage_columns,\n"
           "                input_dtype=_DTYPE_IDS[x.dtype], weight_dtype=_DTYPE_IDS[weight.dtype],\n"
           "                output_dtype=_native_dtype(output.dtype), eps=float(eps), weight_offset=float(offset))\n"
           "def pattern(x: Tensor, weight: Tensor, *, eps: float = 1e-6, weight_offset: float = 0.0, dtype: DType | None = None) -> tuple[Tensor, ...]:\n"
           "    return (RMSNorm(x, weight=weight, eps=eps, weight_offset=weight_offset, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_rmsnorm_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(RedwoodRMSNormParameters, rows), NULL},
        {"width", "size_t", offsetof(RedwoodRMSNormParameters, width), NULL},
        {"row_stride", "size_t", offsetof(RedwoodRMSNormParameters, row_stride), NULL},
        {"column_stride", "size_t", offsetof(RedwoodRMSNormParameters, column_stride), NULL},
        {"storage_rows", "size_t", offsetof(RedwoodRMSNormParameters, storage_rows), NULL},
        {"storage_columns", "size_t", offsetof(RedwoodRMSNormParameters, storage_columns), NULL},
        {"input_dtype", "uint32_t", offsetof(RedwoodRMSNormParameters, input_dtype), NULL},
        {"weight_dtype", "uint32_t", offsetof(RedwoodRMSNormParameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(RedwoodRMSNormParameters, output_dtype), NULL},
        {"eps", "float", offsetof(RedwoodRMSNormParameters, eps), NULL},
        {"weight_offset", "float", offsetof(RedwoodRMSNormParameters, weight_offset), NULL}
    };
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodRMSNormParameters), REDWOOD_ALIGNOF(RedwoodRMSNormParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1, redwood_rms_requirements,
        can_alias, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_rmsnorm_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_LIBM};
    return &capabilities;
}
