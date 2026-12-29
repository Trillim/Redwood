#include "common.h"

typedef struct {
    size_t rows, left, right;
    uint32_t dtype, transpose_right;
} Parameters;

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    if (!bytes || p->dtype == REDWOOD_BOOL || p->transpose_right > 1 ||
        (p->transpose_right && p->dtype != REDWOOD_BF16 && p->dtype != REDWOOD_FP16) ||
        p->left > SIZE_MAX - p->right ||
        (p->rows && p->left + p->right > SIZE_MAX / bytes / p->rows)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->left * bytes;
    inputs[1] = p->rows * p->right * bytes;
    outputs[0] = inputs[0] + inputs[1];
    *scratch = 0;
    return REDWOOD_OK;
}

typedef struct {
    uint8_t *output;
    const void *const *inputs;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

enum { TILE = 32768 };

static RedwoodStatus concatenate(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t bytes = redwood_itemsize(p->dtype), width = p->left + p->right;
    size_t start = index * TILE, end = p->rows * width;
    if (end - start > TILE) end = start + TILE;
    if (t->context->is_cancelled(t->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t row = start / width, column = start % width;
    for (size_t i = start; i < end;) {
        bool right = column >= p->left;
        size_t length = (right ? width : p->left) - column;
        if (length > end - i) length = end - i;
        bool transpose = right && p->transpose_right;
        size_t offset = right ? column - p->left : column;
        size_t source = transpose ? offset * p->rows + row :
            row * (right ? p->right : p->left) + offset;
        const uint8_t *src = (const uint8_t *)t->inputs[right] + source * bytes;
        uint8_t *dst = t->output + i * bytes;
        if (p->dtype == REDWOOD_BF16 || p->dtype == REDWOOD_FP16) {
            // Scatter quiets signaling NaNs on store.
            uint16_t infinity = p->dtype == REDWOOD_BF16 ? 0x7f80 : 0x7c00;
            uint16_t quiet = p->dtype == REDWOOD_BF16 ? 0x40 : 0x200;
            size_t stride = transpose ? p->rows : 1;
            for (size_t j = 0; j < length; ++j) {
                uint16_t bits;
                memcpy(&bits, src + j * stride * 2, 2);
                if ((bits & 0x7fff) > infinity) bits |= quiet;
                memcpy(dst + j * 2, &bits, 2);
            }
        } else {
            memcpy(dst, src, length * bytes);
        }
        i += length;
        column += length;
        if (column == width) {
            column = 0;
            ++row;
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_concat(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t count = p->rows * (p->left + p->right);
    if (!count) return REDWOOD_OK;
    Task task = {outputs[0], inputs, p, context};
    size_t tiles = 1 + (count - 1) / TILE;
    if (tiles == 1) return concatenate(&task, 0, 0);
    const RedwoodThreadPool *pool = context->thread_pool;
    return pool->run(pool->context, tiles, concatenate, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_concat_rdl(void) {
    return "from redwood.rdl import Concat, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _native_dtype, _product\n"
           "def pattern(tensors: tuple[Tensor, ...], *, axis: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    if len(tensors) != 2:\n"
           "        raise ValueError('expected two inputs')\n"
           "    return (Concat(tensors, axis=axis, rank=rank),)\n"
           "def dense(t):\n"
           "    return not t.strides or all(d.value == 1 or s == expected for d, s, expected in\n"
           "                                zip(t.shape, t.strides, _contiguous_strides(t.shape)))\n"
           "def bind(c):\n"
           "    a, b = c.inputs['tensors.0'], c.inputs['tensors.1']\n"
           "    rank = len(a.shape)\n"
           "    if not rank or rank != len(b.shape) or a.dtype != b.dtype or a.dtype == 'bool' or a.dtype != c.outputs[0].dtype:\n"
           "        raise ValueError('expected matching ranks and numerical dtypes')\n"
           "    axis = c.attrs['axis'] % rank\n"
           "    if not dense(a) or not dense(c.outputs[0]) or a.shape[:axis] != b.shape[:axis] or a.shape[axis+1:] != b.shape[axis+1:]:\n"
           "        raise ValueError('expected dense left input and output and matching non-axis dimensions')\n"
           "    transpose = not dense(b)\n"
           "    if transpose and not (rank == 2 and axis == 1 and b.dtype in ('bf16', 'fp16')\n"
           "                          and b.strides == _contiguous_strides(b.shape[::-1])[::-1]):\n"
           "        raise ValueError('expected dense or transposed right input')\n"
           "    return dict(rows=_product(a.shape[:axis]), left=_product(a.shape[axis:]),\n"
           "                right=_product(b.shape[axis:]), dtype=_native_dtype(a.dtype), transpose_right=int(transpose))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_concat_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"left", "size_t", offsetof(Parameters, left), NULL},
        {"right", "size_t", offsetof(Parameters, right), NULL},
        {"dtype", "uint32_t", offsetof(Parameters, dtype), NULL},
        {"transpose_right", "uint32_t", offsetof(Parameters, transpose_right), NULL}
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters),
        sizeof(fields) / sizeof(fields[0]), fields, 2, 1, requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_concat_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, 0};
    return &capabilities;
}
