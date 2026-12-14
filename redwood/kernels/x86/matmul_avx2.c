#include "common.h"
#include <math.h>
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
} RedwoodMatmulParameters;

typedef struct {
    void *output;
    const void *input, *weight;
    const RedwoodMatmulParameters *p;
    const RedwoodKernelContext *context;
} Task;
static bool floating(uint32_t dtype) { return dtype == REDWOOD_FP16 || dtype == REDWOOD_BF16 || dtype == REDWOOD_FP32; }
static bool extent(size_t base, size_t rows, size_t columns, size_t row_stride, size_t column_stride, size_t capacity) {
    if (!rows || !columns) return true;
    if (row_stride && rows - 1 > (SIZE_MAX - base) / row_stride) return false;
    base += (rows - 1) * row_stride;
    if (column_stride && columns - 1 > (SIZE_MAX - base) / column_stride) return false;
    return base + (columns - 1) * column_stride < capacity;
}
static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const RedwoodMatmulParameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!floating(p->a_dtype) ||
        !floating(p->b_dtype) || !floating(p->out_dtype))
        return REDWOOD_ERROR;
    if (!p->batches || !p->m || !p->n) return REDWOOD_OK;
    if (p->m > SIZE_MAX / p->n || p->batches > SIZE_MAX / p->m / p->n / redwood_itemsize(p->out_dtype)) return REDWOOD_ERROR;
    size_t rows[] = {p->a_storage_rows, p->b_storage_rows}, columns[] = {p->a_storage_columns, p->b_storage_columns};
    uint32_t types[] = {p->a_dtype, p->b_dtype};
    for (size_t i = 0; i < 2; ++i) {
        if (columns[i] && rows[i] > SIZE_MAX / redwood_itemsize(types[i]) / columns[i]) return REDWOOD_ERROR;
        inputs[i] = rows[i] * columns[i] * redwood_itemsize(types[i]);
    }
    size_t a_span, b_span;
    if (!redwood_span(p->rank,p->batch_shape,p->a_batch_strides,&a_span) ||
        !redwood_span(p->rank,p->batch_shape,p->b_batch_strides,&b_span)) return REDWOOD_ERROR;
    size_t a_base = a_span ? a_span - 1 : 0, b_base = b_span ? b_span - 1 : 0;
    if (!extent(a_base,p->m,p->k,p->a_row_stride,p->a_col_stride,rows[0] * columns[0]) ||
        !extent(b_base,p->k,p->n,p->b_row_stride,p->b_col_stride,rows[1] * columns[1])) return REDWOOD_ERROR;
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    return REDWOOD_OK;
}
static void store(const Task *t, size_t row, size_t col, float x) {
    RedwoodValue value = {.f = x};
    redwood_store(t->output, row * t->p->n + col, t->p->out_dtype, value);
}
static RedwoodStatus portable(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t tiles = p->n / 16 + (p->n % 16 != 0), row = tile / tiles, first = tile % tiles * 16,
           end = p->n - first < 16 ? p->n : first + 16;
    for (size_t col = first; col < end; ++col) {
        float value = 0;
        for (size_t k = 0; k < p->k; ++k) {
            if ((k & 1023) == 0 && t->context->is_cancelled(t->context->cancellation_context)) return REDWOOD_CANCELLED;
            value += redwood_load(t->input, row * p->a_row_stride + k * p->a_col_stride, p->a_dtype).f *
                     redwood_load(t->weight, col * p->b_col_stride + k * p->b_row_stride, p->b_dtype).f;
        }
        store(t, row, col, value);
    }
    return REDWOOD_OK;
}
static RedwoodStatus portable_batch(void *opaque, size_t index, size_t worker) {
    const Task *t = opaque;
    const RedwoodMatmulParameters *p = t->p;
    size_t tiles = p->n / 16 + (p->n % 16 != 0), count = p->m * tiles, batch = index / count;
    Task task = *t;
    task.input = (const uint8_t *)t->input + redwood_offset(batch,p->rank,p->batch_shape,p->a_batch_strides) * redwood_itemsize(p->a_dtype);
    task.weight = (const uint8_t *)t->weight + redwood_offset(batch,p->rank,p->batch_shape,p->b_batch_strides) * redwood_itemsize(p->b_dtype);
    task.output = (uint8_t *)t->output + batch * p->m * p->n * redwood_itemsize(p->out_dtype);
    return portable(&task,index % count,worker);
}
REDWOOD_KERNEL RedwoodStatus redwood_x86_matmul_avx2(void *const *outputs, const void *const *inputs, void *scratch,
                                                    const void *parameters, const RedwoodKernelContext *context) {
    (void)scratch;
    const RedwoodMatmulParameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    if (!p->batches || !p->m || !p->n) return REDWOOD_OK;
    Task task = {outputs[0], inputs[0], inputs[1], p, context};
    size_t tiles = p->n / 16 + (p->n % 16 != 0);
    return context->thread_pool->run(context->thread_pool->context, p->batches * p->m * tiles, portable_batch, &task);
}
REDWOOD_KERNEL const char *redwood_x86_matmul_avx2_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _matmul as bind\n"
           "def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Matmul(a, b),)\n";
}
REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_matmul_avx2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(RedwoodMatmulParameters, batches), NULL},
        {"m", "size_t", offsetof(RedwoodMatmulParameters, m), NULL},
        {"n", "size_t", offsetof(RedwoodMatmulParameters, n), NULL},
        {"k", "size_t", offsetof(RedwoodMatmulParameters, k), NULL},
        {"rank", "size_t", offsetof(RedwoodMatmulParameters, rank), NULL},
        {"batch_shape", "size_t", offsetof(RedwoodMatmulParameters, batch_shape), "rank"},
        {"a_batch_strides", "size_t", offsetof(RedwoodMatmulParameters, a_batch_strides), "rank"},
        {"b_batch_strides", "size_t", offsetof(RedwoodMatmulParameters, b_batch_strides), "rank"},
        {"a_row_stride", "size_t", offsetof(RedwoodMatmulParameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(RedwoodMatmulParameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(RedwoodMatmulParameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(RedwoodMatmulParameters, b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(RedwoodMatmulParameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(RedwoodMatmulParameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(RedwoodMatmulParameters, out_dtype), NULL},
        {"a_storage_rows", "size_t", offsetof(RedwoodMatmulParameters, a_storage_rows), NULL},
        {"a_storage_columns", "size_t", offsetof(RedwoodMatmulParameters, a_storage_columns), NULL},
        {"b_storage_rows", "size_t", offsetof(RedwoodMatmulParameters, b_storage_rows), NULL},
        {"b_storage_columns", "size_t", offsetof(RedwoodMatmulParameters, b_storage_columns), NULL}};
    static const size_t inputs[] = {1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {sizeof(RedwoodMatmulParameters),
                                                  REDWOOD_ALIGNOF(RedwoodMatmulParameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  2,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_matmul_avx2_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION,
                                                     REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_LIBM};
    return &capabilities;
}
