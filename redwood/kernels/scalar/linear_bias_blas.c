#include "common.h"
#include <stdatomic.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(__FLT16_MANT_DIG__)
__extension__ typedef _Float16 RedwoodFloat16;
#endif

#define BLOCK_M 64
#define BLOCK_N 128
#define BLOCK_K 1024
#define LANES 32
#define WORKSPACE (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N + BLOCK_M * BLOCK_N)
#define WIDE_LIMIT (8 * 1024 * 1024)

static bool initialize_blas(void);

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
    uint32_t linear_dtype;
    uint32_t bias_dtype;
    size_t a_storage_rows;
    size_t a_storage_columns;
    size_t b_storage_rows;
    size_t b_storage_columns;
} Parameters;

typedef struct {
    void *output;
    const void *a;
    const void *b;
    const void *bias;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

static bool matrix_span(size_t base, size_t rows, size_t columns,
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

static size_t block_n(const Parameters *p) {
    return p->n <= 1024 ? 64 : 128;
}

static size_t block_k(const Parameters *p) {
    return p->m < 64 || p->n <= 1024 ? 1024 : 512;
}

static size_t block_m(const Parameters *p) {
    bool direct_f32 = p->a_dtype == REDWOOD_FP32 && p->b_dtype == REDWOOD_FP32 &&
        p->out_dtype == REDWOOD_FP32 && p->m >= 1024 && p->n >= 512 && p->n <= 2048 &&
        ((p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) ||
         (p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX));
    if (direct_f32) {
        return 256;
    }
    /* Direct A/C access permits taller tiles without larger packing buffers. */
    bool direct = p->a_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32 &&
        p->b_dtype != REDWOOD_FP32 && p->n >= 2560 &&
        ((p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) ||
         (p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX));
    return direct && p->m >= 128 ? 256 : BLOCK_M;
}


static bool bf16_projection(const Parameters *p) {
#if defined(__APPLE__)
    return p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_BF16 &&
        p->out_dtype == REDWOOD_BF16 &&
        p->linear_dtype == REDWOOD_BF16 && p->bias_dtype == REDWOOD_BF16 &&
        p->rank == 0 && p->batches == 1 &&
        p->a_col_stride == 1 && p->a_row_stride == p->k &&
        p->b_row_stride == 1 && p->b_col_stride == p->k;
#else
    (void)p;
    return false;
#endif
}

static bool small(const Parameters *p) {
    bool small_bf16 = p->out_dtype == REDWOOD_BF16 &&
        (p->m < 32 || p->n < 128 || p->k < 256);
    return p->k == 0 || small_bf16 ||
        (p->n != 0 && p->m <= 4096 / p->n && p->m * p->n <= 4096 / p->k);
}

static bool wide_projection(const Parameters *p) {
    return p->rank == 0 && p->batches == 1 && p->m >= 128 && p->n >= 128 &&
        p->n <= 4096 && p->k >= 256 && p->k <= 4096 &&
        p->a_col_stride == 1 && p->a_row_stride == p->k &&
        p->b_row_stride == 1 && p->b_col_stride == p->k &&
        (p->a_dtype == REDWOOD_FP32 || (p->a_dtype == REDWOOD_BF16 && p->m <= WIDE_LIMIT / p->k)) &&
        p->b_dtype == REDWOOD_FP32 && p->bias_dtype == REDWOOD_FP32 &&
        p->linear_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = inputs[2] = outputs[0] = *scratch = 0;
    if (!redwood_float(p->a_dtype) || !redwood_float(p->b_dtype) ||
        !redwood_float(p->bias_dtype) ||
        ((p->out_dtype != REDWOOD_FP32 || p->linear_dtype != REDWOOD_FP32) && !bf16_projection(p))) {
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
        if (!matrix_span(a_span ? a_span - 1 : 0, p->m, p->k, p->a_row_stride, p->a_col_stride, a_count) ||
            !matrix_span(b_span ? b_span - 1 : 0, p->k, p->n, p->b_row_stride, p->b_col_stride, b_count)) {
            return REDWOOD_ERROR;
        }
        inputs[0] = a_count * redwood_itemsize(p->a_dtype);
        inputs[1] = b_count * redwood_itemsize(p->b_dtype);
    }
    if (p->n > SIZE_MAX / redwood_itemsize(p->bias_dtype)) {
        return REDWOOD_ERROR;
    }
    inputs[2] = p->n * redwood_itemsize(p->bias_dtype);
    outputs[0] = p->batches * p->m * p->n * redwood_itemsize(p->out_dtype);
    if (small(p)) {
        return REDWOOD_OK;
    }
    if (p->n > INT32_MAX || !initialize_blas()) {
        return REDWOOD_ERROR;
    }
    size_t rows = p->m / block_m(p) + (p->m % block_m(p) != 0);
    size_t columns = p->n / 64 + (p->n % 64 != 0);
    size_t count = p->batches * rows * columns;
    *scratch = (count < LANES ? count : LANES) * WORKSPACE * sizeof(float);
    if (p->a_dtype == REDWOOD_BF16 && p->b_dtype == REDWOOD_FP32 &&
        p->bias_dtype == REDWOOD_FP32 && p->out_dtype == REDWOOD_FP32 &&
        p->rank == 0 && p->m >= 128 && p->n >= 128 && p->k >= 256) {
        /* Maximum dimensions can exceed the wide path's runtime limits. */
        size_t depth = p->k < 4096 ? p->k : 4096;
        size_t elements = p->m <= WIDE_LIMIT / depth ? p->m * depth : WIDE_LIMIT;
        if (elements * sizeof(float) > *scratch) {
            *scratch = elements * sizeof(float);
        }
    }
    return REDWOOD_OK;
}

typedef void (*Sgemm)(int, int, int, int, int, int, float, const float *, int,
                      const float *, int, float, float *, int);
static Sgemm sgemm;
#ifdef __APPLE__
typedef unsigned (*GetThreading)(void);
typedef int (*SetThreading)(unsigned);
static GetThreading get_threading;
static SetThreading set_threading;
#endif
static atomic_uint blas_state = 0;

static bool initialize_blas(void) {
    if (atomic_load_explicit(&blas_state, memory_order_acquire) == 2) {
        return sgemm != NULL;
    }
    unsigned expected = 0;
    if (atomic_compare_exchange_strong_explicit(&blas_state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
#ifdef _WIN32
        static const char *const names[] = {"libopenblas.dll", "openblas.dll"};
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            HMODULE library = LoadLibraryA(names[i]);
            if (library != NULL) {
                FARPROC address = GetProcAddress(library, "cblas_sgemm");
                if (address != NULL) {
                    _Static_assert(sizeof(sgemm) == sizeof(address), "function pointer size");
                    memcpy(&sgemm, &address, sizeof(sgemm));
#ifdef __APPLE__
                    void *getter = dlsym(library, "BLASGetThreading");
                    void *setter = dlsym(library, "BLASSetThreading");
                    if (getter != NULL && setter != NULL) {
                        memcpy(&get_threading, &getter, sizeof(get_threading));
                        memcpy(&set_threading, &setter, sizeof(set_threading));
                    }
#endif
                    break;
                }
                FreeLibrary(library);
            }
        }
#else
#ifdef __APPLE__
        static const char *const names[] = {"/System/Library/Frameworks/Accelerate.framework/Accelerate"};
#else
        static const char *const names[] = {"libopenblas.so.0", "libopenblas.so"};
#endif
        for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
            void *library = dlopen(names[i], RTLD_LOCAL | RTLD_LAZY);
            if (library != NULL) {
#ifdef __APPLE__
                void *address = dlsym(library, "cblas_sgemm$NEWLAPACK");
                if (address == NULL) {
                    address = dlsym(library, "cblas_sgemm");
                }
#else
                void *address = dlsym(library, "cblas_sgemm");
#endif
                if (address != NULL) {
                    _Static_assert(sizeof(sgemm) == sizeof(address), "function pointer size");
                    memcpy(&sgemm, &address, sizeof(sgemm));
#ifdef __APPLE__
                    void *getter = dlsym(library, "BLASGetThreading");
                    void *setter = dlsym(library, "BLASSetThreading");
                    if (getter != NULL && setter != NULL) {
                        memcpy(&get_threading, &getter, sizeof(get_threading));
                        memcpy(&set_threading, &setter, sizeof(set_threading));
                    }
#endif
                    break;
                }
                dlclose(library);
            }
        }
#endif
        atomic_store_explicit(&blas_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&blas_state, memory_order_acquire) != 2) {
            atomic_signal_fence(memory_order_acquire);
        }
    }
    return sgemm != NULL;
}

static inline float load(const void *data, size_t index, uint32_t dtype) {
    if (dtype == REDWOOD_FP32) {
        float value;
        memcpy(&value, (const uint8_t *)data + index * sizeof(value), sizeof(value));
        return value;
    }
    uint16_t bits;
    memcpy(&bits, (const uint8_t *)data + index * sizeof(bits), sizeof(bits));
    if (dtype == REDWOOD_BF16) {
        return redwood_bf16(bits);
    }
#if defined(__FLT16_MANT_DIG__)
    RedwoodFloat16 value;
    memcpy(&value, &bits, sizeof(value));
    return (float)value;
#else
    return redwood_fp16(bits);
#endif
}

static RedwoodStatus pack(const void *source, uint32_t dtype, size_t base,
                          size_t rows, size_t columns, size_t row_stride,
                          size_t col_stride, float *target,
                          const RedwoodKernelContext *context) {
    for (size_t row = 0; row < rows; ++row) {
        if ((row & 7) == 0 && context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t index = base + row * row_stride;
        if (dtype == REDWOOD_FP32 && col_stride == 1) {
            memcpy(target + row * columns, (const uint8_t *)source + index * sizeof(float), columns * sizeof(float));
        } else if (dtype == REDWOOD_BF16 && col_stride == 1) {
            for (size_t column = 0; column < columns; ++column) {
                uint16_t bits;
                memcpy(&bits, (const uint8_t *)source + (index + column) * sizeof(bits), sizeof(bits));
                target[row * columns + column] = redwood_bf16(bits);
            }
#if defined(__FLT16_MANT_DIG__)
        } else if (dtype == REDWOOD_FP16 && col_stride == 1) {
            for (size_t column = 0; column < columns; ++column) {
                RedwoodFloat16 value;
                memcpy(&value, (const uint8_t *)source + (index + column) * sizeof(value), sizeof(value));
                target[row * columns + column] = (float)value;
            }
#endif
        } else {
            for (size_t column = 0; column < columns; ++column) {
                target[row * columns + column] = load(source, index + column * col_stride, dtype);
            }
        }
    }
    return REDWOOD_OK;
}

static inline float add_bias(const Task *t, size_t column, float value) {
    if (t->p->linear_dtype == REDWOOD_FP16) {
        value = redwood_fp16(redwood_to_fp16(value));
    } else if (t->p->linear_dtype == REDWOOD_BF16) {
        value = redwood_bf16(redwood_to_bf16(value));
    }
    return value + redwood_load(t->bias, column, t->p->bias_dtype).f;
}

static RedwoodStatus small_project(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    const Parameters *p = t->p;
    size_t columns = p->n / 32 + (p->n % 32 != 0);
    size_t batch = index / columns / p->m;
    size_t row = index / columns % p->m;
    size_t first = index % columns * 32;
    size_t last = p->n - first < 32 ? p->n : first + 32;
    size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
    size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides);
    float sums[32] = {0};
    for (size_t k = 0; k < p->k; ++k) {
        if ((k & 255) == 0 && t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        float a = load(t->a, a_base + k * p->a_col_stride, p->a_dtype);
        for (size_t column = first; column < last; ++column) {
            float b = load(t->b, b_base + k * p->b_row_stride + column * p->b_col_stride, p->b_dtype);
            sums[column - first] += a * b;
        }
    }
    for (size_t column = first; column < last; ++column) {
        RedwoodValue value = {.f = add_bias(t, column, sums[column - first])};
        redwood_store(t->output, (batch * p->m + row) * p->n + column, p->out_dtype, value);
    }
    return REDWOOD_OK;
}

static size_t row_reuse(const Parameters *p, const RedwoodKernelContext *context) {
    size_t workers = context->thread_pool->worker_count;
    size_t minimum_rows = workers <= 8 || p->n >= 2048 ? 128 : 512;
    if (p->m < minimum_rows || p->out_dtype != REDWOOD_FP32 || p->b_dtype == REDWOOD_FP32 || p->k == 0) {
        return 1;
    }
    size_t rows = p->m / block_m(p) + (p->m % block_m(p) != 0);
    size_t columns = p->n / block_n(p) + (p->n % block_n(p) != 0);
    if (columns == 0) {
        return 1;
    }
    size_t target = workers == 0 ? 1 : (workers < LANES / 2 ? workers * 2 : LANES);
    size_t groups = target / columns + (target % columns != 0);
    size_t reuse = rows / groups;
    return reuse < 2 ? 1 : (reuse < 8 ? reuse : 8);
}

typedef struct {
    Task task;
    float *scratch;
    size_t count;
    size_t lanes;
    size_t row_reuse;
} BlasTask;

static RedwoodStatus ungrouped_project_impl(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const BlasTask *job = opaque;
    const Task *t = &job->task;
    const Parameters *p = t->p;
    size_t width = block_n(p);
    size_t depth = block_k(p);
    size_t columns = p->n / width + (p->n % width != 0);
    size_t row_tiles = p->m / block_m(p) + (p->m % block_m(p) != 0);
    float *a_pack = job->scratch + index * WORKSPACE;
    float *b_pack = a_pack + BLOCK_M * BLOCK_K;
    float *c_pack = b_pack + BLOCK_K * BLOCK_N;
    for (size_t tile = index; tile < job->count; tile += job->lanes) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t batch = tile / columns / row_tiles;
        size_t row = tile / columns % row_tiles * block_m(p);
        size_t column = tile % columns * width;
        size_t m = p->m - row < block_m(p) ? p->m - row : block_m(p);
        size_t n = p->n - column < width ? p->n - column : width;
        size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides) + row * p->a_row_stride;
        size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides) + column * p->b_col_stride;
        size_t output = (batch * p->m + row) * p->n + column;
        float *c = p->out_dtype == REDWOOD_FP32 ? (float *)t->output + output : c_pack;
        int ldc = p->out_dtype == REDWOOD_FP32 ? (int)p->n : (int)n;
        if (p->k == 0) {
            for (size_t r = 0; r < m; ++r) {
                memset(c + r * (size_t)ldc, 0, n * sizeof(float));
            }
        }
        for (size_t first = 0; first < p->k; first += depth) {
            if (t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t k = p->k - first < depth ? p->k - first : depth;
            size_t a_index = a_base + first * p->a_col_stride;
            size_t b_index = b_base + first * p->b_row_stride;
            const float *a = a_pack;
            const float *b = b_pack;
            int a_trans = 111, b_trans = 111, lda = (int)k, ldb = (int)n;
            RedwoodStatus status;
            if (p->a_dtype == REDWOOD_FP32 && p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) {
                a = (const float *)t->a + a_index;
                lda = (int)p->a_row_stride;
            } else if (p->a_dtype == REDWOOD_FP32 && p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX) {
                a = (const float *)t->a + a_index;
                a_trans = 112;
                lda = (int)p->a_col_stride;
            } else {
                status = pack(t->a, p->a_dtype, a_index, m, k, p->a_row_stride, p->a_col_stride, a_pack, t->context);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
            if (p->b_dtype == REDWOOD_FP32 && p->b_col_stride == 1 && p->b_row_stride >= p->n && p->b_row_stride <= INT32_MAX) {
                b = (const float *)t->b + b_index;
                ldb = (int)p->b_row_stride;
            } else if (p->b_dtype == REDWOOD_FP32 && p->b_row_stride == 1 && p->b_col_stride >= p->k && p->b_col_stride <= INT32_MAX) {
                b = (const float *)t->b + b_index;
                b_trans = 112;
                ldb = (int)p->b_col_stride;
            } else if (p->b_row_stride == 1) {
                status = pack(t->b, p->b_dtype, b_index, n, k, p->b_col_stride, 1, b_pack, t->context);
                if (status != REDWOOD_OK) {
                    return status;
                }
                b_trans = 112;
                ldb = (int)k;
            } else {
                status = pack(t->b, p->b_dtype, b_index, k, n, p->b_row_stride, p->b_col_stride, b_pack, t->context);
                if (status != REDWOOD_OK) {
                    return status;
                }
            }
            sgemm(101, a_trans, b_trans, (int)m, (int)n, (int)k, 1.0f,
                  a, lda, b, ldb, first == 0 ? 0.0f : 1.0f, c, ldc);
        }
        for (size_t r = 0; r < m; ++r) {
            for (size_t col = 0; col < n; ++col) {
                RedwoodValue value = {.f = add_bias(t, column + col, c[r * (size_t)ldc + col])};
                redwood_store(t->output, output + r * p->n + col, p->out_dtype, value);
            }
        }
    }
    return t->context->is_cancelled(t->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus grouped_project_impl(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const BlasTask *job = opaque;
    const Task *t = &job->task;
    const Parameters *p = t->p;
    size_t width = block_n(p), depth = block_k(p);
    size_t columns = p->n / width + (p->n % width != 0);
    size_t rows = p->m / block_m(p) + (p->m % block_m(p) != 0);
    size_t groups = rows / job->row_reuse + (rows % job->row_reuse != 0);
    float *a_pack = job->scratch + index * WORKSPACE;
    float *b_pack = a_pack + BLOCK_M * BLOCK_K;
    for (size_t tile = index; tile < job->count; tile += job->lanes) {
        if (t->context->is_cancelled(t->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t batch = tile / columns / groups;
        size_t group = tile / columns % groups;
        size_t first_row = group * job->row_reuse;
        size_t last_row = rows - first_row < job->row_reuse ? rows : first_row + job->row_reuse;
        size_t column = tile % columns * width;
        size_t n = p->n - column < width ? p->n - column : width;
        size_t a_base = redwood_offset(batch, p->rank, p->batch_shape, p->a_batch_strides);
        size_t b_base = redwood_offset(batch, p->rank, p->batch_shape, p->b_batch_strides) + column * p->b_col_stride;
        for (size_t first = 0; first < p->k; first += depth) {
            if (t->context->is_cancelled(t->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t k = p->k - first < depth ? p->k - first : depth;
            /* Partial C stays in output while packed B is shared across row tiles. */
            size_t b_index = b_base + first * p->b_row_stride;
            int b_trans = 111, ldb = (int)n;
            RedwoodStatus status;
            if (p->b_row_stride == 1) {
                status = pack(t->b, p->b_dtype, b_index, n, k, p->b_col_stride, 1, b_pack, t->context);
                b_trans = 112;
                ldb = (int)k;
            } else {
                status = pack(t->b, p->b_dtype, b_index, k, n, p->b_row_stride, p->b_col_stride, b_pack, t->context);
            }
            if (status != REDWOOD_OK) {
                return status;
            }
            for (size_t block = first_row; block < last_row; ++block) {
                if (t->context->is_cancelled(t->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                size_t row = block * block_m(p);
                size_t m = p->m - row < block_m(p) ? p->m - row : block_m(p);
                size_t a_index = a_base + row * p->a_row_stride + first * p->a_col_stride;
                const float *a = a_pack;
                int a_trans = 111, lda = (int)k;
                if (p->a_dtype == REDWOOD_FP32 && p->a_col_stride == 1 && p->a_row_stride >= p->k && p->a_row_stride <= INT32_MAX) {
                    a = (const float *)t->a + a_index;
                    lda = (int)p->a_row_stride;
                } else if (p->a_dtype == REDWOOD_FP32 && p->a_row_stride == 1 && p->a_col_stride >= p->m && p->a_col_stride <= INT32_MAX) {
                    a = (const float *)t->a + a_index;
                    a_trans = 112;
                    lda = (int)p->a_col_stride;
                } else {
                    status = pack(t->a, p->a_dtype, a_index, m, k, p->a_row_stride, p->a_col_stride, a_pack, t->context);
                    if (status != REDWOOD_OK) {
                        return status;
                    }
                }
                size_t output = (batch * p->m + row) * p->n + column;
                float *c = (float *)t->output + output;
                sgemm(101, a_trans, b_trans, (int)m, (int)n, (int)k, 1.0f,
                      a, lda, b_pack, ldb, first == 0 ? 0.0f : 1.0f, c, (int)p->n);
                if (first + k == p->k) {
                    for (size_t r = 0; r < m; ++r) {
                        for (size_t col = 0; col < n; ++col) {
                            RedwoodValue value = {.f = add_bias(t, column + col, c[r * p->n + col])};
                            redwood_store(t->output, output + r * p->n + col, p->out_dtype, value);
                        }
                    }
                }
            }
        }
    }
    return t->context->is_cancelled(t->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

static RedwoodStatus project_impl(void *opaque, size_t index, size_t worker) {
    const BlasTask *job = opaque;
    return job->row_reuse > 1 ? grouped_project_impl(opaque, index, worker) :
        ungrouped_project_impl(opaque, index, worker);
}

static RedwoodStatus project(void *opaque, size_t index, size_t worker) {
#ifdef __APPLE__
    if (get_threading != NULL && set_threading != NULL) {
        unsigned previous = get_threading();
        if (previous != 1 && set_threading(1) == 0) {
            RedwoodStatus status = project_impl(opaque, index, worker);
            (void)set_threading(previous);
            return status;
        }
    }
#endif
    return project_impl(opaque, index, worker);
}

typedef struct {
    const Task *task;
    float *activation;
    size_t rows;
} WideProjection;

static RedwoodStatus project_wide(void *opaque, size_t index, size_t worker) {
    (void)worker;
    const WideProjection *job = opaque;
    const Task *task = job->task;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t row = index * job->rows;
    size_t rows = p->m - row < job->rows ? p->m - row : job->rows;
    size_t start = row * p->k;
    const float *input;
    if (p->a_dtype == REDWOOD_BF16) {
        const uint16_t *source = (const uint16_t *)task->a + start;
        float *packed = job->activation + start;
        for (size_t i = 0; i < rows * p->k; ++i) {
            packed[i] = redwood_bf16(source[i]);
        }
        input = packed;
    } else {
        input = (const float *)task->a + start;
    }
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    float *output = (float *)task->output + row * p->n;
#ifdef __APPLE__
    unsigned previous = get_threading && set_threading ? get_threading() : 1;
    if (previous != 1 && set_threading(1) != 0) {
        return REDWOOD_ERROR;
    }
#endif
    sgemm(101, 111, 112, (int)rows, (int)p->n, (int)p->k, 1.0f,
          input, (int)p->k, task->b, (int)p->k, 0.0f, output, (int)p->n);
#ifdef __APPLE__
    if (previous != 1) {
        (void)set_threading(previous);
    }
#endif
    const float *bias = task->bias;
    for (size_t r = 0; r < rows; ++r) {
        if ((r & 15) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        for (size_t c = 0; c < p->n; ++c) {
            output[r * p->n + c] += bias[c];
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_scalar_blas_linear_bias(void *const *outputs, const void *const *inputs,
                                  void *scratch, const void *parameters,
                                  const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (p->batches == 0 || p->m == 0 || p->n == 0) {
        return REDWOOD_OK;
    }
    if (small(p)) {
        Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context};
        size_t columns = p->n / 32 + (p->n % 32 != 0);
        size_t count = p->batches * p->m * columns;
        return count == 1 ? small_project(&task, 0, 0) :
            context->thread_pool->run(context->thread_pool->context, count, small_project, &task);
    }
    if (!initialize_blas()) {
        return REDWOOD_ERROR;
    }
    if (wide_projection(p)) {
        const RedwoodThreadPool *pool = context->thread_pool;
        size_t target = pool->worker_count <= 1 ? 1 : (pool->worker_count < 16 ? pool->worker_count * 2 : 32);
        size_t rows = p->m / target + (p->m % target != 0);
        size_t limit = 256;
#if defined(__APPLE__) && defined(__aarch64__)
        if (pool->worker_count == 1 && get_threading && set_threading) {
            /* Reuse weights across more rows while bounding work between cancellation checks. */
            limit = (UINT64_C(1) << 32) / (p->n * p->k);
        }
#endif
        rows = rows >= limit ? limit : (rows + 15) / 16 * 16;
        const Task task = {outputs[0], inputs[0], inputs[1], inputs[2], p, context};
        WideProjection job = {&task, scratch, rows};
        return rows >= p->m ? project_wide(&job, 0, 0) :
            pool->run(pool->context, p->m / rows + (p->m % rows != 0), project_wide, &job);
    }
    size_t rows = p->m / block_m(p) + (p->m % block_m(p) != 0);
    size_t columns = p->n / block_n(p) + (p->n % block_n(p) != 0);
    size_t reuse = row_reuse(p, context);
    size_t groups = rows / reuse + (rows % reuse != 0);
    size_t count = p->batches * groups * columns;
    size_t lanes = count < LANES ? count : LANES;
    BlasTask task = {{outputs[0], inputs[0], inputs[1], inputs[2], p, context}, scratch, count, lanes, reuse};
    return context->thread_pool->run(context->thread_pool->context, lanes, project, &task);
}

REDWOOD_KERNEL const char *redwood_scalar_blas_linear_bias_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _DTYPE_IDS\n"
           "from redwood.compiler.passes.infer import _promote\n"
           "def bind(c):\n"
           "    x, weight, bias = c.inputs['x'], c.inputs['weight'], c.inputs['bias']\n"
           "    if bias.shape != weight.shape[:1] or bias.dtype not in {'fp16', 'bf16', 'fp32'} or (bias.strides or _contiguous_strides(bias.shape)) != _contiguous_strides(bias.shape):\n"
           "        raise ValueError('linear bias requires a contiguous channel vector')\n"
           "    if c.outputs[0].dtype == 'bf16' and any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, weight)):\n"
           "        raise ValueError('BF16 BLAS linear requires contiguous operands')\n"
           "    result = _linear(c)\n"
           "    result['linear_dtype'] = _DTYPE_IDS[_promote(x.dtype, weight.dtype)]\n"
           "    result['bias_dtype'] = _DTYPE_IDS[bias.dtype]\n"
           "    return result\n"
           "def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight, bias=bias),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_scalar_blas_linear_bias_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"batches", "size_t", offsetof(Parameters, batches), NULL},
        {"m", "size_t", offsetof(Parameters, m), NULL},
        {"n", "size_t", offsetof(Parameters, n), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"rank", "size_t", offsetof(Parameters, rank), NULL},
        {"batch_shape", "size_t", offsetof(Parameters, batch_shape), "rank"},
        {"a_batch_strides", "size_t", offsetof(Parameters, a_batch_strides), "rank"},
        {"b_batch_strides", "size_t", offsetof(Parameters, b_batch_strides), "rank"},
        {"a_row_stride", "size_t", offsetof(Parameters, a_row_stride), NULL},
        {"a_col_stride", "size_t", offsetof(Parameters, a_col_stride), NULL},
        {"b_row_stride", "size_t", offsetof(Parameters, b_row_stride), NULL},
        {"b_col_stride", "size_t", offsetof(Parameters, b_col_stride), NULL},
        {"a_dtype", "uint32_t", offsetof(Parameters, a_dtype), NULL},
        {"b_dtype", "uint32_t", offsetof(Parameters, b_dtype), NULL},
        {"out_dtype", "uint32_t", offsetof(Parameters, out_dtype), NULL},
        {"linear_dtype", "uint32_t", offsetof(Parameters, linear_dtype), NULL},
        {"bias_dtype", "uint32_t", offsetof(Parameters, bias_dtype), NULL},
        {"a_storage_rows", "size_t", offsetof(Parameters, a_storage_rows), NULL},
        {"a_storage_columns", "size_t", offsetof(Parameters, a_storage_columns), NULL},
        {"b_storage_rows", "size_t", offsetof(Parameters, b_storage_rows), NULL},
        {"b_storage_columns", "size_t", offsetof(Parameters, b_storage_columns), NULL},
    };
    static const size_t inputs[] = {1, 1, 1};
    static const size_t outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 3, 1, requirements, NULL, inputs, outputs, 64
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_scalar_blas_linear_bias_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_PLATFORM_BLAS};
    return &capabilities;
}
