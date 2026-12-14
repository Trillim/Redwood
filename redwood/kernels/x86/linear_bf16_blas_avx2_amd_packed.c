#include "common.h"
#include <immintrin.h>
#include <stdatomic.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

enum { BLOCK_M = 512, BLOCK_N = 128, DIRECT_N = 64, BLOCK_K = 256, MAX_LANES = 16 };
enum { WORKSPACE = BLOCK_M * BLOCK_K + BLOCK_N * BLOCK_K + BLOCK_M * BLOCK_N };
enum { MR = 6, NR = 16, PACK_M = 288, PACK_N = 384, PACK_K = 128, MAX_NARROW_K = WORKSPACE / NR };
_Static_assert(PACK_M % MR == 0 && PACK_N % NR == 0 &&
               (PACK_M + PACK_N) * PACK_K + PACK_M * PACK_N <= WORKSPACE, "packed tile capacity");
#define VECTOR __attribute__((target("avx2,fma")))

typedef struct {
    size_t rows, columns, width;
} Parameters;

typedef struct {
    const uint8_t *input, *weight;
    void *output;
    float *scratch;
    size_t lanes, column_tiles, tile_width, group;
    const Parameters *p;
    const RedwoodKernelContext *context;
} Task;

typedef void (*Sgemm)(int, int, int, int, int, int, float, const float *, int,
                      const float *, int, float, float *, int);

static Sgemm sgemm;
static atomic_uint provider_state;

static bool initialize_blas(void) {
    if (atomic_load_explicit(&provider_state, memory_order_acquire) == 2) {
        return sgemm != NULL;
    }
    unsigned expected = 0;
    if (atomic_compare_exchange_strong_explicit(&provider_state, &expected, 1,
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
                    break;
                }
                dlclose(library);
            }
        }
#endif
        atomic_store_explicit(&provider_state, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&provider_state, memory_order_acquire) != 2) {
            atomic_signal_fence(memory_order_acquire);
        }
    }
    return sgemm != NULL;
}

static size_t ceil_div(size_t n, size_t d) {
    return n / d + (n % d != 0);
}

static bool prefill_shape(const Parameters *p) {
    return p->rows >= 32 && p->columns >= 128 && p->width >= 256;
}

static size_t scratch_lanes(const Parameters *p) {
    size_t tiles = ceil_div(p->columns, 16);
    return tiles < MAX_LANES ? tiles : MAX_LANES;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs,
                                  size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    inputs[0] = inputs[1] = outputs[0] = *scratch = 0;
    if (!p->rows || !p->columns) {
        return REDWOOD_OK;
    }
    if (p->rows > SIZE_MAX / p->columns / sizeof(uint16_t) ||
        (p->width && (p->rows > SIZE_MAX / p->width / sizeof(uint16_t) ||
                      p->columns > SIZE_MAX / p->width / sizeof(uint16_t)))) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * sizeof(uint16_t);
    inputs[1] = p->columns * p->width * sizeof(uint16_t);
    outputs[0] = p->rows * p->columns * sizeof(uint16_t);
    if (prefill_shape(p)) {
        *scratch = scratch_lanes(p) * WORKSPACE * sizeof(float);
    } else if (p->rows >= 32 && p->columns >= 2 * NR && p->width >= 256) {
        // Dynamic upper bounds must cover smaller aligned shapes too.
        size_t width = p->width < MAX_NARROW_K ? p->width : MAX_NARROW_K;
        *scratch = width * (p->columns / NR * NR) * sizeof(float);
    }
    return REDWOOD_OK;
}

VECTOR static inline __m256 widen8(const uint8_t *source) {
    __m128i bits = _mm_loadu_si128((const __m128i *)source);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

VECTOR static inline __m256 expand8(const uint8_t *source) {
    // Duplicate the eight BF16 values so each lane can zero-extend four into FP32.
    const __m256i indices = _mm256_setr_epi8(
        -1, -1, 0, 1, -1, -1, 2, 3, -1, -1, 4, 5, -1, -1, 6, 7,
        -1, -1, 8, 9, -1, -1, 10, 11, -1, -1, 12, 13, -1, -1, 14, 15);
    __m128i bits = _mm_loadu_si128((const __m128i *)source);
    return _mm256_castsi256_ps(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(bits), indices));
}

VECTOR static inline __attribute__((always_inline)) RedwoodStatus direct_columns(
    const Task *task, size_t row, size_t column, size_t count, size_t limit
) {
    const Parameters *p = task->p;
    size_t a = row * p->width;
    __m256 totals[8] = {0};
    size_t k = 0;
    while (p->width - k >= 8) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t stop = p->width - k < 4096 ? p->width : k + 4096;
        for (; stop - k >= 32; k += 32) {
            // A four-column group needs only the next group's prefetch.
            if (count > 1) {
                const uint8_t *current = task->weight + (column * p->width + k) * 2;
                for (size_t i = 0; i < count; ++i) {
                    const uint8_t *line = current + i * p->width * 2;
                    if (limit - column >= 2 * count) {
                        _mm_prefetch((const char *)(line + 2 * count * p->width), _MM_HINT_T2);
                    }
                    if (count == 8 && p->width - k > 128) {
                        _mm_prefetch((const char *)(line + 128 * 2), _MM_HINT_T0);
                    }
                }
            }
            for (size_t j = 0; j < 32; j += 8) {
                __m256 x = expand8(task->input + (a + k + j) * 2);
                for (size_t i = 0; i < count; ++i) {
                    size_t b = (column + i) * p->width;
                    __m256 w = expand8(task->weight + (b + k + j) * 2);
                    totals[i] = _mm256_fmadd_ps(x, w, totals[i]);
                }
            }
        }
        for (; stop - k >= 8; k += 8) {
            __m256 x = expand8(task->input + (a + k) * 2);
            for (size_t i = 0; i < count; ++i) {
                size_t b = (column + i) * p->width;
                __m256 w = expand8(task->weight + (b + k) * 2);
                totals[i] = _mm256_fmadd_ps(x, w, totals[i]);
            }
        }
    }
    for (size_t i = 0; i < count; ++i) {
        __m256 total = totals[i];
        __m128 sum = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
        sum = _mm_hadd_ps(sum, sum);
        float value = _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
        size_t b = (column + i) * p->width;
        for (size_t j = k; j < p->width; ++j) {
            value = fmaf(redwood_load(task->input, a + j, REDWOOD_BF16).f,
                         redwood_load(task->weight, b + j, REDWOOD_BF16).f, value);
        }
        redwood_store(task->output, row * p->columns + column + i, REDWOOD_BF16, (RedwoodValue){.f = value});
    }
    return REDWOOD_OK;
}

VECTOR static RedwoodStatus direct(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t row = tile / task->column_tiles;
    size_t first = tile % task->column_tiles * task->tile_width;
    size_t end = p->columns - first < task->tile_width ? p->columns : first + task->tile_width;
    // The next tile can run on another core during parallel decode.
    size_t limit = p->rows == 1 && task->context->thread_pool->worker_count > 1 ? end : p->columns;
    size_t group = task->group;
    for (size_t column = first; column < end;) {
        size_t count = end - column >= group ? group : 1;
        RedwoodStatus status = count == 8 ? direct_columns(task, row, column, 8, limit)
                             : count == 4 ? direct_columns(task, row, column, 4, limit)
                                          : direct_columns(task, row, column, 1, limit);
        if (status != REDWOOD_OK) {
            return status;
        }
        column += count;
    }
    return task->context->is_cancelled(task->context->cancellation_context) ? REDWOOD_CANCELLED : REDWOOD_OK;
}

VECTOR static void pack(const uint8_t *source, size_t first, size_t depth, size_t width,
                        size_t rows, size_t columns, float *packed) {
    for (size_t r = 0; r < rows; ++r) {
        size_t index = (first + r) * width + depth;
        size_t k = 0;
        for (; columns - k >= 8; k += 8) {
            _mm256_storeu_ps(packed + r * columns + k, widen8(source + (index + k) * 2));
        }
        for (; k < columns; ++k) {
            packed[r * columns + k] = redwood_load(source, index + k, REDWOOD_BF16).f;
        }
    }
}

VECTOR static void store_block(const Task *task, const float *c, size_t row, size_t column,
                               size_t m, size_t n) {
    const Parameters *p = task->p;
    for (size_t r = 0; r < m; ++r) {
        size_t i = 0;
        for (; n - i >= 8; i += 8) {
            __m256i v = _mm256_castps_si256(_mm256_loadu_ps(c + r * n + i));
            __m256i high = _mm256_srli_epi32(v, 16);
            __m256i magnitude = _mm256_and_si256(v, _mm256_set1_epi32(0x7fffffff));
            __m256i nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
            __m256i round = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), _mm256_and_si256(high, _mm256_set1_epi32(1)));
            __m256i out = _mm256_srli_epi32(_mm256_add_epi32(v, round), 16);
            out = _mm256_blendv_epi8(out, _mm256_or_si256(high, _mm256_set1_epi32(64)), nan);
            __m128i bf = _mm_packus_epi32(_mm256_castsi256_si128(out), _mm256_extracti128_si256(out, 1));
            size_t index = (row + r) * p->columns + column + i;
            _mm_storeu_si128((__m128i *)((uint8_t *)task->output + index * 2), bf);
        }
        for (; i < n; ++i) {
            RedwoodValue value = {.f = c[r * n + i]};
            redwood_store(task->output, (row + r) * p->columns + column + i, REDWOOD_BF16, value);
        }
    }
}

// Transpose 8x8 weights into a 16-column panel, widening BF16 while packing.
VECTOR static inline void transpose8(const uint8_t *weight, size_t stride, float *dest) {
    __m256 a[8], b[8];
    for (size_t i = 0; i < 8; ++i) {
        a[i] = widen8(weight + i * stride);
    }
    for (size_t i = 0; i < 8; i += 2) {
        b[i] = _mm256_unpacklo_ps(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_ps(a[i], a[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        a[i] = _mm256_shuffle_ps(b[i], b[i + 2], 0x44);
        a[i + 1] = _mm256_shuffle_ps(b[i], b[i + 2], 0xee);
        a[i + 2] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0x44);
        a[i + 3] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0xee);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_ps(dest + i * NR, _mm256_permute2f128_ps(a[i], a[i + 4], 0x20));
        _mm256_storeu_ps(dest + (i + 4) * NR, _mm256_permute2f128_ps(a[i], a[i + 4], 0x31));
    }
}

VECTOR static void pack_panels(const Task *task, size_t column, size_t start,
                               size_t n, size_t k, float *dest) {
    size_t width = task->p->width;
    for (size_t j = 0; j < n; j += NR) {
        for (size_t d = 0; d < k; d += 8) {
            for (size_t q = 0; q < NR; q += 8) {
                size_t offset = (column + j + q) * width + start + d;
                transpose8(task->weight + offset * 2, width * 2, dest + j * k + d * NR + q);
            }
        }
    }
}

// Twelve accumulators keep a 6x16 tile in registers across the reduction.
VECTOR static inline __attribute__((always_inline)) void multiply_tile(
    const float *restrict a, const float *restrict b, float *restrict c, size_t n, size_t k, bool first
) {
    __m256 acc[MR][NR / 8];
    for (size_t i = 0; i < MR; ++i) {
        for (size_t j = 0; j < NR / 8; ++j) {
            acc[i][j] = first ? _mm256_setzero_ps() : _mm256_loadu_ps(c + i * n + j * 8);
        }
    }
    for (size_t t = 0; t < k; ++t) {
        __m256 y[NR / 8];
        for (size_t j = 0; j < NR / 8; ++j) {
            y[j] = _mm256_loadu_ps(b + t * NR + j * 8);
        }
        for (size_t i = 0; i < MR; ++i) {
            __m256 x = _mm256_broadcast_ss(a + i * k + t);
            for (size_t j = 0; j < NR / 8; ++j) {
                acc[i][j] = _mm256_fmadd_ps(x, y[j], acc[i][j]);
            }
        }
    }
    for (size_t i = 0; i < MR; ++i) {
        for (size_t j = 0; j < NR / 8; ++j) {
            _mm256_storeu_ps(c + i * n + j * 8, acc[i][j]);
        }
    }
}

VECTOR static RedwoodStatus pack_narrow(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    size_t start = tile * PACK_K;
    size_t k = p->width - start < PACK_K ? p->width - start : PACK_K;
    pack_panels(task, 0, start, p->columns, k, task->scratch + start * p->columns);
    return REDWOOD_OK;
}

VECTOR static inline __attribute__((always_inline)) RedwoodStatus multiply_block(
    const Task *task, size_t row, size_t column, size_t m, size_t n, float *a, float *b, float *c
) {
    const Parameters *p = task->p;
    for (size_t start = 0; start < p->width; start += PACK_K) {
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        size_t k = p->width - start < PACK_K ? p->width - start : PACK_K;
        pack(task->input, row, start, p->width, m, k, a);
        if (m % MR) {
            memset(a + m * k, 0, (MR - m % MR) * k * sizeof(float));
        }
        if (b) {
            pack_panels(task, column, start, n, k, b);
        }
        const float *panels = b ? b : task->scratch + start * n;
        for (size_t j = 0; j < n; j += NR) {
            for (size_t i = 0; i < m; i += MR) {
                multiply_tile(a + i * k, panels + j * k, c + i * n + j, n, k, start == 0);
            }
        }
    }
    store_block(task, c, row, column, m, n);
    return REDWOOD_OK;
}

VECTOR static RedwoodStatus narrow_prefill(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t row = tile * MR;
    size_t m = p->rows - row < MR ? p->rows - row : MR;
    float a[MR * PACK_K], c[MR * BLOCK_N];
    return multiply_block(task, row, 0, m, p->columns, a, NULL, c);
}

VECTOR static RedwoodStatus packed_prefill(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t blocks = p->columns / NR;
    size_t begin = blocks * lane / task->lanes * NR;
    size_t end = blocks * (lane + 1) / task->lanes * NR;
    float *a = task->scratch + lane * WORKSPACE;
    float *b = a + PACK_M * PACK_K;
    float *c = b + PACK_N * PACK_K;
    for (size_t row = 0; row < p->rows; row += PACK_M) {
        size_t m = p->rows - row < PACK_M ? p->rows - row : PACK_M;
        for (size_t column = begin; column < end; column += PACK_N) {
            size_t n = end - column < PACK_N ? end - column : PACK_N;
            RedwoodStatus status = multiply_block(task, row, column, m, n, a, b, c);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus prefill(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t blocks = ceil_div(p->columns, 16);
    size_t begin = blocks * lane / task->lanes * 16;
    size_t end = lane + 1 == task->lanes ? p->columns : blocks * (lane + 1) / task->lanes * 16;
    size_t rows = p->rows < BLOCK_M ? p->rows : BLOCK_M;
    // After packing the inputs, each column needs BLOCK_K weights and rows output values.
    size_t capacity = WORKSPACE * scratch_lanes(p) / task->lanes;
    size_t panel_columns = (capacity - rows * BLOCK_K) / (rows + BLOCK_K) / 32 * 32;
    size_t columns = ceil_div(end - begin, panel_columns);
    size_t tiles = ceil_div(p->rows, BLOCK_M) * columns;
    float *a = task->scratch + lane * capacity;
    float *b = a + rows * BLOCK_K;
    float *c = b + panel_columns * BLOCK_K;
    for (size_t tile = 0; tile < tiles; ++tile) {
        size_t row = tile / columns * BLOCK_M;
        size_t column = begin + tile % columns * panel_columns;
        size_t m = p->rows - row < BLOCK_M ? p->rows - row : BLOCK_M;
        size_t n = end - column < panel_columns ? end - column : panel_columns;
        for (size_t start = 0; start < p->width;) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t k = p->width - start < BLOCK_K ? p->width - start : BLOCK_K;
            pack(task->input, row, start, p->width, m, k, a);
            pack(task->weight, column, start, p->width, n, k, b);
            sgemm(101, 111, 112, (int)m, (int)n, (int)k, 1.0f,
                  a, (int)k, b, (int)k, start ? 1.0f : 0.0f, c, (int)n);
            start += k;
        }
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        store_block(task, c, row, column, m, n);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_bf16_blas_avx2_amd_packed(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    const Parameters *p = parameters;
    size_t sizes[2], output_size, scratch_size;
    RedwoodStatus status = requirements(p, sizes, &output_size, &scratch_size);
    if (status != REDWOOD_OK || !output_size) {
        return status;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    Task task = {
        .input = inputs[0], .weight = inputs[1], .output = outputs[0], .scratch = scratch,
        .tile_width = DIRECT_N, .group = 8, .p = p, .context = context
    };
    bool aligned = p->columns % NR == 0 && p->width % 8 == 0;
    size_t workers = pool->worker_count;
    if (scratch_size && aligned && p->columns < BLOCK_N && p->width <= MAX_NARROW_K &&
        workers <= p->rows / (4 * MR) && workers <= p->width / (2 * PACK_K)) {
        // Narrow projections share packed weights and split the output by rows.
        status = pool->run(pool->context, ceil_div(p->width, PACK_K), pack_narrow, &task);
        if (status != REDWOOD_OK) return status;
        return pool->run(pool->context, ceil_div(p->rows, MR), narrow_prefill, &task);
    }
    if (prefill_shape(p)) {
        size_t reserved = scratch_lanes(p);
        task.lanes = workers && workers < reserved ? workers : reserved;
        if (aligned) {
            return pool->run(pool->context, task.lanes, packed_prefill, &task);
        }
        if (!initialize_blas()) return REDWOOD_ERROR;
        return pool->run(pool->context, task.lanes, prefill, &task);
    }
    if (p->rows == 1 && p->width >= 8 && p->width <= 1536 && pool->worker_count) {
        size_t share = ceil_div(p->columns, pool->worker_count);
        // Narrow rows need fewer concurrent streams on Zen.
        task.group = 4;
        task.tile_width = share < 144 ? ceil_div(share, 4) * 4 : 144;
    }
    task.column_tiles = ceil_div(p->columns, task.tile_width);
    return pool->run(pool->context, p->rows * task.column_tiles, direct, &task);
}

REDWOOD_KERNEL const char *redwood_x86_linear_bf16_blas_avx2_amd_packed_rdl(void) {
    return "from redwood.rdl import Linear, Tensor\n"
           "from redwood.compiler.kernels.bindings import _linear, _contiguous_strides, _storage_shape\n"
           "def pattern(x: Tensor, weight: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (Linear(x, weight),)\n"
           "def bind(context):\n"
           "    x, w, y = context.inputs['x'], context.inputs['weight'], context.outputs[0]\n"
           "    if any(t.dtype != 'bf16' for t in (x, w, y)):\n"
           "        raise ValueError('requires BF16 activations, weights and output')\n"
           "    for t in (x, w):\n"
           "        if (t.strides or _contiguous_strides(t.shape)) != _contiguous_strides(t.shape) or _storage_shape(t) != t.shape:\n"
           "            raise ValueError('requires contiguous complete operands')\n"
           "    p = _linear(context)\n"
           "    return dict(rows=p['m'], columns=p['n'], width=p['k'])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_bf16_blas_avx2_amd_packed_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
    };
    static const size_t inputs[] = {1, 1}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 2, 1,
        requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_bf16_blas_avx2_amd_packed_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_X86_AMD |
        REDWOOD_CAP_PLATFORM_BLAS | REDWOOD_CAP_OPENBLAS_PACKED
    };
    return &caps;
}
