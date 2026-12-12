#if defined(__linux__) && defined(__x86_64__) && (defined(__clang__) ? __clang_major__ >= 14 : __GNUC__ >= 12)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <asm/prctl.h>
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(ARCH_REQ_XCOMP_PERM) && defined(ARCH_GET_XCOMP_PERM)
#define HAVE_AMX_BF16 1
#endif
#endif
#include "common.h"
#include <immintrin.h>
#include <stdatomic.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

enum { BLOCK_M = 512, BLOCK_N = 128, DIRECT_N = 64, BLOCK_K = 256, MAX_LANES = 16 };
enum { PACK_ROWS = 8 };
enum { WORKSPACE = BLOCK_M * BLOCK_K + BLOCK_N * BLOCK_K + BLOCK_M * BLOCK_N };
#define VECTOR __attribute__((target("avx2,fma")))

typedef struct {
    size_t rows, columns, width;
} Parameters;

typedef struct {
    const uint8_t *input, *weight;
    void *output;
    float *scratch;
    float *activations;
    size_t lanes, column_tiles;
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
    const Task *task, size_t row, size_t column, size_t count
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
            // Bring the next group into cache and stage upcoming loads for this group in L1.
            if (count == 8 && p->columns - column >= 16) {
                const uint8_t *ahead = task->weight + ((column + 8) * p->width + k) * 2;
                for (size_t i = 0; i < 8; ++i) {
                    const uint8_t *line = ahead + i * p->width * 2;
                    _mm_prefetch((const char *)line, _MM_HINT_T2);
                    if (p->width - k > 128) {
                        _mm_prefetch((const char *)(line - 16 * p->width + 128 * 2), _MM_HINT_T0);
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
    size_t first = tile % task->column_tiles * DIRECT_N;
    size_t end = p->columns - first < DIRECT_N ? p->columns : first + DIRECT_N;
    for (size_t column = first; column < end;) {
        size_t count = end - column >= 8 ? 8 : 1;
        RedwoodStatus status = count == 8 ? direct_columns(task, row, column, 8)
                                          : direct_columns(task, row, column, 1);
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

static RedwoodStatus pack_activations(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t column_tiles = ceil_div(p->width, BLOCK_K);
    size_t first = tile / column_tiles * PACK_ROWS;
    size_t end = p->rows - first < PACK_ROWS ? p->rows : first + PACK_ROWS;
    size_t start = tile % column_tiles * BLOCK_K;
    size_t k = p->width - start < BLOCK_K ? p->width - start : BLOCK_K;
    if (task->context->is_cancelled(task->context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    for (size_t row = first; row < end; ++row) {
        pack(task->input, row, start, p->width, 1, k, task->activations + row * p->width + start);
    }
    return REDWOOD_OK;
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

#ifdef HAVE_AMX_BF16
// Tile data is an opt-in extended register state on Linux.
static bool tiles_available(void) {
    unsigned a, b, c, d;
    const unsigned features = (1u << 24) | (1u << 22);
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & features) != features) return false;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_OSXSAVE)) return false;
    unsigned long state;
    if (syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &state) != 0) return false;
    return (state & (1ul << 18)) || syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18) == 0;
}

// A tile row holds the same adjacent pair of BF16 weights from each output column.
VECTOR static void transpose_pairs(const uint8_t *w, size_t stride, uint8_t *dest) {
    __m256i a[8], b[8];
    for (size_t i = 0; i < 8; ++i)
        a[i] = _mm256_loadu_si256((const __m256i *)(w + i * stride));
    for (size_t i = 0; i < 8; i += 2) {
        b[i] = _mm256_unpacklo_epi32(a[i], a[i + 1]);
        b[i + 1] = _mm256_unpackhi_epi32(a[i], a[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        a[i] = _mm256_unpacklo_epi64(b[i], b[i + 2]);
        a[i + 1] = _mm256_unpackhi_epi64(b[i], b[i + 2]);
        a[i + 2] = _mm256_unpacklo_epi64(b[i + 1], b[i + 3]);
        a[i + 3] = _mm256_unpackhi_epi64(b[i + 1], b[i + 3]);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_si256((__m256i *)(dest + i * 128), _mm256_permute2x128_si256(a[i], a[i + 4], 0x20));
        _mm256_storeu_si256((__m256i *)(dest + (i + 4) * 128), _mm256_permute2x128_si256(a[i], a[i + 4], 0x31));
    }
}

enum { TILE_K = 1024 };
_Static_assert((BLOCK_N + 32) * TILE_K * 2 + BLOCK_M * BLOCK_N * 4 <= WORKSPACE * 4, "tile workspace");

__attribute__((target("amx-tile,amx-bf16")))
static void tile_panel(const uint8_t *x, size_t stride, const uint8_t *weights, float *out,
                       size_t rows, size_t n, size_t k, size_t depth, uint8_t *tail) {
    static const struct {
        uint8_t palette, reserved[15];
        uint16_t columns[16];
        uint8_t rows[16];
    } config = {1, {0}, {64, 64, 64, 64, 64, 64, 64, 64}, {16, 16, 16, 16, 16, 16, 16, 16}};
    if (rows % 32) {
        size_t first = rows - rows % 32;
        for (size_t r = 0; r < rows % 32; ++r)
            memcpy(tail + r * k * 2, x + (first + r) * stride, k * 2);
        memset(tail + rows % 32 * k * 2, 0, (32 - rows % 32) * k * 2);
    }
    // The eight registers hold a 2 x 2 output tile and two tiles from each input.
    _tile_loadconfig(&config);
    for (size_t i = 0; i < rows; i += 32) {
        const uint8_t *a = rows - i < 32 ? tail : x + i * stride;
        size_t as = rows - i < 32 ? k * 2 : stride;
        for (size_t j = 0; j < n; j += 32) {
            const uint8_t *b = weights + j * k * 2;
            float *c = out + i * n + j;
            if (!depth) {
                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);
            } else {
                _tile_loadd(0, c, n * 4);
                _tile_loadd(1, c + 16, n * 4);
                _tile_loadd(2, c + 16 * n, n * 4);
                _tile_loadd(3, c + 16 * n + 16, n * 4);
            }
            for (size_t t = 0; t < k; t += 32) {
                _tile_loadd(4, a + t * 2, as);
                _tile_loadd(5, a + 16 * as + t * 2, as);
                _tile_loadd(6, b + t * 64, 128);
                _tile_loadd(7, b + t * 64 + 64, 128);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                _tile_dpbf16ps(2, 5, 6);
                _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stored(0, c, n * 4);
            _tile_stored(1, c + 16, n * 4);
            _tile_stored(2, c + 16 * n, n * 4);
            _tile_stored(3, c + 16 * n + 16, n * 4);
        }
    }
    _tile_release();
}

VECTOR static RedwoodStatus tile_prefill(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t blocks = p->columns / 32;
    size_t first = blocks * lane / task->lanes * 32;
    size_t end = blocks * (lane + 1) / task->lanes * 32;
    float *c = task->scratch + lane * WORKSPACE;
    uint8_t *b = (uint8_t *)(c + BLOCK_M * BLOCK_N);
    uint8_t *tail = b + BLOCK_N * TILE_K * 2;
    for (size_t j = first; j < end; j += BLOCK_N) {
        size_t n = end - j < BLOCK_N ? end - j : BLOCK_N;
        for (size_t row = 0; row < p->rows; row += BLOCK_M) {
            size_t m = p->rows - row < BLOCK_M ? p->rows - row : BLOCK_M;
            for (size_t d = 0; d < p->width; d += TILE_K) {
                if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
                size_t k = p->width - d < TILE_K ? p->width - d : TILE_K;
                for (size_t col = 0; col < n; col += 8) {
                    const uint8_t *w = task->weight + ((j + col) * p->width + d) * 2;
                    uint8_t *dst = b + col / 32 * 32 * k * 2 + (col % 32) * 4;
                    for (size_t t = 0; t < k; t += 16)
                        transpose_pairs(w + t * 2, p->width * 2, dst + t * 64);
                }
                tile_panel(task->input + (row * p->width + d) * 2, p->width * 2, b, c, m, n, k, d, tail);
            }
            if (task->context->is_cancelled(task->context->cancellation_context)) return REDWOOD_CANCELLED;
            store_block(task, c, row, j, m, n);
        }
    }
    return REDWOOD_OK;
}
#endif

static RedwoodStatus prefill(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t blocks = ceil_div(p->columns, 16);
    size_t begin = blocks * lane / task->lanes * 16;
    size_t end = lane + 1 == task->lanes ? p->columns : blocks * (lane + 1) / task->lanes * 16;
    size_t columns = ceil_div(end - begin, BLOCK_N);
    size_t tiles = ceil_div(p->rows, BLOCK_M) * columns;
    float *a = task->scratch + lane * WORKSPACE;
    float *b = a + BLOCK_M * BLOCK_K;
    float *c = b + BLOCK_N * BLOCK_K;
    for (size_t tile = 0; tile < tiles; ++tile) {
        size_t row = tile / columns * BLOCK_M;
        size_t column = begin + tile % columns * BLOCK_N;
        size_t m = p->rows - row < BLOCK_M ? p->rows - row : BLOCK_M;
        size_t n = end - column < BLOCK_N ? end - column : BLOCK_N;
        for (size_t start = 0; start < p->width;) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t k = p->width - start < BLOCK_K ? p->width - start : BLOCK_K;
            const float *x = a;
            int input_stride = (int)k;
            if (task->activations) {
                x = task->activations + row * p->width + start;
                input_stride = (int)p->width;
            } else {
                pack(task->input, row, start, p->width, m, k, a);
            }
            pack(task->weight, column, start, p->width, n, k, b);
            sgemm(101, 111, 112, (int)m, (int)n, (int)k, 1.0f,
                  x, input_stride, b, (int)k, start ? 1.0f : 0.0f, c, (int)n);
            start += k;
        }
        if (task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        store_block(task, c, row, column, m, n);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_linear_bf16_blas_avx2(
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
        .column_tiles = ceil_div(p->columns, DIRECT_N), .p = p, .context = context
    };
#ifdef HAVE_AMX_BF16
    if (scratch_size && p->width % 32 == 0 && p->columns % 32 == 0 && tiles_available()) {
        task.lanes = pool->worker_count && pool->worker_count < MAX_LANES ? pool->worker_count : MAX_LANES;
        if (task.lanes > p->columns / 32) task.lanes = p->columns / 32;
        return pool->run(pool->context, task.lanes, tile_prefill, &task);
    }
#endif
    if (scratch_size && initialize_blas()) {
        size_t reserved = scratch_lanes(p);
        size_t workers = pool->worker_count;
        task.lanes = workers && workers < reserved ? workers : reserved;
        if (p->columns > task.lanes * BLOCK_N && workers && workers < reserved && p->width <= INT32_MAX &&
            p->rows <= (reserved - workers) * WORKSPACE / p->width) {
            task.activations = task.scratch + workers * WORKSPACE;
            size_t tiles = ceil_div(p->rows, PACK_ROWS) * ceil_div(p->width, BLOCK_K);
            status = pool->run(pool->context, tiles, pack_activations, &task);
            if (status != REDWOOD_OK) {
                return status;
            }
        }
        return pool->run(pool->context, task.lanes, prefill, &task);
    }
    return pool->run(pool->context, p->rows * task.column_tiles, direct, &task);
}

REDWOOD_KERNEL const char *redwood_x86_linear_bf16_blas_avx2_rdl(void) {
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

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_linear_bf16_blas_avx2_parameters(void) {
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

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_linear_bf16_blas_avx2_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_PLATFORM_BLAS
    };
    return &caps;
}
