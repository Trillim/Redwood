#include "common.h"
#include <immintrin.h>
#include <math.h>

#define PACKED_TARGET __attribute__((target("avx2")))

enum {
    INTERLEAVED_ROWS = 32,
    INTERLEAVED_BYTES = 32 + sizeof(int32_t),
    PACKED_COLUMNS = 16,
    PACKED_SUM_MAX_BYTES = 2 * 1024 * 1024,
};

typedef struct {
    size_t tokens, width, outputs;
    uint32_t weight_dtype, output_dtype;
} Parameters;

typedef struct {
    const uint8_t *values, *high;
    uint32_t dtype;
} Block;

typedef struct {
    void *output;
    const int8_t *input;
    const uint8_t *values, *scales, *high;
    const float *activation_scales;
    int16_t *activation_sums;
    const Parameters *p;
    size_t groups, columns, column_tiles, rows_per_tile;
    const RedwoodKernelContext *context;
} Task;

static bool centered_codes(uint32_t dtype) {
    return dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5;
}

static size_t panel_rows(const Parameters *p) {
    if (p->tokens < INTERLEAVED_ROWS) {
        return p->tokens;
    }
    size_t rows = PACKED_SUM_MAX_BYTES / INTERLEAVED_BYTES / (p->width / 32);
    rows -= rows % INTERLEAVED_ROWS;
    return p->tokens < rows ? p->tokens : rows;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!centered_codes(p->weight_dtype) || !redwood_float(p->output_dtype) ||
        !p->width || p->width % 32 || p->width > 32768) {
        return REDWOOD_ERROR;
    }
    size_t groups = p->width / 32;
    size_t record = p->weight_dtype == REDWOOD_GRP_INT4 ? 18 : 22;
    size_t size = redwood_itemsize(p->output_dtype);
    if (p->outputs > SIZE_MAX / (groups * record) || p->tokens > SIZE_MAX / p->width ||
        (p->tokens && p->outputs > SIZE_MAX / size / p->tokens)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->tokens * p->width;
    inputs[1] = p->outputs * groups * record;
    inputs[2] = p->tokens * sizeof(float);
    outputs[0] = p->tokens * p->outputs * size;
    *scratch = panel_rows(p) * groups * INTERLEAVED_BYTES;
    return REDWOOD_OK;
}

static float weight_scale(const Task *task, size_t block) {
    uint16_t bits;
    memcpy(&bits, task->scales + block * 2, sizeof(bits));
    return redwood_bf16(bits);
}

static PACKED_TARGET __m256i expand_bits(const uint8_t *data, __m128i mask) {
    int32_t word;
    memcpy(&word, data, sizeof(word));
    const __m256i shuffle = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
    );
    __m256i spread = _mm256_shuffle_epi8(_mm256_set1_epi32(word), shuffle);
    __m256i bits = _mm256_broadcastsi128_si256(mask);
    return _mm256_cmpeq_epi8(_mm256_and_si256(spread, bits), bits);
}

static PACKED_TARGET int32_t sum_lanes(__m256i value) {
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

static PACKED_TARGET RedwoodStatus sum_activation(void *opaque, size_t row, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const int8_t *input = task->input + row * task->p->width;
    int16_t *sums = task->activation_sums + row * task->groups;
    size_t lane = row % INTERLEAVED_ROWS;
    const __m256i bytes = _mm256_set1_epi8(1);
    const __m256i words = _mm256_set1_epi16(1);
    size_t g = 0;
    if (task->p->tokens == 1) {
        // Pair adjacent groups by nibble position and sum each group for the zero-point correction.
        int8_t *reordered = (int8_t *)(sums + task->groups);
        for (; g + 8 <= task->groups; g += 8) {
            if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            __m256i pairs[4];
            for (size_t j = 0; j < 4; ++j) {
                const int8_t *in = input + g * 32 + j * 64;
                int8_t *out = reordered + g * 32 + j * 64;
                __m256i a = _mm256_loadu_si256((const __m256i *)in);
                __m256i b = _mm256_loadu_si256((const __m256i *)(in + 32));
                __m256i lo = _mm256_permute2x128_si256(a, b, 0x20);
                __m256i hi = _mm256_permute2x128_si256(a, b, 0x31);
                _mm256_storeu_si256((__m256i *)out, lo);
                _mm256_storeu_si256((__m256i *)(out + 32), hi);
                pairs[j] = _mm256_add_epi16(_mm256_maddubs_epi16(bytes, lo), _mm256_maddubs_epi16(bytes, hi));
            }
            __m256i ab = _mm256_hadd_epi16(pairs[0], pairs[1]);
            __m256i cd = _mm256_hadd_epi16(pairs[2], pairs[3]);
            __m256i sum = _mm256_madd_epi16(_mm256_hadd_epi16(ab, cd), words);
            __m128i lo = _mm256_castsi256_si128(sum);
            __m128i hi = _mm256_extracti128_si256(sum, 1);
            __m128i packed = _mm_packs_epi32(_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi));
            _mm_storeu_si128((__m128i *)(sums + g), packed);
        }
    }
    for (; g < task->groups; ++g) {
        if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        __m256i x = _mm256_loadu_si256((const __m256i *)(input + g * 32));
        __m256i pairs = _mm256_maddubs_epi16(bytes, x);
        int32_t sum = sum_lanes(_mm256_madd_epi16(pairs, words));
        if (task->rows_per_tile == INTERLEAVED_ROWS) {
            // Each VNNI vector holds four consecutive activations from each of 16 rows.
            size_t base = (row - lane) * task->groups + g * INTERLEAVED_ROWS;
            int8_t *panel = (int8_t *)task->activation_sums + base * INTERLEAVED_BYTES;
            for (size_t k = 0; k < 8; ++k) {
                memcpy(panel + (k * INTERLEAVED_ROWS + lane) * 4, input + g * 32 + k * 4, 4);
            }
            int32_t offset = sum * (task->p->weight_dtype == REDWOOD_GRP_INT4 ? 8 : 16);
            memcpy(panel + INTERLEAVED_ROWS * 32 + lane * sizeof(offset), &offset, sizeof(offset));
        } else {
            sums[g] = (int16_t)sum;
        }
    }
    return REDWOOD_OK;
}

// Let one worker own a panel so adjacent rows never bounce between cores.
static RedwoodStatus pack_panel(void *opaque, size_t tile, size_t worker) {
    for (size_t k = 0; k < INTERLEAVED_ROWS; ++k) {
        RedwoodStatus status = sum_activation(opaque, tile * INTERLEAVED_ROWS + k, worker);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

static PACKED_TARGET __m256i unpack_q4_q5(const Block *block) {
    const __m128i mask = _mm_set1_epi8(15);
    __m128i packed = _mm_loadu_si128((const __m128i *)block->values);
    __m256i codes = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), _mm_and_si128(packed, mask));
    if (block->dtype == REDWOOD_GRP_INT5) {
        __m128i bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
        __m256i high = _mm256_and_si256(expand_bits(block->high, bits), _mm256_set1_epi8(16));
        codes = _mm256_or_si256(codes, high);
    }
    return codes;
}

static PACKED_TARGET void packed_centered_dot(
    const Block *block, const int8_t *input, size_t stride, const int16_t *activation_sums,
    size_t groups, size_t rows, int32_t *sums
) {
    int center = block->dtype == REDWOOD_GRP_INT4 ? 8 : 16;
    __m256i weight = unpack_q4_q5(block);
    const __m256i ones = _mm256_set1_epi16(1);
    for (size_t row = 0; row < rows; ++row) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(input + row * stride));
        __m256i pairs = _mm256_maddubs_epi16(weight, x);
        sums[row] = sum_lanes(_mm256_madd_epi16(pairs, ones)) - center * activation_sums[row * groups];
    }
}

static __attribute__((target("avx512f"))) inline void store_rows(
    const Task *task, size_t row, size_t column, __m512 total
) {
    float result[16];
    _mm512_storeu_ps(result, _mm512_div_ps(total, _mm512_loadu_ps(task->activation_scales + row)));
    for (size_t j = 0; j < 16; ++j) {
        redwood_store(task->output, (row + j) * task->p->outputs + column,
                      task->p->output_dtype, (RedwoodValue){.f = result[j]});
    }
}

static __attribute__((target("avx2,avx512f,avx512vnni"))) RedwoodStatus centered_prefill_vnni(
    const Task *task, size_t row, size_t first, size_t end, uint32_t dtype
) {
    enum { n = INTERLEAVED_ROWS / 16 };
    const int8_t *x = (int8_t *)task->activation_sums + row * task->groups * INTERLEAVED_BYTES;
    // Share each activation panel across independent output channels.
    enum { tile = 4 };
    if (dtype == REDWOOD_GRP_INT4) {
        const __m512i mask = _mm512_set1_epi8(15);
        for (; end - first >= tile; first += tile) {
            __m512 total[tile][n] = {{0}};
            for (size_t g = 0; g < task->groups; ++g) {
                if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                    return REDWOOD_CANCELLED;
                }
                const __m512i *panel = (const __m512i *)(x + g * INTERLEAVED_ROWS * INTERLEAVED_BYTES);
                __m512i sums[tile][n] = {{0}};
                for (size_t k = 0; k < 4; ++k) {
                    for (size_t c = 0; c < tile; ++c) {
                        int bits;
                        size_t block = (first + c) * task->groups + g;
                        memcpy(&bits, task->values + block * 16 + k * 4, sizeof(bits));
                        __m512i w = _mm512_set1_epi32(bits);
                        __m512i lo = _mm512_and_si512(w, mask);
                        __m512i hi = _mm512_and_si512(_mm512_srli_epi32(w, 4), mask);
                        for (size_t r = 0; r < n; ++r) {
                            sums[c][r] = _mm512_dpbusd_epi32(sums[c][r], lo, _mm512_loadu_si512(panel + k * n + r));
                            sums[c][r] = _mm512_dpbusd_epi32(sums[c][r], hi, _mm512_loadu_si512(panel + (k + 4) * n + r));
                        }
                    }
                }
                for (size_t c = 0; c < tile; ++c) {
                    __m512 scale = _mm512_set1_ps(weight_scale(task, (first + c) * task->groups + g));
                    for (size_t r = 0; r < n; ++r) {
                        __m512i offset = _mm512_loadu_si512(panel + 8 * n + r);
                        __m512 dot = _mm512_cvtepi32_ps(_mm512_sub_epi32(sums[c][r], offset));
                        total[c][r] = _mm512_add_ps(total[c][r], _mm512_mul_ps(scale, dot));
                    }
                }
            }
            for (size_t c = 0; c < tile; ++c) {
                for (size_t r = 0; r < n; ++r) {
                    store_rows(task, row + r * 16, first + c, total[c][r]);
                }
            }
        }
    }
    for (size_t column = first; column < end; ++column) {
        __m512 total[n] = {0};
        for (size_t g = 0; g < task->groups; ++g) {
            if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t i = column * task->groups + g;
            Block block = {task->values + i * 16, task->high + i * (dtype == REDWOOD_GRP_INT4 ? 0 : 4), dtype};
            __m256i w = unpack_q4_q5(&block);
            const __m512i *panel = (const __m512i *)(x + g * INTERLEAVED_ROWS * INTERLEAVED_BYTES);
            __m512i sums[n] = {0};
            for (size_t k = 0; k < 8; ++k) {
                __m512i weight = _mm512_permutexvar_epi32(_mm512_set1_epi32(k), _mm512_castsi256_si512(w));
                for (size_t r = 0; r < n; ++r) {
                    __m512i values = _mm512_loadu_si512(panel + k * n + r);
                    sums[r] = _mm512_dpbusd_epi32(sums[r], weight, values);
                }
            }
            __m512 scale = _mm512_set1_ps(weight_scale(task, i));
            for (size_t r = 0; r < n; ++r) {
                __m512i offset = _mm512_loadu_si512(panel + 8 * n + r);
                __m512 dot = _mm512_cvtepi32_ps(_mm512_sub_epi32(sums[r], offset));
                total[r] = _mm512_add_ps(total[r], _mm512_mul_ps(scale, dot));
            }
        }
        for (size_t r = 0; r < n; ++r) {
            store_rows(task, row + r * 16, column, total[r]);
        }
    }
    return REDWOOD_OK;
}

static PACKED_TARGET __m256i fifth_bits(__m256i high, __m256i indices) {
    __m128i bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    __m256i mask = _mm256_broadcastsi128_si256(bits);
    __m256i spread = _mm256_shuffle_epi8(high, indices);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(spread, mask), mask), _mm256_set1_epi8(16));
}

static inline __attribute__((always_inline)) PACKED_TARGET RedwoodStatus centered_decode(
    const Task *task, size_t first, size_t end, uint32_t dtype
) {
    const Parameters *p = task->p;
    const int16_t *sums = task->activation_sums;
    const int8_t *x = (const int8_t *)(sums + task->groups);
    for (size_t column = first; column < end; ++column) {
        float total = 0;
        size_t g = 0;
        while (g + 8 <= task->groups) {
            if (task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t limit = task->groups - g > 128 ? g + 128 : task->groups;
            for (; g + 8 <= limit; g += 8) {
                size_t i = column * task->groups + g;
                __m256i pairs[4];
                const __m256i mask = _mm256_set1_epi8(15);
                for (size_t r = 0; r < 4; ++r) {
                    __m256i packed = _mm256_loadu_si256((const __m256i *)(task->values + i * 16 + r * 32));
                    __m256i lo = _mm256_and_si256(packed, mask);
                    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask);
                    if (dtype == REDWOOD_GRP_INT5) {
                        __m256i high = _mm256_broadcastq_epi64(
                            _mm_loadl_epi64((const __m128i *)(task->high + i * 4 + r * 8)));
                        const __m256i indices = _mm256_setr_epi8(
                            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                            4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5);
                        lo = _mm256_or_si256(lo, fifth_bits(high, indices));
                        hi = _mm256_or_si256(hi, fifth_bits(high, _mm256_add_epi8(indices, _mm256_set1_epi8(2))));
                    }
                    const int8_t *a = x + g * 32 + r * 64;
                    __m256i a0 = _mm256_loadu_si256((const __m256i *)a);
                    __m256i a1 = _mm256_loadu_si256((const __m256i *)(a + 32));
                    pairs[r] = _mm256_add_epi16(_mm256_maddubs_epi16(lo, a0), _mm256_maddubs_epi16(hi, a1));
                }
                // Widen after eight products to keep even 31 * -128 exact.
                __m256i ab = _mm256_hadd_epi16(pairs[0], pairs[1]);
                __m256i cd = _mm256_hadd_epi16(pairs[2], pairs[3]);
                __m256i ones = _mm256_set1_epi16(1);
                __m256i raw = _mm256_hadd_epi32(_mm256_madd_epi16(ab, ones), _mm256_madd_epi16(cd, ones));
                __m256i dot = _mm256_permutevar8x32_epi32(raw, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                __m256i sum = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(sums + g)));
                __m256i offset = _mm256_slli_epi32(sum, dtype == REDWOOD_GRP_INT4 ? 3 : 4);
                __m256i scale = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(task->scales + i * 2)));
                __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(scale, 16));
                // Preserve scalar accumulation order across independently scaled groups.
                float products[8];
                _mm256_storeu_ps(products, _mm256_mul_ps(f, _mm256_cvtepi32_ps(_mm256_sub_epi32(dot, offset))));
                for (size_t r = 0; r < 8; ++r) {
                    total += products[r];
                }
            }
        }
        for (; g < task->groups; ++g) {
            if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t i = column * task->groups + g;
            Block block = {task->values + i * 16, task->high + i * (dtype == REDWOOD_GRP_INT4 ? 0 : 4), dtype};
            int32_t dot;
            packed_centered_dot(&block, task->input + g * 32, p->width, sums + g, task->groups, 1, &dot);
            total += (float)dot * weight_scale(task, i);
        }
        RedwoodValue result = {.f = total / task->activation_scales[0]};
        redwood_store(task->output, column, p->output_dtype, result);
    }
    return REDWOOD_OK;
}

static PACKED_TARGET RedwoodStatus project(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *task = opaque;
    const Parameters *p = task->p;
    size_t row = tile / task->column_tiles * task->rows_per_tile;
    size_t first = tile % task->column_tiles * task->columns;
    size_t end = p->outputs - first < task->columns ? p->outputs : first + task->columns;
    if (task->rows_per_tile == INTERLEAVED_ROWS) {
        return centered_prefill_vnni(task, row, first, end, p->weight_dtype);
    }
    if (p->tokens == 1) {
        return p->weight_dtype == REDWOOD_GRP_INT4
            ? centered_decode(task, first, end, REDWOOD_GRP_INT4)
            : centered_decode(task, first, end, REDWOOD_GRP_INT5);
    }
    size_t rows = p->tokens - row < 4 ? p->tokens - row : 4;
    for (size_t column = first; column < end; ++column) {
        float total[4] = {0};
        for (size_t g = 0; g < task->groups; ++g) {
            if ((g & 31) == 0 && task->context->is_cancelled(task->context->cancellation_context)) {
                return REDWOOD_CANCELLED;
            }
            size_t i = column * task->groups + g;
            Block block = {task->values + i * 16, task->high + i * (p->weight_dtype == REDWOOD_GRP_INT4 ? 0 : 4), p->weight_dtype};
            int32_t dot[4];
            packed_centered_dot(&block, task->input + row * p->width + g * 32, p->width,
                                task->activation_sums + row * task->groups + g, task->groups, rows, dot);
            float scale = weight_scale(task, i);
            for (size_t j = 0; j < rows; ++j) {
                total[j] += (float)dot[j] * scale;
            }
        }
        for (size_t j = 0; j < rows; ++j) {
            RedwoodValue result = {.f = total[j] / task->activation_scales[row + j]};
            redwood_store(task->output, (row + j) * p->outputs + column, p->output_dtype, result);
        }
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_packed_quantized_linear_avx512_vnni(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    const Parameters *p = parameters;
    if (context->is_cancelled(context->cancellation_context)) {
        return REDWOOD_CANCELLED;
    }
    if (!p->tokens || !p->outputs) {
        return REDWOOD_OK;
    }
    const RedwoodThreadPool *pool = context->thread_pool;
    if (!pool->worker_count || !scratch || !centered_codes(p->weight_dtype) ||
        !p->width || p->width % 32 || p->width > 32768) {
        return REDWOOD_ERROR;
    }
    size_t groups = p->width / 32;
    size_t blocks = p->outputs * groups;
    const uint8_t *values = inputs[1];
    const uint8_t *scales = values + blocks * 16;
    const uint8_t *high = scales + blocks * 2;
    size_t columns = p->outputs / pool->worker_count / (4 * PACKED_COLUMNS) * PACKED_COLUMNS;
    if (columns < PACKED_COLUMNS) {
        columns = PACKED_COLUMNS;
    }
    size_t tiles = p->outputs / columns + (p->outputs % columns != 0);
    size_t capacity = panel_rows(p);
    size_t itemsize = redwood_itemsize(p->output_dtype);
    for (size_t first = 0; first < p->tokens;) {
        Parameters panel = *p;
        panel.tokens = p->tokens - first < capacity ? p->tokens - first : capacity;
        size_t rows = 4;
        if (panel.tokens >= INTERLEAVED_ROWS) {
            panel.tokens -= panel.tokens % INTERLEAVED_ROWS;
            rows = INTERLEAVED_ROWS;
        }
        Task task = {
            (uint8_t *)outputs[0] + first * p->outputs * itemsize,
            (const int8_t *)inputs[0] + first * p->width,
            values, scales, high, (const float *)inputs[2] + first,
            scratch, &panel, groups, columns, tiles, rows, context,
        };
        RedwoodStatus status = panel.tokens == 1 ? sum_activation(&task, 0, 0)
            : rows == INTERLEAVED_ROWS
                ? pool->run(pool->context, panel.tokens / rows, pack_panel, &task)
                : pool->run(pool->context, panel.tokens, sum_activation, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        size_t jobs = (panel.tokens / rows + (panel.tokens % rows != 0)) * tiles;
        status = jobs == 1 ? project(&task, 0, 0) : pool->run(pool->context, jobs, project, &task);
        if (status != REDWOOD_OK) {
            return status;
        }
        first += panel.tokens;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_packed_quantized_linear_avx512_vnni_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _DTYPE_IDS, _quantized_linear, _storage_shape, _contiguous_strides\n"
           "def bind(context):\n"
           "    weight = context.inputs['weight']\n"
           "    y = context.outputs[0]\n"
           "    if y.strides and y.strides != _contiguous_strides(y.shape):\n"
           "        raise ValueError('requires contiguous output')\n"
           "    if weight.dtype not in {'grp_int4', 'grp_int5'}:\n"
           "        raise ValueError('projection requires grouped Q4 or Q5 weights')\n"
           "    if len(weight.shape) != 2:\n"
           "        raise ValueError('requires matrix weights')\n"
           "    width = weight.shape[1].value\n"
           "    if not width or width % 32 or width > 32768:\n"
           "        raise ValueError('expected aligned width')\n"
           "    if _storage_shape(weight) != weight.shape:\n"
           "        raise ValueError('projection requires a complete packed weight matrix')\n"
           "    params = _quantized_linear(context, weight_dtype=weight.dtype)\n"
           "    if params['tokens'].maximum is not None and params['tokens'].maximum < 32:\n"
           "        raise ValueError('VNNI prefill requires at least one 32-row tile')\n"
           "    return dict(params, weight_dtype=_DTYPE_IDS[weight.dtype])\n"
           "def pattern(x: Tensor, weight: Tensor, scale: Tensor, *, dtype: DType = 'fp32') -> tuple[Tensor, ...]:\n"
           "    return (QuantizedLinear(x, weight, scale, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_packed_quantized_linear_avx512_vnni_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"outputs", "size_t", offsetof(Parameters, outputs), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"output_dtype", "uint32_t", offsetof(Parameters, output_dtype), NULL},
    };
    static const size_t inputs[] = {1, 1, 4}, outputs[] = {1};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1, requirements, NULL, inputs, outputs, 2,
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_packed_quantized_linear_avx512_vnni_capabilities(void) {
    static const RedwoodCapabilities capabilities = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX2 | REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512_VNNI,
    };
    return &capabilities;
}
