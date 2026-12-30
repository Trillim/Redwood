#include "common.h"
#include <immintrin.h>

#define SIMD __attribute__((target("avx512f,avx512bw,fma")))

enum { LINEAR, BIAS, FFN };
enum { UP, GATE, OUTPUT };
enum { MR = 12, NR = 32, MC = 384, KC = 256, LANES = 32 };

typedef struct {
    size_t rows, width, columns;
    uint32_t weight_dtype, operation, input_dtype;
} Parameters;

typedef struct {
    float weights[KC * NR], sums[MC * NR];
} Workspace;

typedef struct {
    const RedwoodKernelContext *context;
    const void *input;
    const uint8_t *weights;
    const uint8_t *bias;
    float *hidden, *packed;
    uint16_t *output;
    Workspace *workspace;
    size_t rows, width, columns, lanes;
    bool q4, fp32;
    int stage;
} Task;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    const size_t m = p->rows, n = p->columns, k = p->width;
    if (p->input_dtype != REDWOOD_BF16 && p->input_dtype != REDWOOD_FP32) return REDWOOD_ERROR;
    const size_t element = p->input_dtype == REDWOOD_FP32 ? sizeof(float) : sizeof(uint16_t);
    if (p->operation > FFN || (p->weight_dtype != REDWOOD_GRP_INT4 && p->weight_dtype != REDWOOD_GRP_INT8) ||
        !k || k > 65536 || k % 32 || !n || n > 65536 || n % NR ||
        n > SIZE_MAX / k || m > SIZE_MAX / k / element || m > SIZE_MAX / n / sizeof(uint16_t)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = m * k * element;
    if (!redwood_packed_payload_size(n, k, p->weight_dtype, &inputs[1])) return REDWOOD_ERROR;
    inputs[2] = inputs[3] = inputs[0];
    outputs[0] = m * n * sizeof(uint16_t);
    *scratch = 0;
    if (p->operation == BIAS) inputs[2] = n * sizeof(float);
    if (p->operation == FFN) {
        inputs[2] = inputs[1];
        if (!redwood_packed_payload_size(k, n, p->weight_dtype, &inputs[3])) return REDWOOD_ERROR;
        *scratch = (m < MC ? m : MC) * n * sizeof(float);
        outputs[0] = m * k * sizeof(uint16_t);
    }
    if (m >= MR) {
        size_t width = p->operation == FFN && n > k ? n : k;
        size_t rows = m < MC ? (m + MR - 1) / MR * MR : MC;
        *scratch += rows * width * sizeof(float) + LANES * sizeof(Workspace);
    }
    return REDWOOD_OK;
}

static bool stopped(const Task *task) {
    return task->context->is_cancelled(task->context->cancellation_context);
}

static inline float scale(const Task *t, size_t group) {
    uint16_t bits;
    memcpy(&bits, t->weights + t->width * t->columns / (t->q4 ? 2 : 1) + group * 2, 2);
    return redwood_bf16(bits);
}

static inline void store(const Task *t, size_t row, size_t col, float value) {
    size_t index = row * t->columns + col;
    if (t->stage == OUTPUT) {
        if (t->bias) {
            float bias;
            memcpy(&bias, t->bias + col * sizeof(float), sizeof(float));
            value += bias;
        }
        t->output[index] = redwood_to_bf16(value);
    } else if (t->stage == UP) {
        t->hidden[index] = value;
    } else {
        float e = expf(-fabsf(value));
        t->hidden[index] *= value * ((value >= 0.0f ? 1.0f : e) / (1.0f + e));
    }
}

SIMD static inline __m512 load(const Task *t, size_t index) {
    if (t->fp32) return _mm512_loadu_ps((const uint8_t *)t->input + index * sizeof(float));
    __m256i bits = _mm256_loadu_si256((const __m256i *)((const uint16_t *)t->input + index));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}

SIMD static RedwoodStatus direct(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t row = tile / (t->columns / NR);
    size_t first = tile % (t->columns / NR) * NR;
    size_t bytes = t->q4 ? 16 : 32;
    for (size_t col = first; col < first + NR; col += 4) {
        __m512 sum[4] = {0};
        for (size_t d = 0; d < t->width; d += 32) {
            if (!(d % 2048) && stopped(t)) return REDWOOD_CANCELLED;
            __m512 x = load(t, row * t->width + d), y = load(t, row * t->width + d + 16);
            for (size_t j = 0; j < 4; ++j) {
                size_t g = ((col + j) * t->width + d) / 32;
                const uint8_t *w = t->weights + g * bytes;
                __m128i raw = _mm_loadu_si128((const __m128i *)w);
                __m512i lo, hi;
                if (t->q4) {
                    __m512i u = _mm512_cvtepu8_epi32(raw);
                    lo = _mm512_sub_epi32(_mm512_and_si512(u, _mm512_set1_epi32(15)), _mm512_set1_epi32(8));
                    hi = _mm512_sub_epi32(_mm512_srli_epi32(u, 4), _mm512_set1_epi32(8));
                } else {
                    lo = _mm512_cvtepi8_epi32(raw);
                    hi = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(w + 16)));
                }
                __m512 dot = _mm512_mul_ps(x, _mm512_cvtepi32_ps(lo));
                dot = _mm512_fmadd_ps(y, _mm512_cvtepi32_ps(hi), dot);
                sum[j] = _mm512_fmadd_ps(dot, _mm512_set1_ps(scale(t, g)), sum[j]);
            }
        }
        for (size_t j = 0; j < 4; ++j) store(t, row, col + j, _mm512_reduce_add_ps(sum[j]));
    }
    return REDWOOD_OK;
}

// Interleave MR input rows so broadcasts in the product read consecutive floats.
SIMD static RedwoodStatus pack_input(void *opaque, size_t tile, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    size_t first = tile * MR;
    float *dst = t->packed + first * t->width;
    for (size_t k = 0; k < t->width; k += 16) {
        if (!(k % 512) && stopped(t)) return REDWOOD_CANCELLED;
        float block[MR][16];
        for (size_t i = 0; i < MR; ++i) {
            __m512 value = first + i < t->rows ? load(t, (first + i) * t->width + k) : _mm512_setzero_ps();
            _mm512_storeu_ps(block[i], value);
        }
        for (size_t j = 0; j < 16; ++j) {
            for (size_t i = 0; i < MR; ++i) dst[(k + j) * MR + i] = block[i][j];
        }
    }
    return REDWOOD_OK;
}

// Gather four bytes from 16 output channels, then unpack directly into the transposed panel.
SIMD static void pack_weights(const Task *t, size_t col, size_t d, size_t k, float *panel) {
    const size_t bytes = t->q4 ? 16 : 32;
    const __m512i stride = _mm512_mullo_epi32(
        _mm512_set1_epi32((int)(t->width / 32 * bytes)),
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    for (size_t offset = 0; offset < NR; offset += 16) {
        for (size_t start = 0; start < k; start += 32) {
            size_t group = ((col + offset) * t->width + d + start) / 32;
            float scales[16];
            for (size_t i = 0; i < 16; ++i) scales[i] = scale(t, group + i * (t->width / 32));
            __m512 s = _mm512_loadu_ps(scales);
            for (size_t j = 0; j < bytes; j += 4) {
                __m512i v = _mm512_i32gather_epi32(stride, t->weights + group * bytes + j, 1);
                for (size_t b = 0; b < 4; ++b) {
                    float *dst = panel + (start + j + b) * NR + offset;
                    if (t->q4) {
                        __m512i lo = _mm512_and_si512(v, _mm512_set1_epi32(15));
                        __m512i hi = _mm512_and_si512(_mm512_srli_epi32(v, 4), _mm512_set1_epi32(15));
                        lo = _mm512_sub_epi32(lo, _mm512_set1_epi32(8));
                        hi = _mm512_sub_epi32(hi, _mm512_set1_epi32(8));
                        _mm512_storeu_ps(dst, _mm512_mul_ps(s, _mm512_cvtepi32_ps(lo)));
                        _mm512_storeu_ps(dst + 16 * NR, _mm512_mul_ps(s, _mm512_cvtepi32_ps(hi)));
                    } else {
                        __m512i code = _mm512_srai_epi32(_mm512_slli_epi32(v, 24), 24);
                        _mm512_storeu_ps(dst, _mm512_mul_ps(s, _mm512_cvtepi32_ps(code)));
                    }
                    v = _mm512_srli_epi32(v, 8);
                }
            }
        }
    }
}

SIMD static inline void product(const float *a, const float *b, float *c, size_t k, bool first) {
    __m512 left[MR], right[MR];
    for (int i = 0; i < MR; ++i) {
        left[i] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(c + i * NR);
        right[i] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(c + i * NR + 16);
    }
    for (size_t d = 0; d < k; ++d) {
        __m512 w0 = _mm512_loadu_ps(b + d * NR);
        __m512 w1 = _mm512_loadu_ps(b + d * NR + 16);
#pragma GCC unroll 12
        for (int i = 0; i < MR; ++i) {
            __m512 x = _mm512_set1_ps(a[d * MR + i]);
            left[i] = _mm512_fmadd_ps(x, w0, left[i]);
            right[i] = _mm512_fmadd_ps(x, w1, right[i]);
        }
    }
    for (int i = 0; i < MR; ++i) {
        _mm512_storeu_ps(c + i * NR, left[i]);
        _mm512_storeu_ps(c + i * NR + 16, right[i]);
    }
}

SIMD static RedwoodStatus project(void *opaque, size_t lane, size_t worker) {
    (void)worker;
    const Task *t = opaque;
    Workspace *ws = t->workspace + lane;
    for (size_t col = lane * NR; col < t->columns; col += t->lanes * NR) {
        for (size_t d = 0; d < t->width; d += KC) {
            if (stopped(t)) return REDWOOD_CANCELLED;
            size_t k = t->width - d < KC ? t->width - d : KC;
            pack_weights(t, col, d, k, ws->weights);
            for (size_t row = 0; row < t->rows; row += MR) {
                if (stopped(t)) return REDWOOD_CANCELLED;
                product(t->packed + row * t->width + d * MR, ws->weights, ws->sums + row * NR, k, d == 0);
            }
        }
        for (size_t i = 0; i < t->rows; ++i) {
            for (size_t j = 0; j < NR; ++j) store(t, i, col + j, ws->sums[i * NR + j]);
        }
    }
    return REDWOOD_OK;
}

static RedwoodStatus run(Task *t, const void *weights, int stage) {
    const RedwoodThreadPool *pool = t->context->thread_pool;
    t->weights = weights;
    t->stage = stage;
    if (t->rows < MR) {
        return pool->run(pool->context, t->rows * (t->columns / NR), direct, t);
    }
    if (stage != GATE) {
        RedwoodStatus status = pool->run(pool->context, (t->rows + MR - 1) / MR, pack_input, t);
        if (status != REDWOOD_OK) return status;
    }
    t->lanes = t->columns / NR < LANES ? t->columns / NR : LANES;
    return pool->run(pool->context, t->lanes, project, t);
}

REDWOOD_KERNEL RedwoodStatus redwood_x86_grouped_projection_avx512(
    void *const *outputs, const void *const *inputs, void *scratch, const void *parameters,
    const RedwoodKernelContext *context
) {
    if (context->is_cancelled(context->cancellation_context)) return REDWOOD_CANCELLED;
    const Parameters *p = parameters;
    size_t sizes[4], bytes, space;
    RedwoodStatus status = requirements(p, sizes, &bytes, &space);
    if (status != REDWOOD_OK || !bytes) return status;
    if (space && !scratch) return REDWOOD_ERROR;
    Workspace *workspace = p->rows < MR ? NULL : scratch;
    float *hidden = workspace ? (float *)(workspace + LANES) : scratch;
    float *packed = hidden;
    if (p->operation == FFN) packed += (p->rows < MC ? p->rows : MC) * p->columns;
    const size_t stride = sizes[0] / p->rows;
    for (size_t row = 0; row < p->rows; row += MC) {
        Task t = {
            .context = context, .input = (const uint8_t *)inputs[0] + row * stride,
            .fp32 = p->input_dtype == REDWOOD_FP32,
            .bias = p->operation == BIAS ? inputs[2] : NULL,
            .hidden = hidden, .packed = packed, .workspace = workspace,
            .rows = p->rows - row < MC ? p->rows - row : MC,
            .columns = p->columns, .width = p->width, .q4 = p->weight_dtype == REDWOOD_GRP_INT4,
        };
        if (p->operation == FFN) {
            status = run(&t, inputs[1], UP);
            if (status != REDWOOD_OK) return status;
            status = run(&t, inputs[2], GATE);
            if (status != REDWOOD_OK) return status;
            t.input = hidden;
            t.fp32 = true;
            t.width = p->columns;
            t.columns = p->width;
        }
        t.output = (uint16_t *)outputs[0] + row * t.columns;
        status = run(&t, inputs[p->operation == FFN ? 3 : 1], OUTPUT);
        if (status != REDWOOD_OK) return status;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL const char *redwood_x86_grouped_projection_avx512_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides, _DTYPE_IDS, _product, _storage_shape\n"
           "physical_inputs = ('x', 'up', 'gate', 'down')\n"
           "def pattern(x: Tensor, up: Tensor, down: Tensor, gate: Tensor, *, activation, "
           "up_bias=None, gate_bias=None, down_bias=None, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    if activation is not Silu or dtype != 'bf16' or any(b is not None for b in (up_bias, gate_bias, down_bias)):\n"
           "        raise ValueError('requires an unbiased BF16 SwiGLU cast')\n"
           "    return (Cast(FFN(x, up=up, gate=gate, down=down), 'bf16'),)\n"
           "def linear(x: Tensor, weight: Tensor, *, bias, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    if bias is not None or dtype != 'bf16':\n"
           "        raise ValueError('requires unbiased BF16 projection')\n"
           "    return (Cast(Linear(x, weight), 'bf16'),)\n"
           "def biased(x: Tensor, weight: Tensor, bias: Tensor, *, dtype: DType = 'bf16') -> tuple[Tensor, ...]:\n"
           "    if dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 projection')\n"
           "    return (Cast(Linear(x, weight, bias=bias), 'bf16'),)\n"
           "pattern_variants = {linear: ('x', 'weight', 'x', 'x'), biased: ('x', 'weight', 'bias', 'x')}\n"
           "def bind(c):\n"
           "    x = c.inputs['x']\n"
           "    y = c.outputs[0]\n"
           "    ffn = 'up' in c.inputs\n"
           "    w = c.inputs['up' if ffn else 'weight']\n"
           "    if not x.shape or x.dtype not in ('bf16', 'fp32') or y.dtype != 'bf16':\n"
           "        raise ValueError('requires BF16 or FP32 input and BF16 output')\n"
           "    for t in (*c.inputs.values(), y):\n"
           "        if t.strides and t.strides != _contiguous_strides(t.shape):\n"
           "            raise ValueError('requires contiguous operands')\n"
           "    if w.dtype not in ('grp_int4', 'grp_int8') or len(w.shape) != 2 or _storage_shape(w) != w.shape:\n"
           "        raise ValueError('requires a complete grouped Q4 or Q8 matrix')\n"
           "    n, k = w.shape\n"
           "    if any(not d.value or d.value > 65536 or d.value % 32 for d in (n, k)):\n"
           "        raise ValueError('requires fixed widths aligned to 32')\n"
           "    if x.shape[-1] != k or y.shape != (x.shape if ffn else (*x.shape[:-1], n)):\n"
           "        raise ValueError('incompatible projection shape')\n"
           "    if ffn:\n"
           "        for v, shape in ((c.inputs['gate'], (n, k)), (c.inputs['down'], (k, n))):\n"
           "            if v.dtype != w.dtype or v.shape != shape or _storage_shape(v) != shape:\n"
           "                raise ValueError('requires compatible gated projection matrices')\n"
           "    bias = c.inputs.get('bias')\n"
           "    if bias is not None and (bias.dtype != 'fp32' or bias.shape != (n,)):\n"
           "        raise ValueError('requires one FP32 bias per channel')\n"
           "    return dict(rows=_product(x.shape[:-1]), width=k, columns=n, weight_dtype=_DTYPE_IDS[w.dtype],\n"
           "                operation=2 if ffn else int(bias is not None), input_dtype=_DTYPE_IDS[x.dtype])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_x86_grouped_projection_avx512_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"weight_dtype", "uint32_t", offsetof(Parameters, weight_dtype), NULL},
        {"operation", "uint32_t", offsetof(Parameters, operation), NULL},
        {"input_dtype", "uint32_t", offsetof(Parameters, input_dtype), NULL},
    };
    static const size_t inputs[] = {2, 1, 1, 1}, outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields,
        4, 1, requirements, NULL, inputs, outputs, REDWOOD_ALIGNOF(float)
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_x86_grouped_projection_avx512_capabilities(void) {
    static const RedwoodCapabilities caps = {
        REDWOOD_KERNEL_ABI_VERSION,
        REDWOOD_CAP_X86_AVX512F | REDWOOD_CAP_X86_AVX512BW | REDWOOD_CAP_X86_FMA | REDWOOD_CAP_LIBM
    };
    return &caps;
}
