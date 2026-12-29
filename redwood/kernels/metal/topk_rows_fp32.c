#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, width, k, normalize;
} Parameters;

#if defined(__METAL_VERSION__)

template<uint count>
kernel void rank_routes(device const float *x [[buffer(0)]], device float *values [[buffer(1)]],
                        device long *indices [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // One SIMD group keeps the entire row in registers. Only the winning lane updates its candidates.
    float scores[count];
    uint valid = 0, nan = 0;
    x += row * p.width;
    values += row * p.k;
    indices += row * p.k;
    for (uint j = 0; j < count; ++j) {
        uint i = lane + 32 * j;
        scores[j] = i < p.width ? x[i] : -INFINITY;
        if (i < p.width) valid |= 1u << j;
        if ((as_type<uint>(scores[j]) & 0x7fffffffu) > 0x7f800000u) nan |= 1u << j;
    }
    bool ordered = !simd_any(nan != 0);
    float score_out = -INFINITY;
    for (uint t = 0; t < p.k; ++t) {
        // The suffix following the last remaining NaN ranks first, then that NaN.
        uint lower = 0;
        if (!ordered) {
            uint mask = nan & valid;
            lower = simd_max(mask ? lane + 32 * (31 - clz(mask)) + 1 : 0u);
        }
        float best = -INFINITY;
        uint idx = UINT_MAX;
        for (uint j = 0; j < count; ++j) {
            uint i = lane + 32 * j;
            if ((valid & (1u << j)) && i >= lower && (scores[j] > best || idx == UINT_MAX)) {
                best = scores[j];
                idx = i;
            }
        }
        float score = simd_max(best);
        uint winner = simd_min(best == score ? idx : UINT_MAX);
        if (winner == UINT_MAX) winner = lower - 1;
        if (lane == winner % 32) valid &= ~(1u << (winner / 32));
        if (lane == t) {
            score_out = x[winner];
            indices[t] = winner;
        }
    }
    if (p.normalize) {
        float maximum = simd_max(score_out);
        if (!ordered) {
            // Nonfinite rows follow the scalar maximum's order.
            bool reset = true;
            for (uint i = 0; i < p.k; ++i) {
                float next = simd_shuffle(score_out, i);
                bool isnan = (as_type<uint>(next) & 0x7fffffffu) > 0x7f800000u;
                if (reset || isnan || next > maximum) maximum = next;
                reset = isnan;
            }
        }
        if (as_type<uint>(maximum) == 0xff800000u) maximum = 0;
        float numerator = lane < p.k ? precise::exp(score_out - maximum) : 0;
        float sum = simd_sum(numerator);
        score_out = numerator / (sum > 0 ? sum : 1);
    }
    if (lane < p.k) values[lane] = score_out;
}

template [[host_name("rank_short")]] kernel decltype(rank_routes<8>) rank_routes<8>;
template [[host_name("rank_medium")]] kernel decltype(rank_routes<16>) rank_routes<16>;

template<bool sorting>
kernel void rank_memory(device const float *x [[buffer(0)]], device float *values [[buffer(1)]],
                        device long *indices [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[sorting ? 2048 : 16];
    threadgroup uint ids[sorting ? 2048 : 16];
    // A NaN resets the ordered Argmax scan. Rank each following run before its predecessors.
    uint has_nan = 0;
    for (uint i = tid; i < p.width; i += 512) {
        has_nan |= (as_type<uint>(x[row * p.width + i]) & 0x7fffffffu) > 0x7f800000u;
    }
    uint any_nan = simd_max(has_nan);
    if (!lane) {
        ids[sg] = any_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    any_nan = simd_max(lane < 16 ? ids[lane] : 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any_nan) {
        if (!tid) {
            uint run = 0;
            for (uint i = 0; i < p.width; ++i) {
                float v = x[row * p.width + i];
                bool nan = (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
                uint j = nan ? 0 : run;
                while (j && v > values[row * p.k + j - 1]) {
                    --j;
                }
                if (j == p.k) {
                    continue;
                }
                for (uint t = min(i, uint(p.k) - 1); t > j; --t) {
                    values[row * p.k + t] = values[row * p.k + t - 1];
                    indices[row * p.k + t] = indices[row * p.k + t - 1];
                }
                values[row * p.k + j] = v;
                indices[row * p.k + j] = i;
                run = nan ? 0 : min(run + 1, uint(p.k));
            }
        }
        return;
    }
    if (sorting) {
        // Bitonic sort all candidates in shared memory. Prefer lower indices on ties.
        uint n = 1u << (32 - clz(uint(p.width - 1)));
        for (uint i = tid; i < n; i += 512) {
            scores[i] = i < p.width ? x[row * p.width + i] : -INFINITY;
            ids[i] = i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint span = 2; span <= n; span *= 2) {
            for (uint step = span / 2; step; step /= 2) {
                for (uint pair = tid; pair < n / 2; pair += 512) {
                    uint a = pair + (pair & ~(step - 1)), b = a + step;
                    float va = scores[a], vb = scores[b];
                    uint ia = ids[a], ib = ids[b];
                    bool first = va > vb || (va == vb && ia < ib);
                    if (first == bool(a & span)) {
                        scores[a] = vb;
                        scores[b] = va;
                        ids[a] = ib;
                        ids[b] = ia;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (tid < p.k) {
            values[row * p.k + tid] = scores[tid];
            indices[row * p.k + tid] = ids[tid];
        }
        return;
    }
    // Keep one candidate per lane. Only the winning lane needs to rescan.
    uint4 used = 0;
    float best = -INFINITY, second = -INFINITY;
    uint next = UINT_MAX;
    uint idx = UINT_MAX, winner = UINT_MAX;
    for (uint t = 0; t < p.k; t++) {
        if (t && idx == winner && next != UINT_MAX) {
            best = second;
            idx = next;
            next = UINT_MAX;
            second = -INFINITY;
        } else if (!t || idx == winner) {
            best = -INFINITY;
            idx = UINT_MAX;
            for (uint i = tid; i < p.width; i += 512) {
                float v = x[row * uint(p.width) + i];
                if (used[i >> 14] & (1u << ((i >> 9) & 31))) {
                    continue;
                }
                if (v > best || (v == best && i < idx)) {
                    second = best;
                    next = idx;
                    best = v;
                    idx = i;
                } else if (v > second || (v == second && i < next)) {
                    second = v;
                    next = i;
                }
            }
        }
        float s = simd_max(best);
        uint j = simd_min(best == s ? idx : UINT_MAX);
        if (!lane) {
            scores[sg] = s;
            ids[sg] = j;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v = lane < 16 ? scores[lane] : -INFINITY;
        uint id = lane < 16 ? ids[lane] : UINT_MAX;
        float high = simd_max(v);
        winner = simd_min(v == high ? id : UINT_MAX);
        if (winner != UINT_MAX && idx == winner) {
            used[idx >> 14] |= 1u << ((idx >> 9) & 31);
        }
        if (!tid) {
            values[row * p.k + t] = high;
            indices[row * p.k + t] = winner;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("rank_memory")]] kernel decltype(rank_memory<false>) rank_memory<false>;
template [[host_name("rank_sorted")]] kernel decltype(rank_memory<true>) rank_memory<true>;

#else

REDWOOD_METAL_LIBRARY(redwood_metal_topk_rows_fp32);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (p->normalize > 1 || (p->normalize && (p->width > 512 || p->k > 32)) ||
        !p->width || p->width > 65536 || p->rows > 65536 || !p->k || p->k > 128 || p->k > p->width) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->width * 4;
    outputs[0] = p->rows * p->k * 4;
    outputs[1] = p->rows * p->k * 8;
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_topk_rows_fp32(void *const *outputs, const void *const *inputs,
                                                          void *scratch, const void *parameters,
                                                          const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    (void)scratch;
    if (!p->rows) return REDWOOD_OK;
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}};
    if (p->width <= 512 && p->k <= 32) {
        const RedwoodMetalGrid g = {{p->rows * 32, 1, 1}, {32, 1, 1}};
        const char *entry = p->width <= 256 ? "rank_short" : "rank_medium";
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_topk_rows_fp32, entry, b, g);
    }
    const RedwoodMetalGrid g = {{p->rows * 512, 1, 1}, {512, 1, 1}};
    const char *entry = p->k >= 64 && p->width <= 2048 ? "rank_sorted" : "rank_memory";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_topk_rows_fp32, entry, b, g);
}

REDWOOD_KERNEL const char *redwood_metal_topk_rows_fp32_rdl(void) {
    return "from redwood.rdl import Construct, Softmax, Tensor, TopK\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    return TopK(x, k=k, rank=rank)\n"
           "\n"
           "\n"
           "@Construct\n"
           "def route(logits: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    scores, indices = TopK(logits, k=k, rank=rank)\n"
           "    return Softmax(scores), indices\n"
           "def routing(logits: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    return route(logits, k=k, rank=rank)\n"
           "pattern_variants = {routing: ('logits',)}\n"
           "def bind(ctx):\n"
           "    normalize = 'logits' in ctx.inputs\n"
           "    x = ctx.inputs['logits' if normalize else 'x']\n"
           "    if (\n"
           "        len(x.shape) != 2\n"
           "        or x.dtype != 'fp32'\n"
           "        or ctx.outputs[0].dtype != 'fp32'\n"
           "        or any(t.strides and t.strides != _contiguous_strides(t.shape) for t in (x, *ctx.outputs))\n"
           "    ):\n"
           "        raise ValueError('expected contiguous FP32 rows')\n"
           "    if (\n"
           "        x.maximum_shape[0] is None\n"
           "        or x.maximum_shape[0] > 65536\n"
           "        or not x.maximum_shape[1]\n"
           "        or x.maximum_shape[1] > 65536\n"
           "        or ctx.outputs[1].dtype != 'int64'\n"
           "    ):\n"
           "        raise ValueError('row too long or invalid indices')\n"
           "    if ctx.outputs[0].shape[-1].value not in range(1, min(128, x.maximum_shape[1]) + 1):\n"
           "        raise ValueError('requires k from 1 to min(128, width)')\n"
           "    k = ctx.outputs[0].shape[-1]\n"
           "    if normalize and (x.maximum_shape[1] > 512 or k.value > 32):\n"
           "        raise ValueError('routing requires up to 512 candidates and 32 winners')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], k=k, normalize=int(normalize))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_topk_rows_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"normalize", "size_t", offsetof(Parameters, normalize), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4, 8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 4, fields, 1, 2, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_topk_rows_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
