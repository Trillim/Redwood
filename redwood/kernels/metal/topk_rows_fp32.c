#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, width, k;
} Parameters;

#if defined(__METAL_VERSION__)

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
    if (!p->width || p->width > 65536 || p->rows > 65536 || !p->k || p->k > 128 || p->k > p->width) {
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
    const RedwoodMetalBinding b[] = {{inputs[0], 0}, {outputs[0], 0}, {outputs[1], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{p->rows * 512, 1, 1}, {512, 1, 1}};
    const char *entry = p->k >= 64 && p->width <= 2048 ? "rank_sorted" : "rank_memory";
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_topk_rows_fp32, entry, b, g);
}

REDWOOD_KERNEL const char *redwood_metal_topk_rows_fp32_rdl(void) {
    return "from redwood.rdl import Tensor, TopK\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(x: Tensor, *, k: int, rank: int) -> tuple[Tensor, ...]:\n"
           "    return TopK(x, k=k, rank=rank)\n"
           "\n"
           "\n"
           "def bind(ctx):\n"
           "    x = ctx.inputs['x']\n"
           "    if (\n"
           "        len(x.shape) != 2\n"
           "        or x.dtype != 'fp32'\n"
           "        or x.strides\n"
           "        and x.strides != _contiguous_strides(x.shape)\n"
           "    ):\n"
           "        raise ValueError('expected contiguous FP32 rows')\n"
           "    if (\n"
           "        x.maximum_shape[0] > 65536\n"
           "        or not x.maximum_shape[1]\n"
           "        or x.maximum_shape[1] > 65536\n"
           "        or ctx.outputs[1].dtype != 'int64'\n"
           "    ):\n"
           "        raise ValueError('row too long or invalid indices')\n"
           "    if ctx.outputs[0].shape[-1].value not in range(1, 129):\n"
           "        raise ValueError('supports k from 1 to 128')\n"
           "    return dict(rows=x.shape[0], width=x.shape[1], k=ctx.outputs[0].shape[-1])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_topk_rows_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
    };
    static const size_t inputs[] = {4}, outputs[] = {4, 8};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 3, fields, 1, 2, requirements, NULL, inputs, outputs, 1};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_topk_rows_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
