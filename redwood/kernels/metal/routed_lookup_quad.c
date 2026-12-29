#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t tokens, routes, experts, rows, k, shared, ternary, int8;
} Parameters;

enum { TILE = 4 };

#if defined(__METAL_VERSION__)

// Shifting a pair of bits into the high bits of a half maps 01, 00, 11, 10
// to 2, 0, -2, -0. The table check in bind covers both zero codes.
static half4 levels(uint bits) {
    uint even = (bits << 14) & 0xc000c000;
    uint odd = (bits << 6) & 0xc000c000;
    return half4(as_type<half2>(even), as_type<half2>(odd)).xzyw * -0.5h;
}

kernel void project(
    device const uchar *input [[buffer(0)]],
    device const long *indices [[buffer(1)]],
    device const packed_uchar4 *codes [[buffer(2)]],
    device const half *scales [[buffer(3)]],
    device const packed_float4 *values [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant Parameters &p [[buffer(6)]],
    device atomic_uint *error [[buffer(7)]],
    uint2 id [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    size_t item = id.y, row = id.x / 32 * TILE;
    size_t expert = size_t(indices[item]);
    if (expert >= p.experts) {
        if (!id.x) atomic_store_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    size_t groups = p.k / 16;
    size_t base = (expert * p.rows + row) * groups;
    size_t offset = (p.shared ? item / p.routes : item) * (p.k / 4);
    float4 sums(0);
    if (p.int8 && p.ternary) {
        // Each 16-term ternary dot is an integer in [-2048, 2048], exact in half.
        for (size_t i = lane; i < groups; i += 32) {
            device const packed_char4 *x = reinterpret_cast<device const packed_char4 *>(input) + offset + i * 4;
            half4 a = half4(char4(x[0])), b = half4(char4(x[1]));
            half4 c = half4(char4(x[2])), d = half4(char4(x[3]));
            half4 v0(a.x, b.x, c.x, d.x), v1(a.y, b.y, c.y, d.y);
            half4 v2(a.z, b.z, c.z, d.z), v3(a.w, b.w, c.w, d.w);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < TILE; ++j) {
                size_t index = base + min(size_t(j), p.rows - row - 1) * groups + i;
                uint word = as_type<uint>(uchar4(codes[index])) ^ 0x55555555;
                half4 total = v0 * levels(word) + v1 * levels(word >> 2)
                            + v2 * levels(word >> 4) + v3 * levels(word >> 6);
                sums[j] += float(dot(total, half4(1))) * float(scales[index]);
            }
        }
    } else {
        for (size_t i = lane; i < groups; i += 32) {
            float4 a, b, c, d;
            size_t first = offset + i * 4;
            if (p.int8) {
                device const packed_char4 *x = reinterpret_cast<device const packed_char4 *>(input) + first;
                a = float4(x[0]);
                b = float4(x[1]);
                c = float4(x[2]);
                d = float4(x[3]);
            } else {
                device const packed_ushort4 *x = reinterpret_cast<device const packed_ushort4 *>(input) + first;
                a = as_type<float4>(uint4(x[0]) << 16);
                b = as_type<float4>(uint4(x[1]) << 16);
                c = as_type<float4>(uint4(x[2]) << 16);
                d = as_type<float4>(uint4(x[3]) << 16);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < TILE; ++j) {
                size_t index = base + min(size_t(j), p.rows - row - 1) * groups + i;
                uchar4 ids = codes[index];
                float sum;
                if (p.ternary) {
                    uint word = as_type<uint>(ids) ^ 0x55555555;
                    float4 total = 0;
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 4; ++h) {
                        total += float4(a[h], b[h], c[h], d[h]) * float4(levels(word >> (h * 2)));
                    }
                    sum = dot(total, float4(1));
                } else {
                    sum = dot(a, float4(values[ids.x])) + dot(b, float4(values[ids.y]))
                        + dot(c, float4(values[ids.z])) + dot(d, float4(values[ids.w]));
                }
                sums[j] += sum * float(scales[index]);
            }
        }
    }
    float4 reduced = simd_sum(sums);
    if (!lane) {
        for (uint j = 0; j < TILE && row + j < p.rows; ++j) out[item * p.rows + row + j] = reduced[j];
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_routed_lookup_quad);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->k || p->k % 16 || !p->experts || !p->rows ||
        p->experts > SIZE_MAX / p->rows / p->k || p->shared > 1 || p->ternary > 1 || p->int8 > 1 ||
        (p->routes && p->tokens > SIZE_MAX / p->routes)) {
        return REDWOOD_ERROR;
    }
    size_t items = p->tokens * p->routes;
    if (p->rows > UINT32_MAX / 32 || items > UINT32_MAX) return REDWOOD_ERROR;
    size_t bank = p->experts * p->rows;
    size_t vectors = p->shared && items ? p->tokens : items;
    size_t bytes = p->int8 ? sizeof(int8_t) : sizeof(uint16_t);
    if (items > SIZE_MAX / sizeof(int64_t) || vectors > SIZE_MAX / p->k / bytes ||
        items > SIZE_MAX / p->rows / sizeof(float)) {
        return REDWOOD_ERROR;
    }
    inputs[0] = vectors * p->k * bytes;
    inputs[1] = items * sizeof(int64_t);
    inputs[2] = bank * (p->k / 4);
    inputs[3] = bank * (p->k / 16) * sizeof(uint16_t);
    inputs[4] = 256 * 4 * sizeof(float);
    outputs[0] = items * p->rows * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_routed_lookup_quad(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->tokens || !p->routes) return REDWOOD_OK;
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {inputs[3], 0}, {inputs[4], 0},
        {outputs[0], 0}, {p, sizeof(*p)}, {NULL, 0}
    };
    size_t tiles = (p->rows + TILE - 1) / TILE;
    const RedwoodMetalGrid grid = {{tiles * 32, p->tokens * p->routes, 1}, {64, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_routed_lookup_quad, "project", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_routed_lookup_quad_rdl(void) {
    return "import numpy as np\n"
           "from redwood.rdl import RoutedLookup, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('x', 'indices', 'codes', 'scales', 'values')\n"
           "def pattern(x: Tensor, indices: Tensor, codes: Tensor, scales: Tensor,\n"
           "            values: Tensor) -> tuple[Tensor, ...]:\n"
           "    return (RoutedLookup(x, indices, codes, scales, values),)\n"
           "def bind(c):\n"
           "    inputs = tuple(c.inputs[name] for name in physical_inputs)\n"
           "    x, indices, codes, scales, values = inputs\n"
           "    out = c.outputs[0]\n"
           "    if x.dtype not in ('bf16', 'int8') or tuple(v.dtype for v in inputs[1:]) != ('int64', 'uint8', 'fp16', 'fp32') or out.dtype != 'fp32':\n"
           "        raise ValueError('expected BF16 or INT8 activations, int64 routes, byte codes, FP16 scales and FP32 table and result')\n"
           "    if tuple(len(v.shape) for v in inputs) != (4, 3, 3, 3, 2):\n"
           "        raise ValueError('expected routed vectors, expert banks and lookup tables')\n"
           "    if any(v.strides and v.strides != _contiguous_strides(v.shape) for v in (*inputs, out)):\n"
           "        raise ValueError('routed lookup requires contiguous tensors')\n"
           "    tokens, routes, one = indices.shape\n"
           "    if one.value != 1 or x.shape[0] != tokens or x.shape[2].value != 1:\n"
           "        raise ValueError('expected one index and one activation vector per route')\n"
           "    if x.shape[1].value != 1 and x.shape[1] != routes:\n"
           "        raise ValueError('expected shared or per-route activations')\n"
           "    experts, rows, width = codes.shape\n"
           "    k = x.shape[3].value\n"
           "    if tuple(d.value for d in values.shape) != (256, 4):\n"
           "        raise ValueError('expected four values per code')\n"
           "    if not k or k % 16 or width.value != k // 4:\n"
           "        raise ValueError('expected group-aligned packed rows')\n"
           "    if scales.shape[:2] != codes.shape[:2] or scales.shape[2].value != k // 16:\n"
           "        raise ValueError('expected one scale per 16 weights')\n"
           "    if not rows.value or not experts.value or out.shape != (tokens, routes, one, rows):\n"
           "        raise ValueError('expected fixed expert matrices and a routed result')\n"
           "    producer = c.attrs['values']._producer\n"
           "    table = producer.args.value if producer and producer.op == 'constant' else None\n"
           "    ternary = False\n"
           "    if isinstance(table, np.ndarray):\n"
           "        symbols = (np.arange(256)[:, None] >> (2 * np.arange(4))) & 3\n"
           "        ternary = np.array_equal(table, np.array([-1, 0, 1, 0])[symbols])\n"
           "    return dict(int8=int(x.dtype == 'int8'), ternary=int(ternary), tokens=tokens, routes=routes, experts=experts, rows=rows, k=k, shared=int(x.shape[1].value == 1))\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_routed_lookup_quad_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"tokens", "size_t", offsetof(Parameters, tokens), NULL},
        {"routes", "size_t", offsetof(Parameters, routes), NULL},
        {"experts", "size_t", offsetof(Parameters, experts), NULL},
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"k", "size_t", offsetof(Parameters, k), NULL},
        {"shared", "size_t", offsetof(Parameters, shared), NULL},
        {"ternary", "size_t", offsetof(Parameters, ternary), NULL},
        {"int8", "size_t", offsetof(Parameters, int8), NULL},
    };
    static const size_t inputs[] = {1, 8, 1, 2, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]),
        fields, 5, 1, requirements, NULL, inputs, outputs, 4
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_routed_lookup_quad_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
