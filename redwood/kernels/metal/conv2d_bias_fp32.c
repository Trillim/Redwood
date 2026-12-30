#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t h, w, cin, cout, kh, tiles;
} Parameters;

#if defined(__METAL_VERSION__)

// Keep all fragment indices static so Metal can keep accumulators in registers.
#define FOUR(F) F(0) F(1) F(2) F(3)
#define ROW(F, i) F(i, 0) F(i, 1) F(i, 2) F(i, 3)
#define TILE(F) ROW(F, 0) ROW(F, 1) ROW(F, 2) ROW(F, 3)

// Winograd F(4,3). Each 6x6 input patch gives 4x4 output pixels per channel.
// Keep the 36 independent products in FP32, with adjacent tiles contiguous.
// Points ±3/4 and ±3/2 reduce cancellation in the inverse transform.
constant float U = 0.75f, V = 1.5f;

static inline void filter_transform(thread float *a, thread float *b) {
    float u2 = U * U, v2 = V * V;
    float left = 1 / (2 * u2 * (u2 - v2)), right = 1 / (2 * v2 * (v2 - u2));
    b[0] = a[0] / (u2 * v2);
    b[1] = (a[0] + u2 * a[2] + U * a[1]) * left;
    b[2] = (a[0] + u2 * a[2] - U * a[1]) * left;
    b[3] = (a[0] + v2 * a[2] + V * a[1]) * right;
    b[4] = (a[0] + v2 * a[2] - V * a[1]) * right;
    b[5] = a[2];
}

static inline void input_transform(thread float *a, thread float *b) {
    float u2 = U * U, v2 = V * V;
    float even = a[4] - v2 * a[2], odd = a[3] - v2 * a[1];
    b[0] = u2 * v2 * a[0] - (u2 + v2) * a[2] + a[4];
    b[1] = even + U * odd;
    b[2] = even - U * odd;
    b[3] = a[4] - u2 * a[2] + V * (a[3] - u2 * a[1]);
    b[4] = a[4] - u2 * a[2] - V * (a[3] - u2 * a[1]);
    b[5] = u2 * v2 * a[1] - (u2 + v2) * a[3] + a[5];
}

static inline float4 inverse_transform(thread float *a) {
    float s = a[1] + a[2], d = a[1] - a[2], t = a[3] + a[4], e = a[3] - a[4];
    return float4(a[0] + s + t, U * d + V * e, U * U * s + V * V * t, U * U * U * d + V * V * V * e + a[5]);
}

kernel void transform_filters(device const float *weights [[buffer(0)]], device float *scratch [[buffer(1)]],
                              constant Parameters &p [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    uint ic = p.cin, oc = p.cout, i = id.x, o = id.y;
    float temp[3][6];
#pragma unroll
    for (uint y = 0; y < 3; y++) {
        float a[3];
#pragma unroll
        for (uint x = 0; x < 3; x++) {
            a[x] = weights[(o * ic + i) * 9 + y * 3 + x];
        }
        filter_transform(a, temp[y]);
    }
#pragma unroll
    for (uint x = 0; x < 6; x++) {
        float a[3] = {temp[0][x], temp[1][x], temp[2][x]}, b[6];
        filter_transform(a, b);
#pragma unroll
        for (uint y = 0; y < 6; y++) {
            scratch[((y * 6 + x) * oc + o) * ic + i] = b[y];
        }
    }
}

kernel void transform_input(device const float *image [[buffer(0)]], device float *scratch [[buffer(1)]],
                            constant Parameters &p [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    uint w = p.w, h = p.h, ic = p.cin, oc = p.cout, n = p.tiles;
    uint t = id.x, c = id.y, row = (t / ((w + 3) / 4)) * 4, col = (t % ((w + 3) / 4)) * 4;
    device float *v = scratch + 36 * oc * ic;
    float temp[6][6];
#pragma unroll
    for (uint y = 0; y < 6; y++) {
        float a[6];
        uint iy = row + y - 1;
#pragma unroll
        for (uint x = 0; x < 6; x++) {
            uint ix = col + x - 1;
            a[x] = iy < h && ix < w ? image[(c * h + iy) * w + ix] : 0.f;
        }
        input_transform(a, temp[y]);
    }
#pragma unroll
    for (uint x = 0; x < 6; x++) {
        float a[6], b[6];
#pragma unroll
        for (uint y = 0; y < 6; y++) {
            a[y] = temp[y][x];
        }
        input_transform(a, b);
#pragma unroll
        for (uint y = 0; y < 6; y++) {
            v[((y * 6 + x) * ic + c) * n + t] = b[y];
        }
    }
}

kernel void winograd_product(device float *scratch [[buffer(0)]], constant Parameters &p [[buffer(1)]],
                             uint3 tile [[threadgroup_position_in_grid]]) {
    uint n = p.tiles, ic = p.cin, oc = p.cout, batch = tile.z;
    uint row = tile.x * 32, col = tile.y * 32;
    auto u = scratch + (batch * oc + row) * ic;
    auto v = scratch + 36 * ic * oc + batch * ic * n + col;
    auto m = scratch + 36 * ic * (oc + n) + (batch * oc + row) * n + col;
    simdgroup_float8x8 sum[4][4];
#define INIT(i, j) sum[i][j] = simdgroup_float8x8(0);
    TILE(INIT)
#undef INIT
    for (uint k = 0; k < ic; k += 8) {
        simdgroup_float8x8 a[4], b[4];
#define LOAD(i)                                                                                                   \
    simdgroup_load(a[i], u + i * 8 * ic + k, ic);                                                                 \
    simdgroup_load(b[i], v + k * n + i * 8, n);
        FOUR(LOAD)
#undef LOAD
#define MAC(i, j) simdgroup_multiply_accumulate(sum[i][j], a[i], b[j], sum[i][j]);
        TILE(MAC)
#undef MAC
    }
#define STORE(i, j) simdgroup_store(sum[i][j], m + i * 8 * n + j * 8, n);
    TILE(STORE)
#undef STORE
}

kernel void inverse(device const float *scratch [[buffer(0)]], device const float *bias [[buffer(1)]],
                    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                    uint2 id [[thread_position_in_grid]]) {
    uint w = p.w, h = p.h, ic = p.cin, oc = p.cout, n = p.tiles;
    uint t = id.x, c = id.y, row = (t / ((w + 3) / 4)) * 4, col = t % ((w + 3) / 4);
    auto m = scratch + 36 * ic * (oc + n);
    if (row >= h) {
        return;
    }
    float4 temp[6];
#pragma unroll
    for (uint y = 0; y < 6; y++) {
        float a[6];
#pragma unroll
        for (uint x = 0; x < 6; x++) {
            a[x] = m[((y * 6 + x) * oc + c) * n + t];
        }
        temp[y] = inverse_transform(a);
    }
    float4 s = temp[1] + temp[2], d = temp[1] - temp[2], q = temp[3] + temp[4], e = temp[3] - temp[4];
    float b = float(bias[c]);
    float4 pixels[4] = {temp[0] + s + q + b, U * d + V * e + b, U * U * s + V * V * q + b,
                        U * U * U * d + V * V * V * e + temp[5] + b};
#pragma unroll
    for (uint i = 0; i < 4; i++) {
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            if (row + i < h && col * 4 + j < w) {
                out[(c * h + row + i) * w + col * 4 + j] = pixels[i][j];
            }
        }
    }
}

kernel void pointwise(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                      device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
                      constant Parameters &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    uint ic = p.cin, n = p.h * p.w;
    uint row = tile.x * 32, col = tile.y * 32;
    uint r = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint c = ((lane & 8) >> 1) + ((lane & 1) << 1);
    simdgroup_float8x8 sum[4][4];
#define INIT(i, j) sum[i][j] = simdgroup_float8x8(0);
    TILE(INIT)
#undef INIT
    for (uint k = 0; k < ic; k += 8) {
        simdgroup_float8x8 a[4], b[4];
#define LOAD(i)                                                                                                   \
    {                                                                                                             \
        simdgroup_load(a[i], weight + (row + i * 8) * ic + k, ic);                                                \
        uint t = col + i * 8 + c;                                                                                 \
        b[i].thread_elements()[0] = x[(k + r) * n + min(t, n - 1)];                                               \
        b[i].thread_elements()[1] = x[(k + r) * n + min(t + 1, n - 1)];                                           \
    }
        FOUR(LOAD)
#undef LOAD
#define MAC(i, j) simdgroup_multiply_accumulate(sum[i][j], a[i], b[j], sum[i][j]);
        TILE(MAC)
#undef MAC
    }
#define STORE(i, j)                                                                                               \
    {                                                                                                             \
        uint ch = row + i * 8 + r, t = col + j * 8 + c;                                                           \
        if (t < n)                                                                                                \
            out[ch * n + t] = sum[i][j].thread_elements()[0] + bias[ch];                                          \
        if (t + 1 < n)                                                                                            \
            out[ch * n + t + 1] = sum[i][j].thread_elements()[1] + bias[ch];                                      \
    }
    TILE(STORE)
#undef STORE
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_conv2d_bias_fp32);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->h || !p->w || p->h > 1024 || p->w > 1024 || !p->cin || !p->cout || p->cin > 4096 || p->cout > 2048 ||
        p->cin % 8 || p->cout % 32 || (p->kh != 1 && p->kh != 3) ||
        p->tiles != (((p->h + 3) / 4) * ((p->w + 3) / 4) + 31) / 32 * 32) {
        return REDWOOD_ERROR;
    }
    size_t n = p->h * p->w;
    inputs[0] = n * p->cin * 4;
    inputs[1] = p->kh * p->kh * p->cin * p->cout * 4;
    inputs[2] = p->cout * 4;
    outputs[0] = n * p->cout * 4;
    *scratch = p->kh == 3 ? 36 * 4 * (p->cin * p->cout + p->tiles * (p->cin + p->cout)) : 0;
    if (*scratch / 4 > UINT32_MAX || n * p->cin > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_conv2d_bias_fp32(void *const *outputs, const void *const *inputs,
                                                            void *scratch, const void *parameters,
                                                            const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (p->kh == 3) {
        size_t tiles = p->tiles;
        const RedwoodMetalBinding filters[] = {{inputs[1], 0}, {scratch, 0}, {p, sizeof(*p)}};
        const RedwoodMetalBinding image[] = {{inputs[0], 0}, {scratch, 0}, {p, sizeof(*p)}};
        const RedwoodMetalBinding product[] = {{scratch, 0}, {p, sizeof(*p)}};
        const RedwoodMetalBinding result[] = {{scratch, 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
        const RedwoodMetalGrid u = {{p->cin, p->cout, 1}, {32, 1, 1}};
        const RedwoodMetalGrid v = {{tiles, p->cin, 1}, {32, 1, 1}};
        const RedwoodMetalGrid m = {{p->cout, tiles / 32, 36}, {32, 1, 1}};
        const RedwoodMetalGrid y = {{tiles, p->cout, 1}, {32, 1, 1}};
        RedwoodStatus s =
            REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_fp32, "transform_filters", filters, u);
        if (s != REDWOOD_OK) {
            return s;
        }
        s = REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_fp32, "transform_input", image, v);
        if (s != REDWOOD_OK) {
            return s;
        }
        s = REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_fp32, "winograd_product", product, m);
        if (s != REDWOOD_OK) {
            return s;
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_fp32, "inverse", result, y);
    }
    const RedwoodMetalBinding dense[] = {
        {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid grid = {{p->cout, (p->h * p->w + 31) / 32, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_fp32, "pointwise", dense, grid);
}

REDWOOD_KERNEL const char *redwood_metal_conv2d_bias_fp32_rdl(void) {
    return "from redwood.rdl import Conv, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "\n"
           "\n"
           "def pattern(\n"
           "    x: Tensor,\n"
           "    weight: Tensor,\n"
           "    bias: Tensor,\n"
           "    *,\n"
           "    kernel: tuple[int, ...],\n"
           "    stride=1,\n"
           "    padding=0,\n"
           "    dilation=1,\n"
           "    groups: int = 1,\n"
           ") -> tuple[Tensor, ...]:\n"
           "    return (\n"
           "        Conv(\n"
           "            x,\n"
           "            weight,\n"
           "            kernel=kernel,\n"
           "            stride=stride,\n"
           "            padding=padding,\n"
           "            dilation=dilation,\n"
           "            groups=groups,\n"
           "            bias=bias,\n"
           "        ),\n"
           "    )\n"
           "\n"
           "\n"
           "def bind(c):\n"
           "    x, w, b = (c.inputs[n] for n in ('x', 'weight', 'bias'))\n"
           "    y = c.outputs[0]\n"
           "    for v in (x, w, b, y):\n"
           "        if v.dtype != 'fp32' or v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous CHW')\n"
           "    if len(x.shape) != 3 or len(w.shape) != 4 or w.shape[1] != x.shape[0] or b.shape != w.shape[:1]:\n"
           "        raise ValueError('requires 2D weights')\n"
           "\n"
           "    def pair(name, default):\n"
           "        v = c.attrs.get(name, default)\n"
           "        return (v, v) if isinstance(v, int) else v\n"
           "\n"
           "    k = c.attrs['kernel']\n"
           "    if tuple(d.value for d in w.shape[2:]) != k:\n"
           "        raise ValueError('weight dimensions must match the convolution kernel')\n"
           "    stride = pair('stride', 1)\n"
           "    if k not in ((3, 3), (1, 1)) or c.attrs.get('groups', 1) != 1 or pair('dilation', 1) != (1, 1):\n"
           "        raise ValueError('unsupported kernel')\n"
           "    if stride != (1, 1) or pair('padding', 0) != (k[0] // 2,) * 2:\n"
           "        raise ValueError('requires unit stride and same padding')\n"
           "    ci, h, width = (d.value for d in x.shape)\n"
           "    co = w.shape[0].value\n"
           "    if (\n"
           "        not ci\n"
           "        or not co\n"
           "        or ci % 8\n"
           "        or co % 32\n"
           "        or not width\n"
           "        or not h\n"
           "        or ci > 4096\n"
           "        or co > 2048\n"
           "        or max(h, width) > 1024\n"
           "        or h * width * ci > 4294967295\n"
           "    ):\n"
           "        raise ValueError('requires channel tiles')\n"
           "    tiles = (((h + 3) // 4) * ((width + 3) // 4) + 31) // 32 * 32\n"
           "    return dict(h=h, w=width, cin=ci, cout=co, kh=k[0], tiles=tiles)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_conv2d_bias_fp32_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"h", "size_t", offsetof(Parameters, h), NULL},     {"w", "size_t", offsetof(Parameters, w), NULL},
        {"cin", "size_t", offsetof(Parameters, cin), NULL}, {"cout", "size_t", offsetof(Parameters, cout), NULL},
        {"kh", "size_t", offsetof(Parameters, kh), NULL},   {"tiles", "size_t", offsetof(Parameters, tiles), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 6, fields, 3, 1, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_conv2d_bias_fp32_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
