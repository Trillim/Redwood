#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t h, w, cin, cout, kh, step;
} Parameters;

#if defined(__METAL_VERSION__)

// Keep all fragment indices static so Metal can keep accumulators in registers.
#define FOUR(F) F(0) F(1) F(2) F(3)
#define ROW(F, i) F(i, 0) F(i, 1) F(i, 2) F(i, 3)
#define TILE(F) ROW(F, 0) ROW(F, 1) ROW(F, 2) ROW(F, 3)

// Lay out successive 8-channel weight fragments contiguously for each SIMD group.
kernel void pack_weights(device const bfloat *w [[buffer(0)]], device float *packed [[buffer(1)]],
                         constant Parameters &p [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    uint taps = p.kh * p.kh, cin = p.cin, cout = p.cout;
    uint tap = idx % taps, channel = (idx / taps) % cin, out = idx / (taps * cin);
    packed[((tap * (cin / 8) + channel / 8) * cout + out) * 8 + channel % 8] = w[idx];
}

kernel void convolve(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device const bfloat *bias [[buffer(2)]], device float *y [[buffer(3)]],
                     constant Parameters &p [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    uint height = p.h, width = p.w, cin = p.cin, cout = p.cout, kh = p.kh, step = p.step;
    uint oh = (height + 1 - step) / step, ow = (width + 1 - step) / step;
    uint pad = step == 1 ? kh / 2 : 0;
    uint row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    uint left = tile.x * 32 + col;
    uint out = tile.z * 32;
    simdgroup_float8x8 sum[4][4];
#define INIT(i, j) sum[i][j] = simdgroup_float8x8(0);
    TILE(INIT)
#undef INIT

    for (uint dy = 0; dy < kh; ++dy) {
        uint h = tile.y * step + dy - pad;
        if (h >= height) {
            continue;
        }
        for (uint dx = 0; dx < kh; ++dx) {
            uint xpos = left * step + dx - pad;
            uint wi = ((dy * kh + dx) * (cin / 8) * cout + out) * 8;
            for (uint ch = 0; ch < cin; ch += 8) {
                simdgroup_float8x8 bank[4];
                simdgroup_float8x8 pixels[4];
#define LOAD(j)                                                                                                   \
    {                                                                                                             \
        simdgroup_load(bank[j], w + wi + 64 * j, 8);                                                              \
        uint u = xpos + 8 * j * step;                                                                             \
        uint index = ((ch + row) * height + h) * width + u;                                                       \
        thread auto &v = pixels[j].thread_elements();                                                             \
        v[0] = u < width ? x[index] : 0;                                                                          \
        v[1] = u + step < width ? x[index + step] : 0;                                                            \
    }
                FOUR(LOAD)
#undef LOAD
                wi += 8 * cout;
#define MAC(i, j) simdgroup_multiply_accumulate(sum[i][j], bank[i], pixels[j], sum[i][j]);
                TILE(MAC)
#undef MAC
            }
        }
    }
#define STORE(i, j)                                                                                               \
    {                                                                                                             \
        uint channel = out + i * 8 + row;                                                                         \
        uint index = (channel * oh + tile.y) * ow + left;                                                         \
        thread auto &v = sum[i][j].thread_elements();                                                             \
        if (left + 8 * j < ow) y[index + 8 * j] = v[0] + float(bias[channel]);                                    \
        if (left + 8 * j + 1 < ow) y[index + 8 * j + 1] = v[1] + float(bias[channel]);                            \
    }
    TILE(STORE)
#undef STORE
}

kernel void rgb_unaligned(
    device const float *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
    device const bfloat *bias [[buffer(2)]], device float *y [[buffer(3)]],
    constant Parameters &p [[buffer(4)]], uint3 id [[thread_position_in_grid]]
) {
    float sum = 0;
    for (uint ch = 0; ch < p.cin; ++ch) {
        for (uint k = 0; k < 9; ++k) {
            uint r = id.y + k / 3 - 1, c = id.x + k % 3 - 1;
            if (r < p.h && c < p.w) {
                sum += x[(ch * p.h + r) * p.w + c] * float(w[(id.z * p.cin + ch) * 9 + k]);
            }
        }
    }
    y[(id.z * p.h + id.y) * p.w + id.x] = sum + float(bias[id.z]);
}

kernel void rgb_conv(device const float4 *x [[buffer(0)]], device const bfloat *w [[buffer(1)]],
                     device const bfloat *bias [[buffer(2)]], device float4 *y [[buffer(3)]],
                     constant Parameters &p [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    uint pitch = p.w / 4, h = p.h, cin = p.cin;
    float4 sum = 0;
    for (uint ch = 0; ch < cin; ++ch) {
        for (uint k = 0; k < 3; ++k) {
            uint r = id.y + k - 1;
            if (r >= h) {
                continue;
            }
            uint i = (ch * h + r) * pitch + id.x;
            float4 a = x[i];
            float4 left = float4(id.x ? x[i - 1].w : 0, a.xyz);
            float4 right = float4(a.yzw, id.x + 1 < pitch ? x[i + 1].x : 0);
            uint j = (id.z * cin + ch) * 9 + 3 * k;
            sum += left * float(w[j]) + a * float(w[j + 1]) + right * float(w[j + 2]);
        }
    }
    y[(id.z * h + id.y) * pitch + id.x] = sum + float(bias[id.z]);
}

// Winograd F(4,3). Each 6x6 input patch gives 4x4 output pixels per channel.
// Keep the 36 independent products in FP32, with adjacent tiles contiguous.
static inline void filter_transform(thread float *a, thread float *b) {
    b[0] = a[0] * .25f;
    b[1] = -(a[0] + a[1] + a[2]) / 6.f;
    b[2] = (-a[0] + a[1] - a[2]) / 6.f;
    b[3] = (a[0] + 2 * a[1] + 4 * a[2]) / 24.f;
    b[4] = (a[0] - 2 * a[1] + 4 * a[2]) / 24.f;
    b[5] = a[2];
}

static inline void input_transform(thread float *a, thread float *b) {
    b[0] = 4 * a[0] - 5 * a[2] + a[4];
    b[1] = -4 * (a[1] + a[2]) + a[3] + a[4];
    b[2] = 4 * (a[1] - a[2]) - a[3] + a[4];
    b[3] = 2 * (a[3] - a[1]) - a[2] + a[4];
    b[4] = 2 * (a[1] - a[3]) - a[2] + a[4];
    b[5] = 4 * a[1] - 5 * a[3] + a[5];
}

static inline float4 inverse_transform(thread float *a) {
    float s = a[1] + a[2], d = a[1] - a[2], t = a[3] + a[4], e = a[3] - a[4];
    return float4(a[0] + s + t, d + 2 * e, s + 4 * t, d + 8 * e + a[5]);
}

kernel void transform_filters(device const bfloat *weights [[buffer(0)]], device float *scratch [[buffer(1)]],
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
    uint w = p.w, h = p.h, ic = p.cin, oc = p.cout, n = w * h / 16;
    uint t = id.x, c = id.y, row = (t / (w / 4)) * 4, col = (t % (w / 4)) * 4;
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
    uint n = p.w * p.h / 16, ic = p.cin, oc = p.cout, batch = tile.z;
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

kernel void inverse(device const float *scratch [[buffer(0)]], device const bfloat *bias [[buffer(1)]],
                    device float4 *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                    uint2 id [[thread_position_in_grid]]) {
    uint w = p.w, h = p.h, ic = p.cin, oc = p.cout, n = w * h / 16;
    uint t = id.x, c = id.y, row = (t / (w / 4)) * 4, col = t % (w / 4);
    auto m = scratch + 36 * ic * (oc + n);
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
    out[((c * h + row + 0) * w / 4) + col] = temp[0] + s + q + b;
    out[((c * h + row + 1) * w / 4) + col] = d + 2 * e + b;
    out[((c * h + row + 2) * w / 4) + col] = s + 4 * q + b;
    out[((c * h + row + 3) * w / 4) + col] = d + 8 * e + temp[5] + b;
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_conv2d_bias_bf16);

// Scratch is planned at maximum dimensions. Smaller images can align to
// Winograd tiles even when the maximum does not.
static size_t transform_elements(const Parameters *p) {
    return 36 * (p->h * p->w / 16 * (p->cin + p->cout) + p->cin * p->cout);
}

static const size_t transform_limit = 1u << 28;

static bool winograd(const Parameters *p) {
    return p->step == 1 && p->kh == 3 && !(p->h % 4) && !(p->w % 4) && !(p->cin % 32) && !(p->cout % 32) &&
           !((p->h * p->w / 16) % 32) &&
           transform_elements(p) <= transform_limit;
}

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    bool rgb = (p->cin == 3 || p->cout == 3) && p->kh == 3 && p->step == 1;
    if (!p->h || !p->w || p->h > 4096 || p->w > 4096 || !p->cin || !p->cout || p->cin > 2048 || p->cout > 2048 ||
        (!rgb && (p->cin % 8 || p->cout % 32)) || (p->kh != 1 && p->kh != 3) || (p->step != 1 && p->step != 2) ||
        (p->step == 2 && (p->kh != 3 || p->h < 3 || p->w < 3))) {
        return REDWOOD_ERROR;
    }
    size_t rows = (p->h + 1 - p->step) / p->step;
    size_t cols = (p->w + 1 - p->step) / p->step;
    if (p->cin * p->h * p->w > UINT32_MAX || p->cout * rows * cols > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->cin * p->h * p->w * 4;
    inputs[1] = p->cin * p->cout * p->kh * p->kh * 2;
    inputs[2] = p->cout * 2;
    outputs[0] = p->cout * rows * cols * 4;
    *scratch = rgb ? 0 : 2 * inputs[1];
    if (p->step == 1 && p->kh == 3 && !(p->cin % 32) && !(p->cout % 32)) {
        size_t count = transform_elements(p);
        *scratch = (count < transform_limit ? count : transform_limit) * sizeof(float);
    }
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_conv2d_bias_bf16(void *const *outputs, const void *const *inputs,
                                                            void *scratch, const void *parameters,
                                                            const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    if (winograd(p)) {
        size_t tiles = p->h * p->w / 16;
        const RedwoodMetalBinding filters[] = {{inputs[1], 0}, {scratch, 0}, {p, sizeof(*p)}};
        const RedwoodMetalBinding image[] = {{inputs[0], 0}, {scratch, 0}, {p, sizeof(*p)}};
        const RedwoodMetalBinding product[] = {{scratch, 0}, {p, sizeof(*p)}};
        const RedwoodMetalBinding result[] = {{scratch, 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
        const RedwoodMetalGrid u = {{p->cin, p->cout, 1}, {32, 1, 1}};
        const RedwoodMetalGrid v = {{tiles, p->cin, 1}, {32, 1, 1}};
        const RedwoodMetalGrid m = {{p->cout, tiles / 32, 36}, {32, 1, 1}};
        const RedwoodMetalGrid y = {{tiles, p->cout, 1}, {32, 1, 1}};
        RedwoodStatus s =
            REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "transform_filters", filters, u);
        if (s != REDWOOD_OK) {
            return s;
        }
        s = REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "transform_input", image, v);
        if (s != REDWOOD_OK) {
            return s;
        }
        s = REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "winograd_product", product, m);
        if (s != REDWOOD_OK) {
            return s;
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "inverse", result, y);
    }
    if (p->cin == 3 || p->cout == 3) {
        const RedwoodMetalBinding rgb[] = {
            {inputs[0], 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
        const RedwoodMetalGrid pixels = {{p->w / 4, p->h, p->cout}, {64, 1, 1}};
        if (p->w % 4) {
            const RedwoodMetalGrid scalar = {{p->w, p->h, p->cout}, {64, 1, 1}};
            return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "rgb_unaligned", rgb, scalar);
        }
        return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "rgb_conv", rgb, pixels);
    }
    const RedwoodMetalBinding pack[] = {{inputs[1], 0}, {scratch, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid weights = {{p->cin * p->cout * p->kh * p->kh, 1, 1}, {0, 1, 1}};
    RedwoodStatus result =
        REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "pack_weights", pack, weights);
    if (result != REDWOOD_OK) {
        return result;
    }
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {scratch, 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    size_t rows = (p->h + 1 - p->step) / p->step;
    size_t cols = (p->w + 1 - p->step) / p->step;
    const RedwoodMetalGrid grid = {{(cols + 31) / 32 * 32, rows, p->cout / 32}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_bf16, "convolve", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_conv2d_bias_bf16_rdl(void) {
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
           "    for v, d in zip((x, w, b, y), ('fp32', 'bf16', 'bf16', 'fp32')):\n"
           "        if v.dtype != d or v.strides and v.strides != _contiguous_strides(v.shape):\n"
           "            raise ValueError('requires contiguous CHW')\n"
           "    if len(x.shape) != 3 or len(w.shape) != 4 or w.shape[1] != x.shape[0] or b.shape != w.shape[:1]:\n"
           "        raise ValueError('requires 2D weights')\n"
           "\n"
           "    def pair(name, default):\n"
           "        v = c.attrs.get(name, default)\n"
           "        return (v, v) if isinstance(v, int) else v\n"
           "\n"
           "    k = c.attrs['kernel']\n"
           "    stride = pair('stride', 1)\n"
           "    if (k not in ((3, 3), (1, 1)) or tuple(d.value for d in w.shape[2:]) != k or\n"
           "            c.attrs.get('groups', 1) != 1 or pair('dilation', 1) != (1, 1)):\n"
           "        raise ValueError('unsupported kernel')\n"
           "    if (\n"
           "        (stride, pair('padding', 0)) not in [((1, 1), (k[0] // 2,) * 2), ((2, 2), (0, 0))]\n"
           "        or stride == (2, 2)\n"
           "        and k != (3, 3)\n"
           "    ):\n"
           "        raise ValueError('unsupported stride')\n"
           "    ci, h, width = x.shape[0].value, x.shape[1], x.shape[2]\n"
           "    co = w.shape[0].value\n"
           "    rgb = 3 in (ci, co) and k == (3, 3) and stride == (1, 1)\n"
           "    if (\n"
           "        not ci\n"
           "        or not co\n"
           "        or (not rgb and (ci % 8 or co % 32))\n"
           "        or max(ci, co) > 2048\n"
           "        or not h.maximum or not width.maximum or max(h.maximum, width.maximum) > 4096\n"
           "        or (stride == (2, 2) and (not width.value or not h.value))\n"
           "    ):\n"
           "        raise ValueError('unaligned channels or width')\n"
           "    return dict(h=h, w=width, cin=ci, cout=co, kh=k[0], step=stride[0])\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_conv2d_bias_bf16_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"h", "size_t", offsetof(Parameters, h), NULL},     {"w", "size_t", offsetof(Parameters, w), NULL},
        {"cin", "size_t", offsetof(Parameters, cin), NULL}, {"cout", "size_t", offsetof(Parameters, cout), NULL},
        {"kh", "size_t", offsetof(Parameters, kh), NULL},   {"step", "size_t", offsetof(Parameters, step), NULL},
    };
    static const size_t inputs[] = {16, 2, 2}, outputs[] = {16};
    static const RedwoodParameterSchema schema = {sizeof(Parameters),
                                                  REDWOOD_ALIGNOF(Parameters),
                                                  sizeof(fields) / sizeof(fields[0]),
                                                  fields,
                                                  3,
                                                  1,
                                                  requirements,
                                                  NULL,
                                                  inputs,
                                                  outputs,
                                                  4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_conv2d_bias_bf16_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION,
                                             REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16};
    return &caps;
}

#endif
