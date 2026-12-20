#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t cout, cin, h, w, padded;
} Parameters;

#if defined(__METAL_VERSION__)

// Keep all fragment indices static so Metal can keep accumulators in registers.
#define FOUR(F) F(0) F(1) F(2) F(3)
#define ROW(F, i) F(i, 0) F(i, 1) F(i, 2) F(i, 3)
#define TILE(F) ROW(F, 0) ROW(F, 1) ROW(F, 2) ROW(F, 3)

kernel void patches(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                    device float *out [[buffer(2)]], constant Parameters &p [[buffer(3)]],
                    uint2 t [[thread_position_in_grid]]) {
    uint k = t.y, i = t.x, n = p.h * p.w / 4;
    uint iy = i / (p.w / 2) * 2 + k % 49 / 7 - 3, ix = i % (p.w / 2) * 2 + k % 7 - 3;
    bool valid = k < p.cin * 49;
    out[k * n + i] = valid && iy < p.h && ix < p.w ? x[((k / 49) * p.h + iy) * p.w + ix] : 0.f;
    if (i < p.cout) {
        out[(n + i) * p.padded + k] = valid ? w[i * p.cin * 49 + k] : 0.f;
    }
}
kernel void pointwise(device const float *x [[buffer(0)]], device const float *unused [[buffer(1)]],
                      device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
                      constant Parameters &p [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    uint ic = p.padded, n = p.h * p.w / 4;
    auto weight = x + n * ic;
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

REDWOOD_METAL_LIBRARY(redwood_metal_conv2d_bias_7x7_stride2);

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    const Parameters *p = parameters;
    if (!p->cin || p->cin > 32 || !p->cout || p->cout > 1024 || p->cout % 32 || !p->h || p->h > 2048 || !p->w ||
        p->w > 2048 || p->h % 2 || p->w % 2 || p->h * p->w % 128 || p->h * p->w / 4 < p->cout ||
        p->padded != (p->cin * 49 + 7) / 8 * 8) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->cin * p->h * p->w * 4;
    inputs[1] = p->cin * 49 * p->cout * 4;
    inputs[2] = p->cout * 4;
    outputs[0] = p->cout * p->h * p->w;
    *scratch = (p->h * p->w / 4 + p->cout) * p->padded * 4;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_conv2d_bias_7x7_stride2(void *const *outputs, const void *const *inputs,
                                                                   void *scratch, const void *parameters,
                                                                   const RedwoodKernelContext *context) {
    const Parameters *p = parameters;
    const size_t n = p->h * p->w / 4;
    const RedwoodMetalBinding a[] = {{inputs[0], 0}, {inputs[1], 0}, {scratch, 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid g = {{n, p->padded, 1}, {128, 1, 1}};
    RedwoodStatus s = REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_7x7_stride2, "patches", a, g);
    if (s != REDWOOD_OK) {
        return s;
    }
    const RedwoodMetalBinding b[] = {
        {scratch, 0}, {inputs[1], 0}, {inputs[2], 0}, {outputs[0], 0}, {p, sizeof(*p)}};
    const RedwoodMetalGrid h = {{p->cout, n / 32, 1}, {32, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_conv2d_bias_7x7_stride2, "pointwise", b, h);
}

REDWOOD_KERNEL const char *redwood_metal_conv2d_bias_7x7_stride2_rdl(void) {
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
           "    ci, h, width = (d.value for d in x.shape)\n"
           "    co = w.shape[0].value\n"
           "    if (\n"
           "        not all((ci, h, width, co))\n"
           "        or ci > 32\n"
           "        or co > 1024\n"
           "        or co % 32\n"
           "        or max(h, width) > 2048\n"
           "        or h % 2\n"
           "        or width % 2\n"
           "        or h * width % 128\n"
           "        or h * width // 4 < co\n"
           "    ):\n"
           "        raise ValueError('expected aligned 7x7 convolution')\n"
           "    if (\n"
           "        c.attrs['kernel'] != (7, 7)\n"
           "        or pair('stride', 1) != (2, 2)\n"
           "        or pair('padding', 0) != (3, 3)\n"
           "        or pair('dilation', 1) != (1, 1)\n"
           "        or c.attrs.get('groups', 1) != 1\n"
           "    ):\n"
           "        raise ValueError('expected stride 2, 7x7')\n"
           "    return dict(cin=ci, cout=co, h=h, w=width, padded=(ci * 49 + 7) // 8 * 8)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_conv2d_bias_7x7_stride2_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"cout", "size_t", offsetof(Parameters, cout), NULL},
        {"cin", "size_t", offsetof(Parameters, cin), NULL},
        {"h", "size_t", offsetof(Parameters, h), NULL},
        {"w", "size_t", offsetof(Parameters, w), NULL},
        {"padded", "size_t", offsetof(Parameters, padded), NULL},
    };
    static const size_t inputs[] = {4, 4, 4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), 5, fields, 3, 1, requirements, NULL, inputs, outputs, 4};
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_conv2d_bias_7x7_stride2_capabilities(void) {
    static const RedwoodCapabilities caps = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &caps;
}

#endif
