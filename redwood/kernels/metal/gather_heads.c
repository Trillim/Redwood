#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#else
#include "common.h"
#endif

typedef struct {
    size_t rows, columns, start, groups, repeats, width;
} Parameters;

#if defined(__METAL_VERSION__)

// Read each selected channel once and write its consecutive head copies.
kernel void gather_heads(
    device const float *input [[buffer(0)]], device float *output [[buffer(1)]],
    constant Parameters &p [[buffer(2)]], uint3 index [[thread_position_in_grid]]
) {
    uint group = index.y, row = index.z;
    uint width = p.width, repeats = p.repeats;
    uint source = row * uint(p.columns) + uint(p.start) + group * width;
    uint target = (row * uint(p.groups) + group) * repeats * width;
    if (width % 4 == 0) {
        float4 x = reinterpret_cast<device const packed_float4 *>(input + source)[index.x];
        for (uint i = 0; i < repeats; ++i) {
            reinterpret_cast<device packed_float4 *>(output + target + i * width)[index.x] = x;
        }
    } else {
        float x = input[source + index.x];
        for (uint i = 0; i < repeats; ++i) output[target + i * width + index.x] = x;
    }
}

#else

REDWOOD_METAL_LIBRARY(redwood_metal_gather_heads);

static RedwoodStatus requirements(
    const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch
) {
    const Parameters *p = parameters;
    if (!p->width || !p->groups || !p->repeats || p->columns > UINT32_MAX ||
        p->start >= p->columns || p->groups > (p->columns - p->start) / p->width ||
        p->repeats > UINT32_MAX / p->groups / p->width ||
        p->rows > UINT32_MAX / p->columns || p->rows > UINT32_MAX / p->groups / p->width / p->repeats) {
        return REDWOOD_ERROR;
    }
    inputs[0] = p->rows * p->columns * sizeof(float);
    outputs[0] = p->rows * p->groups * p->repeats * p->width * sizeof(float);
    *scratch = 0;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_gather_heads(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)scratch;
    const Parameters *p = parameters;
    if (!p->rows) return REDWOOD_OK;
    size_t lanes = p->width % 4 ? p->width : p->width / 4;
    const RedwoodMetalGrid grid = {{lanes, p->groups, p->rows}, {32, 4, 1}};
    const RedwoodMetalBinding bindings[] = {
        {inputs[0], 0}, {outputs[0], 0}, {p, sizeof(*p)}
    };
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_gather_heads, "gather_heads", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_gather_heads_rdl(void) {
    return "import numpy as np\n"
           "from redwood.rdl import Gather, Permute, Reshape, Tensor\n"
           "from redwood.compiler.kernels.bindings import _contiguous_strides\n"
           "physical_inputs = ('mixed',)\n"
           "\n"
           "def _indices(context, name):\n"
           "    source = context.attrs[name]._producer\n"
           "    if not source or source.op != 'constant' or not isinstance(source.args.value, np.ndarray):\n"
           "        raise ValueError('head gather requires constant indices')\n"
           "    values = source.args.value\n"
           "    if values.ndim != 2 or values.shape[1] != 1 or not len(values):\n"
           "        raise ValueError('head gather requires a nonempty vector of indices')\n"
           "    return values[:, 0]\n"
           "\n"
           "def bind(context):\n"
           "    x = context.inputs['mixed']\n"
           "    rows, columns = x.shape\n"
           "    if x.dtype != 'fp32' or x.strides != _contiguous_strides(x.shape):\n"
           "        raise ValueError('head gather requires contiguous FP32 rows')\n"
           "    shape = context.attrs['shape']\n"
           "    if len(shape) != 3 or not all(isinstance(d, int) and d > 0 for d in shape[1:]):\n"
           "        raise ValueError('head gather requires a static channel split')\n"
           "    _, groups, width = shape\n"
           "    channels = _indices(context, 'channels')\n"
           "    start = int(channels[0])\n"
           "    if (len(channels) != groups * width or start < 0 or columns.minimum is None or\n"
           "        start + len(channels) > columns.minimum or\n"
           "        not np.array_equal(channels, start + np.arange(len(channels)))):\n"
           "        raise ValueError('head gather requires a contiguous slice')\n"
           "    heads = _indices(context, 'heads')\n"
           "    repeats = len(heads) // groups\n"
           "    if not np.array_equal(heads, np.repeat(np.arange(groups), repeats)):\n"
           "        raise ValueError('head gather requires consecutive repeated heads')\n"
           "    return {'rows': rows, 'columns': columns, 'start': start, 'groups': groups,\n"
           "            'repeats': repeats, 'width': width}\n"
           "\n"
           "def pattern(mixed: Tensor, heads: Tensor, channels: Tensor, *, shape: tuple) -> tuple[Tensor, ...]:\n"
           "    source = Permute(Gather(Permute(mixed, (1, 0)), indices=channels), (1, 0))\n"
           "    values = Reshape(source, shape)\n"
           "    groups = Gather(Permute(values, (1, 0, 2)), indices=heads)\n"
           "    return (Permute(groups, (1, 0, 2)),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_gather_heads_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"rows", "size_t", offsetof(Parameters, rows), NULL},
        {"columns", "size_t", offsetof(Parameters, columns), NULL},
        {"start", "size_t", offsetof(Parameters, start), NULL},
        {"groups", "size_t", offsetof(Parameters, groups), NULL},
        {"repeats", "size_t", offsetof(Parameters, repeats), NULL},
        {"width", "size_t", offsetof(Parameters, width), NULL}
    };
    static const size_t inputs[] = {4}, outputs[] = {4};
    static const RedwoodParameterSchema schema = {
        sizeof(Parameters), REDWOOD_ALIGNOF(Parameters), sizeof(fields) / sizeof(fields[0]), fields, 1, 1,
        requirements, NULL, inputs, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_gather_heads_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
