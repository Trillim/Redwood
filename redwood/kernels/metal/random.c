typedef struct {
    unsigned long seed, offset;
    unsigned int distribution, dtype;
} Layout;

#if defined(__METAL_VERSION__)

#include <metal_stdlib>
using namespace metal;

enum { FP16 = 9, BF16 = 10, FP32 = 11 };
static ushort bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 64);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1)) >> 16);
}

static void store_value(device uchar *output, ulong index, uint dtype, float value) {
    if (dtype == FP32) ((device float *)output)[index] = value;
    else if (dtype == BF16) ((device ushort *)output)[index] = bf16(value);
    else ((device half *)output)[index] = half(value);
}

static ulong mix_bits(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31);
}

kernel void generate(
    device uchar *output [[buffer(0)]], constant Layout &p [[buffer(1)]],
    uint index [[thread_position_in_grid]]
) {
    ulong counter = (p.offset + index) * 2;
    ulong first = mix_bits(p.seed ^ counter);
    float value;
    if (p.distribution == 0) {
        float limit = p.dtype == FP16 ? 0x1.ffcp-1f : p.dtype == BF16 ? 0x1.fep-1f : 0x1.fffffep-1f;
        value = min(float(first >> 40) * 0x1p-24f, limit);
    } else {
        // Fold the phase around a zero of cosine before converting to float.
        ulong bits = mix_bits(p.seed ^ (counter + 1));
        long phase = long((bits >> 11) & ((1ul << 52) - 1)) - (1l << 51);
        float sine = precise::sin((float(phase) + 0.5f) * (0x1p-53f * 6.283185307179586f));
        float u = (float(first >> 11) + 0.5f) * 0x1p-53f;
        float v = (float((~first) >> 11) + 0.5f) * 0x1p-53f;
        float log_u = v < 0.01f ? -v * (1 + v * (0.5f + v / 3)) : precise::log(u);
        value = precise::sqrt(-2 * log_u) * ((bits >> 63) ? sine : -sine);
    }
    store_value(output, index, p.dtype, value);
}

#else

#include "common.h"

REDWOOD_METAL_LIBRARY(redwood_metal_random);

typedef struct {
    size_t count;
    uint64_t seed;
    uint64_t offset;
    uint32_t distribution;
    uint32_t dtype;
} RedwoodRandomParameters;

static RedwoodStatus requirements(const void *parameters, size_t *inputs, size_t *outputs, size_t *scratch) {
    (void)inputs;
    const RedwoodRandomParameters *p = (const RedwoodRandomParameters *)parameters;
    size_t bytes = redwood_itemsize(p->dtype);
    outputs[0] = 0;
    *scratch = 0;
    if (!redwood_float(p->dtype) || p->distribution > 1 || p->count > UINT32_MAX) {
        return REDWOOD_ERROR;
    }
    outputs[0] = p->count * bytes;
    return REDWOOD_OK;
}

REDWOOD_KERNEL RedwoodStatus redwood_metal_random(
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, const RedwoodKernelContext *context
) {
    (void)inputs;
    (void)scratch;
    const RedwoodRandomParameters *p = parameters;
    const Layout layout = {p->seed, p->offset, p->distribution, p->dtype};
    const RedwoodMetalBinding bindings[] = {{outputs[0], 0}, {&layout, sizeof(layout)}};
    const RedwoodMetalGrid grid = {{p->count, 1, 1}, {0, 1, 1}};
    return REDWOOD_METAL_DISPATCH(context, redwood_metal_random, "generate", bindings, grid);
}

REDWOOD_KERNEL const char *redwood_metal_random_rdl(void) {
    return "from redwood.rdl import *\n"
           "from redwood.compiler.kernels.bindings import _random as bind\n"
           "physical_inputs = ()\n"
           "def pattern(*, shape, seed, offset = 0, distribution = \"uniform\", dtype = \"fp32\") -> tuple[Tensor, ...]:\n"
           "    return (Random(shape, seed=seed, offset=offset, distribution=distribution, dtype=dtype),)\n";
}

REDWOOD_KERNEL const RedwoodParameterSchema *redwood_metal_random_parameters(void) {
    static const RedwoodParameter fields[] = {
        {"count", "size_t", offsetof(RedwoodRandomParameters, count), NULL},
        {"seed", "uint64_t", offsetof(RedwoodRandomParameters, seed), NULL},
        {"offset", "uint64_t", offsetof(RedwoodRandomParameters, offset), NULL},
        {"distribution", "uint32_t", offsetof(RedwoodRandomParameters, distribution), NULL},
        {"dtype", "uint32_t", offsetof(RedwoodRandomParameters, dtype), NULL},
    };
    static const size_t outputs[] = {2};
    static const RedwoodParameterSchema schema = {
        sizeof(RedwoodRandomParameters), REDWOOD_ALIGNOF(RedwoodRandomParameters),
        sizeof(fields) / sizeof(fields[0]), fields, 0, 1, requirements, NULL, NULL, outputs, 1
    };
    return &schema;
}

REDWOOD_KERNEL const RedwoodCapabilities *redwood_metal_random_capabilities(void) {
    static const RedwoodCapabilities capabilities = {REDWOOD_KERNEL_ABI_VERSION, REDWOOD_CAP_METAL};
    return &capabilities;
}

#endif
