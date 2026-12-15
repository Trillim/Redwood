---
title: "Writing kernels"
description: "Implement a computation with the four-function native kernel contract."
section: "Extend Redwood"
order: 11
---

A kernel implements a model computation in C. It describes that computation in RDL so the compiler can match it, fill parameters and arrange execution.

A basic kernel can support only contiguous tensors, use no scratch, refuse input/output overlap and execute on one thread. Add more layout or threading support when it benefits the workload.

## One file, four exports

Keep each kernel in one `.c` file. Include `common.h` from Redwood and any needed system/SIMD headers. Keep helpers `static` in the same file.

Export exactly four functions using `REDWOOD_KERNEL`:

| Function | Job |
| --- | --- |
| `<name>` | Execute the computation |
| `<name>_rdl` | Return Python defining its `pattern` and parameter `bind` function |
| `<name>_parameters` | Describe the C parameter struct and memory requirements |
| `<name>_capabilities` | Declare the ABI version and required device/software features |

The [complete add example](kernel-example.md) shows these working together. [Metadata](kernel-metadata.md) covers binding and schemas; [memory and threading](kernel-memory.md) covers execution ownership.

## Execution signature

```c
REDWOOD_KERNEL RedwoodStatus redwood_scalar_example(
    void *const *outputs,
    const void *const *inputs,
    void *scratch,
    const void *parameters,
    const RedwoodKernelContext *context
);
```

Inputs and outputs are pointer arrays in the declared order. Parameters tell this implementation how to interpret them. Cache storage also comes through these bindings.

The context supplies cancellation and either a CPU thread pool or a Metal dispatch function. Use supplied memory and avoid heap allocations. Follow the [buffer lifetime rules](kernel-memory.md) for your backend.

Return `REDWOOD_OK`, `REDWOOD_CANCELLED` or `REDWOOD_ERROR`. Poll cancellation at entry and between bounded chunks of work, outside the innermost arithmetic loop where possible.

## Metal kernels

Keep the shader and host code in one `.c` file. Put the shader under `#if defined(__METAL_VERSION__)` and the C implementation under `#else`. Both compilers can read a shared layout struct above the conditional. The build embeds one compiled shader library in each host object.

Include `common.h` on the C side, declare `REDWOOD_METAL_LIBRARY(my_add)` at file scope and require `REDWOOD_CAP_METAL` in the capabilities function. The C function reads parameters, computes offsets and chooses the shader. Only the shader may read or write tensor, cache and scratch contents.

For example, a host function named `my_add` can dispatch a shader named `add` with two inputs, one output and a layout struct.

```c
const RedwoodMetalBinding bindings[] = {
    {inputs[0], 0}, {inputs[1], 0}, {outputs[0], 0}, {&layout, sizeof(layout)}
};
const RedwoodMetalGrid grid = {{count, 1, 1}, {0, 1, 1}};
return REDWOOD_METAL_DISPATCH(context, my_add, "add", bindings, grid);
```

Each position in the bindings array corresponds to the shader's `[[buffer(i)]]`. Use zero bytes for a tensor or scratch pointer. A positive size copies up to 4096 bytes of constants during dispatch. The grid gives the number of threads along each axis and the threadgroup dimensions. The worker chooses the group width when it is zero.

For multiple dispatches, check each return value and propagate errors or cancellation immediately. The worker handles [ordering and synchronization](kernel-memory.md#metal-dispatch).

Build a custom kernel with `redwood kernels --backend metal my_add.c`. See [Metal setup](installation.md#metal-on-apple-silicon) for the required tools.

## Match the actual computation

The pattern must describe the kernel's math, including outputs, casts and cache effects. Prefer an existing higher-level composition when it fits; core operators can express unusual computations.

`bind` rejects unsupported dtypes, shapes or layouts with `ValueError`. A contiguous FP32 kernel should check that dtype and layout in its binder.

Kernel metadata can use version-specific compiler binding helpers. These helpers follow the installed Redwood version.

## Capabilities

Return `REDWOOD_KERNEL_ABI_VERSION` and a bitmask using the defined constants. For example, an AVX2/FMA implementation declares both `REDWOOD_CAP_X86_AVX2` and `REDWOOD_CAP_X86_FMA`.

Give each implementation its own file and four exported symbols. A baseline NEON kernel requires `REDWOOD_CAP_NEON`. A separate dot-product implementation requires `REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_DOTPROD`. Include software requirements such as OpenBLAS or Accelerate too.

The compiler chooses from kernels whose required bits are all available. The worker checks them again when it loads a model. Keep hardware detection in the backend. Kernels can still choose tiles or shaders by shape, layout and dtype.

Stock and custom CPU kernels use `redwood_blas(context)` for BLAS and Accelerate calls. Only the backend loads libraries and resolves symbols. See [CPU library functions](kernel-metadata.md#cpu-library-functions) for the available functions, optional fallbacks and how to expose a new function.

## Compile and use

From a source checkout, `uv run task kernels` builds the built-in libraries. Use the CLI below to add your own kernel; source files are required.

```sh
redwood kernels --backend scalar example_add.c
```

Objects go under `$REDWOOD_HOME/<version>/kernels/<backend>/custom/` and link into `custom_kernels.so` alongside it. Redwood manages the indexes.

Recompiling a custom symbol replaces it while retaining other custom kernels. Shipped symbols cannot be replaced; use a distinct symbol for another implementation. The compiler then considers compatible candidates for the same computation.

Compile the model again after changing kernels. Existing compiled models retain their selected libraries.
