---
title: "Writing kernels"
description: "Implement a computation with the four-function native kernel contract."
section: "Extend Redwood"
order: 11
---

A kernel implements a model computation in C. It describes that computation in RDL so the compiler can match it, fill parameters and arrange execution.

A basic kernel can support only contiguous tensors, use no scratch, refuse input/output overlap and execute on one thread. Add more layout or threading support when it benefits the workload.

Use [redwood bench](kernel-bench.md) to check and measure an edited C file before installing it.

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

The context supplies cancellation and either a CPU thread pool or a Metal dispatch function. Use the supplied buffers and scratch. Do not allocate heap memory or retain invocation pointers. Follow the [buffer lifetime rules](kernel-memory.md) for your backend.

Return `REDWOOD_OK`, `REDWOOD_CANCELLED` or `REDWOOD_ERROR`. CPU tasks poll cancellation at entry and between bounded chunks of work. The Metal worker checks at dispatch. Follow the [cancellation rules](kernel-memory.md#cancellation-and-failure) for each backend.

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

For multiple dispatches, check each return value and propagate errors or cancellation immediately. The worker handles [ordering and synchronization](kernel-memory.md#metal-dispatch). Use the [shader error flag](kernel-memory.md#shader-errors) for failures detected on the GPU.

Build a custom kernel with `redwood kernels --backend metal my_add.c`. See [Metal setup](installation.md#metal-on-apple-silicon) for the required tools.

## Match the actual computation

The pattern must describe the kernel's math, including outputs, casts and cache effects. Prefer an existing higher-level composition when it fits; core operators can express unusual computations.

`bind` rejects unsupported dtypes, shapes or layouts with `ValueError`. A contiguous FP32 kernel should check that dtype and layout in its binder.

Prefer kernels that work across models. A tile of 256 tokens can process a longer sequence in chunks and handle a shorter final tile. Avoid requiring exactly 256 tokens just because the benchmark used that length. Specialize for a common operation such as single-token decode or a 3×3 convolution when measurements justify it. Put the actual restrictions in `bind` and check that other shapes still select a compatible implementation.

If several computations share a native implementation, declare [pattern variants](kernel-metadata.md#pattern-variants) with their input order. Kernel metadata can use version-specific compiler binding helpers. These helpers follow the installed Redwood version.

## Floating-point behavior

Do not read or change the thread's floating-point control settings. This includes probing the rounding mode with `fegetround()` or reading Arm FPCR or x86 MXCSR to choose an implementation.

When an operation requires a specific rounding rule, express it in the computation. For example, use an explicit round-to-nearest-even conversion for a quantizer that requires it. Keep checks on the values themselves, such as rejecting a nonfinite scale or verifying that a value survives an FP16 round trip.

## Capabilities

Return `REDWOOD_KERNEL_ABI_VERSION` and a bitmask using the defined constants. For example, an AVX2/FMA implementation declares both `REDWOOD_CAP_X86_AVX2` and `REDWOOD_CAP_X86_FMA`.

Give each implementation its own file and four exported symbols. A baseline NEON kernel requires `REDWOOD_CAP_NEON`. A separate dot-product implementation requires `REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_DOTPROD`. Include software requirements such as OpenBLAS or Accelerate too.

The compiler chooses from kernels whose required bits are all available. The worker checks them again when it loads a model. Leave device, OS, CPU vendor and instruction detection to the backend. Kernels can still choose tiles or shaders by shape, layout and dtype.

Stock and custom CPU kernels use `redwood_blas(context)` for BLAS and Accelerate calls. Only the backend loads libraries and resolves symbols. See [CPU library functions](kernel-metadata.md#cpu-library-functions) for the available functions, optional fallbacks and how to expose a new function.

## Compile and use

From a checkout, `uv run task kernels` builds the scalar and host CPU libraries. Select one backend with `uv run task kernels --backend BACKEND`. On Apple silicon, build the Metal library explicitly.

```sh
uv run task kernels --backend metal
```

For a custom kernel, pass the source file to the CLI as in the [scalar add example](kernel-example.md).

```sh
redwood kernels --backend scalar example_add.c
```

Objects go under `$REDWOOD_HOME/<version>/kernels/<backend>/custom/` and link into `custom_kernels.so` alongside it. Redwood manages the indexes.

Recompiling a custom symbol replaces it while retaining other custom kernels. Shipped symbols cannot be replaced; use a distinct symbol for another implementation. The compiler then considers compatible candidates for the same computation.

Compile the model again after changing kernels. Existing compiled models retain their selected libraries.

## Verify the result

Compile the same graph for the scalar reference and your target using separate output directories. These commands use the [add graph](kernel-example.md#compile-and-select) on Apple silicon.

```sh
redwood compile add.rdl --backend scalar --output reference
redwood compile add.rdl --backend metal --output candidate
```

1. Inspect `program` in the candidate's `executable.json`. Find the relevant `call` and check its `kernel` symbol, including inside loops and branches. A library can contain many unused symbols.
2. Run both bundles with the same inputs and weights using [Runtime](runtime.md). Compare integer and boolean results exactly. For floating point, use tolerances appropriate to the operation and dtype. Include odd sizes, supported layouts and repeated calls for stateful graphs.
3. Exercise cancellation and invalid inputs where applicable. Open a fresh session after cancellation or a native failure.
4. For performance claims, compare the target backend before and after the change. Check the selected kernels in both bundles, warm up and measure repeated end-to-end calls without competing workloads. Report the workload, dtypes, hardware, CPU thread count where applicable and baseline. Omit `--threads` for Metal.
