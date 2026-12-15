---
name: redwood-kernel
description: Implement or optimize Redwood CPU kernels in C and Metal kernels in C and Metal Shading Language.
---

# Redwood Kernel

Implement one standalone kernel for a single backend.

## File structure

- Keep the kernel and its static helpers in one C file
- Only include `common.h` from Redwood; SIMD and system headers are allowed
- Export exactly 4 functions using `REDWOOD_KERNEL`

## Public functions

- `<kernel_name>`: Runs the computation; accepts outputs, inputs, scratch, parameters and context, in that order
- `<kernel_name>_rdl`: Returns Python source defining `pattern` and `bind`
- `<kernel_name>_parameters`: Returns the parameter struct layout, pointer counts, alignments and memory callbacks
- `<kernel_name>_capabilities`: Returns `REDWOOD_KERNEL_ABI_VERSION` and the required hardware/software bitmask

Use ABI v1 and OR together all the instructions and libraries this implementation may use in `required`. The backend detects hardware. The compiler admits a kernel only when all of its requirements are available, and the worker verifies them again at load time.

- Give each hardware or library variant a separate self-contained `.c` file and a unique set of four symbols. Duplicating code is fine.
- Keep device, OS, CPU vendor and instruction probes out of kernels. Never use the context or a cached flag to choose between capability sets.
- Keep scalar kernels free of explicit SIMD.
- Limit instruction-specific target attributes to compute functions so metadata and memory callbacks work on the baseline architecture.
- Shape, layout and dtype decisions can stay in a kernel when every path works with its declared requirements.
- For example, a NEON baseline declares `REDWOOD_CAP_NEON`. Its dot-product variant declares `REDWOOD_CAP_NEON | REDWOOD_CAP_NEON_DOTPROD`. Declare the same requirements on every platform that uses these instructions.
- Use only capability bits defined by the installed Redwood version. Adding a bit requires coordinated changes to Redwood's header, backend and compiler.

## RDL and parameters

- `pattern` describes the computation and returns a tuple of output tensors
- Include all outputs and cache effects; keep pointer order consistent with the pattern
- By default, C receives matched tensor inputs in pattern order. Set `physical_inputs` to a tuple of names in C pointer order to reorder inputs or omit metadata-only tensors.
- For additional computations handled by the same implementation, map each pattern function to its input tuple, e.g. `pattern_variants = {with_residual: ("x", "weight", "residual")}`. Each tuple must match the schema's input count. All patterns share the binder, parameter schema, capability mask and C entry point.
- `bind(context)` returns parameter values in a dictionary keyed by C field names
- Use the matched tensor shapes, dtypes and strides to fill parameters
- Keep runtime dimensions as expressions when filling parameters
- Declare physical packing separately from logical dtype through the `packings` mapping

## Memory

- `requirements` reports bytes needed for each input/output and scratch
- Reserve enough scratch for every supported input size within the declared bounds
- `can_alias` declares whether an output may overwrite an input; refuse it when unsafe
- Do **NOT** allocate heap memory; use supplied buffers, scratch and bounded stack temporaries
- Cache storage comes through input/output bindings; respect its position, capacity and layout
- Do **NOT** retain invocation pointers after returning

## CPU execution

- Use the thread pool supplied in the context; do **NOT** spawn threads and avoid writing races
- Poll `context->is_cancelled(context->cancellation_context)` at entry and between bounded chunks, including inside long pool tasks. Return `REDWOOD_CANCELLED` when set. Bound external calls too.
- Propagate the status from `context->thread_pool->run`. It waits for tasks to stop accessing invocation memory before returning.
- Return `REDWOOD_OK`, `REDWOOD_CANCELLED` or `REDWOOD_ERROR` as appropriate

## CPU library functions

- Stock and custom kernels must use the backend's read-only `redwood_blas(context)` table. Never load libraries or resolve symbols in a kernel.
- Declare `REDWOOD_CAP_PLATFORM_BLAS` for portable BLAS or `REDWOOD_CAP_ACCELERATE` for an Apple-only implementation. Both guarantee `sgemm`.
- Accelerate's `get_threading`, `set_threading`, `vector_exp`, `matmul_workspace` and `matmul` are optional. Check every pointer the path needs and fall back when one is missing. Cast BNNS pointers to their SDK signatures before calling them.
- If a function is absent from the installed `RedwoodBlas` table, use an available alternative or explain which backend support is missing. A custom kernel cannot extend the table.
- Exposing a new function requires Redwood to append a pointer to `RedwoodBlas`, resolve the symbol in the CPU backend and rebuild the worker and benchmark library. Recompile affected kernels against the matching header.

## Metal execution

- Put Metal Shading Language under `#if defined(__METAL_VERSION__)` and C under `#else` in the same `.c` file. Define shared layout structs above the conditional using fields with matching sizes and alignment.
- Declare `REDWOOD_METAL_LIBRARY(name)` at file scope on the C side. Use the exported kernel name for `name` and require `REDWOOD_CAP_METAL`.
- Embed one shader library per kernel. Give a native BF16 implementation its own file, library and symbols and declare `REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16`.
- Only shaders may read or write tensor, cache and scratch contents. C can inspect parameters, calculate offsets, choose shaders and prepare dispatches.
- Use a local `RedwoodMetalBinding` array in shader `[[buffer(i)]]` order. Bind a tensor or scratch pointer with zero constant bytes. For inline parameters use the address and byte size, up to 4096 bytes per binding.
- Set `RedwoodMetalGrid` to the total thread counts and threadgroup dimensions. Use `{0, 1, 1}` for automatic group width in a one-dimensional dispatch.
- Call `REDWOOD_METAL_DISPATCH(context, name, "shader_entry", bindings, grid)`. Propagate any non-OK status immediately. The backend owns synchronization and copies inline parameters during dispatch.
- The worker checks cancellation at dispatch. Poll `context->is_cancelled(context->cancellation_context)` during long host-side work. Submitted shaders can run to completion.
- To report a shader error, bind `{NULL, 0}` at slot `i` and declare `device atomic_uint *error [[buffer(i)]]` in the shader. Guard invalid accesses and call `atomic_store_explicit(error, 1u, memory_order_relaxed)` on failure. Leave the flag set for the worker to check and clear at synchronization.

## Compilation

For a custom kernel, choose `scalar`, `x86`, `neon` or `metal` as the backend on a compatible host.

```sh
redwood kernels --backend BACKEND FILE.c
```

- Objects go in `$REDWOOD_HOME/<version>/kernels/<backend>/custom/`
- They are linked into `custom_kernels.so` alongside that directory
- Use unique symbols; recompiling a custom symbol replaces it, but shipped symbols cannot be replaced
- Do **NOT** edit kernel index files
- Compile the model again to use the updated kernel

From a Redwood source checkout, `uv run task kernels` builds the built-in scalar and host CPU libraries. Use `uv run task kernels --backend BACKEND` for one backend. On Apple silicon, build Metal explicitly with `uv run task kernels --backend metal`. Compiling Metal requires Clang and the Metal Toolchain. The build finds `metal` and `metallib` through `xcrun` or `REDWOOD_METAL_TOOLCHAIN`.

## Verification

- Compile the same graph and weights with `redwood compile model.rdl --backend scalar --output reference` and the target backend with a separate output directory. Add the same checkpoint bindings to both commands.
- Inspect `program` in the target's `executable.json`. Check the `kernel` field of the relevant `call`, including nested branches and loops. Compiling a library alone does not establish selection.
- Run both bundles with identical inputs. Compare integer and boolean outputs exactly and floating-point outputs with tolerances appropriate to the operation and dtype. Check odd sizes, supported strides, boundary cases and repeated calls for cache effects.
- Check cancellation and applicable failure paths. Use a fresh session after cancellation or a native error.
- For optimizations, compare end-to-end performance before and after the change on the same target. Warm up and repeat runs without competing work. Report the workload, dtypes, hardware features, CPU thread count where applicable and baseline. Omit `--threads` for Metal.
