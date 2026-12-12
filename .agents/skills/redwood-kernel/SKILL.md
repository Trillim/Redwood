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

Use capability constants from `common.h`, including any required SIMD instructions and libraries.

## RDL and parameters

- `pattern` describes the computation and returns a tuple of output tensors
- Include all outputs and cache effects; keep pointer order consistent with the pattern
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
- Check cancellation at entry and between chunks, outside hot arithmetic loops
- Wait for all workers to stop accessing invocation memory before returning
- Return `REDWOOD_OK`, `REDWOOD_CANCELLED` or `REDWOOD_ERROR` as appropriate

## Metal execution

- Put Metal Shading Language under `#if defined(__METAL_VERSION__)` and C under `#else` in the same `.c` file. Define shared layout structs above the conditional using fields with matching sizes and alignment.
- Declare `REDWOOD_METAL_LIBRARY(name)` at file scope on the C side. Use the exported kernel name for `name` and require `REDWOOD_CAP_METAL`.
- Only shaders may read or write tensor, cache and scratch contents. C can inspect parameters, calculate offsets, choose shaders and prepare dispatches.
- Use a local `RedwoodMetalBinding` array in shader `[[buffer(i)]]` order. Bind a tensor or scratch pointer with zero constant bytes. For inline parameters use the address and byte size, up to 4096 bytes per binding.
- Set `RedwoodMetalGrid` to the total thread counts and threadgroup dimensions. Use `{0, 1, 1}` for automatic group width in a one-dimensional dispatch.
- Call `REDWOOD_METAL_DISPATCH(context, name, "shader_entry", bindings, grid)`. Propagate any non-OK status immediately. The backend owns synchronization and copies inline parameters during dispatch.

## Compilation

```sh
redwood kernels --backend BACKEND FILE.c
```

- Objects go in `$REDWOOD_HOME/<version>/kernels/<backend>/custom/`
- They are linked into `custom_kernels.so` alongside that directory
- Use unique symbols; recompiling a custom symbol replaces it, but shipped symbols cannot be replaced
- Do **NOT** edit kernel index files
- Compile the model again to use the updated kernel
