---
name: redwood-kernel
description: Implement, optimize or review Redwood CPU kernels in C and Metal kernels in C and Metal Shading Language.
---

# Redwood kernels

## Kernel don'ts

- **No heap allocations or variable-length stack arrays.** Use supplied buffers, declared scratch and fixed-size stack temporaries.
- **No retained invocation pointers.** Finish all CPU tasks before returning.
- **No capability detection.** Leave device, OS, vendor and instruction probes to the backend. Keep capability bits in the capabilities export. Do not branch on target architecture or instruction macros such as `__aarch64__`, `__x86_64__`, `FP_FAST_FMAF` or `__FMA__`. Choose tiles and instruction paths using workload shape and worker count. Reserve platform guards for platform APIs.
- **No floating-point mode probes or changes.** Never use `fegetround()`, Arm FPCR or x86 MXCSR. Express required rounding in the math. Keep checks for nonfinite values, invalid scales and lossy conversions.
- **No mixing capability sets.** Give each hardware or library variant its own file and symbols. Never add capability bits to influence selection.
- **No explicit SIMD in scalar kernels.** Apply instruction-specific target attributes only to compute functions. Metadata and memory callbacks must run on the baseline architecture.
- **No library loading or symbol lookup.** Use `redwood_blas(context)` for BLAS and Accelerate.
- **No spawning threads or oversubscribing the CPU.** Use `redwood_run_blas` for independent pool tasks that call BLAS.
- **No benchmark-specific shapes.** A 256-token prefill tile should handle other sequence lengths and partial tiles. Specialize for common operations such as single-token decode or 3×3 convolution when measurements justify it.
- **No host access to Metal tensor, cache or scratch contents.** Only shaders may read or write them.
- **Never swallow errors or cancellation.** Propagate each pool or dispatch status before continuing.

## One file, four exports

Keep each kernel in one self-contained `.c` file. Only include `common.h` from Redwood. System and SIMD headers are allowed. Keep C helpers `static` and export exactly four functions with `REDWOOD_KERNEL`.

| Function | Contract |
| --- | --- |
| `<name>` | Compute with outputs, inputs, scratch, parameters and context, in order. |
| `<name>_rdl` | Return Python defining `pattern` and `bind`. |
| `<name>_parameters` | Describe struct layout, pointer counts, alignments and memory callbacks. |
| `<name>_capabilities` | Return `REDWOOD_KERNEL_ABI_VERSION` and the OR of all required hardware and library bits. |

Use existing bits. A new capability needs matching definitions in `redwood/kernels/common.h` and `redwood/compiler/kernels/native.py` plus backend detection.

## Matching and memory

- Return a tuple from `pattern`. Match exact math, casts, outputs and cache effects. Use `physical_inputs` for C pointer order, `pattern_variants` for shared implementations and `packings` for physical formats.
- Return a dictionary keyed by C fields from `bind(context)`. Reject unsupported shapes, strides, dtypes and attributes with `ValueError`. Preserve runtime expressions.
- Report physical byte spans in `requirements`, including strides and packing. Guard against overflow. Size scratch for every path within the bounds, including smaller shapes.
- Grant `can_alias` only when overwriting an input is safe across all tasks. `NULL` parameters ask for shape-independent permission. Return false if unsure.

## CPU

- Use separate multiplication and addition in scalar kernels. For x86 FMA, target `fma` on the compute function and declare `REDWOOD_CAP_X86_FMA`.
- Partition writes and scratch across `context->thread_pool->run` tasks. Poll `context->is_cancelled(context->cancellation_context)` at entry and between bounded chunks inside tasks. Bound external calls too. Return `REDWOOD_CANCELLED` when stopped.
- Declare `REDWOOD_CAP_PLATFORM_BLAS` or Apple-only `REDWOOD_CAP_ACCELERATE`. Both guarantee `sgemm`. Check optional callbacks and provide fallbacks. Restore threading settings on every exit.

## Metal

- Compile the same file twice. Put shared layouts above `#if defined(__METAL_VERSION__)`, shaders inside it and host C under `#else`.
- Declare `REDWOOD_METAL_LIBRARY(name)` and require `REDWOOD_CAP_METAL`. Native BF16 variants also require `REDWOOD_CAP_METAL_BF16`.
- Order bindings by `[[buffer(i)]]`. Use zero constant bytes for buffers and up to 4096 bytes per inline constant. Guard invalid accesses and signal shader errors through the shared `{NULL, 0}` atomic flag.
- Pass total thread counts and group dimensions to `REDWOOD_METAL_DISPATCH`. The worker handles synchronization and checks cancellation at dispatch. Poll during lengthy host preparation.

## Build and verify

1. Build stock kernels with `uv run task kernels --backend BACKEND` or custom kernels with `redwood kernels --backend BACKEND FILE.c`. Use unique symbols. Never edit kernel indexes.
2. Recompile the same graph and weights for scalar and target in separate directories. Confirm the selected `kernel` in `executable.json` under `program`, including loops and branches.
3. Compare identical inputs. Require exact integer and boolean results and dtype-appropriate floating-point tolerances. Check tails, strides, cache reuse, cancellation and errors. Start a fresh session after cancellation or failure.
4. For optimizations, warm up and repeat end-to-end runs without competing work. Report workload, dtypes, hardware features, CPU thread count and before/after timings. Omit `--threads` for Metal.

In a Redwood checkout, see `docs/kernel-example.md` for a complete kernel, `docs/kernel-metadata.md` for binding and BLAS, and `docs/kernel-memory.md` for buffer ownership and dispatch.
