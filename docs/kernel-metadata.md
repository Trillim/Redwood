---
title: "Kernel metadata"
description: "Describe the RDL computation, bind C parameters and report requirements."
section: "Extend Redwood"
order: 12
---

Metadata connects a mathematical operation to one native implementation. There are three questions: what does it compute, which inputs can it handle, and what must be passed to C?

## RDL pattern and binding

`<name>_rdl()` returns a string of Python source. It defines `pattern` and `bind`. For a contiguous FP32 add implementation, the metadata can look like this:

```python
from redwood.rdl import *
from redwood.compiler.kernels.bindings import _contiguous_binary, _contiguous_strides


def pattern(a: Tensor, b: Tensor) -> tuple[Tensor, ...]:
    return (Add(a, b),)


def bind(context):
    output = context.outputs[0]
    strides = _contiguous_strides(output.shape)
    if output.dtype != "fp32" or (output.strides or strides) != strides:
        raise ValueError("requires contiguous FP32 output")
    return {"count": _contiguous_binary(context)["count"]}
```

The [add example](kernel-example.md) supplies the matching C schema and execution function.

`pattern` takes named tensor arguments and returns a tuple of results. Matching compares the computation described by the pattern. Expose cache effects when the implementation reads or updates persistent state.

`bind` returns a dictionary whose keys match C parameter field names. In this example, `count` supplies the element count. It also rejects unsupported inputs through the helper. The helper returns additional fields used by other kernels; return only those in this kernel's schema.

## Pattern variants

By default the compiler passes the matched tensor inputs to C in pattern order. Set `physical_inputs` to a tuple of binding names in native pointer order to reorder inputs or omit tensors used only for metadata.

One implementation can accept several computations. For example, the Metal linear kernel can add a bias vector or a residual matrix. Its RDL metadata can declare both forms.

```python
from redwood.rdl import Add, Cast, Linear, Tensor


def pattern(x: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, ...]:
    return (Linear(x, weight, bias=bias),)


def with_residual(x: Tensor, weight: Tensor, residual: Tensor) -> tuple[Tensor, ...]:
    return (Add(residual, Cast(Linear(x, weight), "bf16")),)


physical_inputs = ("x", "weight", "bias")
pattern_variants = {with_residual: ("x", "weight", "residual")}
```

Each key is a pattern function. Its value orders that pattern's native inputs. Both forms use the same `bind`, parameter schema, capability requirements and C entry point. Each tuple must supply exactly the schema's input count. Here `inputs[2]` holds either the bias or the residual. The binder can check `"residual" in context.inputs` to select the strides and preserve the cast before addition.

## Binding context

| Field | Contents |
| --- | --- |
| `inputs` | Pattern argument names mapped to tensor information |
| `outputs` | Tensor information in output order |
| `attrs` | Matched operation attributes, such as an axis or epsilon |

Tensor information includes logical dtype, shape, maximum shape and strides. Dimensions and strides may contain runtime expressions. Preserve those expressions when filling parameters.

Use `ValueError` to reject unsupported combinations. Matching can then consider another implementation.

Binding objects and helpers currently live in the private compiler module and can change with the installed version. Kernel authors target that version; application code should use the public RDL/runtime APIs.

## Parameter schema

`<name>_parameters()` returns a pointer to a `RedwoodParameterSchema` that remains valid while the library is loaded.

| Schema information | Purpose |
| --- | --- |
| Struct size and alignment | Allocate a correctly laid-out parameter block |
| Field names, types and offsets | Put each bound value in the correct C field |
| Input/output counts | Match pointer arrays to the implementation |
| Input/output and scratch alignments | Arrange compatible storage |
| `requirements` | Calculate input/output byte spans and scratch bytes |
| `can_alias` | Grant safe output/input overwrite permissions |

Describe field offsets with `offsetof`. Supported scalar field types are `size_t`, `int32_t`, `uint32_t`, `int64_t`, `uint64_t` and `float`. An array field identifies the parameter field containing its length; the C field itself is a pointer to those elements.

For a simple `struct { size_t count; }`, the binding returns `{"count": ...}` and the schema describes one `size_t` field. `requirements` can then report `count * sizeof(float)` bytes per FP32 tensor and zero scratch.

See [memory requirements](kernel-memory.md) before adding views, aliasing, cache destinations or shared scratch.

## Physical packing

Logical dtype says what numbers the tensor represents. Packing says how a particular implementation stores/accesses them.

The optional `packings` metadata maps pattern input names to required physical format names.

The compiler selects physical packing to satisfy kernel requirements. Model authors choose logical dtypes in RDL.

## Capability schema

`<name>_capabilities()` returns a persistent `RedwoodCapabilities` with `abi_version` and `required` fields. Use `REDWOOD_KERNEL_ABI_VERSION` and OR the required constants together.

Hardware bits belong to the backend. Software bits include `REDWOOD_CAP_LIBM`, `REDWOOD_CAP_OPENBLAS` and `REDWOOD_CAP_ACCELERATE`. `REDWOOD_CAP_PLATFORM_BLAS` selects Accelerate on Apple platforms and OpenBLAS elsewhere.

Declare every feature the implementation can use. For example, put a Metal 3.0 kernel requiring `REDWOOD_CAP_METAL` in one file. Put the native BF16 variant in another file and declare `REDWOOD_CAP_METAL | REDWOOD_CAP_METAL_BF16`. The build targets Metal 3.1 for that variant. Each object contains one library and exports its own four functions.

The compiler checks `(required & available) == required` before matching a kernel. The worker validates the selected kernel's requirements when loading the model. ABI v1 keeps the device capability mask out of the kernel execution context.

Declare only the capabilities the implementation needs. Never add a bit to raise selection priority. A new capability requires matching definitions in `redwood/kernels/common.h` and `redwood/compiler/kernels/native.py`, plus detection in the relevant backend. Use the same bit for a given feature on every platform that supports that backend.

Metadata functions and memory callbacks must run on the baseline architecture. Apply target attributes only to computation functions. Scalar kernels use portable code without explicit SIMD.

## CPU library functions

The CPU backend loads the platform BLAS provider once. Stock and custom kernels use the read-only `RedwoodBlas` table returned by `redwood_blas(context)`. Kernels must never load libraries or resolve symbols themselves.

Declare `REDWOOD_CAP_PLATFORM_BLAS` for portable BLAS calls or `REDWOOD_CAP_ACCELERATE` for an Apple-only implementation. The x86 packed OpenBLAS layout also requires `REDWOOD_CAP_OPENBLAS_PACKED`.

| Table field | Library function | Availability |
| --- | --- | --- |
| `sgemm` | `cblas_sgemm` for FP32 matrix multiplication | Guaranteed when the declared BLAS provider is available |
| `get_threading` | `BLASGetThreading` or a single-thread check using `openblas_get_num_threads` | Optional on Accelerate and OpenBLAS |
| `set_threading` | `BLASSetThreading` | Optional on Accelerate |
| `vector_exp` | `vvexpf` for elementwise exponentials | Optional on Accelerate |
| `matmul_workspace` | `BNNSMatMulWorkspaceSize` | Optional on Accelerate |
| `matmul` | `BNNSMatMul` | Optional on Accelerate |

Call `sgemm` directly. Optional pointers are `NULL` when the provider lacks that function. Check every pointer a path needs and provide a fallback. For example, check both threading callbacks before changing a setting you need to restore. Cast the BNNS pointers to their SDK signatures before calling them.

Use `redwood_run_blas(context, count, task, data)` for independent tasks that call BLAS. It temporarily selects single-threaded Accelerate on each worker and restores the previous mode when the task returns. With single-threaded OpenBLAS it uses the pool directly. If BLAS can use multiple threads and lacks per-thread controls, or its mode is unknown, the caller runs the tasks sequentially. Redwood leaves process-wide OpenBLAS settings unchanged.

### Exposing another function

1. Append a function pointer to `RedwoodBlas` in `redwood/kernels/common.h`. Preserve the order of existing fields.
2. Resolve the symbol in `load_blas()` in `redwood/backends/cpu/blas.cpp`. Leave optional entries `NULL` when unavailable. If a kernel requires the function and has no fallback, declare a capability that the backend advertises only when the function exists.
3. Rebuild the CPU worker with `uv run task build-cpu` and recompile the affected kernels against the updated header. Use the same backend revision for the CPU benchmark library. A source checkout builds it on demand unless a prebuilt copy is installed.
4. Verify the kernel with the function available and unavailable. Update the table above.

An older backend has no storage for a newly appended field. Even checking that field for `NULL` requires the updated backend.
