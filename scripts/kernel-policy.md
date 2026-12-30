# Stock kernel checks

Run `uv run task lint` from the checkout. The same gate runs in `uv run task check`.
It reads `redwood/kernels` only. It never loads kernel code, executes embedded
RDL, runs a benchmark or inspects kernels supplied to the compiler by a user.

Use Clang with headers for AArch64 and x86-64. On macOS, install the Command
Line Tools. Linux hosts also need the development headers for the other
architecture. Missing toolchains and parse failures stop the check. Clang
checks the host platform's active C branches. The source checks also see
inactive branches. The Metal pass preprocesses shader declarations without
the Metal SDK.

## Review guide

The [kernel standard](../.agents/skills/redwood-kernel/SKILL.md) defines the
rules. Use this table when reviewing a change. A passing check covers the
forms in the middle column. Check the last column against the changed code.

| Area | CI rejects | Review |
| --- | --- | --- |
| Files and ABI | Other implementation files, local headers, extra exports, mismatched signatures, nonstatic helpers and duplicate names | Physical pointer order and intended layouts |
| Allocation and ownership | VLAs, known allocators, unapproved external functions, mutable static pointers and most writable global storage | Escapes through aggregates and task lifetimes |
| Capabilities | Unknown or foreign bits, missing target features, explicit scalar SIMD patterns, target attributes reachable from metadata, unreviewed assembly forms | Every instruction needs the declared capabilities. Keep independent variants separate and avoid extra bits |
| Hardware and FP state | Known probe, loader and floating-point control APIs, unrecognized NEON instruction encodings | Nonfinite values, scaling and rounding |
| Dispatch | Discarded results, callback aliasing, status assignments without a recognized check or return, missing CPU entry cancellation return | Propagation on all paths, polling intervals, bounded calls and task partitioning |
| BLAS | Mismatch with declared BLAS capabilities, missing optional callback checks and missing thread restore patterns | Guard dominance, fallback behavior, oversubscription and restoration on every exit |
| Matching | Invalid embedded Python, missing pattern or bind, invalid direct return forms and mismatched literal bind keys | Tuple and dictionary results through helpers, exact math and effects, layout guards, runtime expressions and generality beyond benchmark shapes |
| Memory | Incomplete schema forms, missing requirements callback, short fixed alignment vectors and zero literal scratch alignment | Byte spans, overflow, scratch for all paths and alias safety including null parameters |
| Metal | Host access through tensor or scratch aliases, invalid shader index order, missing literal entries or slots, inline tensor bytes, oversized literal constants and misplaced error flags on resolved bindings | Dynamic entry selection, computed sizes, argument meaning, grids, shader bounds and error signaling |

The checker uses Clang's typed syntax tree and declaration identities. It
follows references from metadata to helpers and propagates opaque Metal
handles through local aliases and helper parameters. It recognizes the
library's status handling idioms. It does not prove arbitrary control flow.
The host pass type checks large constant tables in full and elides their
initializers from the JSON tree to limit memory use.

When introducing a new facility, extend the relevant rule and show that
a prohibited example still fails. Avoid exceptions keyed to kernel names.
