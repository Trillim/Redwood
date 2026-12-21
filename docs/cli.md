---
title: "CLI reference"
description: "Arguments and behavior of public Redwood commands."
section: "Use Redwood"
order: 1
---

Redwood has four public commands: `compile`, `run`, `kernels` and `version`. Use `--help` on a command for its arguments.

## `redwood compile`

```sh
redwood compile model.rdl checkpoint=/path/to/weights [options]
```

Supply each checkpoint as a named `NAME=PATH` argument.

| Argument or option | Meaning | Default |
| --- | --- | --- |
| `model.rdl` | Program describing the model's computation | Required |
| `NAME=PATH` | A checkpoint or processing-asset binding | As required by the RDL |
| `--output PATH` | New compiled model directory | Versioned `compiled/` directory |
| `--backend scalar\|x86\|neon\|metal` | Target backend | Host backend |
| `--depth none\|low\|high` | Kernel search effort | `none` |
| `--dry-run` | Validate the model and print a JSON estimate at depth `none` | Off |
| `--threads N` | Tuning threads and default execution threads | CPU count reported to Python |
| `--max-input-size N` | Default bound for variable input dimensions | `4096` |

The [Metal backend](installation.md#metal-on-apple-silicon) targets Apple silicon. Omit `--threads` for Metal during compilation and execution. The GPU manages its own threads.

Compilation validates checkpoint paths early. Ctrl+C stops compilation and removes incomplete output. See [compiler](compiler.md) for bounds, search levels and artifacts.

### Check a model before compiling

```sh
redwood compile model.rdl checkpoint=/path/to/model --dry-run
```

Redwood runs the RDL, checks checkpoint metadata and processing assets, selects kernels and plans memory. It always uses `--depth none`, even if you supply another depth. It skips benchmarks, weight conversion and model writes.

Read the JSON object from stdout. Exit code 0 means planning succeeded. On failure, the command exits with code 1 and returns `errors` and `warnings` without estimates. A successful plan can still fail during compilation, for example if two copies of a tied weight contain different values.

All sizes are in bytes.

| Field | Estimate |
| --- | --- |
| `disk.compiled` | Final model files, including headers, processing assets, kernel libraries and the executable manifest |
| `disk.peak` | Additional disk space needed at depth `none`. Redwood writes only selected weights and renames the finished directory, so this equals `disk.compiled` |
| `memory.weights` | Packed weight data, including alignment gaps and counting shared data once |
| `memory.constants` | Constant tensor storage |
| `memory.cache` | Persistent cache at full capacity |
| `memory.arena` | Intermediate tensors and kernel scratch space after buffer reuse |
| `memory.total` | Sum of the four memory fields for one session |

The disk estimates exclude the original checkpoint and filesystem overhead. Session memory excludes runtime overhead, processing and external input and output arrays. Peak compiler memory depends on graph construction and conversion buffers, so the report omits it.

The report also includes `backend`, `threads` and the compiled `processing` specification, or `null` if none is declared. The `inputs` and `outputs` objects map tensor names to their dtype and maximum shape. For example, a variable-length token input with `--max-input-size 512` can appear as follows.

```json
{
  "inputs": {
    "tokens": {"dtype": "int32", "maximum_shape": [512]}
  }
}
```

## `redwood run`

```sh
redwood run COMPILED_DIRECTORY [--threads N] [--output PATH]
```

Pass the directory produced by the compiler. `--threads` overrides the compiled default. `--output` selects an audio or image output file.

Input comes from standard input, one request per line. A line beginning with `{`, `[` or `"` is parsed as JSON. Other nonempty lines are passed as text. The processor then validates the request.

For a standard text model, either of these is a request:

```text
Explain attention briefly.
{"messages":[{"role":"user","content":"Explain attention briefly."}],"reset":true}
```

The CLI prints text results. Audio defaults to `output.wav` and images to `output.png`; later requests receive numbered filenames. Other results are printed as JSON. Ctrl+C or termination cancels the active session.

The CLI uses [Model](model.md), including its processors. Your application supplies conversation history.

## `redwood kernels`

```sh
redwood kernels [--backend scalar|x86|neon|metal] FILE.c [FILE.c ...]
```

Compile the supplied kernels and relink the custom library while retaining other custom kernels. At least one source file is required. Recompiling a custom symbol replaces that implementation; built-in symbols cannot be replaced through this command.

The backend defaults to the host backend. Builds target the current host. Use [kernel authoring](kernels.md) for the four-function contract and capability declarations.

## `redwood version`

```sh
redwood version
```

Print the installed package version. That version also selects the active data directory. The kernel ABI and artifact schema version are separate from this package version.
