---
title: "CLI reference"
description: "Arguments and behavior of public Redwood commands."
section: "Use Redwood"
order: 1
---

Redwood provides `compile`, `run`, `kernels`, `bench` and `version`. Use `--help` on a command for its arguments.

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
| `--dry-run` | Print validation results and byte estimates as JSON | Off |
| `--depth none\|low\|high` | Kernel search effort | `none` |
| `--threads N` | Tuning threads and default execution threads | CPU count reported to Python |
| `--max-input-size N` | Default bound for variable input dimensions | `4096` |

The [Metal backend](installation.md#metal-on-apple-silicon) targets Apple silicon. Omit `--threads` for Metal during compilation and execution. The GPU manages its own threads.

Compilation validates checkpoint paths early. Ctrl+C stops compilation and removes incomplete output. See [compiler](compiler.md) for bounds, search levels and artifacts.

### Estimate resources before compiling

```sh
redwood compile model.rdl checkpoint=/path/to/weights --dry-run
```

A dry run always uses `--depth none`. It checks kernel coverage for the inference graph on the requested backend and for each live `Materialize` expression on the scalar backend. It skips benchmarking and execution, reads only checkpoint metadata and writes no weights or model files. Checks that compare tensor values still require a full compile.

The JSON includes the backend, threads, processing specification, input and output dtypes and maximum shapes, warnings and errors. Validation errors give exit code 1.

- `disk.compiled` includes weights, constants, processing assets, kernels and the executable manifest. `disk.peak` also accounts for temporary weight storage before compaction.
- `memory.total` sums packed weights, constants, cache and arena for one session. All sizes are in bytes.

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

## `redwood bench`

```sh
redwood bench list [FILTER] [--backend BACKEND]
redwood bench calibrate [--backend BACKEND] [--threads N]
redwood bench plan MODEL.rdl [NAME=PATH ...] [--backend BACKEND] [--max-input-size N]
redwood bench model DIRECTORY STEP.npz [STEP.npz ...] [--threads N] [--stream] [--plan PLAN.json] [--split-generation CAP_INPUT] [--token-input NAME] [--token-axis N] [--profile-steps I,J | --timing-only] [--save-outputs DIR] [--probe-metal-weights] [--replace FILE.c ...]
redwood bench SYMBOL|FILE.c NAME=SHAPE[:DTYPE] ... [options]
```

Use `plan` to inspect the kernels selected at depth none without writing a bundle. Use `model` to measure step latency and each kernel’s share of profiled native time. Pass a symbol or source file to time an individual kernel, check its outputs and estimate its distance to the roofline. Every bench command writes JSON to stdout by default. Use `-o PATH` or `--output PATH` to write only to a new file. See [Profile kernels and models](kernel-bench.md) for examples.

## `redwood version`

```sh
redwood version
```

Print the installed package version. That version also selects the active data directory. The kernel ABI and artifact schema version are separate from this package version.
