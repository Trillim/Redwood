---
title: "Compiler"
description: "Bind checkpoints, choose compilation settings and produce a runnable directory."
section: "Use Redwood"
order: 2
---

The compiler turns RDL and checkpoints into a directory the runtime can execute. Its public interface is `redwood compile`.

```sh
redwood compile model.rdl checkpoint=/path/to/model
```

The Python passes and intermediate records are private. Applications should use the CLI to compile and `redwood.runtime` to execute the result.

## Checkpoint bindings

The model file declares checkpoint names:

```python
from redwood.rdl import *

BASE = Model("base")
ADAPTER = Model("adapter")
```

Supply those names on the command line:

```sh
redwood compile model.rdl base=/path/to/base adapter=/path/to/adapter
```

The strings passed to `Model` supply the binding names. A reference such as `BASE["layer.weight"]` resolves `layer.weight` from the `base` binding.

Paths must exist and be readable. You can bind a safetensors file, a sharded safetensors checkpoint, a GGUF file or a directory containing a checkpoint. A binding can also supply tokenizer or feature-extractor assets.

Quantized checkpoints need a supported interpretation of their codes, scales and configuration.

Express the adapter's computation in RDL and supply its checkpoint path during compilation.

### GGUF weights

Bind a single little-endian GGUF v2 or v3 file. For a directory with multiple GGUF files or a mix of formats, use the file path to select the GGUF checkpoint.

```sh
redwood compile model.rdl base=/path/to/model.gguf
```

Use the names stored in the file, for example `BASE["blk.0.attn_q.weight"]`. The compiler reads weights in chunks and skips embedded tokenizer data. Supply separate processing assets when your model needs them.

Redwood accepts F32, F16, BF16, I8, I16, I32 and I64 tensors and these packed formats.

| GGUF | Redwood |
| --- | --- |
| Q1_0 | `grp_binary` |
| Q4_0 | `grp_int4` |
| Q5_0 | `grp_int5` |
| Q6_K | `dubgrp_int6` |
| Q8_0 | `grp_int8` |
| MXFP4 | `mxfp4` |

The compiler preserves packed codes and rounds FP16 scales to BF16 for Redwood's grouped integer and binary formats. An explicit `fp32` weight override uses the original FP16 scales. MXFP4 keeps its original scales. An unsupported tensor type anywhere in the file stops compilation.

## Input bounds

The compiler plans storage before execution. Variable input dimensions therefore need upper bounds. An RDL input's `maximum_shape` takes precedence; otherwise `--max-input-size` supplies the dimension bound, defaulting to 4096.

Set cache capacities and generation limits separately in RDL. For an 8192-token prompt, the cache must also have room for the prompt and any generated tokens.

Scalar controls affecting allocation also need useful bounds in the model. See [graph inputs](rdl-graph.md#input).

## Search levels

| Depth | What Redwood does |
| --- | --- |
| `none` | Pick compatible kernels using heuristics, without benchmarking |
| `low` | Measure alternative kernels for the selected computations |
| `high` | Also explore alternative fused and composed implementations |

Start with `none`. Use more search when compilation time is worthwhile for a model you will run repeatedly.

Measurements use the selected machine and thread count. Exact workloads and search algorithms are implementation details and may change. The benefit of deeper search depends on the model and request size.

## Compilation flow

```text
RDL + checkpoints
      -> validate references and infer shapes/dtypes
      -> simplify computation and select kernels
      -> pack weights and plan execution/memory
      -> verify and publish a compiled directory
```

Kernel selection considers the computation, supported dtypes/layouts and available hardware/software. It can retain different choices for different workload sizes. Memory planning reuses intermediate storage after its consumers finish; caches remain persistent state.

Logical dtypes come from the model and supported promotion rules. Physical packing is chosen for the selected kernels.

## Output

The compiled directory contains:

| Item | Purpose |
| --- | --- |
| `executable.json` | Inputs, outputs, execution, memory and kernel requirements |
| `weights.bin` | Logical weight metadata and prepared tensor payloads |
| Kernel libraries | Selected native implementations |
| Processing assets, when declared | Local tokenizer and feature-extractor files |

Use the compiler to write these artifacts and the runtime to read them.

The default location is `$REDWOOD_HOME/<installed-version>/compiled/<model-name>/`. With one binding, its directory name supplies the model name, or the parent name for a checkpoint file. Otherwise the RDL filename supplies it.

Use `--output` for an explicit path. Existing output is refused. Compilation writes to a temporary sibling directory, verifies the result, then renames it into place. Failure or Ctrl+C removes incomplete output.

For all flags, see [CLI](cli.md). For storage and compatibility, see [files and versions](files-and-versions.md).
