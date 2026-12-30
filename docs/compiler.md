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

Bind a safetensors file, a GGUF file, a PyTorch file (`.pt`, `.pth` or `.bin`), or a directory containing the weights. For sharded safetensors and PyTorch weights, pass the `.index.json` file. Its `weight_map` must map each tensor name to a shard filename in the same directory.

```sh
redwood compile model.rdl checkpoint=/path/to/model.pth
redwood compile model.rdl checkpoint=/path/to/pytorch_model.bin.index.json
```

In a directory, Redwood looks for safetensors first, then GGUF, then a PyTorch shard index such as `pytorch_model.bin.index.json`, then a single PyTorch file. Pass the file or index directly to select one of several checkpoints.

PyTorch and safetensors use the same quantization rules. Keep any required `config.json` beside the weights. Unsupported encodings, including PyTorch quantized tensors such as `qint8`, raise an error.

A single GGUF checkpoint with a GPT-2 BPE vocabulary and the Qwen 3.5 pre-tokenizer can supply its embedded tokenizer when no local tokenizer is present. Other tokenizer formats still require local assets.

A binding can also supply tokenizer or feature-extractor assets. Express an adapter's computation in RDL and supply its checkpoint path during compilation.

### Preparing weights in RDL

Use the original checkpoint names whenever possible. For example, a projection stored as BF16 can be requested as `Weight("base.proj.weight", dtype="grp_int4")`. The compiler handles the conversion.

For weights that need more than a dtype change, define `prepare(checkpoints)` in the RDL. The compiler calls it once before resolving graph weights. For example, this recipe combines two matrices that the graph reads as `BASE["gate_up.weight"]`.

```python
import numpy as np
from redwood.rdl import *

BASE = Model("base")

def prepare(checkpoints):
    base = checkpoints[BASE.root]
    weights = base.load()
    joined = np.concatenate((weights["gate.weight"], weights["up.weight"]))
    base.put("gate_up.weight", joined, dtype="bf16")
```

- `load()` exposes the original tensors to the graph and returns a read-only mapping of input names to NumPy arrays. Accessing a BF16 tensor converts it to FP32. Use `raw(name)` to read its original bits. Packed GGUF tensors require format-specific handling.
- `load("shard.st")` reads a named safetensors file from the bound directory without adding all its tensors to the graph. For custom formats, read data from `base.path` and register just the tensors the graph needs.
- `put(name, values)` adds or replaces a weight. By default, the NumPy dtype determines the stored dtype. For large matrices, fill `allocate(name, shape, dtype="fp16")` in slices. BF16 destinations accept raw 16-bit words.
- `reinterpret(name, dtype)` changes the interpretation of each element without changing its bits or width. For example, use `"uint8"` when the graph unpacks an 8-bit encoding itself.
- `metadata` exposes checkpoint metadata, including GGUF fields. For example, an RDL recipe can read a stored head order and call `reorder(name, indices)` with a NumPy permutation of complete rows. This preserves the original packed bytes.
- `config` contains the loaded checkpoint configuration. Changes affect weight resolution for this compilation only. Use `load(config=...)` to supply an explicit configuration in place of the source config.

RDL is executable Python. Review recipes before running them and treat checkpoint contents as data. The compiler removes temporary weights on success or failure. Recipes also run during `--dry-run` and can require substantial temporary disk space. Peak disk estimates include the prepared weights. Recipe array allocations depend on the operations in the RDL.

### Conversion memory

Redwood streams weight data from all three formats. It limits each payload read to 8 MiB and sizes conversion batches to account for padding and temporary arrays. Large weights can span many batches. A quantizer that needs one scale for a whole row or tensor can scan it twice.

The compiler also keeps checkpoint metadata and the graph in memory. Total memory use depends on these, conversion buffers and any kernel benchmarks you enable.

### PyTorch state dictionaries

Redwood reads dense tensor state dictionaries directly from little-endian `torch.save` files. It supports uncompressed ZIP archives and the older binary format with a storage table. The compiler reads tensor data in chunks, including slices, transposed views and tensors that share storage. Compilation requires neither PyTorch nor an intermediate safetensors file.

A state dictionary maps names to tensors. It can stand alone or sit inside other dictionaries. Redwood requires exactly one state dictionary per file. It rejects multiple state dictionaries even when they occur at different depths. For example, a checkpoint containing `{"run": {"weights": {"layer.weight": tensor}}}` exposes `layer.weight` to RDL. Wrapper keys do not change tensor names.

Save weights with `torch.save(model.state_dict(), "model.pth")`. Redwood interprets tensor metadata without running checkpoint code. Serialized Python models, TorchScript archives and custom tensor classes are unsupported.

### GGUF weights

Bind a GGUF v2 or v3 checkpoint. Version 3 supports both byte orders. For sharded weights, bind the directory containing the complete set or point to any numbered shard. Use a file path to select a checkpoint in a directory with several models or formats.

```sh
redwood compile model.rdl base=/path/to/model.gguf
redwood compile model.rdl base=/path/to/model-00001-of-00003.gguf
```

Use the names stored in the file, for example `BASE["blk.0.attn_q.weight"]`. Redwood preserves logical shapes and reads the declared tensor representations in chunks. RDL defines the architecture and inference procedure. GGUF metadata and nearby configuration files do not rename tensors or select model-specific conversions. Supply separate processing assets when your model needs them.

If any shard has a numbered filename, every shard in the set must use the same prefix and total, and each number must match its shard metadata. Keep unnumbered shards together in a directory containing only that checkpoint.

Redwood checks the shard numbers and counts, any declared tensor total, and the uniqueness of tensor names across the set. A shard can contain only metadata.

Redwood accepts F32, F16, BF16, I8, I16, I32 and I64 tensors and these packed formats.

| GGUF | Redwood |
| --- | --- |
| Q1_0 | `grp_binary` |
| Q2_K, Q3_K | `fp16` by default, decoded in chunks during compilation |
| Q4_0 | `grp_int4` |
| Q5_0 | `grp_int5` |
| Q6_K | `dubgrp_int6` |
| Q8_0, Q8_1, Q8_K | `grp_int8` |
| TQ1_0, TQ2_0, PTQ1_0 | `grp_ternary` |
| F8_E4M3 | `fp8_e4m3` with unit scales |
| MXFP4 | `mxfp4` |

Redwood repacks codes and rounds scales to BF16 for grouped integer, binary and ternary weights. An explicit `fp32` override uses the original scales. If a Q8_K scale overflows BF16, use `fp32` to retain it. MXFP4 keeps its original exponents. Q8_1 uses the GGML layout with an FP16 scale and sum followed by 32 signed bytes.

An unsupported tensor type anywhere in the checkpoint stops compilation, even if RDL does not reference that tensor. For example, Q4_K uses a different representation from Q4_0 and is unsupported.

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
