---
title: "Redwood documentation"
description: "Describe a model, compile it and run inference."
section: "Start Here"
order: 1
---

Redwood is a versatile inference engine. You describe a model in RDL, compile it against its checkpoint files, then run the compiled directory from Python or the CLI.

```text
application input -> preprocessing -> model computation -> postprocessing -> result
```

A compiled model can contain several cooperating parts, such as a text encoder, image generator and image decoder. Its inference runs on one backend.

## Start here

- [Installation](installation.md): set up Redwood, its workers and kernels
- [Quick start](quick-start.md): compile a model and run a request
- [CLI](cli.md): use `compile`, `run`, `kernels` and `version`

## Run models

Use [Model](model.md) when your application works with text, audio, images or other application values. Use [Runtime](runtime.md) when you already have the model's numerical tensors.

Both keep caches while they are open. Your application supplies conversation history; the RDL controls cache reuse. See [sessions and cancellation](sessions.md).

## Describe models

[RDL](rdl.md) is Python that builds a computation graph. Prefer its higher-level operations for familiar model blocks. Use core operators to describe unusual computations.

- [Graph and checkpoint declarations](rdl-graph.md)
- [Core tensor operations](rdl-operators.md)
- [Control flow](rdl-control-flow.md)
- [Caches](rdl-caches.md)
- [Dtypes and quantization](rdl-dtypes.md)
- [Higher-level compositions](rdl-layers.md)

The [compiler](compiler.md) chooses kernels and prepares memory. Its Python implementation is private; the public entry point is `redwood compile`.

## Extend Redwood

[Processing](processing.md) connects application data to the graph's inputs and outputs. You can use the supplied functions or [write custom callbacks](custom-processing.md).

[Kernels](kernels.md) implement model computations in C. Each exposes its RDL computation, parameter schema, requirements and execution function.

## Current scope

The CPU backends are `scalar`, `x86` and `neon`. Apple silicon Macs also support [Metal](installation.md#metal-on-apple-silicon). Hardware instructions and software libraries are capabilities of individual kernels. Compilation requires compatible kernels for the chosen operations, shapes and dtypes.

Build application services and conversation handling around the Python API.

For setup and execution problems, start with [troubleshooting](troubleshooting.md).
