---
name: redwood-rdl
description: How to describe a model's computations in RDL for the compiler to optimize
---

# Redwood RDL

RDL (Redwood Description Language) is Python + Redwood defined component functions to describe the computations happening in any AI model. It is a compact way to represent a model at a high level and allow the compiler to optimize its inference.

RDL has certain core components which allow representing any computation, but may be verbose. These components can be used to define higher level reusable constructs like attention, mlp, lstm, normalizations etc. Custom components can be defined too, as long as they recursively decompose into core components.

RDL is not only used to describe model architectures, but also to specify the computations happening in kernels. This allows matching kernels to subgraphs in the model's inference and searching for optimized inference plans.

- One RDL file per model - `model.rdl`
- One import - `from redwood.rdl import *`
- One `Model` object per checkpoint directory; includes weights, lora adapters, encoder components etc - `W = Model("checkpoint")`
- Use constants, local functions and static Python loops to describe the model architecture - keep it simple
- Use the `Graph` context manager as the outermost scope to describe the model's end-to-end computation graph; this is where the compiler starts
- Prefer existing higher-level compositions
- Custom computations use core operators and optionally `@Construct` so the composition remains available for lowering and kernel matching
- Derive weight references from the model checkpoint variables; the references must match the layer names in the safetensors files
- Use `W["tensor.name"]` to use `tensor.name`'s weights as is, or `Weight(f"{W.root}.tensor.name", dtype=...)` for explicit storage dtypes
- For custom quantization, use `Weight(f"{W.root}.codes", raw=True)` for packed tensors and express decoding in RDL. Do not request a dtype conversion on raw words.
- Keep logical shapes, explicit casts and quantization semantics accurate
- Declare inputs/outputs in the outer graph
- Bound dynamic dimensions and scalar controls; only fixed cache capacities are supported
- Use RDL `If`/`While` for runtime decisions
- For a complete model, include all steps (for example, prefill, decode, token selection and stopping conditions for LLMs)
- Use token-major KV caches and explicit reads/writes
- Session state persists; every `run` starts with caches populated by the previous run; reuse policies like longest common prefix can be implemented in RDL using `ReusePrefix`
- Use `Materialize` for fixed-shape, weight-only transformations such as packing expert tables. It runs scalar kernels during compilation and holds the expression in memory.
- Use Redwood's input/output processing functions identifiers when they fit
