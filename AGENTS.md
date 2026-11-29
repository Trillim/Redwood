# Redwood

## What is Redwood?

Redwood is an open source inference engine. The goal is the flexibility of PyTorch with peak hardware performance for inference.

- **RDL:** Describes model architecture and the full inference procedure
- **Compiler:** Converts RDL graphs and checkpoints into executable models
- **Runtime:** Provides the public interface for running compiled models and managing sessions
- **Backends:** Manage hardware resources, memory and execution
- **Kernels:** Implement model computations efficiently on the target hardware
- **Processing:** Converts application inputs into tensors and model outputs into usable results

## How to help

### Compiler

Discuss improvements and their tradeoffs, then implement the agreed changes. Focus on graph optimization, kernel matching and selection, scheduling, weight handling and memory reuse. Compiler internals are private and can evolve as needed.

### RDL

Add reusable compositions when they make model authoring simpler. Build them from existing core operators and keep the full inference procedure in the model's `.rdl` file.

Treat core operators as fixed. New dtypes can be added as needed. Any other core change needs an exceptional reason and agreement with the user. First establish why the existing core cannot express the required computation.

Use the [RDL writing skill](.agents/skills/redwood-rdl/SKILL.md).

### Backends

Support additional hardware, including GPUs, and extend support for hardware features. Implement resource allocation, execution and capability detection while preserving memory ownership and cancellation guarantees.

### Kernels

When asked to improve performance, add or optimize kernels in the stock library. Follow the four-function kernel standard and keep each implementation self-contained.

Check correctness against the scalar reference. Benchmark the model being optimized and verify that the compiler selects the kernel for the target workload. Report the workload, dtypes, hardware features, thread count and comparison baseline. Run benchmarks without competing work.

Use the [kernel writing skill](.agents/skills/redwood-kernel/SKILL.md).

### Processing

Add preprocessing and postprocessing functions to `redwood.processing` when new models need them. Reuse existing utilities and declare standard defaults in the model's RDL where appropriate.

Use the [processing skill](.agents/skills/redwood-processing/SKILL.md).

## Implementation

- Keep implementations simple, consistent and within the requested scope
- Focus on type safety; use strict mypy checks and avoid `Any`
- Use type inference where sufficient and explicit annotations where needed
- Use Pydantic for external inputs and dataclasses for internal records, grouped in `<module>_pydantic_models.py` and `<module>_dataclasses.py` respectively
- Keep helpers private and expose only the interfaces users need

The public Python modules are `redwood.rdl`, `redwood.processing` and `redwood.runtime`. Backend implementations and compiler passes are private.

Generated files belong under `$REDWOOD_HOME/<installed-version>`, with `REDWOOD_HOME` defaulting to `~/.redwood`. Use the shared version configuration.

## Documentation

Update the docs when a public-facing feature changes behavior or introduces something users need to know. Use plain English, short sections and practical examples. Follow the readable format established in the existing docs and explain behavior directly.

## Tests and local CI

- Get user approval before adding tests
- Add tests to components that benefit from them; use the current suite to understand where checks are valuable
- Derive cases and expected results from the feature's intended behavior
- Choose cases that expose implementation bugs and incorrect assumptions
- Use pytest, with Hypothesis for invariants that benefit from generated inputs

Run local CI before committing, opening a PR and merging:

```sh
uv run task check
```

This runs linting, strict mypy checks and the existing tests. Fix failures before proceeding. Repeat checks after changes introduced by a rebase.

## Git etiquette

- Work on each change in a separate branch (and worktree if needed)
- Keep `main` updated with remote `main`
- Complete the work and rebase onto the latest `main` before requesting review
- Open a PR for each feature; review may happen in the PR as requested
- After review, rebase onto `main` again; if that introduces changes, rerun checks and repeat review
- Once review is complete and the final rebase introduces no changes, the user merges and closes the PR
- If the user chooses to merge a change without a PR, squash-merge onto `main` and push after review
- After merging, pull the updated `main`, then remove the feature branch (and possible worktree) locally and remotely

Use commit messages in the form `type: short description`, for example `perf: improve grouped-query attention kernels`. Write the PR title as the commit message the merge should produce. Detail the problem/feature and the fix/solution in the description in plain English. Sign off your PRs as "authored by Chat".
