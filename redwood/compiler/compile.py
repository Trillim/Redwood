from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from .. import _VERSION_ROOT
from .artifacts.artifact_pydantic_models import _ExecutableManifest
from .bench.tune import _tune
from .compiler_dataclasses import _CompilationPlan
from .compiler_pydantic_models import _CompileRequest
from .kernels.catalog import _discover
from .kernels.kernel_dataclasses import _Backend
from .passes.allocate import _allocate
from .passes.emit import _emit, _write_artifact
from .passes.infer import _infer
from .passes.match import _match, _selected_loop_inference
from .passes.optimize import _optimize
from .passes.packing import _set_packings
from .passes.processing import _processing
from .passes.schedule import _schedule
from .passes.select import _select
from .passes.trace import _trace
from .passes.validate import _validate
from .passes.verify import _verify, _verify_plan
from .passes.walk import _collect_checkpoints
from .weights.bundle import _compact_weights, _write_weights
from .weights.resolve import _resolve_payloads, _resolve_weights
from .weights.weights_dataclasses import _WeightRequest


def _output_path(request: _CompileRequest) -> Path:
    model_name = request.rdl_path.stem
    if len(request.checkpoints) == 1:
        checkpoint = next(iter(request.checkpoints.values())).resolve()
        model_name = checkpoint.parent.name if checkpoint.is_file() else checkpoint.name
    return (request.output or _VERSION_ROOT / "compiled" / model_name).resolve()


def _plan(
    request: _CompileRequest,
    bundle: Path | None,
    progress: Callable[[str], None] | None = None,
) -> _CompilationPlan:
    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    report("Tracing and validating RDL")
    graph = _trace(request)
    _validate(graph)
    files: dict[str, Path] = {}
    processing = _processing(graph, request.checkpoints, files)
    report("Resolving checkpoint tensors")
    assert graph._region is not None
    _collect_checkpoints(graph._region, request.checkpoints)
    weights = _resolve_weights(graph, request.checkpoints)
    report("Inferring shapes and dtypes")
    inference = _infer(
        graph,
        max_input_size=request.max_input_size,
    )
    report("Simplifying the graph")
    if _optimize(graph, inference):
        inference = _infer(
            graph,
            max_input_size=request.max_input_size,
        )
    _validate(graph)
    report("Loading and matching kernels")
    backends: tuple[_Backend, ...] = (
        ("scalar", request.backend)
        if request.backend != "scalar" and request.depth != "none"
        else (request.backend,)
    )
    kernels = _discover(backends)
    all_matches = _match(graph, kernels, inference, algebraic=False)
    structural = all_matches
    matches = replace(
        all_matches,
        candidates={
            operator: tuple(
                candidate
                for candidate in candidates
                if candidate.kernel.backend == request.backend
            )
            for operator, candidates in all_matches.candidates.items()
        },
    )
    selection = _select(graph, matches, fast=True)
    selection = _set_packings(graph, matches, selection, weights)
    if request.depth == "high":
        report("Exploring algebraic fusion alternatives")
        all_matches = _match(graph, kernels, inference, algebraic=True)
    report("Writing model weights")
    representations = None
    if request.depth != "none":
        formats = {
            (binding.logical, binding.dtype, "canonical")
            for binding in weights.bindings.values()
        }
        for candidates in all_matches.candidates.values():
            for candidate in candidates:
                for tensor, packing in candidate.packings.items():
                    binding = weights.bindings[tensor]
                    formats.add((binding.logical, binding.dtype, packing))
        representations = [
            _WeightRequest(logical, dtype, packing, f"{logical}@{dtype}@{packing}")
            for logical, dtype, packing in sorted(formats)
        ]
    payloads = _resolve_payloads(weights, representations, metadata_only=bundle is None)
    manifest = _write_weights(payloads, bundle)
    initial_bundle_size = manifest.data_start + manifest.payload_size
    if request.depth != "none":
        report("Benchmarking representative kernel workloads")
        assert bundle is not None
        tuning = _tune(
            graph,
            all_matches,
            inference,
            weights,
            manifest,
            bundle,
            request,
            selection,
            structural,
        )
        selection = tuning.selection
        report(
            f"Measured {tuning.measured} fresh kernel workloads; "
            f"accepted {tuning.accepted} region improvements "
            f"({tuning.propagated} propagated to equivalent regions)"
        )
    report("Scheduling selected kernels")
    selected_inference = _selected_loop_inference(inference, selection)
    _schedule(graph, selected_inference, selection)
    report("Allocating intermediate and cache memory")
    layout = _allocate(
        graph,
        selected_inference,
        selection,
        weights,
        manifest,
        transfer_kernel=matches.transfers.get(request.backend),
    )
    used = [
        buffer
        for buffer in layout.buffers.values()
        if buffer.storage == "weight" and buffer.first <= buffer.last
    ]
    names = {buffer.source for buffer in used if buffer.source is not None}
    if names != manifest.entries.keys():
        report("Removing unused weight representations")
        manifest = _compact_weights(bundle, manifest, names)
        for buffer in used:
            assert buffer.source is not None
            buffer.offset = manifest.entries[buffer.source].offset
    report("Writing and verifying executable manifest")
    executable = _emit(graph, layout, selection, request, files)
    workload = next(
        (
            {"input": name, "axis": axis}
            for name, tensor in graph._inputs.items()
            if tensor.shape is not None
            for axis, dimension in enumerate(tensor.shape.dimensions)
            if dimension is None
        ),
        None,
    )
    executable = executable.model_copy(
        update={"processing": processing, "workload": workload}
    )
    return _CompilationPlan(
        executable, manifest, initial_bundle_size, layout.constants, files
    )


def _dry_run(request: _CompileRequest) -> dict[str, object]:
    plan = _plan(request.model_copy(update={"depth": "none"}), bundle=None)
    executable = plan.executable
    constants = len(plan.constants)
    _verify_plan(executable, None, plan.weights, constants)

    def tensors(names: dict[str, str]) -> dict[str, object]:
        return {
            name: {
                "dtype": executable.buffers[key].dtype,
                "maximum_shape": executable.buffers[key].maximum_shape,
            }
            for name, key in names.items()
        }

    weights = plan.weights.payload_size
    compiled = (
        plan.weights.data_start
        + weights
        + constants
        + len(executable.model_dump_json().encode())
        + 1
        + sum(path.stat().st_size for path in plan.files.values())
    )
    memory = {
        "weights": weights,
        "constants": constants,
        "cache": executable.cache_size,
        "arena": executable.arena_size,
    }
    return {
        "backend": executable.backend,
        "threads": executable.threads,
        "disk": {"compiled": compiled, "peak": max(compiled, plan.initial_bundle_size)},
        "memory": {**memory, "total": sum(memory.values())},
        "processing": executable.processing.model_dump(mode="json")
        if executable.processing
        else None,
        "inputs": tensors(executable.inputs),
        "outputs": tensors(executable.outputs),
    }


def _compile_model(
    request: _CompileRequest, *, progress: Callable[[str], None] | None = None
) -> _ExecutableManifest:
    output = _output_path(request)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}-", dir=output.parent
    ) as directory:
        temporary = Path(directory)
        plan = _plan(request, temporary / "weights.bin", progress)
        _write_artifact(temporary, plan.executable, plan.constants, plan.files)
        _verify(temporary)
        if output.exists():
            raise FileExistsError(
                f"output directory appeared during compilation: {output}"
            )
        temporary.rename(output)
    if progress is not None:
        progress(f"Compiled model written to {output}")
    return plan.executable
