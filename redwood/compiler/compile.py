from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from .. import _VERSION_ROOT
from .artifacts.artifact_pydantic_models import _ExecutableManifest
from .bench.tune import _tune
from .compiler_dataclasses import _CompilationPlan, _PreparedModel
from .compiler_pydantic_models import _CompileRequest
from .kernels.catalog import _discover
from .kernels.kernel_dataclasses import _Backend
from .passes.allocate import _allocate
from .passes.emit import _emit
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
from .weights.bundle import _compact_weights, _select_weights, _write_weights
from .weights.resolve import _plan_weights, _resolve_payloads, _resolve_weights
from .weights.weights_dataclasses import _WeightRequest
from .weights.weights_pydantic_models import _WeightManifest


def _output_path(request: _CompileRequest) -> Path:
    model_name = request.rdl_path.stem
    if len(request.checkpoints) == 1:
        checkpoint = next(iter(request.checkpoints.values())).resolve()
        model_name = checkpoint.parent.name if checkpoint.is_file() else checkpoint.name
    return (request.output or _VERSION_ROOT / "compiled" / model_name).resolve()


def _quiet(message: str) -> None:
    pass


def _prepare(
    request: _CompileRequest, report: Callable[[str], None] = _quiet
) -> _PreparedModel:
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
    return _PreparedModel(
        request,
        graph,
        inference,
        weights,
        selection,
        structural,
        all_matches,
        processing,
        files,
    )


def _benchmark_weights(
    model: _PreparedModel, bundle: Path, report: Callable[[str], None]
) -> _WeightManifest:
    formats = {
        (binding.logical, binding.dtype, "canonical")
        for binding in model.weights.bindings.values()
    }
    for candidates in model.matches.candidates.values():
        for candidate in candidates:
            for tensor, packing in candidate.packings.items():
                binding = model.weights.bindings[tensor]
                formats.add((binding.logical, binding.dtype, packing))
    representations = [
        _WeightRequest(logical, dtype, packing, f"{logical}@{dtype}@{packing}")
        for logical, dtype, packing in sorted(formats)
    ]
    report("Packing benchmark weights")
    manifest = _plan_weights(model.weights, representations)
    manifest = _write_weights(_resolve_payloads(model.weights, manifest), bundle)
    report("Benchmarking representative kernel workloads")
    tuning = _tune(
        model.graph,
        model.matches,
        model.inference,
        model.weights,
        manifest,
        bundle,
        model.request,
        model.selection,
        model.structural,
    )
    model.selection = tuning.selection
    report(
        f"Measured {tuning.measured} fresh kernel workloads; "
        f"accepted {tuning.accepted} region improvements "
        f"({tuning.propagated} propagated to equivalent regions)"
    )
    return manifest


def _plan(
    model: _PreparedModel,
    report: Callable[[str], None] = _quiet,
    benchmark: _WeightManifest | None = None,
) -> _CompilationPlan:
    graph, request = model.graph, model.request
    inference, selection, weights = model.inference, model.selection, model.weights
    manifest = benchmark or _plan_weights(weights)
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
        transfer_kernel=model.structural.transfers.get(request.backend),
    )
    used = [
        buffer
        for buffer in layout.buffers.values()
        if buffer.storage == "weight" and buffer.first <= buffer.last
    ]
    names = {buffer.source for buffer in used if buffer.source is not None}
    manifest = _select_weights(manifest, names)
    for buffer in used:
        assert buffer.source is not None
        buffer.offset = manifest.entries[buffer.source].offset
    files = model.files.copy()
    report("Preparing and verifying executable manifest")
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
        update={"processing": model.processing, "workload": workload}
    )
    _verify_plan(executable, None, manifest, len(layout.constants))
    return _CompilationPlan(executable, manifest, weights, layout.constants, files)


def _write_artifact(
    directory: Path, plan: _CompilationPlan, benchmark: _WeightManifest | None = None
) -> None:
    bundle = directory / plan.executable.weights
    if benchmark is None:
        _write_weights(_resolve_payloads(plan.index, plan.weights), bundle)
    else:
        _compact_weights(bundle, benchmark, plan.weights)
    for filename, source in plan.files.items():
        target = directory / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    (directory / plan.executable.constants).write_bytes(plan.constants)
    (directory / "executable.json").write_bytes(plan.executable_bytes)
    _verify(directory)


def _compile_model(
    request: _CompileRequest,
    *,
    progress: Callable[[str], None] = _quiet,
) -> _ExecutableManifest:
    output = _output_path(request)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    model = _prepare(request, progress)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}-", dir=output.parent
    ) as temporary:
        directory = Path(temporary)
        bundle = directory / "weights.bin"
        benchmark = None
        if request.depth != "none":
            benchmark = _benchmark_weights(model, bundle, progress)
        plan = _plan(model, progress, benchmark)
        progress("Writing and verifying compiled model")
        _write_artifact(directory, plan, benchmark)
        if output.exists():
            raise FileExistsError(
                f"output directory appeared during compilation: {output}"
            )
        directory.rename(output)
    progress(f"Compiled model written to {output}")
    return plan.executable
