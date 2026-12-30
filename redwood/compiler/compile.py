from __future__ import annotations

import shutil
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from .. import _VERSION_ROOT
from .artifacts.artifact_pydantic_models import _ExecutableManifest
from .bench.tune import _tune
from .compiler_dataclasses import _DryRun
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
from .weights.bundle import _compact_weights, _plan_weights, _write_weights
from .weights.nemo import _extract_nemo
from .weights.prepare import _prepare
from .weights.resolve import _resolve_payloads, _resolve_weights
from .weights.weights_dataclasses import _WeightRequest


def _compile_model(
    request: _CompileRequest,
    *,
    progress: Callable[[str], None] | None = None,
    dry_run: _DryRun | None = None,
) -> _ExecutableManifest:
    model_name = request.rdl_path.stem
    if len(request.checkpoints) == 1:
        checkpoint = next(iter(request.checkpoints.values())).resolve()
        model_name = checkpoint.parent.name if checkpoint.is_file() else checkpoint.name
    output = (request.output or _VERSION_ROOT / "compiled" / model_name).resolve()
    if dry_run is not None:
        if request.depth != "none":
            warnings.warn("--dry-run always uses --depth none", stacklevel=2)
            request = request.model_copy(update={"depth": "none"})
        if output.exists():
            warnings.warn(f"output directory already exists: {output}", stacklevel=2)
        temporary = dry_run
    else:
        if output.exists():
            raise FileExistsError(f"output directory already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))

    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    scratch: tempfile.TemporaryDirectory[str] | None = None
    try:
        report("Tracing and validating RDL")
        graph, recipe = _trace(request)
        _validate(graph)
        report("Resolving checkpoint tensors")
        assert graph._region is not None
        _collect_checkpoints(graph._region, request.checkpoints)
        prepared = None
        recipe_files: set[Path] = set()
        paths = request.checkpoints
        if recipe is not None or any(
            p.suffix.lower() == ".nemo" or (p.is_dir() and any(p.glob("*.nemo")))
            for p in paths.values()
        ):
            scratch = tempfile.TemporaryDirectory(prefix="redwood-weights-")
            workdir = Path(scratch.name)
            paths = {
                name: _extract_nemo(path, workdir / f"archive-{i}")
                for i, (name, path) in enumerate(paths.items())
            }
            if recipe is not None:
                report("Preparing checkpoint tensors")
                prepared = _prepare(recipe, paths, workdir, outputs=recipe_files)
        processing = _processing(graph, paths, temporary)
        weights = _resolve_weights(graph, paths, prepared)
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
        if isinstance(temporary, _DryRun):
            bundle = None
            payloads = _resolve_payloads(weights, metadata_only=True)
            manifest, _, _ = _plan_weights(payloads)
            temporary.peak = (
                temporary.compiled + manifest.data_start + manifest.payload_size
            )
        else:
            bundle = temporary / "weights.bin"
            payloads = _resolve_payloads(weights, representations)
            manifest = _write_weights(payloads, bundle, recipe_files=recipe_files)
        if request.depth != "none":
            assert bundle is not None
            report("Benchmarking representative kernel workloads")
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
        executable = _emit(graph, layout, selection, request, temporary)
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
        serialized = executable.model_dump_json() + "\n"
        if isinstance(temporary, _DryRun):
            temporary.weights = manifest.payload_size
            temporary.constants = len(layout.constants)
            temporary.compiled += (
                manifest.data_start
                + temporary.weights
                + temporary.constants
                + len(serialized.encode())
            )
            temporary.peak = max(temporary.peak, temporary.compiled)
            if scratch is not None:
                temporary.peak += sum(
                    p.stat().st_size
                    for p in Path(scratch.name).rglob("*")
                    if p.is_file()
                )
            _verify_plan(executable, None, manifest, temporary.constants)
            return executable
        (temporary / "executable.json").write_text(serialized)
        _verify(temporary)
        if output.exists():
            raise FileExistsError(
                f"output directory appeared during compilation: {output}"
            )
        temporary.rename(output)
        report(f"Compiled model written to {output}")
        return executable
    finally:
        if scratch is not None:
            scratch.cleanup()
        if isinstance(temporary, Path) and temporary.exists():
            shutil.rmtree(temporary)
