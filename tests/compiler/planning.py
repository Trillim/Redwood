from __future__ import annotations

from pathlib import Path

from redwood.compiler.artifacts.artifact_pydantic_models import _ExecutableManifest
from redwood.compiler.compile import _write_artifact
from redwood.compiler.compiler_dataclasses import _CompilationPlan
from redwood.compiler.compiler_pydantic_models import _CompileRequest
from redwood.compiler.kernels.kernel_dataclasses import _Kernel
from redwood.compiler.passes.allocate import _allocate
from redwood.compiler.passes.emit import _emit
from redwood.compiler.passes.infer import _infer
from redwood.compiler.passes.match import _match
from redwood.compiler.passes.optimize import _optimize
from redwood.compiler.passes.schedule import _schedule
from redwood.compiler.passes.select import _select
from redwood.compiler.passes.validate import _validate
from redwood.compiler.weights.resolve import (
    _plan_weights,
    _resolve_weights,
)

from .compiler_dataclasses import PlannedCase
from .model_cases import FIXTURES, model_case


def plan(name: str, directory: Path, kernels: tuple[_Kernel, ...]) -> PlannedCase:
    case = model_case(name)
    graph = case.graph
    _validate(graph)
    weights = _resolve_weights(
        graph, {"checkpoint": FIXTURES / "Qwen3-0.6B.safetensors"}
    )
    inference = _infer(graph, max_input_size=4)
    if _optimize(graph, inference):
        inference = _infer(graph, max_input_size=4)
    selected = _select(graph, _match(graph, kernels, inference), fast=True)
    manifest = _plan_weights(weights)
    _schedule(graph, inference, selected)
    layout = _allocate(
        graph,
        inference,
        selected,
        weights,
        manifest,
        transfer_kernel=next(
            kernel for kernel in kernels if kernel.name == "redwood_scalar_copy"
        ),
    )
    return PlannedCase(case, inference, selected, layout, directory, weights, manifest)


def emit(planned: PlannedCase) -> _ExecutableManifest:
    request = _CompileRequest(
        rdl_path=Path(__file__), backend="scalar", max_input_size=4, threads=1
    )
    files: dict[str, Path] = {}
    manifest = _emit(
        planned.case.graph,
        planned.layout,
        planned.selection,
        request,
        files,
    )
    artifact = _CompilationPlan(
        manifest, planned.manifest, planned.weights, planned.layout.constants, files
    )
    _write_artifact(planned.directory, artifact)
    return manifest
