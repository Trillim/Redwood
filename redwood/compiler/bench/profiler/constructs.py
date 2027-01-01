"""Join selected RDL regions to native timings without changing shipped bundles."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from pydantic import JsonValue

from ....rdl.core.core_dataclasses import _Region
from ....rdl.core.core_pydantic_models import _ConstructArgs
from ....rdl.core.graph import Graph
from ....rdl.core.operator import _Operator
from ... import compile as compiler
from ...artifacts.artifact_dataclasses import _Layout
from ...artifacts.artifact_pydantic_models import _ExecutableManifest
from ...artifacts.expressions import _byte_size
from ...compiler_dataclasses import _DryRun
from ...compiler_pydantic_models import _CompileRequest
from ...passes.passes_dataclasses import _Selection
from .profiler_dataclasses import _ConstructPlan, _RegionTime
from .profiler_pydantic_models import _SiteMap


def _sites(program: object) -> Iterator[dict[str, JsonValue]]:
    if isinstance(program, list):
        for item in program:
            yield from _sites(item)
    elif isinstance(program, dict):
        if program.get("op") == "call":
            yield program
        else:
            for key in ("condition", "body", "branches", "program"):
                if key in program:
                    yield from _sites(program[key])


def _identity(manifest: _ExecutableManifest) -> str:
    # Attribution follows the ordered calls, not the order in which the
    # compiler emits independent guards or assigns expression IDs.
    def operands(keys: JsonValue) -> list[tuple[str, str, list[int]]]:
        assert isinstance(keys, list)
        result: list[tuple[str, str, list[int]]] = []
        for key in keys:
            assert isinstance(key, str)
            buffer = manifest.buffers[key]
            result.append((key, buffer.dtype, buffer.maximum_shape))
        return result

    sites = [
        (
            op["kernel"],
            operands(op["inputs"]),
            operands(op["outputs"]),
            op.get("input_packings"),
        )
        for op in _sites(manifest.program)
    ]
    data = json.dumps([manifest.backend, sites], separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _plan_regions(
    request: _CompileRequest, size: _DryRun, started: Callable[[str], None]
) -> tuple[_ExecutableManifest, dict[str, object]]:
    owners: dict[str, tuple[str, int]] = {}
    scopes: dict[_Operator, tuple[str, int]] = {}

    def trace(config: _CompileRequest) -> Graph:
        graph = original_trace(config)

        def visit(region: _Region, owner: tuple[str, int] | None) -> None:
            for node in region.operators:
                current = owner
                if current is None and isinstance(node.args, _ConstructArgs):
                    current = (node.op, id(node))
                if current is not None:
                    scopes[node] = current
                for body in node.regions:
                    visit(body, current)

        if config is request and graph._region is not None:
            visit(graph._region, None)
        return graph

    def observe(
        graph: Graph,
        layout: _Layout,
        selection: _Selection,
        config: _CompileRequest,
        destination: Path | _DryRun,
    ) -> _ExecutableManifest:
        if destination is size:
            for node, call in selection.calls.items():
                scope = scopes.get(node, (node.op, id(node)))
                for output in call.outputs:
                    owners[layout.buffers[output].name] = scope
        return emit(graph, layout, selection, config, destination)

    # Stateful constructs get inlined during simplification. Capture their
    # ownership before that pass and join by tensor name at emission.
    original_trace = compiler._trace
    emit = compiler._emit
    with (
        patch.object(compiler, "_trace", trace),
        patch.object(compiler, "_emit", observe),
    ):
        manifest = compiler._compile_model(request, dry_run=size, progress=started)

    summary: dict[str, _ConstructPlan] = {}
    instances: set[tuple[str, int]] = set()
    labels: list[str] = []
    for index, op in enumerate(_sites(manifest.program)):
        outputs = op["outputs"]
        inputs = op["inputs"]
        scratch = op["scratch"]
        assert (
            isinstance(inputs, list)
            and isinstance(outputs, list)
            and isinstance(scratch, dict)
        )
        owner = next(
            (owners[str(t)] for t in outputs if str(t) in owners),
            ("unattributed", index),
        )
        label = owner[0]
        labels.append(label)
        item = summary.setdefault(label, _ConstructPlan())
        if owner not in instances:
            instances.add(owner)
            item.instances += 1
        item.call_sites += 1
        name = str(op["kernel"])
        item.kernels[name] = item.kernels.get(name, 0) + 1
        for tensors, write in ((inputs, False), (outputs, True)):
            for key in tensors:
                buf = manifest.buffers[str(key)]
                volume = _byte_size(buf.dtype, tuple(buf.maximum_shape))
                if not write:
                    item.max_read_bytes += volume
                    continue
                item.max_write_bytes += volume
                if volume > item.largest_output_bytes:
                    item.largest_output_bytes = volume
                    item.largest_output_shape = buf.maximum_shape
                    item.largest_output_kernel = name
        amount = scratch["size"]
        if isinstance(amount, int):
            item.max_scratch_bytes = max(item.max_scratch_bytes, amount)
    return manifest, {
        "program_id": _identity(manifest),
        "call_constructs": labels,
        "constructs": {
            k: asdict(v)
            for k, v in sorted(summary.items(), key=lambda item: -item[1].call_sites)
        },
    }


def _label_calls(
    manifest: _ExecutableManifest, path: Path
) -> dict[str, tuple[str, str]]:
    plan = _SiteMap.model_validate_json(path.read_bytes())
    if manifest.plans or _identity(manifest) != plan.program_id:
        raise ValueError(
            "bench plan does not match the executable call sites; use the same depth-none build"
        )
    aliases: dict[str, tuple[str, str]] = {}
    groups: dict[tuple[str, str], str] = {}
    for op, label in zip(_sites(manifest.program), plan.call_constructs, strict=True):
        name = str(op["kernel"])
        pair = (name, label)
        if pair not in groups:
            alias = f"bench_region_{len(groups)}"
            if alias in manifest.kernels:
                raise ValueError(f"kernel alias already exists: {alias}")
            manifest.kernels[alias] = manifest.kernels[name]
            groups[pair] = alias
            aliases[alias] = pair
        op["kernel"] = groups[pair]
    return aliases


def _group_timings(
    timings: dict[str, tuple[int, int]], aliases: dict[str, tuple[str, str]]
) -> tuple[dict[str, tuple[int, int]], dict[str, _RegionTime]]:
    totals: dict[str, tuple[int, int]] = {}
    regions: dict[str, _RegionTime] = {}
    for key, (ns, count) in timings.items():
        name, label = aliases.get(key, (key, "runtime"))
        prior, hits = totals.get(name, (0, 0))
        totals[name] = (prior + ns, hits + count)
        if aliases:
            row = regions.setdefault(label, _RegionTime())
            row.calls += count
            row.total_us += ns / 1e3
            row.kernels[name] = row.kernels.get(name, 0) + count
    return totals, dict(sorted(regions.items(), key=lambda pair: -pair[1].total_us))
