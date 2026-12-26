from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from math import ceil, prod
from statistics import median

from ....rdl.core.core_dataclasses import _Region
from ....rdl.core.core_pydantic_models import _ConstructArgs, _MatmulArgs, _ReduceArgs
from ....rdl.core.tensor import Tensor
from ...compiler_dataclasses import _Inference
from .profiler_dataclasses import _Roof


def _calls(program: object) -> Iterator[tuple[str, object]]:
    if isinstance(program, list):
        for item in program:
            yield from _calls(item)
    elif isinstance(program, dict):
        name = program.get("kernel")
        if program.get("op") == "call" and isinstance(name, str):
            yield name, program.get("argument_key")
        elif program.get("op") == "while":
            yield from _calls(program["condition"])
            yield from _calls(program["body"])
        elif "branches" in program:
            yield from _calls(program["branches"])
        elif "program" in program:
            yield from _calls(program["program"])


def _scalar_argument_sites(program: object) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for _, key in _calls(program):
        if isinstance(key, list):
            for item in key:
                if isinstance(item, dict) and item.get("op") == "scalar":
                    counts[str(item["tensor"])] += 1
    return dict(counts.most_common())


def _operations(region: _Region, inference: _Inference) -> dict[str, int]:
    """Count dense logical work, including intermediate tensors of fused patterns."""
    counts: Counter[str] = Counter()

    def shape(tensor: Tensor) -> tuple[int, ...]:
        dimensions = inference.tensors[tensor].shape
        if dimensions is None or any(d.value is None for d in dimensions):
            raise ValueError("dynamic work")
        return tuple(d.value for d in dimensions if d.value is not None)

    def visit(body: _Region) -> None:
        for node in body.operators:
            if isinstance(node.args, _ConstructArgs):
                visit(node.regions[0])
                continue
            if node.regions and not isinstance(node.args, _ReduceArgs):
                raise ValueError("data-dependent work")
            if not node.outputs or inference.tensors[node.outputs[0]].dtype not in (
                "fp16",
                "bf16",
                "fp32",
            ):
                continue
            if isinstance(node.args, _MatmulArgs):
                counts["matmul"] += (
                    2 * prod(shape(node.outputs[0])) * shape(node.args.a)[-1]
                )
            elif isinstance(node.args, _ReduceArgs):
                if len(node.args.values) == 1:
                    reducer = node.regions[0].outputs[0]._producer
                    if reducer is not None and reducer.op == "add":
                        counts["sum"] += prod(shape(node.args.values[0]))
            elif node.op in {
                "add",
                "sub",
                "mul",
                "div",
                "sqrt",
                "exp",
                "log",
                "sin",
                "cos",
                "erf",
            }:
                counts[node.op] += prod(shape(node.outputs[0]))

    try:
        visit(region)
    except ValueError:
        return {}
    return dict(counts)


def _timing(samples: tuple[float, ...]) -> dict[str, float]:
    center = median(samples)
    if center <= 0:
        raise ValueError("below timer resolution, increase --batch or the workload")
    return {
        "median_us": center * 1e6,
        "p95_us": sorted(samples)[ceil(0.95 * len(samples)) - 1] * 1e6,
        "mad_pct": 100 * median(abs(t - center) for t in samples) / center,
    }


def _rates(
    flops: int, traffic: int, us: float, roof: _Roof | None
) -> dict[str, float | str]:
    result: dict[str, float | str] = {
        "traffic_bytes": traffic,
        "effective_gbs": traffic / (us * 1000),
    }
    if flops:
        result["gflops"] = flops / (us * 1000)
        if traffic:
            result["flops_per_byte"] = flops / traffic
    if roof is not None and traffic:
        memory = traffic / (roof.bandwidth_gbs * 1000)
        result["memory_us"] = memory
        if flops:
            compute = flops / (roof.peak_gflops * 1000)
            roof_us = max(memory, compute)
            result.update(
                roof_us=roof_us,
                compute_us=compute,
                ridge_flops_per_byte=roof.peak_gflops / roof.bandwidth_gbs,
                limit="memory" if memory >= compute else "compute",
                roof_pct=100 * roof_us / us,
            )
            if us >= roof_us:
                result["headroom_x"] = us / roof_us
    return result
