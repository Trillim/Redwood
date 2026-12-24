from __future__ import annotations

from dataclasses import asdict
from math import ceil, floor, log2
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .profiler_dataclasses import _Report


def _axis(values: list[float], start: int, end: int) -> dict[float, float]:
    low = floor(log2(min(values))) - 1
    high = ceil(log2(max(values))) + 1
    step = ceil((high - low) / 7)
    high = low + ceil((high - low) / step) * step
    return {
        2.0**n: start + (end - start) * (n - low) / (high - low)
        for n in range(low, high + 1, step)
    }


def _render(report: _Report) -> str:
    template = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=True,
        undefined=StrictUndefined,
    ).get_template("report.html")
    roof = report.roof
    chart: dict[str, object] = {}
    points: list[tuple[int, float, float, str]] = []
    for i, case in enumerate(report.results, 1):
        if "flops_per_byte" not in case.rates:
            continue
        intensity = float(case.rates["flops_per_byte"])
        rate = float(case.rates["gflops"])
        if case.speedup:
            points.append((i, intensity, rate / case.speedup, "baseline"))
        points.append((i, intensity, rate, "target"))
    if roof and points:
        peak, bandwidth = roof.peak_gflops, roof.bandwidth_gbs
        ridge = peak / bandwidth
        xs = _axis([ridge, *(x for _, x, _, _ in points)], 84, 954)
        ys = _axis([peak, min(xs) * bandwidth, *(y for _, _, y, _ in points)], 302, 32)

        def position(ticks: dict[float, float], value: float) -> float:
            first, last = min(ticks), max(ticks)
            ratio = log2(value / first) / log2(last / first)
            return ticks[first] + ratio * (ticks[last] - ticks[first])

        chart = {
            "xs": xs,
            "ys": ys,
            "ridge": ridge,
            "curve": [
                (position(xs, x), position(ys, min(peak, x * bandwidth)))
                for x in (min(xs), ridge, max(xs))
            ],
            "points": [
                (i, position(xs, x), position(ys, y), label, y)
                for i, x, y, label in points
            ],
        }
    return template.render(**asdict(report), chart=chart)
