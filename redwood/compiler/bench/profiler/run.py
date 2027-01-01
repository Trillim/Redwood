from __future__ import annotations

import inspect
import json
from dataclasses import replace
from math import ceil, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from .... import _VERSION
from ...kernels.kernel_dataclasses import _Kernel
from ..bench_dataclasses import _Invocation
from ..benchmark import _MAX_BYTES
from .analysis import _rates, _timing
from .hardware import _calibrate, _environment, _hardware
from .measure import _compare, _invoke
from .profile import _profile
from .profiler_dataclasses import (
    _Environment,
    _Measurement,
    _Report,
    _Result,
    _Roof,
    _Workload,
)
from .profiler_pydantic_models import _Input, _Request
from .source import _instrument, _source
from .workload import _cases, _workload


def _measure(
    invocation: _Invocation,
    env: _Environment,
    req: _Request,
    expected: tuple[bytes, ...] | None,
) -> _Measurement:
    batch = req.batch or 1
    samples, outputs, _ = _invoke(
        invocation,
        env.harness[invocation.backend],
        _MAX_BYTES,
        repeats=req.samples,
        warmup=req.warmup,
        batch=batch,
    )
    if req.batch is None and invocation.backend != "metal" and median(samples) < 10e-6:
        # Amortize timer quantization and clock reads for small CPU kernels.
        batch = min(1024, ceil(100e-6 / max(median(samples), 1e-9)))
        samples, outputs, _ = _invoke(
            invocation,
            env.harness[invocation.backend],
            _MAX_BYTES,
            repeats=req.samples,
            warmup=req.warmup,
            batch=batch,
        )
    samples = tuple(t / batch for t in samples)
    correct = error = None
    if req.parity and outputs == expected:
        correct, error = True, 0.0
    elif expected is not None:
        passed, maximum = _compare(invocation, outputs, expected)
        correct = passed and req.parity is None
        if isfinite(maximum):
            error = maximum
    return _Measurement(
        invocation.kernel,
        invocation.parameters,
        batch,
        [s * 1e6 for s in samples],
        _timing(samples),
        correct,
        error,
    )


def _shape(shape: tuple[int, ...], dtype: str) -> str:
    return ("x".join(map(str, shape)) or "scalar") + ":" + dtype


def _run_case(
    req: _Request,
    env: _Environment,
    inputs: dict[str, _Input],
    job: _Workload,
    roof: _Roof | None,
    instrumented: Path | None,
    directory: Path,
) -> _Result:
    expected = None
    reference = None
    if job.reference:
        reference = (
            f"bitwise parity with {req.parity}" if req.parity else job.reference.kernel
        )
        _, expected, _ = _invoke(
            job.reference, env.harness[job.reference.backend], _MAX_BYTES, repeats=1
        )
    target = _measure(job.target, env, req, expected)
    baseline = _measure(job.baseline, env, req, expected) if job.baseline else None
    speedup = None
    if baseline and baseline.correct and target.correct:
        speedup = baseline.timing["median_us"] / target.timing["median_us"]
    operations = {"override": req.flops} if req.flops else job.operations
    rates = _rates(
        sum(operations.values()),
        req.traffic or job.input_bytes + job.output_bytes,
        target.timing["median_us"],
        roof,
    )
    rates["traffic_source"] = "override" if req.traffic else "full_input_output_spans"
    rates["flops_source"] = "override" if req.flops else "logical_rdl"
    profile = None
    if instrumented:
        profile, trace = _profile(
            job.target, instrumented, env.harness[req.backend], req.warmup
        )
        if req.trace:
            (directory / "trace.json").write_text(json.dumps({"traceEvents": trace}))
    return _Result(
        {name: _shape(item.shape, item.dtype) for name, item in inputs.items()},
        [_shape(item.shape, item.dtype) for item in job.target.outputs],
        operations,
        job.input_bytes,
        job.output_bytes,
        job.scratch_bytes,
        reference,
        target,
        baseline,
        speedup,
        rates,
        profile,
    )


def _signature(kernel: _Kernel) -> str:
    params = []
    for param in inspect.signature(kernel.pattern).parameters.values():
        default = param.default
        if default is not inspect.Parameter.empty and callable(default):
            default = default.__name__
        params.append(
            param.replace(annotation=inspect.Parameter.empty, default=default)
        )
    return str(inspect.Signature(params))


def _run(req: _Request, directory: Path) -> _Report:
    env = _environment(req)
    report = _Report(_VERSION, _hardware(env, req), req.model_dump())
    if req.target == "calibrate":
        report.roof = _calibrate(env, req)
        return report
    kernels = tuple(k for k in env.stock if k.backend == req.backend)
    if req.target == "list":
        substring = req.arguments[0] if req.arguments else ""
        for kernel in kernels:
            if (
                substring in kernel.name
                and not kernel.capabilities & ~env.features[req.backend]
            ):
                report.kernels.setdefault(kernel.name, []).append(_signature(kernel))
        return report
    cases = _cases(req.arguments, req.sweep, req.cases)
    instrumented = None
    if req.target.endswith(".c"):
        choices = _source(req, req.target, directory / "clean")
        if req.profile or req.trace:
            instrumented = _instrument(req, choices[0].name, directory)
    else:
        choices = tuple(k for k in kernels if k.name == req.target)
    if req.variant >= len(choices):
        raise ValueError(
            f"unknown kernel or variant {req.target} [{req.variant}], see redwood bench list --backend {req.backend}"
        )
    references = baselines = ()
    if req.reference:
        if (
            req.backend == "scalar"
            and req.target.endswith(".c")
            and Path(req.target).samefile(req.reference)
        ):
            raise ValueError("choose a different scalar source file for --reference")
        references = _source(
            req.model_copy(update={"backend": "scalar"}),
            req.reference,
            directory / "reference",
        )
    if req.against and req.against.endswith(".c"):
        baselines = _source(req, req.against, directory / "baseline")
    prior = None
    if req.parity:
        if Path(req.target).samefile(req.parity):
            raise ValueError("choose a different source file for --parity")
        previous = _source(req, req.parity, directory / "prior")
        if req.variant >= len(previous):
            raise ValueError("missing variant in parity source")
        prior = previous[req.variant]
    for inputs in cases:
        job = _workload(
            env,
            choices[req.variant],
            inputs,
            req.attrs,
            req.threads or 1,
            req.seed,
            check=not req.no_check and prior is None,
            against=req.against,
            references=references,
            baselines=baselines,
            random_bits=req.random_bits,
            ranges=req.ranges,
            arrays=req.fixtures,
            permutations=req.permutations,
        )
        if prior:
            original = _workload(
                env,
                prior,
                inputs,
                req.attrs,
                req.threads or 1,
                req.seed,
                check=False,
                random_bits=req.random_bits,
                ranges=req.ranges,
                arrays=req.fixtures,
                permutations=req.permutations,
            ).target
            if (
                original.inputs != job.target.inputs
                or original.outputs != job.target.outputs
            ):
                raise ValueError(
                    "parity requires identical input buffers and output layouts"
                )
            original = replace(original, inputs=job.target.inputs)
            job = replace(job, reference=original, baseline=original)
            del original
        if report.roof is None and not req.no_roof:
            report.roof = _calibrate(env, req)
        report.results.append(
            _run_case(req, env, inputs, job, report.roof, instrumented, directory)
        )
        del job
    ratios = [case.speedup for case in report.results if case.speedup is not None]
    if len(ratios) == len(cases):
        report.geomean_speedup = geometric_mean(ratios)
    return report
