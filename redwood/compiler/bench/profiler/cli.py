from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
from argparse import ArgumentParser
from dataclasses import asdict
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory

from .... import _VERSION_ROOT
from ...toolchain import _host_backend
from .profiler_dataclasses import _Measurement, _Report
from .profiler_pydantic_models import _Request


def _parse(arguments: list[str]) -> _Request:
    parser = ArgumentParser(
        prog="redwood bench",
        description="Profile a single kernel with synthetic inputs or replay a compiled model.",
        epilog="Use redwood bench model DIR STEP.npz to rank kernels in a compiled model.",
    )
    parser.add_argument("target", metavar="KERNEL|FILE.c|list|calibrate|model")
    parser.add_argument(
        "arguments",
        nargs="*",
        metavar="NAME=SHAPE[:DTYPE]",
        help="e.g. a=2x64:bf16 or a substring for list",
    )
    parser.add_argument(
        "--backend", choices=("scalar", "neon", "x86", "metal"), default=_host_backend()
    )
    parser.add_argument(
        "--variant", type=int, default=0, help="zero-based pattern index"
    )
    parser.add_argument(
        "--attrs", type=json.loads, default={}, help="JSON object of pattern attributes"
    )
    parser.add_argument("--sweep", help="substitute a dimension, e.g. M=1,8,64")
    parser.add_argument("--against", help="also time a matching installed symbol")
    parser.add_argument(
        "--parity",
        metavar="BASE.c",
        help="time a prior source version and require bitwise agreement in place of scalar validation",
    )
    parser.add_argument("--threads", type=int, help="CPU pool size (default 1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--batch", type=int, help="calls per sample, synchronize after the group"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument(
        "--timeout", type=float, default=120, help="whole command timeout in seconds"
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="skip scalar validation and suppress speedups",
    )
    parser.add_argument("--flops", type=int, help="override logical FLOPs per call")
    parser.add_argument("--peak", type=float, help="override measured FP32 GFLOP/s")
    parser.add_argument("--bandwidth", type=float, help="override measured GB/s")
    parser.add_argument("--no-roof", action="store_true", help="skip calibration")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="collect named host spans in a separate build",
    )
    parser.add_argument(
        "--trace", metavar="PATH", help="enable profiling and save Chrome trace JSON"
    )
    parser.add_argument("--html", metavar="PATH", help="write a standalone HTML report")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="emit a report with raw samples",
    )
    return _Request.model_validate(vars(parser.parse_intermixed_args(arguments)))


def _worker(pipe: Connection, req: _Request, directory: Path) -> None:
    # Native diagnostics must not corrupt a JSON report on stdout.
    os.dup2(2, 1)
    from .run import _run

    with pipe:
        try:
            pipe.send(_run(req, directory))
        except (
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            ArithmeticError,
            LookupError,
            AttributeError,
            MemoryError,
        ) as error:
            pipe.send(str(error) or type(error).__name__)


def _isolated(req: _Request, directory: Path) -> _Report:
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(child, req, directory))
    process.start()
    child.close()
    try:
        if not parent.poll(req.timeout):
            raise TimeoutError(f"benchmark exceeded {req.timeout:g} seconds")
        try:
            result = parent.recv()
        except EOFError:
            process.join(0.5)
            raise RuntimeError(
                f"benchmark worker exited without results (exit {process.exitcode})"
            ) from None
        if not isinstance(result, _Report):
            raise RuntimeError(str(result))  # noqa: TRY004 - worker failure
        return result
    finally:
        parent.close()
        process.join(0.2)
        if process.is_alive():
            process.kill()
            process.join()


def _summary(item: _Measurement) -> str:
    timing = item.timing
    check = "unchecked" if item.correct is None else "pass" if item.correct else "FAIL"
    error = f", max error {item.max_error:.3g}" if item.max_error is not None else ""
    batch = (
        f"  {item.calls_per_sample} calls/sample" if item.calls_per_sample > 1 else ""
    )
    return (
        f"{item.kernel}  {timing['median_us']:.3f} µs median  {timing['p95_us']:.3f} µs p95  "
        f"{timing['mad_pct']:.1f}% MAD  {check}{error}{batch}"
    )


def _print(report: _Report) -> None:
    hardware = report.hardware
    pool = f"{hardware.threads} CPU thread(s)" if hardware.threads else "GPU"
    print(
        f"{hardware.device}  {hardware.backend}  {pool}  {', '.join(hardware.features)}"
    )
    for name, patterns in report.kernels.items():
        for i, pattern in enumerate(patterns):
            print(f"{name} [{i}] {pattern}")
    roof = report.roof
    if roof:
        print(
            f"Roof  {roof.bandwidth_gbs:.2f} GB/s ({roof.bandwidth_source})  "
            f"{roof.peak_gflops:.2f} GFLOP/s ({roof.peak_source})"
        )
    for case in report.results:
        print()
        print(
            "  ".join(f"{name}={spec}" for name, spec in case.inputs.items()),
            "→",
            ", ".join(case.outputs),
        )
        print(_summary(case.target))
        if case.reference:
            print(f"Checked against {case.reference}")
        if case.baseline:
            print(_summary(case.baseline))
        if case.speedup is not None:
            print(f"{case.speedup:.3f}× vs baseline")
        rates = case.rates
        print(
            f"{case.input_bytes} B in  {case.output_bytes} B out  {case.scratch_bytes} B scratch  "
            f"{rates['effective_gbs']:.2f} effective GB/s"
        )
        if "flops_per_byte" in rates:
            print(
                f"Estimated  {rates['gflops']:.2f} GFLOP/s  {rates['flops_per_byte']:.3f} FLOP/B"
            )
        if "limit" in rates:
            print(
                f"{rates['limit']} roof  {rates['roof_pct']:.1f}%  "
                f"memory {rates['memory_us']:.3f} µs  compute {rates['compute_us']:.3f} µs"
            )
            if "headroom_x" in rates:
                print(
                    f"Estimated roof time {rates['roof_us']:.3f} µs  ·  {rates['headroom_x']:.2f}× to roof"
                )
            else:
                print("Above estimated roof. Headroom unavailable.")
        if case.profile:
            print(
                f"Instrumented host spans  {case.profile.instrumented_us:.3f} µs wall"
            )
            for name, span in case.profile.spans.items():
                print(
                    f"  {name}  {span['calls']} calls  {span['sum_us']:.3f} µs total  "
                    f"{span['median_us']:.3f} µs median  {span['max_us']:.3f} µs max"
                )
    if report.geomean_speedup and len(report.results) > 1:
        print(f"\nGeometric mean speedup  {report.geomean_speedup:.3f}×")


def _bench(arguments: list[str]) -> None:
    if arguments[:1] == ["model"]:
        from .model import _model

        _model(arguments[1:])
        return
    req = _parse(arguments)
    root = _VERSION_ROOT / "bench"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="run-", dir=root) as folder:
        report = _isolated(req, Path(folder))
        if req.trace:
            with (
                (Path(folder) / "trace.json").open("rb") as src,
                Path(req.trace).expanduser().open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst)
    if req.html:
        from .report import _render

        page = _render(report)
        with Path(req.html).expanduser().open("x", encoding="utf-8") as stream:
            stream.write(page)
    if req.json_output:
        print(json.dumps(asdict(report), allow_nan=False))
    else:
        _print(report)
    if any(
        item.correct is False
        for case in report.results
        for item in (case.target, case.baseline)
        if item
    ):
        raise SystemExit(1)
