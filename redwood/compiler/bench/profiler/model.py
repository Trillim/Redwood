from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from ....runtime import Runtime
from .profiler_dataclasses import _KernelTime, _Step
from .profiler_pydantic_models import _ModelRequest, _RunStats


def _inputs(path: Path) -> dict[str, NDArray[np.generic]]:
    try:
        data = np.load(path, allow_pickle=False)
        if isinstance(data, np.ndarray):
            raise TypeError("expected a named NPZ archive")
        with data:
            return {key: data[key] for key in data.files}
    except (BadZipFile, EOFError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid inputs in {path}: {exc}") from exc


def _fingerprint(array: NDArray[np.generic]) -> str:
    digest = hashlib.sha256(str((array.dtype.str, array.shape)).encode())
    digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def _replay(req: _ModelRequest) -> tuple[str, int | None, list[_Step]]:
    steps: list[_Step] = []
    # Replay the same sequence from an empty cache. Profiling adds a fence per kernel.
    for profile in (False, True):
        with Runtime(req.directory, threads=req.threads) as runtime:
            worker = runtime._backend
            worker._profile = profile
            manifest = worker.manifest
            for i, path in enumerate(req.inputs):
                outputs = runtime.run(_inputs(path))
                stats = _RunStats.model_validate(worker.last_stats)
                digests = {name: _fingerprint(value) for name, value in outputs.items()}
                if not profile:
                    steps.append(
                        _Step(
                            str(path),
                            stats.execute_ns / 1e6,
                            stats.sample_count,
                            stats.first_sample_ns / 1e6
                            if stats.first_sample_ns is not None
                            else None,
                            (stats.sample_count - 1) * 1e9 / stats.decode_ns
                            if stats.sample_count > 1 and stats.decode_ns
                            else None,
                            digests,
                        )
                    )
                    continue
                steps[i].profiled_outputs_match = digests == steps[i].outputs
                timings = stats.native_by_kernel
                total = sum(ns for ns, _ in timings.values())
                for name, (ns, calls) in sorted(
                    timings.items(), key=lambda pair: -pair[1][0]
                ):
                    share = 100 * ns / total if total else 0.0
                    steps[i].kernels.append(
                        _KernelTime(
                            kernel=name,
                            calls=calls,
                            total_us=ns / 1e3,
                            mean_us=ns / (calls * 1e3) if calls else 0.0,
                            native_pct=share,
                            native_savings_pct_at_2x=share / 2,
                        )
                    )
    threads = None if manifest.backend == "metal" else req.threads or manifest.threads
    return manifest.backend, threads, steps


def _model(arguments: list[str]) -> None:
    parser = ArgumentParser(
        prog="redwood bench model",
        description="Replay NPZ inputs twice and rank the kernels called by a compiled model.",
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path, metavar="STEP.npz")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--json", action="store_true", dest="json_output")
    req = _ModelRequest.model_validate(vars(parser.parse_args(arguments)))
    backend, threads, steps = _replay(req)
    if req.json_output:
        print(
            json.dumps(
                {
                    "backend": backend,
                    "threads": threads,
                    "steps": [asdict(step) for step in steps],
                },
                allow_nan=False,
            )
        )
        return
    device = f"{threads} CPU threads" if threads else "GPU"
    print(f"{backend}  {device}  {req.directory}")
    print(
        "Savings assume one kernel runs twice as fast and use profiled native time only."
    )
    for step in steps:
        print(f"\n{step.inputs}  {step.execute_ms:.3f} ms unprofiled")
        if not step.profiled_outputs_match:
            print(
                "Profiled output bytes differ. The two runs may have executed different work."
            )
        if step.first_sample_ms is not None:
            print(
                f"First sample {step.first_sample_ms:.3f} ms  ·  {step.sample_count} samples"
            )
        if step.decode_per_second is not None:
            print(f"Decode {step.decode_per_second:.2f} samples/s")
        print("  Share     Total µs    Calls     Mean µs   Savings at 2×  Kernel")
        for item in step.kernels:
            print(
                f"{item.native_pct:6.1f}%  {item.total_us:11.2f}  {item.calls:7d}  "
                f"{item.mean_us:10.2f}  {item.native_savings_pct_at_2x:12.1f}%  {item.kernel}"
            )
