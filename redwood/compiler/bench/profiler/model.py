from __future__ import annotations

import hashlib
from pathlib import Path
from time import perf_counter_ns
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

from .... import _VERSION
from ....runtime import Runtime
from .profiler_dataclasses import _KernelTime, _ModelReport, _Step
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


def _replay(req: _ModelRequest) -> _ModelReport:
    steps: list[_Step] = []
    selected = set(
        req.profile_steps if req.profile_steps is not None else range(len(req.inputs))
    )
    if req.save_outputs:
        req.save_outputs.expanduser().mkdir()
    # Replay the prefix from an empty cache. Only the selected steps need per-call fences.
    for replay in (False,) if req.timing_only else (False, True):
        with Runtime(req.directory, threads=req.threads) as runtime:
            worker = runtime._backend
            manifest = worker.manifest
            paths = req.inputs[: max(selected) + 1] if replay else req.inputs
            for i, path in enumerate(paths):
                worker._profile = replay and i in selected
                inputs = _inputs(path)
                start = perf_counter_ns()
                outputs = runtime.run(inputs)
                wall_ms = (perf_counter_ns() - start) / 1e6
                if replay and i not in selected:
                    continue
                stats = _RunStats.model_validate(worker.last_stats)
                digests = {name: _fingerprint(value) for name, value in outputs.items()}
                if not replay:
                    if req.save_outputs:
                        destination = req.save_outputs.expanduser() / f"{i:06d}.npz"
                        with ZipFile(destination, "x") as archive:
                            for name, array in outputs.items():
                                with archive.open(
                                    name + ".npy", "w", force_zip64=True
                                ) as stream:
                                    np.save(stream, array, allow_pickle=False)
                    steps.append(
                        _Step(
                            str(path),
                            {name: array.shape for name, array in inputs.items()},
                            wall_ms,
                            stats.execute_ns / 1e6,
                            stats.sample_count,
                            stats.first_sample_ns / 1e6
                            if stats.first_sample_ns is not None
                            else None,
                            (stats.sample_count - 1) * 1e9 / stats.decode_ns
                            if stats.sample_count > 1 and stats.decode_ns
                            else None,
                            digests,
                            stats.host_copy_bytes,
                        )
                    )
                    continue
                step = steps[i]
                step.profiled_execute_ms = stats.execute_ns / 1e6
                if step.execute_ms:
                    step.profiling_slowdown_x = (
                        step.profiled_execute_ms / step.execute_ms
                    )
                step.profiled_host_copy_us = stats.host_copy_ns / 1e3
                step.profiled_outputs_match = digests == step.outputs
                timings = stats.native_by_kernel
                step.native_calls = sum(calls for _, calls in timings.values())
                total = sum(ns for ns, _ in timings.values())
                for name, (ns, calls) in sorted(
                    timings.items(), key=lambda pair: -pair[1][0]
                ):
                    share = 100 * ns / total if total else 0.0
                    step.kernels.append(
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
    return _ModelReport(
        _VERSION,
        str(req.directory),
        manifest.backend,
        threads,
        manifest.arena_size,
        manifest.cache_size,
        (req.directory / manifest.weights).stat().st_size,
        (req.directory / manifest.constants).stat().st_size,
        steps,
    )
