from __future__ import annotations

import hashlib
import subprocess
from dataclasses import replace
from heapq import nlargest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray

from .... import _VERSION, _VERSION_ROOT
from ....runtime import Runtime, TokenEvent
from ...artifacts.artifact_pydantic_models import _ExecutableManifest
from ...kernels.kernel_pydantic_models import _KernelIndex
from ...kernels.native import _CAPABILITY_FLAGS, _load_library, _read_capabilities
from .analysis import _scalar_argument_sites
from .constructs import _group_timings, _label_calls
from .hardware import _device
from .profiler_dataclasses import (
    _CacheCopy,
    _CallTime,
    _InstructionTime,
    _KernelTime,
    _MetalWeights,
    _ModelReport,
    _Phase,
    _Step,
)
from .profiler_pydantic_models import _ModelRequest, _RunStats
from .source import _build_source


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


def _probe_weights(path: Path) -> _MetalWeights:
    root = _VERSION_ROOT / "bench"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        binary = Path(folder) / "probe"
        source = Path(__file__).with_name("metal_weights.m")
        try:
            subprocess.run(
                [
                    "clang",
                    "-fobjc-arc",
                    "-framework",
                    "Foundation",
                    "-framework",
                    "Metal",
                    str(source),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            # A reused Metal process can hide the cost of the second mapping.
            result = subprocess.check_output([binary, path, "shared"])
            private_result = subprocess.check_output([binary, path, "private"])
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"Metal weights probe failed for {path}: {exc}") from exc
    return _MetalWeights(
        *map(float, result.split()), *map(float, private_result.split())
    )


def _record_profile(
    step: _Step, stats: _RunStats, before_step: _Step | None, *, metal: bool
) -> None:
    step.profiled_execute_ms = stats.execute_ns / 1e6
    if step.execute_ms:
        step.profiling_slowdown_x = step.profiled_execute_ms / step.execute_ms
    step.instructions = {
        op: _InstructionTime(count, ns / 1e3)
        for op, (ns, count) in stats.instruction_ns.items()
    }
    step.profiled_host_copy_us = stats.host_copy_ns / 1e3
    step.cache_copies = {
        key: _CacheCopy(value.count, value.bytes, value.ns / 1e3)
        for key, value in stats.copy_by_cache.items()
    }
    if metal:
        # A host predicate or snapshot asks for a fence even if the queue is empty.
        step.metal_sync_sites = {
            "if_predicates": stats.instruction_ns.get("if", (0, 0))[1],
            "cache_snapshots": sum(
                copy.count
                for key, copy in step.cache_copies.items()
                if key.startswith("read:")
            ),
        }
    timings = stats.native_by_kernel
    if before_step is not None:
        step.wall_delta_ms = step.wall_ms - before_step.wall_ms
        before = {row.kernel: row for row in before_step.kernels}
        changes: dict[str, float] = {}
        for name in sorted(before.keys() | timings.keys()):
            ns, calls = timings.get(name, (0, 0))
            prior = before.get(name)
            delta = calls - (prior.calls if prior else 0)
            if delta:
                step.kernel_call_deltas[name] = delta
            changes[name] = ns / 1e3 - (prior.total_us if prior else 0.0)
        step.kernel_time_deltas_us = dict(
            sorted(changes.items(), key=lambda item: abs(item[1]), reverse=True)
        )
    step.native_calls = sum(calls for _, calls in timings.values())
    total = sum(ns for ns, _ in timings.values())
    step.profiled_native_us = total / 1e3
    step.profiled_non_kernel_us = (stats.execute_ns - total) / 1e3
    for name, (ns, calls) in sorted(timings.items(), key=lambda pair: -pair[1][0]):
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


def _replay(req: _ModelRequest) -> _ModelReport:
    if not req.replace and not req.plan:
        return _measure_model(req)
    manifest = _ExecutableManifest.model_validate_json(
        (req.directory / "executable.json").read_bytes()
    )
    root = _VERSION_ROOT / "bench"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        work = Path(folder)
        bundle = work / "bundle"
        bundle.mkdir()
        replacements: dict[str, str] = {}
        for i, source in enumerate(req.replace):
            dest = _build_source(manifest.backend, source, work / str(i))
            compiled = dest / "kernels" / manifest.backend
            index = _KernelIndex.model_validate_json(
                (compiled / "custom_index.json").read_bytes()
            )
            (name,) = index.symbols
            if name not in manifest.kernels:
                raise ValueError(f"{name} is not selected in this model")
            if name in replacements:
                raise ValueError(f"duplicate replacement for {name}")
            replacements[name] = str(source)
            library = f"candidate-{i}.so"
            candidate = (compiled / "custom_kernels.so").resolve()
            (bundle / library).symlink_to(candidate)
            # The worker checks the candidate's requirements against the device.
            required = _read_capabilities(_load_library(candidate), name)
            metadata = manifest.kernels[name]
            metadata["library"] = library
            metadata["capabilities"] = required
            metadata["features"] = [
                feature
                for feature, flag in _CAPABILITY_FLAGS[manifest.backend].items()
                if required & flag
            ]

        def write_bundle(path: Path) -> None:
            path.mkdir(exist_ok=True)
            for item in req.directory.iterdir():
                if item.name != "executable.json":
                    (path / item.name).symlink_to(
                        item.resolve(), target_is_directory=item.is_dir()
                    )
            (path / "executable.json").write_text(
                manifest.model_dump_json(exclude_unset=True)
            )

        timed = req
        if req.replace:
            write_bundle(bundle)
            timed = req.model_copy(update={"directory": bundle})
        if req.plan:
            aliases = _label_calls(manifest, req.plan)
            profiled = work / "profiled"
            profiled.mkdir()
            for item in bundle.glob("candidate-*.so"):
                (profiled / item.name).symlink_to(item.resolve())
            write_bundle(profiled)
            report = _measure_model(timed, profiled, aliases)
        else:
            report = _measure_model(timed)
        return replace(report, directory=str(req.directory), replacements=replacements)


def _phase(
    timings: dict[str, tuple[int, int]],
    aliases: dict[str, tuple[str, str]],
    tokens: int | None,
) -> _Phase:
    kernels, constructs = _group_timings(timings, aliases)
    return _Phase(
        tokens,
        {
            name: _CallTime(calls, ns / 1e3)
            for name, (ns, calls) in sorted(
                kernels.items(), key=lambda pair: -pair[1][0]
            )
        },
        constructs,
    )


def _prefill(req: _ModelRequest, directory: Path, index: int, first: int) -> _RunStats:
    assert req.split_generation is not None
    with Runtime(directory, threads=req.threads) as runtime:
        worker = runtime._backend
        worker._profile = False
        for path in req.inputs[:index]:
            runtime.run(_inputs(path))
        inputs = _inputs(req.inputs[index])
        cap = inputs.get(req.split_generation)
        if cap is None or cap.shape or cap.dtype.kind not in "iu" or cap.item() < 1:
            raise ValueError(
                "--split-generation expects a positive integer scalar input"
            )
        inputs[req.split_generation] = np.ones_like(cap)
        worker._profile = True
        generated: list[int] = []
        runtime.run(inputs, on_token=lambda event: generated.append(event.token))
        if generated != [first]:
            raise ValueError(
                "one-token replay changed the first token or did not stop at one token"
            )
        return _RunStats.model_validate(worker.last_stats)


def _measure_model(
    req: _ModelRequest,
    profiled: Path | None = None,
    labels: dict[str, tuple[str, str]] | None = None,
) -> _ModelReport:
    aliases = labels or {}
    split: tuple[int, int, dict[str, tuple[int, int]]] | None = None
    steps: list[_Step] = []
    previous: dict[tuple[tuple[str, tuple[int, ...]], ...], int] = {}
    runtime_open_ms = 0.0
    tokens_seen = 0
    arrivals: list[int] = []
    first_token: int | None = None

    def record_token(event: TokenEvent) -> None:
        nonlocal first_token
        if not arrivals:
            first_token = event.token
        arrivals.append(perf_counter_ns())

    selected = set(
        req.profile_steps if req.profile_steps is not None else range(len(req.inputs))
    )
    # Replay the prefix from an empty cache. Only the selected steps need per-call fences.
    for replay in (False,) if req.timing_only else (False, True):
        opened = perf_counter_ns()
        directory = profiled if replay and profiled else req.directory
        with Runtime(directory, threads=req.threads) as runtime:
            if not replay:
                runtime_open_ms = (perf_counter_ns() - opened) / 1e6
            worker = runtime._backend
            manifest = worker.manifest
            if req.stream and not any(
                op.get("token_stream") for op in manifest.program
            ):
                raise ValueError("--stream requires an RDL loop that streams tokens")
            if req.probe_metal_weights and manifest.backend != "metal":
                raise ValueError("--probe-metal-weights requires a Metal bundle")
            if not replay and req.save_outputs:
                req.save_outputs.expanduser().mkdir()
            paths = req.inputs[: max(selected) + 1] if replay else req.inputs
            for i, path in enumerate(paths):
                worker._profile = replay and i in selected
                inputs = _inputs(path)
                if not replay and req.token_input is not None:
                    tensor = inputs.get(req.token_input)
                    if tensor is None or tensor.ndim <= req.token_axis:
                        raise ValueError(
                            f"{path}: missing token input {req.token_input!r} or axis {req.token_axis}"
                        )
                    count = tensor.shape[req.token_axis]
                    tokens_seen += count
                arrivals.clear()
                start = perf_counter_ns()
                outputs = runtime.run(
                    inputs, on_token=record_token if req.stream else None
                )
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
                    step = steps[-1]
                    if req.stream:
                        step.streamed_tokens = len(arrivals)
                    if arrivals:
                        step.first_token_ms = (arrivals[0] - start) / 1e6
                        if arrivals[-1] > arrivals[0]:
                            step.decode_tokens_per_second = (
                                (len(arrivals) - 1) * 1e9 / (arrivals[-1] - arrivals[0])
                            )
                    if req.token_input is not None:
                        step.input_tokens_seen = tokens_seen
                        if step.first_token_ms:
                            step.prompt_tokens_per_second = (
                                1000 * count / step.first_token_ms
                            )
                        if wall_ms:
                            step.input_tokens_per_second = 1000 * count / wall_ms
                    continue
                step = steps[i]
                shape = tuple(sorted(step.input_shapes.items()))
                prior = previous.get(shape)
                previous[shape] = i
                step.compared_step = prior
                step.profiled_outputs_match = digests == step.outputs
                if req.split_generation:
                    if (
                        not arrivals
                        or first_token is None
                        or not step.profiled_outputs_match
                    ):
                        raise ValueError(
                            "generation profiling requires reproducible, nonempty streamed output"
                        )
                    split = (i, first_token, stats.native_by_kernel)
                stats.native_by_kernel, step.constructs = _group_timings(
                    stats.native_by_kernel, aliases
                )
                _record_profile(
                    step,
                    stats,
                    steps[prior] if prior is not None else None,
                    metal=manifest.backend == "metal",
                )
    if split is not None:
        index, first, full = split
        prefix = _prefill(req, profiled or req.directory, index, first).native_by_kernel
        step = steps[index]
        assert step.streamed_tokens is not None
        prompt = (
            step.input_shapes[req.token_input][req.token_axis]
            if req.token_input
            else None
        )
        step.prefill_profile = _phase(prefix, aliases, prompt)
        if step.streamed_tokens > 1:
            delta: dict[str, tuple[int, int]] = {}
            for key in full.keys() | prefix.keys():
                ns, hits = full.get(key, (0, 0))
                prior, count = prefix.get(key, (0, 0))
                delta[key] = (ns - prior, hits - count)
            step.decode_delta = _phase(delta, aliases, step.streamed_tokens - 1)
    threads = None if manifest.backend == "metal" else req.threads or manifest.threads
    weights = {
        buffer.source: buffer.size
        for buffer in manifest.buffers.values()
        if buffer.storage == "weight" and buffer.source
    }
    return _ModelReport(
        _VERSION,
        str(req.directory),
        manifest.backend,
        threads,
        manifest.arena_size,
        manifest.cache_size,
        (req.directory / manifest.weights).stat().st_size,
        (req.directory / manifest.constants).stat().st_size,
        runtime_open_ms,
        _device(),
        {name: weights[name] for name in nlargest(5, weights, key=weights.__getitem__)},
        {
            name: {
                key: entry[key]
                for key in ("dtype", "shape", "size", "mode")
                if key in entry
            }
            for name, entry in manifest.caches.items()
        },
        _probe_weights(req.directory / manifest.weights)
        if req.probe_metal_weights
        else None,
        steps,
        _scalar_argument_sites(manifest.program),
    )
