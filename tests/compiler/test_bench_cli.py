from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from struct import pack

import numpy as np
import pytest

from redwood.compiler.bench.profiler.analysis import _rates, _timing
from redwood.compiler.bench.profiler.cli import _parse
from redwood.compiler.bench.profiler.profiler_dataclasses import _Environment, _Roof
from redwood.compiler.bench.profiler.run import _run_case
from redwood.compiler.bench.profiler.workload import _cases, _workload
from redwood.compiler.kernels.build import _build_harness
from redwood.compiler.kernels.kernel_dataclasses import _Kernel


def test_roofline_uses_slower_resource_and_keeps_above_roof_points() -> None:
    roof = _Roof(100, 1000, "override", "override")
    memory = _rates(1_000_000, 400_000, 2, roof)
    assert memory["flops_per_byte"] == 2.5
    assert memory["roof_pct"] == 200
    assert memory["roof_us"] == 4
    assert "headroom_x" not in memory
    assert memory["limit"] == "memory"
    compute = _rates(10_000_000, 400_000, 20, roof)
    assert compute["limit"] == "compute"
    assert compute["roof_pct"] == 50
    assert compute["headroom_x"] == 2
    assert compute["gflops"] == 500
    assert "limit" not in _rates(0, 400_000, 2, roof)


def test_timing_keeps_outliers_out_of_median_but_reports_tail() -> None:
    timing = _timing((1e-6, 2e-6, 100e-6))
    assert timing["median_us"] == 2
    assert timing["p95_us"] == 100
    assert timing["mad_pct"] == 50


def test_incorrect_native_kernel_cannot_claim_speedup(
    scalar_kernels: tuple[_Kernel, ...], tmp_path: Path
) -> None:
    add = next(k for k in scalar_kernels if k.name == "redwood_scalar_add")
    # Same ABI, but the implementation subtracts despite declaring an add.
    wrong = replace(add, name="redwood_scalar_sub")
    req = _parse(
        [
            "redwood_scalar_sub",
            "a=Mx32",
            "b=Mx32",
            "--backend",
            "scalar",
            "--sweep",
            "M=1,3",
            "--against",
            add.name,
            "--samples",
            "5",
        ]
    )
    inputs = _cases(req.arguments, req.sweep)[1]
    with _build_harness("cpu") as harness:
        env = _Environment({"scalar": harness}, {"scalar": 0}, scalar_kernels)
        job = _workload(env, wrong, inputs, {}, 1, 42, check=True, against=req.against)
        assert job.operations == {"add": 96}
        assert job.input_bytes == 2 * 96 * 4
        case = _run_case(req, env, inputs, job, None, None, tmp_path)
    assert case.target.correct is False
    assert case.baseline is not None and case.baseline.correct is True
    assert case.speedup is None
    assert len(case.target.samples_us) == 5
    with pytest.raises(ValueError, match="does not match"):
        _workload(env, wrong, inputs, {}, 1, 42, check=True, against=wrong.name)


def test_parity_rejects_roundoff_even_when_scalar_tolerance_accepts_it(
    scalar_kernels: tuple[_Kernel, ...], tmp_path: Path
) -> None:
    add = next(k for k in scalar_kernels if k.name == "redwood_scalar_add")
    req = _parse(
        [
            "edited.c",
            "a=128",
            "b=128",
            "--backend",
            "scalar",
            "--parity",
            "original.c",
            "--batch",
            "1024",
            "--samples",
            "3",
        ]
    )
    inputs = _cases(req.arguments, None)[0]
    with _build_harness("cpu") as harness:
        env = _Environment({"scalar": harness}, {"scalar": 0}, scalar_kernels)
        job = _workload(env, add, inputs, {}, 1, 0, check=False)
        original = replace(
            job.target, inputs=(pack("f", 1.0) * 128, pack("f", 1e-6) * 128)
        )
        edited = replace(original, kernel="redwood_scalar_sub")
        job = replace(job, target=edited, reference=original, baseline=original)
        case = _run_case(req, env, inputs, job, None, None, tmp_path)
        tolerant = _run_case(
            req.model_copy(update={"parity": None}),
            env,
            inputs,
            job,
            None,
            None,
            tmp_path,
        )
    assert tolerant.target.correct
    assert case.target.correct is False
    assert case.baseline and case.baseline.correct
    assert case.speedup is None
    assert case.target.calls_per_sample == 1024
    assert len(case.target.samples_us) == 3


def test_packed_and_index_fixtures_reach_reference_unchanged(
    scalar_kernels: tuple[_Kernel, ...],
    tmp_path: Path,
) -> None:
    add = next(k for k in scalar_kernels if k.name == "redwood_scalar_add")
    env = _Environment({}, {"scalar": 0}, scalar_kernels)
    inputs = _cases(["a=64:uint32", "b=64:uint32"], None)[0]
    job = _workload(
        env,
        replace(add, name="candidate"),
        inputs,
        {},
        1,
        0,
        check=True,
        references=(add,),
        random_bits=("a",),
        ranges=("b=300:304",),
    )
    assert job.reference and job.target.inputs == job.reference.inputs
    packed, indices = job.target.inputs
    assert isinstance(packed, bytes) and isinstance(indices, bytes)
    assert any(value >> 28 for value in memoryview(packed).cast("I"))
    assert set(memoryview(indices).cast("I")) == {300, 301, 302, 303}

    path = tmp_path / "routes.npy"
    routes = np.arange(64, dtype=np.uint32) % 5
    np.save(path, routes)
    job = _workload(
        env,
        replace(add, name="candidate"),
        inputs,
        {},
        1,
        0,
        check=True,
        references=(add,),
        arrays=(f"b={path}",),
    )
    assert job.reference and job.target.inputs == job.reference.inputs
    assert job.target.inputs[1] == routes.tobytes()
    np.save(path, routes.astype(np.float32))
    with pytest.raises(ValueError, match="requires .*uint32"):
        _workload(env, add, inputs, {}, 1, 0, check=False, arrays=(f"b={path}",))


def test_bf16_fixtures_preserve_the_recorded_words(
    scalar_kernels: tuple[_Kernel, ...], tmp_path: Path
) -> None:
    add = next(k for k in scalar_kernels if k.name == "redwood_scalar_add")
    env = _Environment({}, {"scalar": 0}, scalar_kernels)
    inputs = _cases(["a=4:bf16", "b=4:bf16"], None)[0]
    words = np.array([0x8000, 0x0001, 0x3F80, 0xBF80], dtype=np.uint16)
    path = tmp_path / "values.npy"
    np.save(path, words)
    job = _workload(env, add, inputs, {}, 1, 0, check=False, arrays=(f"a={path}",))
    assert job.target.inputs[0] == words.tobytes()
    np.save(path, words.view(np.float16))
    with pytest.raises(ValueError, match="requires .*uint16"):
        _workload(env, add, inputs, {}, 1, 0, check=False, arrays=(f"a={path}",))


def test_linked_dimensions_stay_paired_across_a_query_sweep() -> None:
    args = ["q=Mx16x256", "k=Lx2x256", "scores=MxB"]
    req = _parse(
        [
            "attention",
            *args,
            "--case",
            "L=4096,B=1024",
            "--case",
            "L=31415,B=7854",
            "--sweep",
            "M=1,512",
        ]
    )
    cases = _cases(req.arguments, req.sweep, req.cases)
    assert [(case["k"].shape[0], case["scores"].shape) for case in cases] == [
        (4096, (1, 1024)),
        (4096, (512, 1024)),
        (31415, (1, 7854)),
        (31415, (512, 7854)),
    ]
    with pytest.raises(ValueError, match="missing value for dimension B"):
        _cases(args, req.sweep, ("L=4096,B=1024", "L=31415"))
    with pytest.raises(ValueError, match="unique"):
        _cases(args, req.sweep, ("M=3,L=4096,B=1024",))


def test_permuted_fixture_keeps_physical_bytes_and_binds_logical_strides(
    scalar_kernels: tuple[_Kernel, ...], tmp_path: Path
) -> None:
    add = next(k for k in scalar_kernels if k.name == "redwood_scalar_add")
    env = _Environment({}, {"scalar": 0}, scalar_kernels)
    inputs = _cases(["a=2x3x4", "b=4x2x3"], None)[0]
    path = tmp_path / "hwc.npy"
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    np.save(path, data)
    job = _workload(
        env,
        add,
        inputs,
        {},
        1,
        0,
        check=False,
        arrays=(f"a={path}",),
        permutations=("a=2,0,1",),
    )
    assert job.target.inputs[0] == data.tobytes()
    assert job.target.outputs[0].shape == (4, 2, 3)
    assert job.target.parameters["a_strides"] == (1, 12, 4)
    with pytest.raises(ValueError, match="every axis"):
        _workload(env, add, inputs, {}, 1, 0, check=False, permutations=("a=2,2,0",))
