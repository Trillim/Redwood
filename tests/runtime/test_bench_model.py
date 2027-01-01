from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from redwood.compiler.bench.profiler.cli import _bench


def test_plan_counts_loop_condition_and_body_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = Path(__file__).parent / "fixtures" / "token_model.rdl"
    _bench(["plan", str(model), "--backend", "scalar"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["top_level_loops"][0]["streams_tokens"]
    assert plan["top_level_loops"][0]["maximum_iterations"] > 0
    counts = plan["selected_kernels"]
    assert counts["redwood_scalar_compare"] == 4
    assert counts["redwood_scalar_add"] == 1


def test_replay_separates_cache_snapshots_and_compares_matching_shapes(
    compile_rdl: Callable[[str], Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = compile_rdl("""
        from redwood.rdl import Cache, Graph, If, Input, Mul, Output

        with Graph() as graph:
            x = Input(name="x", shape=(None,), maximum_shape=(2,), dtype="fp32")
            negate = Input(name="negate", shape=(), dtype="bool")
            cache = Cache(name="history", shape=(8,), dtype="fp32", mode="append", axis=0)
            Output(cache.read(), name="before")
            cache.append(x)
            y, = If(negate, then_branch=lambda: (Mul(x, -1.0),), else_branch=lambda: (x,))
            Output(y, name="y")
    """)
    paths = []
    for i, n in enumerate((1, 2, 1, 1)):
        path = tmp_path / f"{i}.npz"
        np.savez(path, x=np.ones(n, dtype=np.float32), negate=np.array(i == 2))
        paths.append(str(path))
    capsys.readouterr()
    _bench(["plan", str(tmp_path / "model.rdl"), "--backend", "scalar"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["selected_kernels"]["redwood_scalar_mul"] == 1
    _bench(["model", str(bundle), *paths, "--token-input", "x"])
    report = json.loads(capsys.readouterr().out)
    assert report["caches"]["history"]["dtype"] == "fp32"
    first, other, on, off = report["steps"]
    assert "read:history" not in first["cache_copies"]
    assert [step["input_tokens_seen"] for step in report["steps"]] == [1, 3, 4, 5]
    assert other["input_tokens_per_second"] == pytest.approx(2000 / other["wall_ms"])
    assert other["compared_step"] is None
    assert other["wall_delta_ms"] is None
    assert on["wall_delta_ms"] == pytest.approx(on["wall_ms"] - first["wall_ms"])
    mul = next(row for row in on["kernels"] if row["kernel"] == "redwood_scalar_mul")
    assert off["kernel_time_deltas_us"]["redwood_scalar_mul"] == -mul["total_us"]
    assert on["instructions"]["if"]["count"] == 1
    assert on["instructions"]["call"]["total_us"] >= mul["total_us"]
    assert on["profiled_native_us"] == pytest.approx(
        sum(row["total_us"] for row in on["kernels"])
    )
    assert on["profiled_native_us"] + on["profiled_non_kernel_us"] == pytest.approx(
        on["profiled_execute_ms"] * 1000
    )
    assert on["compared_step"] == 0
    assert on["cache_copies"]["read:history"]["bytes"] == 3 * 4
    assert on["kernel_call_deltas"]["redwood_scalar_mul"] == 1
    assert off["kernel_call_deltas"]["redwood_scalar_mul"] == -1
    assert off["metal_sync_sites"] is None
    assert all(step["profiled_outputs_match"] for step in report["steps"])


def test_model_replacement_runs_only_in_the_temporary_bundle(
    compile_rdl: Callable[[str], Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = compile_rdl("""
        from redwood.rdl import Graph, Input, Mul, Output

        with Graph() as graph:
            x = Input(name="x", shape=(2,), dtype="fp32")
            Output(Mul(x, x), name="y")
    """)
    manifest = (bundle / "executable.json").read_bytes()
    inputs = tmp_path / "inputs.npz"
    np.savez(inputs, x=np.array([2, 3], dtype=np.float32))
    scalar = Path(__file__).parents[2] / "redwood" / "kernels" / "scalar"
    source = tmp_path / "candidate.c"
    source.write_text(
        (scalar / "add.c")
        .read_text()
        .replace("redwood_scalar_add", "redwood_scalar_mul")
    )
    args = ["model", str(bundle), str(inputs), "--timing-only"]
    capsys.readouterr()
    _bench(
        [*args, "--replace", str(source), "--save-outputs", str(tmp_path / "changed")]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["replacements"] == {"redwood_scalar_mul": str(source)}
    assert report["directory"] == str(bundle)
    _bench([*args, "--save-outputs", str(tmp_path / "original")])
    with np.load(tmp_path / "changed" / "000000.npz") as changed:
        np.testing.assert_array_equal(changed["y"], [4, 6])
    with np.load(tmp_path / "original" / "000000.npz") as original:
        np.testing.assert_array_equal(original["y"], [4, 9])
    assert (bundle / "executable.json").read_bytes() == manifest
    with pytest.raises(ValueError, match="not selected"):
        _bench([*args, "--replace", str(scalar / "add.c")])


def test_stream_counts_tokens_after_early_stop_and_resets_between_requests(
    token_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["model", str(token_model), "--stream", "--token-input", "script"]
    for cap in (0, 1, 8):
        path = tmp_path / f"{cap}.npz"
        np.savez(path, script=np.arange(8, dtype=np.int32), cap=np.int64(cap))
        args.append(str(path))
    capsys.readouterr()
    _bench(args)
    empty, one, stopped = json.loads(capsys.readouterr().out)["steps"]
    assert empty["streamed_tokens"] == 0
    assert empty["first_token_ms"] is None
    assert empty["prompt_tokens_per_second"] is None
    assert one["streamed_tokens"] == 1
    assert one["decode_tokens_per_second"] is None
    assert stopped["streamed_tokens"] == 7
    assert 0 < stopped["first_token_ms"] <= stopped["wall_ms"]
    assert stopped["prompt_tokens_per_second"] == pytest.approx(
        8000 / stopped["first_token_ms"]
    )
    assert stopped["decode_tokens_per_second"] > 0
    assert stopped["profiled_outputs_match"]
