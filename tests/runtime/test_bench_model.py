from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from redwood.compiler.bench.profiler.cli import _bench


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
    _bench(["model", str(bundle), *paths])
    report = json.loads(capsys.readouterr().out)
    assert report["caches"]["history"]["dtype"] == "fp32"
    first, other, on, off = report["steps"]
    assert "read:history" not in first["cache_copies"]
    assert other["compared_step"] is None
    assert on["compared_step"] == 0
    assert on["cache_copies"]["read:history"]["bytes"] == 3 * 4
    assert on["kernel_call_deltas"]["redwood_scalar_mul"] == 1
    assert off["kernel_call_deltas"]["redwood_scalar_mul"] == -1
    assert off["metal_sync_sites"] is None
    assert all(step["profiled_outputs_match"] for step in report["steps"])
