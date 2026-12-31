from pathlib import Path

import pytest

from redwood.compiler.passes.infer import _infer
from redwood.compiler.passes.materialize import _materialize, _prune_materializations
from redwood.compiler.weights.resolve import _resolve_payloads, _resolve_weights
from redwood.compiler.weights.weights_dataclasses import _WeightIndex
from redwood.rdl import Constant, Graph, Input, Materialize, Output, Permute, Weight

from ..weights.helpers import checkpoint


def _unexpected_compile(graph: Graph, weights: _WeightIndex, path: Path) -> None:
    pytest.fail("a dry run must not execute the materialization")


def test_materialize_prunes_unused_inputs_and_preserves_packed_shape(
    tmp_path: Path,
) -> None:
    path = checkpoint(
        tmp_path / "model.safetensors",
        {"codes": ("U32", (2, 3), bytes(24))},
    )
    with Graph() as graph:
        Materialize(Constant(Weight("W.missing")))
        codes = Constant(Weight("W.codes"))
        rows = Materialize(Permute(codes, (1, 0)))
        Output(rows, name="rows")

    assert _prune_materializations(graph)
    weights = _resolve_weights(graph, {"W": path})
    _infer(graph)
    _materialize(graph, weights, None, _unexpected_compile)

    (result,) = _resolve_payloads(weights, metadata_only=True)
    assert result.record.dtype == "uint32"
    assert result.record.shape == [3, 2]
    assert result.record.size == 24
    assert rows in weights.bindings and codes not in weights.bindings


def test_materialize_rejects_request_data_even_with_fixed_shape() -> None:
    with Graph() as graph:
        x = Input(name="x", shape=(2, 3), dtype="uint32")
        Output(Materialize(Permute(x, (1, 0))), name="rows")

    _infer(graph)
    with pytest.raises(ValueError, match="independent of inputs"):
        _materialize(graph, _WeightIndex(), None, _unexpected_compile)
