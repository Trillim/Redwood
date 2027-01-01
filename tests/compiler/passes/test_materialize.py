from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from redwood.compiler.compile import _compile_model
from redwood.compiler.compiler_dataclasses import _DryRun
from redwood.compiler.compiler_pydantic_models import _CompileRequest
from redwood.compiler.passes.infer import _infer
from redwood.compiler.passes.materialize import _materialize
from redwood.compiler.passes.optimize import _prune
from redwood.compiler.passes.validate import _validate
from redwood.compiler.weights.resolve import _resolve_payloads, _resolve_weights
from redwood.compiler.weights.weights_dataclasses import _WeightIndex
from redwood.rdl import (
    Concat,
    Constant,
    Construct,
    Graph,
    If,
    Input,
    Materialize,
    Output,
    Permute,
    Tensor,
    Weight,
)

from ..weights.helpers import checkpoint


def test_materialize_prunes_unused_inputs_and_preserves_packed_shape(
    tmp_path: Path,
) -> None:
    path = checkpoint(
        tmp_path / "model.safetensors",
        {"codes": ("U32", (2, 3), bytes(24))},
    )

    @Construct
    def transpose(codes: Tensor) -> Tensor:
        return Materialize(Permute(codes, (1, 0)))

    @Construct
    def prepare(weights: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        return Materialize(weights[0]), transpose(weights[1])

    with Graph() as graph:
        unused = Constant(Weight("W.missing"))
        codes = Constant(Weight("W.codes"))
        _, rows = prepare((unused, codes))
        Output(rows, name="rows")

    assert _prune(graph)
    weights = _resolve_weights(graph, {"W": path})
    _infer(graph)
    compile_scalar = Mock()
    _materialize(graph, weights, None, compile_scalar)
    compile_scalar.assert_called_once()
    assert isinstance(compile_scalar.call_args.args[2], _DryRun)

    (result,) = _resolve_payloads(weights, metadata_only=True)
    assert result.record.dtype == "uint32"
    assert result.record.shape == [3, 2]
    assert result.record.size == 24
    assert result.record.provenance[0].file == "materialized"
    assert codes not in weights.bindings
    assert rows._producer is not None and not rows._producer.inputs


def test_materialize_isolates_one_of_two_live_construct_results(tmp_path: Path) -> None:
    path = checkpoint(tmp_path / "model.safetensors", {"w": ("F32", (2, 3), bytes(24))})

    @Construct
    def pair(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
        return Permute(w, (1, 0)), x

    with Graph() as graph:
        x = Input(name="x", shape=(2,), dtype="fp32")
        matrix, request = pair(x, Constant(Weight("W.w")))
        Output(request, name="request")
        Output(Materialize(matrix), name="matrix")

    def check_scalar(part: Graph, inputs: _WeightIndex, output: Path | _DryRun) -> None:
        _validate(part)
        assert not part._inputs
        assert [b.logical for b in inputs.bindings.values()] == ["W.w"]

    weights = _resolve_weights(graph, {"W": path})
    _infer(graph)
    _materialize(graph, weights, None, check_scalar)
    _validate(graph)
    (result,) = _resolve_payloads(weights, metadata_only=True)
    assert result.record.shape == [3, 2]
    assert request in graph._tensor_scopes and matrix not in graph._tensor_scopes


def test_materialize_isolates_if_results_and_keeps_concat(tmp_path: Path) -> None:
    path = checkpoint(
        tmp_path / "model.safetensors",
        {"flag": ("BOOL", (), b"\x01"), "w": ("U32", (2, 3), bytes(24))},
    )
    with Graph() as graph:
        flag = Constant(Weight("W.flag"))
        w = Constant(Weight("W.w"))
        x = Input(name="x", shape=(2,), dtype="fp32")
        request, _, table = If(
            flag,
            then_branch=lambda: (
                x,
                Materialize(Constant(Weight("W.missing"))),
                Concat((w, w), axis=0, rank=2),
            ),
            else_branch=lambda: (x, w, Concat((w, w), axis=0, rank=2)),
        )
        Output(request, name="request")
        Output(Materialize(table), name="table")

    assert _prune(graph)
    weights = _resolve_weights(graph, {"W": path})
    _infer(graph)
    compile_scalar = Mock()
    _materialize(graph, weights, None, compile_scalar)
    compile_scalar.assert_called_once()
    part: Graph = compile_scalar.call_args.args[0]
    _validate(part)
    assert not part._inputs
    branch = part._outputs["value"]._producer
    assert branch is not None and branch.op == "if" and len(branch.outputs) == 1
    for body in branch.regions:
        (result,) = body.outputs
        assert result._producer is not None
        assert result._producer.op == "redwood.rdl.math.Concat"
    _validate(graph)
    assert request in graph._tensor_scopes and table not in graph._tensor_scopes


def test_materialize_rejects_request_data_even_with_fixed_shape() -> None:
    with Graph() as graph:
        x = Input(name="x", shape=(2, 3), dtype="uint32")
        Output(Materialize(Permute(x, (1, 0))), name="rows")

    _infer(graph)
    with pytest.raises(ValueError, match="independent of inputs"):
        _materialize(graph, _WeightIndex(), None, Mock())


def test_dry_run_requires_scalar_coverage_without_writing_weights(
    tmp_path: Path,
) -> None:
    path = checkpoint(tmp_path / "model.safetensors", {"x": ("F32", (2,), bytes(8))})
    rdl = tmp_path / "model.rdl"
    program = (
        "from redwood.rdl import *\n"
        "with Graph() as graph:\n"
        '    x = Constant(Weight("W.x"))\n'
        "    extra = Materialize(Add(x, 1.0))\n"
        '    Output(Materialize(x), name="y")\n'
    )
    rdl.write_text(program)
    request = _CompileRequest(
        rdl_path=rdl, checkpoints={"W": path}, backend="metal", output=tmp_path / "out"
    )
    sizes = _DryRun()
    with (
        patch("redwood.compiler.compile._discover", return_value=()) as discover,
        patch(
            "redwood.compiler.weights.resolve._read_bytes", side_effect=AssertionError
        ),
        patch("redwood.compiler.compile._write_weights", side_effect=AssertionError),
        patch("redwood.runtime.Runtime", side_effect=AssertionError),
    ):
        _compile_model(request, dry_run=sizes)
        assert [c.args[0] for c in discover.call_args_list] == [("scalar",), ("metal",)]
        assert sizes.weights == 8
        rdl.write_text(program + '    Output(extra, name="extra")\n')
        with pytest.raises(ValueError, match="Materialize.*no executable kernel.*add"):
            _compile_model(request, dry_run=_DryRun())
    assert set(tmp_path.iterdir()) == {path, rdl}
