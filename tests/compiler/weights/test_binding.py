from __future__ import annotations

from pathlib import Path

import pytest

from redwood.compiler.weights.resolve import _resolve_payloads, _resolve_weights
from redwood.rdl import Constant, Graph, Output, Weight

from .helpers import FIXTURES, PROJECTION


def test_binding_preserves_source_dtype_and_explicit_override() -> None:
    with Graph() as graph:
        native = Constant(Weight(f"Model.{PROJECTION}"))
        overridden = Constant(Weight(f"Model.{PROJECTION}", dtype="fp16"), dtype="fp32")
        Output(native, name="native")
        Output(overridden, name="overridden")
    index = _resolve_weights(graph, {"Model": FIXTURES / "Qwen3-0.6B.safetensors"})
    assert native.dtype == "bf16"
    assert overridden.dtype == "fp16"
    assert native.shape is not None and native.shape.dimensions == (32, 32)
    assert index.bindings[native].source is index.bindings[overridden].source
    resolved = list(_resolve_payloads(index))
    assert {weight.record.dtype for weight in resolved} == {"bf16", "fp16"}
    assert all("@" in weight.record.name for weight in resolved)


def test_binding_errors_and_checkpoint_identity() -> None:
    with Graph() as graph:
        first = Constant(Weight(f"First.{PROJECTION}"))
        second = Constant(Weight(f"Second.{PROJECTION}"))
        Output(first, name="first")
        Output(second, name="second")
    path = FIXTURES / "Qwen3-0.6B.safetensors"
    with pytest.raises(ValueError, match="missing checkpoint binding"):
        _resolve_weights(graph, {})
    index = _resolve_weights(graph, {"First": path, "Second": path})
    assert (
        index.bindings[first].source.identity != index.bindings[second].source.identity
    )
    with pytest.raises(ValueError, match="completed graph"):
        _resolve_weights(Graph(), {})


def test_tied_metadata_rejects_changed_real_copy(tmp_path: Path) -> None:
    from .helpers import checkpoint, raw, source

    entry = source()
    data = raw(entry)
    changed = data[2:4] + data[2:]
    path = checkpoint(
        tmp_path / "tied.safetensors",
        {
            "embedding": ("BF16", entry.shape, data),
            "head": ("BF16", entry.shape, changed),
        },
        {"head": "embedding"},
    )
    with Graph() as graph:
        Output(Constant(Weight("Model.head")), name="head")
    index = _resolve_weights(graph, {"Model": path})
    with pytest.raises(ValueError, match="different values"):
        list(_resolve_payloads(index))


def test_config_embedding_tie_and_shape_mismatch(tmp_path: Path) -> None:
    import json

    from redwood.rdl.core.core_dataclasses import Shape

    from .helpers import checkpoint, raw, source

    entry = source()
    path = checkpoint(
        tmp_path / "model.safetensors",
        {"model.embed_tokens.weight": ("BF16", entry.shape, raw(entry))},
    )
    (tmp_path / "config.json").write_text(json.dumps({"tie_word_embeddings": True}))
    weight = Weight("Model.lm_head.weight")
    weight.shape = Shape((31, 32))
    with Graph() as graph:
        Output(Constant(weight), name="head")
    with pytest.raises(ValueError, match="declared weight shape"):
        _resolve_weights(graph, {"Model": path})
    weight.shape = Shape((None, 32))
    index = _resolve_weights(graph, {"Model": path})
    assert (
        index.sources["Model.lm_head.weight"].identity
        == "Model.model.embed_tokens.weight"
    )


def test_raw_codes_with_ordinary_weights_and_unknown_quantization(tmp_path: Path) -> None:
    from .helpers import checkpoint

    codes = bytes.fromhex("11 22 33 44 aa bb cc dd")
    scales = bytes.fromhex("00 80 7f ff")
    path = checkpoint(
        tmp_path / "model.safetensors",
        {
            "codes": ("U32", (1, 2), codes),
            "scales": ("F8_E4M3", (4,), scales),
            "bias": ("BF16", (1,), bytes.fromhex("80 3f")),
        },
    )
    (tmp_path / "config.json").write_text(
        '{"quantization_config":{"quant_method":"experimental"}}'
    )
    with Graph() as graph:
        Output(Constant(Weight("W.bias", dtype="fp32")), name="bias")
        Output(Constant(Weight("W.codes", raw=True)), name="codes")
        Output(Constant(Weight("W.scales", raw=True)), name="scales")
    index = _resolve_weights(graph, {"W": path})
    resolved = {w.record.logical: w for w in _resolve_payloads(index)}
    assert resolved["W.codes"].record.shape == [1, 2]
    assert resolved["W.codes"].record.dtype == "uint32"
    assert resolved["W.scales"].record.dtype == "uint8"
    assert resolved["W.scales"].record.provenance[0].dtype == "F8_E4M3"
    assert list(resolved["W.scales"].chunks) == [(0, scales)]
    assert list(resolved["W.codes"].chunks) == [(0, codes)]
    assert list(resolved["W.bias"].chunks) == [(0, bytes.fromhex("00 00 80 3f"))]

    with Graph() as graph:
        Output(Constant(Weight("W.codes")), name="codes")
        Output(Constant(Weight("W.scales", raw=True)), name="scales")
    with pytest.raises(ValueError, match="raw=True"):
        _resolve_weights(graph, {"W": path})


def test_raw_weights_reject_ambiguous_conversion() -> None:
    with pytest.raises(ValueError, match="raw weights"):
        Weight("W.codes", dtype="fp16", raw=True)
    with Graph() as graph:
        raw = Weight(f"W.{PROJECTION}", raw=True)
        with pytest.raises(ValueError, match="raw weights"):
            Constant(raw, dtype="fp16")
        Output(Constant(raw), name="raw")
        Output(Constant(Weight(raw.root)), name="resolved")
    with pytest.raises(ValueError, match="cannot mix raw"):
        _resolve_weights(graph, {"W": FIXTURES / "Qwen3-0.6B.safetensors"})
