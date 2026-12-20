from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from redwood.compiler import dtype as codec
from redwood.compiler.weights.reader import _load_checkpoint, _read_bytes
from redwood.compiler.weights.resolve import _resolve_weights
from redwood.rdl import Constant, Graph, Output, Weight
from redwood.rdl.core.types import DType

from .helpers import checkpoint, payload


def _string(value: str) -> bytes:
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def _tensor(name: str, columns: int, kind: int, offset: int = 0) -> bytes:
    return _string(name) + struct.pack("<IQQIQ", 2, columns, 2, kind, offset)


def test_explicit_gguf_scalar_beside_safetensors(tmp_path: Path) -> None:
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + _string("gain")
        + struct.pack("<IIQ", 0, 0, 0)
    )
    path = tmp_path / "weights.GGUF"
    path.write_bytes(header + bytes(-len(header) % 32) + struct.pack("<f", 3.5))
    assert _load_checkpoint("Model", tmp_path).tensors["gain"].shape == ()
    checkpoint(tmp_path / "model.safetensors", {"other": ("F32", (), bytes(4))})
    with Graph() as graph:
        gain = Constant(Weight("Model.gain", dtype="fp16"))
        Output(gain, name="gain")
    index = _resolve_weights(graph, {"Model": path})
    entry = index.bindings[gain].source
    assert entry.shape == ()
    assert payload(entry, "fp16") == struct.pack("<e", 3.5)


def test_gguf_alignment_and_dimensions(tmp_path: Path) -> None:
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 2, 2)
        + _string("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 2)
        + _string("a")
        + _string("bc")
        + _string("general.alignment")
        + struct.pack("<II", 4, 64)
        + _tensor("output.weight", 3, 30, 64)
        + _tensor("other", 1, 0)
    )
    path = tmp_path / "example.gguf"
    data = struct.pack("<6H", 0, 1, 2, 3, 4, 5)
    path.write_bytes(header + bytes(-len(header) % 64) + bytes(64) + data)
    source = _load_checkpoint("Model", tmp_path).tensors["output.weight"]
    assert source.dtype == "BF16"
    assert source.shape == (2, 3)
    assert _read_bytes(source, 0, source.size) == data
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated GGUF tensor"):
        _load_checkpoint("Model", path)


@pytest.mark.parametrize(
    ("kind", "dtype", "block", "expected"),
    [
        (41, "grp_binary", b"\x01" * 16, [1, *([-1] * 7)] * 16),
        (2, "grp_int4", b"\x87" * 16, [-1] * 16 + [0] * 16),
        (6, "grp_int5", b"\xff\xff\0\0" + b"\x87" * 16, [7] * 16 + [-8] * 16),
        (8, "grp_int8", b"\xff\x02" * 16, [-1, 2] * 16),
        (
            14,
            "dubgrp_int6",
            (b"\x31" * 32 + b"\x42" * 32) * 2 + b"\xe4" * 64 + b"\x01" * 16,
            ([-31] * 32 + [-14] * 32 + [3] * 32 + [20] * 32) * 2,
        ),
        (39, "mxfp4", b"\xc2" * 16, [1] * 16 + [-2] * 16),
    ],
)
def test_gguf_import_and_override(
    tmp_path: Path, kind: int, dtype: DType, block: bytes, expected: list[int]
) -> None:
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + _tensor(
        "weight", len(expected), kind
    )
    data = bytearray()
    for factor in (1.0, 2.0 if kind == 39 else 2.001953125):
        scale = struct.pack("<e", factor)
        if kind == 39:
            scale = bytes([126 + int(factor)])
        data.extend(block + scale if kind == 14 else scale + block)
    path = tmp_path / "model.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + data)
    with Graph() as graph:
        weight = Constant(Weight("Model.weight"))
        Output(weight, name="weight")
    index = _resolve_weights(graph, {"Model": path})
    entry = index.bindings[weight].source
    assert weight.dtype == dtype
    reference = np.array([expected, expected], dtype=np.float32)
    reference[1] *= 2
    packed = np.frombuffer(payload(entry, dtype), dtype=np.uint8)
    np.testing.assert_array_equal(
        codec._decode((packed, dtype), entry.shape), reference
    )
    if kind != 39:
        # The next FP16 value above 2 rounds to 2 in BF16.
        reference[1] = np.array(expected, dtype=np.float32) * np.float32(2.001953125)
    np.testing.assert_array_equal(
        np.frombuffer(payload(entry), "<f4"), reference.ravel()
    )


@pytest.mark.parametrize(
    ("second", "error"),
    [
        (_tensor("unused", 256, 12, 32), "unsupported GGUF tensor type 12: unused"),
        (_tensor("other", 32, 0, 32), "duplicate checkpoint tensor"),
        (_tensor("overlap", 32, 0), "invalid GGUF tensor offset"),
        (_tensor("partial", 16, 2, 32), "invalid GGUF shape"),
        (_string("scalar") + struct.pack("<IIQ", 0, 2, 32), "invalid GGUF shape"),
    ],
)
def test_gguf_rejects_invalid_tensor_directory(
    tmp_path: Path, second: bytes, error: str
) -> None:
    path = tmp_path / "model.gguf"
    header = struct.pack("<4sIQQ", b"GGUF", 2, 2, 0) + _tensor("other", 4, 0) + second
    path.write_bytes(header + bytes(512))
    with pytest.raises(ValueError, match=error):
        _load_checkpoint("Model", path)


def test_wide_gguf_conversions_bound_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from redwood.compiler.weights import resolve
    from redwood.compiler.weights.packing import _repack_row_int8
    from redwood.compiler.weights.weights_dataclasses import _WeightSource

    values = np.random.default_rng(1).normal(size=(128, 768)).astype("<f4")
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + _string("weight")
        + struct.pack("<IQQIQ", 2, 768, 128, 0, 0)
    )
    path = tmp_path / "wide.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + values.tobytes())
    with Graph() as graph:
        weight = Constant(Weight("Model.weight"))
        Output(weight, name="weight")
    index = _resolve_weights(graph, {"Model": path})
    entry = index.bindings[weight].source
    limit = 64 * 1024

    def bounded_read(source: _WeightSource, start: int, size: int) -> bytes:
        assert size <= limit
        return _read_bytes(source, start, size)

    monkeypatch.setattr(resolve, "_CHUNK_BYTES", limit)
    monkeypatch.setattr(resolve, "_read_bytes", bounded_read)
    assert payload(entry, "fp8_e4m3") == codec._encode(values, "fp8_e4m3")[0].tobytes()
    packing = "row_int8_block32"
    expected = _repack_row_int8(
        codec._encode(values, "row_int8")[0], values.shape, "canonical", packing
    )
    result = bytearray(expected.nbytes)
    for offset, data in resolve._encoded_chunks(entry, "row_int8", {}, packing):
        result[offset : offset + len(data)] = data
    assert result == expected.tobytes()
