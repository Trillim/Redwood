from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from redwood.compiler import dtype as codec
from redwood.compiler.weights.reader import _load_checkpoint, _read_bytes
from redwood.compiler.weights.resolve import _entry, _resolve_weights
from redwood.compiler.weights.weights_pydantic_models import _CheckpointConfig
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
        (9, "grp_int8", bytes(2) + b"\xff\x01" * 16, [-1, 1] * 16),
        (15, "grp_int8", b"\xff\x01" * 128 + bytes(32), [-1, 1] * 128),
        (
            14,
            "dubgrp_int6",
            (b"\x31" * 32 + b"\x42" * 32) * 2 + b"\xe4" * 64 + b"\x01" * 16,
            ([-31] * 32 + [-14] * 32 + [3] * 32 + [20] * 32) * 2,
        ),
        (
            34,
            "grp_ternary",
            bytes(32) + b"\xff" * 16 + bytes(4),
            [-1] * 160 + [1] * 80 + [-1] * 16,
        ),
        (
            35,
            "grp_ternary",
            b"\x24" * 64,
            ([-1] * 32 + [0] * 32 + [1] * 32 + [-1] * 32) * 2,
        ),
        (
            143,
            "grp_ternary",
            bytes(16) + b"\xff" * 8 + bytes(2),
            [-1] * 80 + [1] * 40 + [-1] * 8,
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
        scale = struct.pack("<f" if kind == 15 else "<e", factor)
        if kind == 39:
            scale = bytes([126 + int(factor)])
        data.extend(block + scale if kind in (14, 34, 35, 143) else scale + block)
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


def _shard(path: Path, number: int, name: str, total: int = 2) -> None:
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, int(bool(name)), 3)
        + _string("split.no")
        + struct.pack("<IH", 2, number)
        + _string("split.count")
        + struct.pack("<IH", 2, 3)
        + _string("split.tensors.count")
        + struct.pack("<Ii", 5, total)
    )
    if name:
        header += _tensor(name, 1, 0)
    data = struct.pack("<ff", number, -number) if name else b""
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def test_gguf_shards_and_metadata_only_first_file(tmp_path: Path) -> None:
    paths = [tmp_path / f"model-{index:05d}-of-00003.gguf" for index in (1, 2, 3)]
    _shard(paths[0], 0, "")
    _shard(paths[1], 1, "odd.α")
    _shard(paths[2], 2, "β")
    for location in (tmp_path, *paths):
        loaded = _load_checkpoint("Model", location)
        assert set(loaded.tensors) == {"odd.α", "β"}
        for number, name in enumerate(("odd.α", "β"), 1):
            source = loaded.tensors[name]
            assert source.path == paths[number].resolve()
            assert _read_bytes(source, 0, 8) == struct.pack("<ff", number, -number)
    (tmp_path / "another.gguf").write_bytes(b"unrelated")
    assert len(_load_checkpoint("Model", paths[1]).tensors) == 2
    with pytest.raises(ValueError):
        _load_checkpoint("Model", tmp_path)


@pytest.mark.parametrize(
    "names",
    [
        ("A", "B-00002-of-00003", "C-00003-of-00003"),
        ("A", "B-00002-of-00003", "B-00003-of-00003"),
        ("A-00001-of-00003", "A-00002-of-00003", "Z"),
        ("A-00001-of-00003", "B-00002-of-00003", "A-00003-of-00003"),
    ],
)
def test_gguf_rejects_ambiguous_shard_names(
    tmp_path: Path, names: tuple[str, str, str]
) -> None:
    paths = [tmp_path / f"{name}.gguf" for name in names]
    for number, path in enumerate(paths):
        _shard(path, number, f"weight{number}", total=3)
    for location in (tmp_path, *paths):
        with pytest.raises(ValueError, match="GGUF shard"):
            _load_checkpoint("Model", location)


def test_gguf_rejects_incomplete_or_inconsistent_shards(tmp_path: Path) -> None:
    _shard(tmp_path / "a.gguf", 0, "")
    _shard(tmp_path / "b.gguf", 1, "a")
    last = tmp_path / "c.gguf"
    with pytest.raises(ValueError, match="expected 3 GGUF"):
        _load_checkpoint("Model", tmp_path)
    _shard(last, 1, "b")
    with pytest.raises(ValueError, match="duplicate GGUF shard"):
        _load_checkpoint("Model", tmp_path)
    _shard(last, 2, "a")
    with pytest.raises(ValueError, match="duplicate checkpoint tensor"):
        _load_checkpoint("Model", tmp_path)
    _shard(last, 2, "b", total=4)
    with pytest.raises(ValueError, match="inconsistent GGUF tensor count"):
        _load_checkpoint("Model", tmp_path)


@pytest.mark.parametrize(
    ("kind", "native", "code"),
    [
        (0, "F32", "f"),
        (1, "F16", "e"),
        (24, "I8", "b"),
        (25, "I16", "h"),
        (26, "I32", "i"),
        (27, "I64", "q"),
        (30, "BF16", "H"),
    ],
)
def test_gguf_native_matches_safetensors(
    tmp_path: Path, kind: int, native: str, code: str
) -> None:
    values = [0, 1, 2, 3, 4, 5]
    if native == "BF16":
        values = [0, 0x3F80, 0xBF80, 0x4000, 0xC000, 0x3F00]
    if native == "I64":
        values[-1] = 2**62 + 1
    key = "alien.0.α_proj.weight"
    safe = checkpoint(
        tmp_path / "model.safetensors",
        {key: (native, (1, 2, 3), struct.pack("<6" + code, *values))},
    )
    reference = _entry(_load_checkpoint("Model", safe), key, _CheckpointConfig())
    path = tmp_path / "model.gguf"
    for version, order in ((2, "<"), (3, ">")):
        header = (
            struct.pack(order + "4sIQQ", b"GGUF", version, 1, 1)
            + struct.pack(order + "Q", 7)
            + b"unknown"
            + struct.pack(order + "I", 9)
            + struct.pack(order + "IQ", 9, 1) * 40
            + struct.pack(order + "IQ", 7, 2)
            + b"\x01\x00"
            + struct.pack(order + "Q", len(key.encode()))
            + key.encode()
            + struct.pack(order + "IQQQIQ", 3, 3, 2, 1, kind, 0)
        )
        path.write_bytes(
            header + bytes(-len(header) % 32) + struct.pack(order + "6" + code, *values)
        )
        entry = _entry(
            _load_checkpoint("Model", path), key, _CheckpointConfig(model_type="bitnet")
        )
        assert entry.shape == reference.shape
        assert entry.dtype == reference.dtype
        for target in (entry.dtype, "fp32", "grp_int4"):
            assert payload(entry, target) == payload(reference, target)


def test_gguf_fp8_matches_unit_scaled_safetensors(tmp_path: Path) -> None:
    codes = bytes([0, 56, 184, 64]) * 128
    path = tmp_path / "model.gguf"
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + _tensor("x", 256, 43)
    path.write_bytes(header + bytes(-len(header) % 32) + codes)
    safe = checkpoint(
        tmp_path / "model.safetensors",
        {
            "x": ("F8_E4M3", (2, 256), codes),
            "x_scale_inv": ("F32", (1, 2), struct.pack("<ff", 1, 1)),
        },
    )
    config = _CheckpointConfig.model_validate(
        {
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            }
        }
    )
    reference = _entry(_load_checkpoint("Model", safe), "x", config)
    entry = _entry(_load_checkpoint("Model", path), "x", _CheckpointConfig())
    for target in ("fp8_e4m3", "fp32", "grp_int8"):
        assert payload(entry, target) == payload(reference, target)


def test_big_endian_q5_high_bits_and_fp16_scale(tmp_path: Path) -> None:
    name = b"projection"
    header = (
        struct.pack(">4sIQQQ", b"GGUF", 3, 1, 0, len(name))
        + name
        + struct.pack(">IQIQ", 1, 32, 6, 0)
    )
    path = tmp_path / "q5.gguf"
    block = struct.pack(">eI", -0.5, 1) + bytes(16)
    path.write_bytes(header + bytes(-len(header) % 32) + block)
    entry = _entry(_load_checkpoint("Model", path), name.decode(), _CheckpointConfig())
    expected = np.array([0] + [8] * 31, dtype=np.float32)
    np.testing.assert_array_equal(np.frombuffer(payload(entry), "<f4"), expected)
    packed = np.frombuffer(payload(entry, entry.dtype), np.uint8)
    np.testing.assert_array_equal(
        codec._decode((packed, entry.dtype), entry.shape), expected
    )


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        (struct.pack("<IB", 7, 2), "boolean"),
        (struct.pack("<IIQ", 9, 99, 0), "metadata type"),
        (struct.pack("<IIQ", 9, 12, 2**63), "truncated GGUF metadata"),
    ],
)
def test_invalid_gguf_metadata(tmp_path: Path, metadata: bytes, error: str) -> None:
    path = tmp_path / "bad.gguf"
    path.write_bytes(
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + _string("custom") + metadata
    )
    with pytest.raises(ValueError, match=error):
        _load_checkpoint("Model", path)
