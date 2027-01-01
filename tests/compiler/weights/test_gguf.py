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

from .helpers import FIXTURES, checkpoint, payload


def _string(value: str) -> bytes:
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def _tensor(name: str, columns: int, kind: int, offset: int = 0) -> bytes:
    return _string(name) + struct.pack("<IQQIQ", 2, columns, 2, kind, offset)


def test_checkpoint_selection_with_mixed_formats(tmp_path: Path) -> None:
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
        + _string("gain")
        + struct.pack("<IIQ", 0, 0, 0)
    )
    path = tmp_path / "weights.GGUF"
    path.write_bytes(header + bytes(-len(header) % 32) + struct.pack("<f", 3.5))
    pytorch = tmp_path / "pytorch_model.bin"
    pytorch.write_bytes((FIXTURES / "views.pth").read_bytes())
    assert _load_checkpoint("Model", tmp_path).tensors["gain"].shape == ()
    safe = checkpoint(tmp_path / "model.safetensors", {"gain": ("F32", (), bytes(4))})
    assert _load_checkpoint("Model", tmp_path).tensors["gain"].path == safe.resolve()
    assert "transposed" in _load_checkpoint("Model", pytorch).tensors
    with Graph() as graph:
        gain = Constant(Weight("Model.gain", dtype="fp16"))
        Output(gain, name="gain")
    extensionless = tmp_path / "weights"
    extensionless.write_bytes(path.read_bytes())
    # A .bin file can hold either format. GGUF carries its own configuration.
    binary = tmp_path / "weights.bin"
    binary.write_bytes(path.read_bytes())
    (tmp_path / "config.json").write_text("invalid")
    for location in (path, extensionless, binary):
        index = _resolve_weights(graph, {"Model": location})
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
            (b"\x31" * 32 + b"\x42" * 32) * 2
            + b"\xe4" * 32
            + b"\x1b" * 32
            + struct.pack("<16b", *range(-8, 8)),
            (
                np.repeat([-31, -14, 3, 20, 17, 2, -13, -28], 32)
                * np.repeat(np.arange(-8, 8), 16)
            ).tolist(),
        ),
        (
            34,
            "grp_ternary",
            # Base-three digits 01210, 12001 and 2010, with a shorter final lane.
            b"\x33" * 32 + b"\x90" * 16 + b"\xb5" * 4,
            np.repeat(
                [-1, 0, 1, 0, -1, 0, 1, -1, -1, 0, 1, -1, 0, -1],
                [32] * 5 + [16] * 5 + [4] * 4,
            ).tolist(),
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
            b"\x33" * 16 + b"\x90" * 8 + b"\xb5" * 2,
            np.repeat(
                [-1, 0, 1, 0, -1, 0, 1, -1, -1, 0, 1, -1, 0, -1],
                [16] * 5 + [8] * 5 + [2] * 4,
            ).tolist(),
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
    from redwood.compiler.weights import resolve, streaming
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

    monkeypatch.setattr(streaming, "_CHUNK_BYTES", limit)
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


def test_nested_metadata_cannot_rebind_or_reinterpret_weights(tmp_path: Path) -> None:
    # Split a multi-byte character across the reader's 64 KiB string chunks.
    tokens = _string("") + _string("x" * 65535 + "🌲") + _string("β")
    head, embedding = "lm_head.weight", "model.embed_tokens.weight"
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 2, 4)
        + _string("general.architecture")
        + struct.pack("<I", 8)
        + _string("bitnet")
        + _string(head)
        + struct.pack("<I", 8)
        + _string(embedding)
        + _string("custom.nested")
        + struct.pack("<IIQ", 9, 9, 4)
        + struct.pack("<IQ", 8, 3)
        + tokens
        + struct.pack("<IQ", 9, 0)
        + struct.pack("<IQdd", 12, 2, -1.25, 0.5)
        + struct.pack("<IQ??", 7, 2, True, False)
        + _string("general.alignment")
        + struct.pack("<II", 4, 24)
        + _tensor(head, 1, 0, 24)
        + _tensor(embedding, 1, 0)
    )
    path = tmp_path / "model.gguf"
    first, second = struct.pack("<ff", 1, 2), struct.pack("<ff", -3, -4)
    path.write_bytes(header + bytes(-len(header) % 24) + first + bytes(16) + second)
    (tmp_path / "config.json").write_text("not JSON")
    with Graph() as graph:
        output = Constant(Weight("Model." + head))
        Output(output, name="output")
    index = _resolve_weights(graph, {"Model": tmp_path})
    entry = index.bindings[output].source
    assert entry.identity == "Model." + head
    assert entry.shape == (2, 1)
    assert output.dtype == "fp32"
    assert payload(entry) == second


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("custom.flag", struct.pack("<IB", 7, 2), "boolean"),
        ("custom.empty", struct.pack("<IIQ", 9, 99, 0), "metadata type"),
        ("custom.huge", struct.pack("<IIQ", 9, 12, 2**63), "truncated GGUF metadata"),
        ("custom.α", struct.pack("<IB", 0, 1), "metadata key"),
        ("general.alignment", struct.pack("<Ii", 5, 32), "must be uint32"),
        ("general.alignment", struct.pack("<II", 4, 12), "general.alignment"),
        ("split.no", struct.pack("<Ih", 3, -1), "split.no"),
        ("custom.text", struct.pack("<IQ", 8, 65537) + b"x" * 65536 + b"\xe2", "utf-8"),
    ],
    ids=[
        "boolean",
        "unknown-element-type",
        "array-overflow",
        "non-ascii-key",
        "signed-alignment",
        "misaligned",
        "negative-shard",
        "incomplete-utf8",
    ],
)
def test_invalid_gguf_metadata(
    tmp_path: Path, key: str, value: bytes, error: str
) -> None:
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
        + _string(key)
        + value
        + _tensor("x", 1, 0)
    )
    path = tmp_path / "invalid.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + bytes(8))
    with pytest.raises(ValueError, match=error):
        _load_checkpoint("Model", path)


def test_quantization_version_on_metadata_only_shard(tmp_path: Path) -> None:
    first = tmp_path / "model-00001-of-00002.gguf"
    last = tmp_path / "model-00002-of-00002.gguf"
    split = _string("split.count") + struct.pack("<IH", 2, 2) + _string("split.no")
    metadata = (
        struct.pack("<4sIQQ", b"GGUF", 3, 0, 3)
        + split
        + struct.pack("<IH", 2, 0)
        + _string("general.quantization_version")
    )
    data = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
        + split
        + struct.pack("<IH", 2, 1)
        + _tensor("x", 32, 2)
    )
    last.write_bytes(
        data + bytes(-len(data) % 32) + (struct.pack("<e", 0.5) + bytes(16)) * 2
    )
    padding = bytes(-(len(metadata) + 8) % 32)
    first.write_bytes(metadata + struct.pack("<II", 4, 2) + padding)
    entry = _entry(_load_checkpoint("Model", last), "x", _CheckpointConfig())
    assert payload(entry) == struct.pack("<f", -4) * 64
    first.write_bytes(metadata + struct.pack("<II", 4, 1) + padding)
    for location in (tmp_path, last):
        with pytest.raises(ValueError, match="unsupported GGUF quantization version"):
            _load_checkpoint("Model", location)


def test_q8_k_keeps_block_scales_across_chunk_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from redwood.compiler.weights import streaming

    # Include both BF16 halfway cases and a value that FP16 would round to -1.
    scales = [1 + 1 / 256, 1 + 3 / 256, -4, -1 - 2**-23, 0.25, 2]
    bf16 = [0x3F80, 0x3F82, 0xC080, 0xBF80, 0x3E80, 0x4000]
    codes = np.arange(6 * 256).reshape(6, 256)
    codes = ((codes * 7 + codes // 256) % 256 - 128).astype("i1")
    header = (
        struct.pack(">4sIQQQ", b"GGUF", 3, 1, 0, 1)
        + b"x"
        + struct.pack(">IQQIQ", 2, 768, 2, 15, 0)
    )
    data = bytearray()
    for scale, block in zip(scales, codes, strict=True):
        sums = block.reshape(16, 16).sum(axis=1).astype(">i2")
        data.extend(struct.pack(">f", scale) + block.tobytes() + sums.tobytes())
    path = tmp_path / "weights.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + data)
    entry = _entry(_load_checkpoint("Model", path), "x", _CheckpointConfig())
    expected = (codes * np.array(scales, dtype="<f4")[:, None]).reshape(2, 768)
    packed = codes.tobytes() + b"".join(struct.pack("<H", s) * 8 for s in bf16)
    # The target alone would allow splitting a 256-value source block.
    monkeypatch.setattr(streaming, "_CHUNK_BYTES", 300 * 32)
    assert payload(entry, "grp_int8") == packed
    assert payload(entry) == expected.tobytes()
    for target in ("row_int8", "mat_ternary", "fp8_e4m3", "grp_int5"):
        assert payload(entry, target) == codec._encode(expected, target)[0].tobytes()


def test_mxfp4_lane_order_matches_safetensors(tmp_path: Path) -> None:
    # All E2M1 codes, including negative zero, in different orders per block.
    codes = np.arange(6 * 32, dtype=np.uint8).reshape(6, 32)
    codes = (codes * 5 + codes // 16) % 16
    scales = bytes([125, 127, 132, 128, 121, 130])
    adjacent = codes[:, ::2] | codes[:, 1::2] << 4
    safe = checkpoint(
        tmp_path / "model.safetensors",
        {
            "x_blocks": ("U8", (2, 3, 16), adjacent.tobytes()),
            "x_scales": ("U8", (2, 3), scales),
        },
    )
    gguf = tmp_path / "model.gguf"
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + _tensor("x.weight", 96, 39)
    halves = codes[:, :16] | codes[:, 16:] << 4
    data = b"".join(
        bytes([s]) + block.tobytes() for s, block in zip(scales, halves, strict=True)
    )
    gguf.write_bytes(header + bytes(-len(header) % 32) + data)
    reference = _entry(_load_checkpoint("Model", safe), "x.weight", _CheckpointConfig())
    entry = _entry(_load_checkpoint("Model", gguf), "x.weight", _CheckpointConfig())
    assert entry.shape == reference.shape == (2, 96)
    assert entry.dtype == reference.dtype == "mxfp4"
    for target in ("mxfp4", "fp32", "fp8_e4m3", "row_int8", "grp_ternary"):
        assert payload(entry, target) == payload(reference, target)


def test_q8_k_finite_scale_overflows_only_on_grouped_import(tmp_path: Path) -> None:
    maximum = struct.pack("<I", 0x7F7FFFFF)
    codes = b"\x01" + bytes(255)
    sums = struct.pack("<h", 1) + bytes(30)
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + _tensor("x", 256, 15)
    path = tmp_path / "weights.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + (maximum + codes + sums) * 2)
    entry = _entry(_load_checkpoint("Model", path), "x", _CheckpointConfig())
    assert payload(entry) == (maximum + bytes(255 * 4)) * 2
    with pytest.raises(ValueError, match="BF16"):
        payload(entry, entry.dtype)


@pytest.mark.parametrize(
    ("kind", "width", "corrupt", "error"),
    [
        (35, 256, bytes(63) + b"\xc0" + struct.pack("<e", 1), "ternary code"),
        (8, 32, struct.pack("<e", float("nan")) + bytes(32), "nonfinite GGUF scale"),
    ],
)
def test_corrupt_last_block_rejected_on_import_and_override(
    tmp_path: Path, kind: int, width: int, corrupt: bytes, error: str
) -> None:
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + _tensor("x", width, kind)
    path = tmp_path / "weights.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + bytes(len(corrupt)) + corrupt)
    for target in ("grp_ternary" if kind == 35 else "grp_int8", "fp32"):
        with pytest.raises(ValueError, match=error):
            entry = _entry(_load_checkpoint("Model", path), "x", _CheckpointConfig())
            payload(entry, target)


def test_raw_gguf_keeps_packed_rows(tmp_path: Path) -> None:
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + _tensor("w", 64, 2)
    blocks = bytes(range(72))
    path = tmp_path / "model.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + blocks)
    with Graph() as graph:
        w = Constant(Weight("Model.w", raw=True))
        Output(w, name="w")
    index = _resolve_weights(graph, {"Model": path})
    assert w.shape is not None and w.shape.dimensions == (2, 36)
    assert w.dtype == "uint8"
    assert payload(index.bindings[w].source, "uint8") == blocks
