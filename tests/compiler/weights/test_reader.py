from __future__ import annotations

import hashlib
import json
import mmap
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from redwood.compiler.weights import resolve, streaming
from redwood.compiler.weights.bundle import _write_weights
from redwood.compiler.weights.reader import _json_object, _load_checkpoint, _read_bytes
from redwood.compiler.weights.resolve import _entry
from redwood.compiler.weights.weights_dataclasses import (
    _ScalarDType,
    _WeightEntry,
    _WeightIndex,
    _WeightRequest,
    _WeightSource,
)
from redwood.compiler.weights.weights_pydantic_models import _CheckpointConfig

from .helpers import FIXTURES, checkpoint, payload, raw, source


def test_shard_index_and_metadata(tmp_path: Path) -> None:
    entry = source()
    checkpoint(
        tmp_path / "first.safetensors",
        {"first": ("BF16", entry.shape, raw(entry))},
        {"first_alias": "first"},
    )
    checkpoint(
        tmp_path / "second.safetensors",
        {"second": ("BF16", entry.shape, raw(entry))},
        {"format": "pt"},
    )
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "metadata": {"total_size": entry.source.size * 2},
                "weight_map": {
                    "first": "first.safetensors",
                    "second": "second.safetensors",
                },
            }
        )
    )
    loaded = _load_checkpoint("Model", index)
    assert set(loaded.tensors) == {"first", "second"}
    assert loaded.metadata == {"first_alias": "first", "format": "pt"}
    index.write_text(
        index.read_text().replace("second.safetensors", "first.safetensors")
    )
    with pytest.raises(ValueError, match="missing tensors"):
        _load_checkpoint("Model", index)


@pytest.mark.parametrize(
    "damage", ["short", "length", "extent", "overlap", "trailing", "duplicate", "empty"]
)
def test_reject_corrupted_real_checkpoint(tmp_path: Path, damage: str) -> None:
    path = tmp_path / "model.safetensors"
    original = (FIXTURES / "Qwen3-0.6B.safetensors").read_bytes()
    length = struct.unpack("<Q", original[:8])[0]
    header = json.loads(original[8 : 8 + length])
    data = original[8 + length :]
    if damage == "short":
        path.write_bytes(original[:4])
    elif damage == "length":
        path.write_bytes(struct.pack("<Q", len(original)) + original[8:])
    elif damage == "trailing":
        path.write_bytes(original + data[:1])
    elif damage == "duplicate":
        key, value = next(iter(header.items()))
        encoded = (
            "{"
            + json.dumps(key)
            + ":"
            + json.dumps(value)
            + ","
            + json.dumps(key)
            + ":"
            + json.dumps(value)
            + "}"
        ).encode()
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    else:
        if damage == "empty":
            header = {}
            data = b""
        elif damage == "extent":
            next(iter(header.values()))["data_offsets"][1] -= 1
        else:
            entries = list(header.values())
            entries[1]["data_offsets"] = [0, 64]
        encoded = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    with pytest.raises(ValueError):
        _load_checkpoint("Model", path)


def test_json_duplicate_and_source_mutation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _json_object(b'{"tensor":{},"tensor":{}}')
    path = tmp_path / "model.safetensors"
    shutil.copyfile(FIXTURES / "Qwen3-0.6B.safetensors", path)
    tensor = next(iter(_load_checkpoint("Model", path).tensors.values()))
    with pytest.raises(ValueError, match="slice exceeds"):
        _read_bytes(tensor, tensor.size, 1)
    with path.open("ab") as file:
        file.write(raw(source())[:1])
    with pytest.raises(ValueError, match="changed"):
        _read_bytes(tensor, 0, 1)


def test_pytorch_shared_storage_and_strided_reads(tmp_path: Path) -> None:
    # torch.save of a wrapped state_dict with three views into arange(30).reshape(6, 5).
    path = tmp_path / "model.pth"
    shutil.copyfile(FIXTURES / "views.pth", path)
    tensors = _load_checkpoint("Model", tmp_path).tensors
    weight = tensors["weight"]
    assert weight.path == path.resolve()
    assert weight.dtype == "BF16"
    assert weight.shape == (2, 5)
    assert weight.offset == tensors["bias"].offset + 10
    assert _read_bytes(weight, 0, 4) == struct.pack("<HH", 0x40A0, 0x40C0)
    transposed = tensors["transposed"]
    assert transposed.shape == (3, 5)
    assert transposed.offset == weight.offset
    expected = b"".join(
        struct.pack("<f", value)[2:]
        for value in (5, 10, 15, 20, 25, 7, 12, 17, 22, 27, 9, 14, 19, 24, 29)
    )
    assert _read_bytes(transposed, 1, 24) == expected[1:25]


@given(
    axes=st.lists(
        st.tuples(st.integers(1, 5), st.integers(0, 31)), min_size=1, max_size=5
    ),
    dtype=st.sampled_from(["U8", "U16", "U32", "U64"]),
    offset=st.integers(0, 63),
    data=st.data(),
)
def test_strided_byte_ranges_match_numpy(
    axes: list[tuple[int, int]], dtype: _ScalarDType, offset: int, data: st.DataObject
) -> None:
    # Independent axis strides allow overlapping elements and broadcast dimensions.
    width = {"U8": 1, "U16": 2, "U32": 4, "U64": 8}[dtype]
    shape = tuple(dim for dim, _ in axes)
    strides = tuple(step * width for _, step in axes)
    storage = np.random.default_rng(42).bytes(8192)
    view = np.ndarray(shape, f"<u{width}", storage, offset, strides)
    expected = view.tobytes()
    start = data.draw(st.integers(0, view.nbytes), label="start")
    end = data.draw(st.integers(start, view.nbytes), label="end")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "storage"
        path.write_bytes(storage)
        tensor = _WeightSource(
            "Model",
            "weight",
            path,
            dtype,
            shape,
            offset,
            view.nbytes,
            len(storage),
            path.stat().st_mtime_ns,
            strides=strides,
        )
        assert _read_bytes(tensor, start, end - start) == expected[start:end]
        assert (
            _read_bytes(tensor, 0, start)
            + _read_bytes(tensor, start, view.nbytes - start)
            == expected
        )


def test_strided_fingerprint_and_conversion_bound_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three columns fit in one mapping only if the alignment padding is ignored.
    values = np.arange(-52, 53, dtype="<f4").reshape(5, 3, 7)
    bits = (values.view("<u4") >> 16).astype("<u2")
    path = tmp_path / "storage"
    window = 8 * 1024**2
    stride = window // 2 - 64
    offset = mmap.ALLOCATIONGRANULARITY - 1
    with path.open("wb") as file:
        for column, plane in enumerate(bits.T):
            file.seek(offset + column * stride)
            file.write(plane.tobytes())
    state = path.stat()
    tensor = _WeightSource(
        "Model",
        "weight",
        path,
        "BF16",
        values.shape,
        offset,
        bits.nbytes,
        state.st_size,
        state.st_mtime_ns,
        strides=(2, 10, stride),
    )
    entry = _WeightEntry("Model.weight", values.shape, "bf16", tensor)
    index = _WeightIndex(sources={"weight": entry})
    limit = 53  # Split BF16 elements during hashing and rows during conversion.

    def bounded_read(source: _WeightSource, start: int, size: int) -> bytes:
        assert size <= limit
        return _read_bytes(source, start, size)

    original = mmap.mmap
    previous: mmap.mmap | None = None

    def bounded_map(fd: int, length: int, *, access: int, offset: int = 0) -> mmap.mmap:
        nonlocal previous
        assert previous is None or previous.closed
        assert 0 < length <= window
        previous = original(fd, length, access=access, offset=offset)
        return previous

    monkeypatch.setattr(mmap, "mmap", bounded_map)
    monkeypatch.setattr(streaming, "_CHUNK_BYTES", limit)
    monkeypatch.setattr(resolve, "_read_bytes", bounded_read)
    destination = tmp_path / "weights.bin"
    plan = resolve._plan_weights(index, [_WeightRequest("weight", "fp16")])
    weights = resolve._resolve_payloads(index, plan)
    manifest = _write_weights(weights, destination)
    record = manifest.entries["weight"]
    assert record.provenance[0].sha256 == hashlib.sha256(bits.tobytes()).hexdigest()
    assert previous is not None and previous.closed
    start = manifest.data_start + record.offset
    assert destination.read_bytes()[start:] == values.astype("<f2").tobytes()


def test_expanded_view_beyond_32_bit_indices() -> None:
    # torch.tensor([-1, 42, 11, 23, 74, 17], dtype=torch.int32)[1::2].expand(2**32 + 1, -1)
    tensors = _load_checkpoint("Model", FIXTURES / "native.pt").tensors
    view = tensors["expanded"]
    row = struct.pack("<3i", 42, 23, 17)
    assert view.size == (2**32 + 1) * len(row)
    assert _read_bytes(view, view.size - 17, 17) == (row * 2)[-17:]
    empty = tensors["empty"]
    assert empty.shape == (0, 3)
    assert _read_bytes(empty, 0, 0) == b""
    with pytest.raises(ValueError, match="slice exceeds"):
        _read_bytes(empty, 0, 1)


@pytest.mark.parametrize(
    ("dtype", "code", "last"),
    [
        ("BOOL", "?", 1),
        ("I8", "b", -7),
        ("U8", "B", 7),
        ("I16", "h", -7),
        ("U16", "H", 7),
        ("I32", "i", -7),
        ("U32", "I", 7),
        ("I64", "q", -(2**62 + 1)),
        ("U64", "Q", 2**63 + 1),
        ("F16", "e", 7),
        ("BF16", "H", 7),
        ("F32", "f", 7),
    ],
)
def test_pytorch_native_views_match_safetensors(
    tmp_path: Path, dtype: str, code: str, last: int
) -> None:
    # Each saved view is a padded 3x3 storage sliced with [:, 1:].T.unsqueeze(1).
    values = (0, 1, 2, 3, 4, last)
    if dtype == "BF16":
        values = (0, 0x3F80, 0x4000, 0x4040, 0x4080, 0x40E0)
    expected = struct.pack("<6" + code, *values)
    path = checkpoint(
        tmp_path / "model.safetensors", {dtype: (dtype, (2, 1, 3), expected)}
    )
    config = _CheckpointConfig()
    reference = _entry(_load_checkpoint("Model", path), dtype, config)
    actual = _entry(_load_checkpoint("Model", FIXTURES / "native.pt"), dtype, config)
    assert actual.shape == reference.shape
    assert actual.dtype == reference.dtype
    assert payload(actual, actual.dtype) == expected
    for target in ("fp32", "grp_int4"):
        assert payload(actual, target) == payload(reference, target)


def test_reject_pytorch_qint8() -> None:
    with pytest.raises(ValueError, match="unsupported PyTorch quantization"):
        _load_checkpoint("Model", FIXTURES / "quantized.pth")


def test_pytorch_indexed_shards_and_nested_legacy_views(tmp_path: Path) -> None:
    shutil.copyfile(FIXTURES / "legacy.pt", tmp_path / "first.bin")
    shutil.copyfile(FIXTURES / "views.pth", tmp_path / "second.bin")
    with pytest.raises(ValueError, match="one weights file"):
        _load_checkpoint("Model", tmp_path)
    weights = dict.fromkeys(("original.name", "repeat", "count"), "first.bin")
    weights.update(dict.fromkeys(("weight", "bias", "transposed"), "second.bin"))
    index = tmp_path / "pytorch_model.bin.index.json"
    index.write_text(json.dumps({"weight_map": weights}))
    tensors = _load_checkpoint("Model", tmp_path).tensors
    assert tensors == _load_checkpoint("Model", index).tensors
    assert tensors.keys() == weights.keys()
    # run.network contains two views of arange(15).reshape(3, 5) and a scalar.
    view = tensors["original.name"]
    assert view.shape == (2, 2)
    assert _read_bytes(view, 0, view.size) == struct.pack("<4f", 6, 8, 11, 13)
    assert _read_bytes(tensors["repeat"], 0, 24) == bytes(24)
    assert tensors["count"].shape == ()
    assert _read_bytes(tensors["count"], 0, 8) == struct.pack("<q", 42)
    weights["count"] = "second.bin"
    index.write_text(json.dumps({"weight_map": weights}))
    with pytest.raises(ValueError, match="shard index disagrees"):
        _load_checkpoint("Model", tmp_path)


def test_pytorch_fp8_view_matches_safetensors(tmp_path: Path) -> None:
    path = checkpoint(
        tmp_path / "model.safetensors",
        {
            "w": ("F8_E4M3", (2, 2), bytes([0x38, 0xB8, 0x40, 0xC0])),
            "w_scale_inv": ("F32", (1, 1), struct.pack("<f", 0.5)),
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
    pytorch = _load_checkpoint("Model", FIXTURES / "fp8.bin")
    actual = _entry(pytorch, "w", config)
    expected = _entry(_load_checkpoint("Model", path), "w", config)
    assert payload(actual, "fp8_e4m3") == payload(expected, "fp8_e4m3")
    assert payload(actual) == payload(expected) == struct.pack("<4f", 0.5, -0.5, 1, -1)
    with pytest.raises(ValueError, match="FP8 weight requires"):
        _entry(pytorch, "w", _CheckpointConfig())


def test_reject_unsupported_quantization_method() -> None:
    with pytest.raises(ValueError, match="quant_method"):
        _CheckpointConfig.model_validate(
            {"quantization_config": {"quant_method": "gptq"}}
        )


def test_reject_truncated_legacy_storage(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    path.write_bytes((FIXTURES / "legacy.pt").read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated legacy PyTorch storage"):
        _load_checkpoint("Model", path)


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        (b"BFloat16Storage", b"DoubleStorage", "unsupported PyTorch dtype"),
        (
            b"torch._utils\n_rebuild_tensor_v2",
            b"custom\nrebuild",
            "unsupported PyTorch tensor",
        ),
        # The final column of this transposed view would exceed its shared storage.
        (b"K\x02K\x05\x86", b"K\x02K\x06\x86", "invalid PyTorch tensor extent"),
    ],
)
def test_reject_invalid_pytorch_metadata(
    tmp_path: Path, before: bytes, after: bytes, error: str
) -> None:
    path = tmp_path / "bad.pth"
    with ZipFile(FIXTURES / "views.pth") as source, ZipFile(path, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name.endswith("/data.pkl"):
                data = after.join(data.rsplit(before, 1))
            target.writestr(name, data)
    with pytest.raises(ValueError, match=error):
        _load_checkpoint("Model", path)


def test_reject_pytorch_state_dicts_at_different_depths() -> None:
    # Both model and training.ema contain a weight named w.
    with pytest.raises(ValueError, match="ambiguous PyTorch checkpoint"):
        _load_checkpoint("Model", FIXTURES / "ambiguous.pt")
