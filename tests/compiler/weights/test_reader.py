from __future__ import annotations

import json
import mmap
import shutil
import struct
from pathlib import Path
from zipfile import ZipFile

import pytest

from redwood.compiler.weights import reader
from redwood.compiler.weights.reader import _json_object, _load_checkpoint, _read_bytes
from redwood.compiler.weights.resolve import _entry
from redwood.compiler.weights.weights_dataclasses import _WeightSource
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


def test_strided_read_bounds_physical_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A transposed view across sparse rows, each more than one window apart.
    path = tmp_path / "storage"
    stride = reader._CHUNK_BYTES + 16
    with path.open("wb") as file:
        for row in range(3):
            file.seek(6 + row * stride)
            file.write(struct.pack("<2H", row, row + 3))
    state = path.stat()
    tensor = _WeightSource(
        "Model",
        "weight",
        path,
        "U16",
        (2, 3),
        6,
        12,
        state.st_size,
        state.st_mtime_ns,
        strides=(2, stride),
    )
    original = mmap.mmap
    previous: mmap.mmap | None = None

    def bounded_map(fd: int, length: int, *, access: int, offset: int = 0) -> mmap.mmap:
        nonlocal previous
        assert previous is None or previous.closed
        assert 0 < length <= reader._CHUNK_BYTES
        previous = original(fd, length, access=access, offset=offset)
        return previous

    monkeypatch.setattr(mmap, "mmap", bounded_map)
    expected = struct.pack("<6H", *range(6))
    assert _read_bytes(tensor, 0, 12) == expected
    assert _read_bytes(tensor, 3, 8) == expected[3:11]


def test_reject_pytorch_qint8() -> None:
    with pytest.raises(ValueError, match="unsupported PyTorch quantization"):
        _load_checkpoint("Model", FIXTURES / "quantized.pth")


def test_pytorch_indexed_shards_and_nested_legacy_views(tmp_path: Path) -> None:
    shutil.copyfile(FIXTURES / "legacy.pt", tmp_path / "first.bin")
    shutil.copyfile(FIXTURES / "views.pth", tmp_path / "second.bin")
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
