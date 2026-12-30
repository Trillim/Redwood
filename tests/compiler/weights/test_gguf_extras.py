from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from redwood.compiler.weights.gguf_extras import _gguf_metadata, _gguf_tokenizer
from redwood.compiler.weights.reader import _load_checkpoint
from redwood.compiler.weights.resolve import _entry
from redwood.compiler.weights.weights_pydantic_models import _CheckpointConfig

from .helpers import payload


def _string(value: str, order: str = "<") -> bytes:
    return struct.pack(order + "Q", len(value)) + value.encode("ascii")


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("kind", [10, 11], ids=["Q2_K", "Q3_K"])
def test_k_block_import(tmp_path: Path, order: str, kind: int) -> None:
    header = (
        struct.pack(order + "4sIQQ", b"GGUF", 3, 1, 0)
        + _string("weight", order)
        + struct.pack(order + "IQIQ", 1, 256, kind, 0)
    )
    codes = b"\xe4" * 32 + b"\x1b" * 32
    if kind == 10:
        block = b"\x21\x12" * 8 + codes + struct.pack(order + "ee", 0.5, 0.25)
        values = np.repeat([0, 1, 2, 3, 3, 2, 1, 0], 32)
        scale = np.tile(np.repeat([0.5, 1.0], 16), 8)
        minimum = np.tile(np.repeat([0.5, 0.25], 16), 8)
        expected = values * scale - minimum
    else:
        # Alternating sign planes, with the high two scale bits increasing every 64 values.
        block = (
            b"\xaa" * 32
            + codes
            + b"\x21" * 8
            + b"\xe4" * 4
            + struct.pack(order + "e", 0.5)
        )
        values = np.repeat([-4, 1, -2, 3, -1, 2, -3, 0], 32)
        expected = values * np.repeat([-31, -15, 2, 18], 64) * 0.5
    path = tmp_path / "model.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + block)
    weight = _entry(_load_checkpoint("Model", path), "weight", _CheckpointConfig())
    assert weight.dtype == "fp16"
    np.testing.assert_array_equal(
        np.frombuffer(payload(weight, "fp16"), "<f2"), expected
    )
    np.testing.assert_array_equal(np.frombuffer(payload(weight), "<f4"), expected)


def test_gguf_metadata_rejects_duplicate_keys_and_truncated_arrays(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metadata.gguf"
    signs = _string("signs") + struct.pack("<IIQii", 9, 5, 2, -1, 1)
    valid = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + signs
    path.write_bytes(valid)
    assert _gguf_metadata(path) == {"signs": [-1, 1]}
    path.write_bytes(valid[:-1])
    with pytest.raises(ValueError, match="truncated"):
        _gguf_metadata(path)
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + signs * 2)
    with pytest.raises(ValueError, match="duplicate"):
        _gguf_metadata(path)


def test_gguf_rejects_unsupported_pre_tokenizer(tmp_path: Path) -> None:
    fields = {
        "model": struct.pack("<I", 8) + _string("gpt2"),
        "pre": struct.pack("<I", 8) + _string("unknown"),
        "tokens": struct.pack("<IIQ", 9, 8, 1) + _string("end"),
        "token_type": struct.pack("<IIQi", 9, 5, 1, 3),
        "merges": struct.pack("<IIQ", 9, 8, 0),
        "eos_token_id": struct.pack("<II", 4, 0),
        "padding_token_id": struct.pack("<II", 4, 0),
    }
    path = tmp_path / "tokenizer.gguf"
    path.write_bytes(
        struct.pack("<4sIQQ", b"GGUF", 3, 0, len(fields))
        + b"".join(
            _string("tokenizer.ggml." + k) + value for k, value in fields.items()
        )
    )
    with pytest.raises(ValueError, match=r"tokenizer\.ggml\.pre"):
        _gguf_tokenizer(path, tmp_path / "assets")
    assert not (tmp_path / "assets").exists()
