from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from ...rdl.core.types import DType
from .weights_dataclasses import _Checkpoint, _SourceDType, _WeightSource

# GGML type ID -> source format, elements per block, bytes per block.
_TYPES: dict[int, tuple[_SourceDType, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    6: ("Q5_0", 32, 22),
    8: ("Q8_0", 32, 34),
    14: ("Q6_K", 256, 210),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
    41: ("Q1_0", 128, 18),
}
_METADATA_WIDTHS = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)


def _uint(data: BinaryIO, width: int) -> int:
    raw = data.read(width)
    if len(raw) != width:
        raise ValueError("truncated GGUF header")
    return int.from_bytes(raw, "little")


def _name(data: BinaryIO, limit: int) -> str:
    size = _uint(data, 8)
    if not 0 < size <= limit:
        raise ValueError("invalid GGUF name length")
    raw = data.read(size)
    if len(raw) != size:
        raise ValueError("truncated GGUF name")
    return raw.decode("utf-8")


def _skip_metadata(
    data: BinaryIO, file_size: int, kind: int, count: int = 1, depth: int = 0
) -> None:
    if kind >= len(_METADATA_WIDTHS) or depth > 32:
        raise ValueError("invalid GGUF metadata type or nesting")
    if kind == 9:  # Arrays carry their own element type and length.
        for _ in range(count):
            _skip_metadata(data, file_size, _uint(data, 4), _uint(data, 8), depth + 1)
    elif kind == 8:
        for _ in range(count):
            size = _uint(data, 8)
            if data.tell() + size > file_size:
                raise ValueError("truncated GGUF string")
            data.seek(size, 1)
    else:
        size = count * _METADATA_WIDTHS[kind]
        if data.tell() + size > file_size:
            raise ValueError("truncated GGUF metadata")
        data.seek(size, 1)


def _read_metadata(data: BinaryIO, file_size: int, count: int) -> int:
    alignment = 32
    keys: set[str] = set()
    for _ in range(count):
        key = _name(data, 65535)
        if key in keys:
            raise ValueError(f"duplicate GGUF metadata key: {key}")
        keys.add(key)
        kind = _uint(data, 4)
        if key == "general.alignment":
            if kind != 4:
                raise ValueError("GGUF alignment must be uint32")
            alignment = _uint(data, 4)
            if not alignment or alignment % 8:
                raise ValueError("invalid GGUF alignment")
        elif key == "general.quantization_version":
            if kind != 4 or _uint(data, 4) != 2:
                raise ValueError("unsupported GGUF quantization version")
        elif key == "split.count":
            if kind != 2 or _uint(data, 2) != 1:
                raise ValueError("split GGUF checkpoints are unsupported")
        else:
            _skip_metadata(data, file_size, kind)
    return alignment


def _load_gguf(name: str, path: Path) -> _Checkpoint:
    path = path.resolve()
    state = path.stat()
    if state.st_size < 24:
        raise ValueError(f"truncated GGUF header: {path}")
    tensors: dict[str, _WeightSource] = {}
    with path.open("rb") as data:
        if data.read(4) != b"GGUF":
            raise ValueError(f"invalid GGUF magic: {path}")
        version = _uint(data, 4)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        count = _uint(data, 8)
        if not count:
            raise ValueError(f"checkpoint contains no tensors: {path}")
        alignment = _read_metadata(data, state.st_size, _uint(data, 8))
        for _ in range(count):
            tensor = _name(data, 64)
            if tensor in tensors:
                raise ValueError(f"duplicate checkpoint tensor: {tensor}")
            rank = _uint(data, 4)
            if rank > 4:
                raise ValueError(f"invalid GGUF rank: {tensor}")
            # GGML lists the contiguous dimension first.
            shape = tuple(_uint(data, 8) for _ in range(rank))[::-1]
            type_id = _uint(data, 4)
            if type_id not in _TYPES:
                raise ValueError(f"unsupported GGUF tensor type {type_id}: {tensor}")
            dtype, group, width = _TYPES[type_id]
            width_in_elements = shape[-1] if shape else 1
            if 0 in shape or width_in_elements % group:
                raise ValueError(f"invalid GGUF shape for {dtype}: {tensor}")
            offset = _uint(data, 8)
            size = math.prod(shape) // group * width
            tensors[tensor] = _WeightSource(
                name,
                tensor,
                path,
                dtype,
                shape,
                offset,
                size,
                state.st_size,
                state.st_mtime_ns,
            )
        start = data.tell() + (-data.tell() % alignment)
    end = 0
    for source in sorted(tensors.values(), key=lambda item: item.offset):
        if source.offset != end + (-end % alignment):
            raise ValueError(f"invalid GGUF tensor offset: {source.tensor}")
        end = source.offset + source.size
        if start + end > state.st_size:
            raise ValueError(f"truncated GGUF tensor: {source.tensor}")
        tensors[source.tensor] = replace(source, offset=start + source.offset)
    if state.st_size > start + end + (-end % alignment):
        raise ValueError(f"unreferenced GGUF bytes: {path}")
    return _Checkpoint(name, {}, tensors)


def _gguf_parts(dtype: DType, raw: bytes, groups: int) -> tuple[NDArray[np.uint8], ...]:
    """Separate GGML blocks into Redwood sections, retaining the source scales."""
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(groups, -1)
    if dtype == "mxfp4":
        # GGML pairs positions i and i+16, Redwood pairs adjacent values.
        codes = blocks[:, 1:]
        even, odd = codes[:, ::2], codes[:, 1::2]
        values = np.concatenate(
            (even & 15 | odd << 4, even >> 4 | odd & 240), axis=1, dtype=np.uint8
        )
        return values, blocks[:, :1]
    if dtype == "dubgrp_int6":
        # Each half pairs positions 0/64 and 32/96. Redwood pairs 0/32 and 64/96.
        low = blocks[:, :128].reshape(groups, 2, 64)
        first, second = low[:, :, :32], low[:, :, 32:]
        values = np.concatenate(
            (first & 15 | second << 4, first >> 4 | second & 240),
            axis=2,
            dtype=np.uint8,
        )
        return values, blocks[:, 208:], blocks[:, 128:192], blocks[:, 192:208]
    scales = blocks[:, :2]
    if dtype == "grp_int5":
        return blocks[:, 6:], scales, blocks[:, 2:6]
    if dtype == "grp_binary":
        signs = np.unpackbits(blocks[:, 2:], axis=1, bitorder="little")
        return np.packbits(signs, axis=1), scales
    return blocks[:, 2:], scales
