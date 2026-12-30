from __future__ import annotations

import codecs
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray

from .. import dtype as _codec
from .weights_dataclasses import _Checkpoint, _SourceDType, _WeightSource
from .weights_pydantic_models import _GGUFMetadata

# GGML type ID -> source format, elements per block, bytes per block.
_TYPES: dict[int, tuple[_SourceDType, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    6: ("Q5_0", 32, 22),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    41: ("Q1_0", 128, 18),
    43: ("F8_E4M3", 1, 1),
    143: ("PTQ1_0", 128, 28),
}
_GGUF_BLOCKS = {dtype: (group, width) for dtype, group, width in _TYPES.values()}
_METADATA_WIDTHS = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
_SHARD = re.compile(r"(.+)-(\d+)-of-(\d+)")


class _Header:
    def __init__(self, data: BinaryIO, size: int) -> None:
        self.data = data
        self.size = size
        if self.read(4) != b"GGUF":
            raise ValueError("invalid GGUF magic")
        version = self.read(4)
        self.order: Literal["little", "big"] = "little"
        if int.from_bytes(version, "big") == 3:
            self.order = "big"
        elif int.from_bytes(version, "little") not in (2, 3):
            raise ValueError(
                f"unsupported GGUF version: {int.from_bytes(version, 'little')}"
            )

    def read(self, size: int) -> bytes:
        raw = self.data.read(size)
        if len(raw) != size:
            raise ValueError("truncated GGUF header")
        return raw

    def uint(self, width: int) -> int:
        return int.from_bytes(self.read(width), self.order)

    def name(self, limit: int) -> str:
        size = self.uint(8)
        if not 0 < size <= limit:
            raise ValueError("invalid GGUF name length")
        name = self.read(size).decode("utf-8")
        if "\0" in name:
            raise ValueError("invalid NUL in GGUF name")
        return name

    def skip(self, kind: int) -> None:
        # Track nested arrays without allocating their elements or recursing.
        pending = [(kind, 1)]
        while pending:
            kind, count = pending.pop()
            if kind >= len(_METADATA_WIDTHS):
                raise ValueError(f"invalid GGUF metadata type: {kind}")
            if not count:
                continue
            if kind == 9:
                if count > 1:
                    pending.append((kind, count - 1))
                pending.append((self.uint(4), self.uint(8)))
                continue
            if kind == 7:
                while count:
                    raw = self.read(min(count, 65536))
                    if max(raw) > 1:
                        raise ValueError("invalid GGUF boolean")
                    count -= len(raw)
                continue
            if kind == 8:
                for _ in range(count):
                    self.string()
            else:
                size = count * _METADATA_WIDTHS[kind]
                if self.data.tell() + size > self.size:
                    raise ValueError("truncated GGUF metadata")
                self.data.seek(size, 1)

    def string(self) -> None:
        size = self.uint(8)
        if size <= 65536:
            self.read(size).decode("utf-8")
            return
        decoder = codecs.getincrementaldecoder("utf-8")()
        while size:
            chunk = self.read(min(size, 65536))
            size -= len(chunk)
            decoder.decode(chunk, final=size == 0)

    def padding(self, start: int, end: int) -> None:
        if start == end:
            return
        self.data.seek(start)
        while start < end:
            chunk = self.read(min(end - start, 65536))
            if any(chunk):
                raise ValueError(f"invalid GGUF padding at offset {start}")
            start += len(chunk)

    def metadata(self) -> _GGUFMetadata:
        fields: dict[str, int] = {}
        keys: set[str] = set()
        for _ in range(self.uint(8)):
            key = self.name(65535)
            if not key.isascii():
                raise ValueError(f"non-ASCII GGUF metadata key: {key}")
            if key in keys:
                raise ValueError(f"duplicate GGUF metadata key: {key}")
            keys.add(key)
            kind = self.uint(4)
            if key in ("general.alignment", "general.quantization_version"):
                if kind != 4:
                    raise ValueError(f"GGUF {key} must be uint32")
                fields[key] = self.uint(4)
            elif key in ("split.count", "split.no", "split.tensors.count"):
                if kind not in (0, 1, 2, 3, 4, 5, 10, 11):
                    raise ValueError(f"GGUF {key} must be an integer")
                fields[key] = int.from_bytes(
                    self.read(_METADATA_WIDTHS[kind]), self.order, signed=bool(kind % 2)
                )
            else:
                self.skip(kind)
        return _GGUFMetadata.model_validate(fields)


def _read_shard(checkpoint: _Checkpoint, path: Path) -> _GGUFMetadata:
    path = path.resolve()
    state = path.stat()
    sources: dict[str, _WeightSource] = {}
    with path.open("rb") as data:
        header = _Header(data, state.st_size)
        count = header.uint(8)
        metadata = header.metadata()
        alignment = metadata.alignment
        for _ in range(count):
            tensor = header.name(64)
            if tensor in sources or tensor in checkpoint.tensors:
                raise ValueError(f"duplicate checkpoint tensor: {tensor}")
            rank = header.uint(4)
            if rank > 4:
                raise ValueError(f"unsupported GGUF rank {rank}: {tensor}")
            # GGML lists the contiguous dimension first.
            shape = tuple(header.uint(8) for _ in range(rank))[::-1]
            type_id = header.uint(4)
            if type_id not in _TYPES:
                raise ValueError(f"unsupported GGUF tensor type {type_id}: {tensor}")
            dtype, group, width = _TYPES[type_id]
            columns = shape[-1] if shape else 1
            if (
                any(dim >= 2**63 for dim in shape)
                or columns % group
                or (0 in shape and (group > 1 or dtype == "F8_E4M3"))
            ):
                raise ValueError(f"invalid GGUF shape for {dtype}: {tensor}")
            offset = header.uint(8)
            size = math.prod(shape) // group * width
            sources[tensor] = _WeightSource(
                checkpoint.name,
                tensor,
                path,
                dtype,
                shape,
                offset,
                size,
                state.st_size,
                state.st_mtime_ns,
                header.order == "big",
            )
        end = data.tell()
        start = end + (-end % alignment)
        for source in sorted(
            sources.values(), key=lambda item: (item.offset, item.size)
        ):
            begin = start + source.offset
            if begin != end + (-end % alignment):
                raise ValueError(f"invalid GGUF tensor offset: {source.tensor}")
            if begin + source.size > state.st_size:
                raise ValueError(f"truncated GGUF tensor: {source.tensor}")
            header.padding(end, begin)
            end = begin + source.size
            checkpoint.tensors[source.tensor] = replace(source, offset=begin)
        if state.st_size not in (end, end + (-end % alignment)):
            raise ValueError(f"unreferenced GGUF bytes: {path}")
        header.padding(end, state.st_size)
    return metadata


def _load_gguf(name: str, location: Path) -> _Checkpoint:
    checkpoint = _Checkpoint(name, {}, {}, gguf=True)
    directory = location.is_dir()
    if directory:
        paths = sorted(location.glob("*.gguf", case_sensitive=False))
        if not paths:
            raise ValueError(f"no GGUF or safetensors checkpoint: {location}")
    else:
        paths = [location]
    first = _read_shard(checkpoint, paths[0])
    # gguf-split writes split.count = 0 when merging shards back into one file.
    count = max(first.split_count, 1)
    match = _SHARD.fullmatch(paths[0].stem) if count > 1 else None
    if count > 1 and not directory:
        for sibling in location.parent.glob("*.gguf", case_sensitive=False):
            if sibling == location:
                continue
            if match:
                other = _SHARD.fullmatch(sibling.stem)
                if not other or other[1] != match[1] or other[3] != match[3]:
                    continue
            paths.append(sibling)
    if len(paths) != count:
        raise ValueError(
            f"expected {count} GGUF shard(s), found {len(paths)}: {location}"
        )

    seen: set[int] = set()
    total_tensors = None
    quantization_versions: set[int] = set()
    for index, path in enumerate(paths):
        part = _SHARD.fullmatch(path.stem) if count > 1 else None
        if (part is None) != (match is None):
            raise ValueError(f"mixed numbered and unnumbered GGUF shards: {location}")
        if part and match and (part[1] != match[1] or part[3] != match[3]):
            raise ValueError(f"inconsistent GGUF shard names: {path}")
        meta = first if index == 0 else _read_shard(checkpoint, path)
        number = meta.split_no
        if count == 1 and number is None:
            number = 0
        if (
            max(meta.split_count, 1) != count
            or number is None
            or number >= count
            or number in seen
        ):
            raise ValueError(f"invalid or duplicate GGUF shard number or count: {path}")
        seen.add(number)
        if part and (int(part[2]) != number + 1 or int(part[3]) != count):
            raise ValueError(f"GGUF shard name disagrees with metadata: {path}")
        if meta.tensor_count is not None:
            if total_tensors is not None and meta.tensor_count != total_tensors:
                raise ValueError(f"inconsistent GGUF tensor count: {path}")
            total_tensors = meta.tensor_count
        if meta.quantization_version is not None:
            quantization_versions.add(meta.quantization_version)
    if quantization_versions - {2} and any(
        _GGUF_BLOCKS[source.dtype][0] > 1 for source in checkpoint.tensors.values()
    ):
        raise ValueError(
            f"unsupported GGUF quantization version {sorted(quantization_versions)}: {location}"
        )
    if total_tensors is not None and total_tensors != len(checkpoint.tensors):
        raise ValueError(f"GGUF tensor count disagrees with shard metadata: {location}")
    if not checkpoint.tensors:
        raise ValueError(f"checkpoint contains no tensors: {location}")
    return checkpoint


def _ternary(blocks: NDArray[np.uint8], dtype: _SourceDType) -> NDArray[np.uint8]:
    if dtype == "TQ2_0":
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
        codes = (blocks.reshape(-1, 1, 32) >> shifts[:, None]) & np.uint8(3)
        if np.any(codes == 3):
            raise ValueError("invalid GGUF TQ2_0 ternary code")
    else:
        # TQ1 and PTQ1 interleave five base-three digits per byte, four in the tail.
        stride = 32 if dtype == "TQ1_0" else 16
        powers = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
        digits = []
        for part, n in zip(
            np.split(blocks, [stride, stride * 3 // 2], axis=1), (5, 5, 4)
        ):
            products = part[:, None, :] * powers[:n, None]
            digits.append(products.reshape(len(blocks), -1))
        codes = ((np.concatenate(digits, axis=1).astype(np.uint16) * 3) >> 8).astype(
            np.uint8
        )
    return _codec._pack_ternary(codes.reshape(-1, 128))


def _gguf_scales(source: _WeightSource, raw: NDArray[np.uint8]) -> NDArray[np.float32]:
    order = ">" if source.big_endian else "<"
    dtype = order + ("f4" if source.dtype == "Q8_K" else "f2")
    scales = raw.view(dtype).astype(np.float32, copy=False)
    if not np.isfinite(scales).all():
        raise ValueError(f"nonfinite GGUF scale: {source.tensor}")
    return scales


def _decode_k_blocks(source: _WeightSource, raw: bytes) -> NDArray[np.float32]:
    """Decode GGML Q2_K and Q3_K superblocks into 16 groups of 16 values."""
    width = _GGUF_BLOCKS[source.dtype][1]
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
    start = 16 if source.dtype == "Q2_K" else 32
    packed = blocks[:, start : start + 64].reshape(-1, 2, 1, 32)
    shifts = np.arange(0, 8, 2, dtype=np.uint8)
    codes = ((packed >> shifts[:, None]) & 3).reshape(-1, 16, 16)
    if source.dtype == "Q2_K":
        factors = _gguf_scales(source, blocks[:, 80:])
        scale = factors[:, :1] * (blocks[:, :16] & 15)
        minimum = factors[:, 1:] * (blocks[:, :16] >> 4)
        return (codes * scale[:, :, None] - minimum[:, :, None]).reshape(-1)

    # Q3_K stores the sign bit inverted, and splits each signed scale across two bytes.
    signs = (blocks[:, None, :32] >> np.arange(8, dtype=np.uint8)[:, None]) & 1
    signed = codes.astype(np.int8) - (
        (1 - signs).reshape(-1, 16, 16).astype(np.int8) * 4
    )
    low = blocks[:, None, 96:104] >> np.array([0, 4], dtype=np.uint8)[:, None]
    high = blocks[:, None, 104:108] >> shifts[:, None]
    packed_scale = (low.reshape(-1, 16) & 15) | ((high.reshape(-1, 16) & 3) << 4)
    scale = _gguf_scales(source, blocks[:, 108:]) * (packed_scale.astype(np.int8) - 32)
    return (signed * scale[:, :, None]).reshape(-1)


def _gguf_parts(source: _WeightSource, raw: bytes) -> tuple[NDArray[np.uint8], ...]:
    """Separate GGML blocks into Redwood sections, retaining the source scales."""
    dtype = source.dtype
    group, width = _GGUF_BLOCKS[dtype]
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
    if dtype == "MXFP4":
        # GGML pairs positions i and i+16, Redwood pairs adjacent values.
        codes = blocks[:, 1:]
        even, odd = codes[:, ::2], codes[:, 1::2]
        values = np.concatenate(
            (even & 15 | odd << 4, even >> 4 | odd & 240), axis=1, dtype=np.uint8
        )
        return values, blocks[:, :1]
    if dtype in ("Q6_K", "TQ1_0", "TQ2_0", "PTQ1_0"):
        scales = blocks[:, -2:]
    elif dtype == "Q8_K":
        scales = blocks[:, :4]
    else:
        scales = blocks[:, :2]
    if dtype in ("TQ1_0", "TQ2_0", "PTQ1_0"):
        return _ternary(blocks[:, :-2], dtype), scales.repeat(group // 128, axis=0)
    # Q8_K and Q8_1 also store sums for dot products. Only the scale and codes
    # contribute to the weight values.
    if dtype == "Q8_K":
        return blocks[:, 4:260], scales.repeat(8, axis=0)
    if dtype == "Q8_1":
        return blocks[:, 4:], scales
    if dtype == "Q6_K":
        # Each half pairs positions 0/64 and 32/96. Redwood pairs 0/32 and 64/96.
        low = blocks[:, :128].reshape(-1, 2, 64)
        first, second = low[:, :, :32], low[:, :, 32:]
        values = np.concatenate(
            (first & 15 | second << 4, first >> 4 | second & 240),
            axis=2,
            dtype=np.uint8,
        )
        return values, scales, blocks[:, 128:192], blocks[:, 192:208]
    if dtype == "Q5_0":
        high = blocks[:, 2:6]
        return blocks[:, 6:], scales, high[:, ::-1] if source.big_endian else high
    if dtype == "Q1_0":
        signs = np.unpackbits(blocks[:, 2:], axis=1, bitorder="little")
        return np.packbits(signs, axis=1), scales
    return blocks[:, 2:], scales
