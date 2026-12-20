from __future__ import annotations

import json
import math
import mmap
import struct
from pathlib import Path

import numpy as np
from pydantic import ConfigDict, JsonValue, TypeAdapter

from .gguf import _load_gguf
from .pytorch import _pytorch_sources
from .weights_dataclasses import _SOURCE_DTYPES, _Checkpoint, _WeightSource
from .weights_pydantic_models import _CheckpointIndex, _TensorHeader

_OBJECT = TypeAdapter(dict[str, JsonValue], config=ConfigDict(strict=True))
_METADATA = TypeAdapter(dict[str, str], config=ConfigDict(strict=True))
_CHUNK_BYTES = 8 * 1024**2
_TORCH_SUFFIXES = {".pt", ".pth", ".bin"}


def _unique(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint JSON key: {key}")
        result[key] = value
    return result


def _json_object(data: bytes) -> dict[str, JsonValue]:
    parsed = json.loads(data, object_pairs_hook=_unique)
    return _OBJECT.validate_python(parsed)


def _checkpoint_file(directory: Path) -> Path | None:
    for filename in ("model.safetensors.index.json", "model.safetensors"):
        path = directory / filename
        if path.is_file():
            return path
    files = [path for path in directory.iterdir() if path.is_file()]
    safetensors = [path for path in files if path.suffix == ".safetensors"]
    if not safetensors and any(path.suffix.lower() == ".gguf" for path in files):
        return None
    indexes = [
        path
        for path in files
        if path.name.endswith(".index.json")
        and Path(path.name.removesuffix(".index.json")).suffix in _TORCH_SUFFIXES
    ]
    candidates = (
        safetensors
        or indexes
        or [path for path in files if path.suffix in _TORCH_SUFFIXES]
    )
    if len(candidates) != 1:
        raise ValueError(
            f"checkpoint needs one weights file or an explicit shard index: {directory}"
        )
    return candidates[0]


def _load_checkpoint(name: str, location: Path) -> _Checkpoint:
    location = location.absolute()
    path = _checkpoint_file(location) if location.is_dir() else location
    if path is None:
        return _load_gguf(name, location)
    if path.suffix.lower() == ".gguf":
        return _load_gguf(name, path)
    if path.is_file() and path.suffix not in (".safetensors", ".json"):
        with path.open("rb") as file:
            if file.read(4) == b"GGUF":
                return _load_gguf(name, path)
    directory = path.parent
    config_path = directory / "config.json"
    config = _json_object(config_path.read_bytes()) if config_path.is_file() else {}
    weight_map: dict[str, str] = {}
    if path.name.endswith(".index.json"):
        weight_map = _CheckpointIndex.model_validate(
            _json_object(path.read_bytes())
        ).weight_map
        shard_names = sorted(set(weight_map.values()))
        if any(
            not shard or Path(shard).name != shard or shard == ".."
            for shard in shard_names
        ):
            raise ValueError("checkpoint shard names must be local basenames")
        paths = [directory / shard for shard in shard_names]
    else:
        paths = [path]
    tensors: dict[str, _WeightSource] = {}
    metadata: dict[str, str] = {}
    for path in paths:
        if path.suffix in _TORCH_SUFFIXES:
            sources = _pytorch_sources(name, path)
        elif path.suffix == ".safetensors":
            sources = _safetensors_sources(name, path, metadata)
        else:
            raise ValueError(f"unsupported checkpoint file: {path}")
        for tensor_name, tensor in sources.items():
            if tensor_name in tensors:
                raise ValueError(f"duplicate checkpoint tensor: {tensor_name}")
            if weight_map and weight_map.get(tensor_name) != path.name:
                raise ValueError(f"shard index disagrees with tensor: {tensor_name}")
            tensors[tensor_name] = tensor
    if not tensors:
        raise ValueError(f"checkpoint contains no tensors: {location}")
    if weight_map and set(tensors) != set(weight_map):
        raise ValueError("checkpoint shard index contains missing tensors")
    return _Checkpoint(name, config, tensors, metadata)


def _safetensors_sources(
    name: str, path: Path, metadata: dict[str, str]
) -> dict[str, _WeightSource]:
    tensors: dict[str, _WeightSource] = {}
    state = path.stat()
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError(f"truncated safetensors header: {path}")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size < 2 or header_size > min(100_000_000, state.st_size - 8):
            raise ValueError(f"invalid safetensors header length: {path}")
        header = _json_object(source.read(header_size))
    start = 8 + header_size
    ranges = []
    for tensor_name, value in header.items():
        if tensor_name == "__metadata__":
            for key, item in _METADATA.validate_python(value).items():
                if key in metadata and metadata[key] != item:
                    raise ValueError(f"conflicting checkpoint metadata: {key}")
                metadata[key] = item
            continue
        info = _TensorHeader.model_validate(value)
        begin, end = info.data_offsets
        expected = math.prod(info.shape) * np.dtype(_SOURCE_DTYPES[info.dtype]).itemsize
        if begin > end or end - begin != expected or start + end > state.st_size:
            raise ValueError(f"invalid safetensors extent: {tensor_name}")
        ranges.append((begin, end))
        tensors[tensor_name] = _WeightSource(
            name,
            tensor_name,
            path.resolve(),
            info.dtype,
            tuple(info.shape),
            start + begin,
            expected,
            state.st_size,
            state.st_mtime_ns,
        )
    position = 0
    for begin, end in sorted(ranges):
        if begin != position:
            raise ValueError(
                f"noncontiguous or overlapping safetensors extents: {path}"
            )
        position = end
    if start + position != state.st_size:
        raise ValueError(f"unreferenced safetensors bytes: {path}")
    return tensors


def _unchanged(source: _WeightSource) -> None:
    state = source.path.stat()
    if state.st_size != source.file_size or state.st_mtime_ns != source.modified_ns:
        raise ValueError(f"checkpoint changed while compiling: {source.path}")


def _read_bytes(source: _WeightSource, start: int, size: int) -> bytes:
    if start < 0 or size < 0 or start + size > source.size:
        raise ValueError(f"checkpoint slice exceeds tensor: {source.tensor}")
    _unchanged(source)
    if size == 0:
        return b""
    with source.path.open("rb") as file:
        if source.strides is None:
            file.seek(source.offset + start)
            data = file.read(size)
        else:
            dtype = np.dtype(_SOURCE_DTYPES[source.dtype])
            first, skip = divmod(start, dtype.itemsize)
            stop = (start + size + dtype.itemsize - 1) // dtype.itemsize
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
                view = np.ndarray(
                    source.shape, dtype, mapping, source.offset, source.strides
                )
                data = view.flat[first:stop].tobytes()[skip : skip + size]
    if len(data) != size:
        raise ValueError(f"checkpoint tensor truncated: {source.tensor}")
    _unchanged(source)
    return data
