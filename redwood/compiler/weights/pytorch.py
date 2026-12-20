from __future__ import annotations

import io
import mmap
import struct
import sys
import zipfile
from pathlib import Path
from typing import BinaryIO

import numpy as np
from pydantic import InstanceOf, TypeAdapter

from .torch_pickle import _read_pickle
from .weights_dataclasses import _SOURCE_DTYPES, _WeightSource
from .weights_pydantic_models import _TorchStorage, _TorchTensor

_MAX_METADATA = 100_000_000
_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C
_STATE_DICT = TypeAdapter(dict[str, InstanceOf[_TorchTensor]])
_KEYS = TypeAdapter(list[str])


def _state_dict(root: object) -> dict[str, _TorchTensor]:
    # Look for the nearest tensor dictionary, independent of wrapper or layer names.
    level = [root]
    seen: set[int] = set()
    while level:
        children: list[object] = []
        candidates = []
        for obj in level:
            if not isinstance(obj, dict) or not obj or id(obj) in seen:
                continue
            seen.add(id(obj))
            if all(isinstance(value, _TorchTensor) for value in obj.values()):
                candidates.append(obj)
            else:
                children.extend(obj.values())
        if len(candidates) > 1:
            raise ValueError(
                "ambiguous PyTorch checkpoint: multiple state dictionaries"
            )
        if candidates:
            return _STATE_DICT.validate_python(candidates[0], strict=True)
        level = children
    raise ValueError("PyTorch checkpoint contains no tensor state dictionary")


def _storage_itemsize(storage: _TorchStorage) -> int:
    if storage.dtype is None:
        return 1
    return np.dtype(_SOURCE_DTYPES[storage.dtype]).itemsize


def _legacy_index(
    file: BinaryIO, length: int
) -> tuple[dict[str, _TorchTensor], dict[str, int]]:
    storages: dict[str, _TorchStorage] = {}
    # Legacy torch.save writes five consecutive pickles followed by count-prefixed storages.
    with mmap.mmap(
        file.fileno(), min(length, _MAX_METADATA), access=mmap.ACCESS_READ
    ) as stream:
        if _read_pickle(stream) != _LEGACY_MAGIC or _read_pickle(stream) != 1001:
            raise ValueError("unsupported legacy PyTorch serialization format")
        system = _read_pickle(stream)
        if (
            not isinstance(system, dict)
            or system.get("little_endian") is not True
            or system.get("protocol_version") != 1001
        ):
            raise ValueError(
                "invalid or unsupported legacy PyTorch byte order or version"
            )
        tensors = _state_dict(_read_pickle(stream, storages, legacy=True))
        keys = _KEYS.validate_python(_read_pickle(stream), strict=True)
        cursor = stream.tell()
    if len(keys) != len(storages) or set(keys) != storages.keys():
        raise ValueError("invalid legacy PyTorch storage table")
    offsets = {}
    for key in keys:
        storage = storages[key]
        file.seek(cursor)
        if file.read(8) != struct.pack("<Q", storage.count):
            raise ValueError(f"invalid legacy PyTorch storage count: {key}")
        offsets[key] = cursor + 8
        cursor += 8 + storage.count * _storage_itemsize(storage)
        if cursor > length:
            raise ValueError(f"truncated legacy PyTorch storage: {key}")
    if cursor != length:
        raise ValueError("unreferenced legacy PyTorch bytes")
    return tensors, offsets


def _zip_index(file: BinaryIO) -> tuple[dict[str, _TorchTensor], dict[str, int]]:
    storages: dict[str, _TorchStorage] = {}
    with zipfile.ZipFile(file) as archive:
        entries = archive.namelist()
        headers = [key for key in entries if key.endswith("/data.pkl")]
        if len(headers) != 1 or len(set(entries)) != len(entries):
            raise ValueError("invalid PyTorch checkpoint directory")
        header = headers[0]
        prefix = header.removesuffix("data.pkl")
        if prefix + "constants.pkl" in entries:
            raise ValueError("TorchScript archives are not tensor state dictionaries")
        version = prefix + "version"
        if version not in entries:
            version = prefix + ".data/version"
        if (
            version not in entries
            or archive.getinfo(version).file_size > 8
            or not 1 <= int(archive.read(version)) <= 10
        ):
            raise ValueError("unsupported PyTorch archive version")
        order = prefix + "byteorder"
        if order in entries and (
            archive.getinfo(order).file_size != 6 or archive.read(order) != b"little"
        ):
            raise ValueError("only little-endian PyTorch checkpoints are supported")
        header_info = archive.getinfo(header)
        if header_info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("compressed PyTorch metadata is unsupported")
        length = header_info.file_size
        if length > _MAX_METADATA:
            raise ValueError("oversized PyTorch checkpoint metadata")
        stream = io.BytesIO(archive.read(header))
        tensors = _state_dict(_read_pickle(stream, storages))
        if stream.tell() != length:
            raise ValueError("trailing PyTorch checkpoint metadata")
        data = prefix + "data/"
        members = {
            entry.removeprefix(data)
            for entry in entries
            if entry.startswith(data) and not entry.endswith("/")
        }
        if members != storages.keys():
            raise ValueError("PyTorch storage records disagree with tensor metadata")
        offsets = {}
        for key, storage in storages.items():
            info = archive.getinfo(data + key)
            if (
                info.compress_type != zipfile.ZIP_STORED
                or info.compress_size != info.file_size
                or info.file_size != storage.count * _storage_itemsize(storage)
            ):
                raise ValueError(f"invalid or compressed PyTorch storage: {key}")
            # Opening a stored member skips its variable-size ZIP header and padding.
            with archive.open(info):
                offsets[key] = file.tell()
    return tensors, offsets


def _pytorch_sources(name: str, path: Path) -> dict[str, _WeightSource]:
    path = path.resolve()
    state = path.stat()
    try:
        with path.open("rb") as file:
            signature = file.read(4)
            file.seek(0)
            if signature == b"PK\x03\x04":
                tensors, offsets = _zip_index(file)
            elif signature.startswith((b"\x80", b"L")):
                tensors, offsets = _legacy_index(file, state.st_size)
            else:
                raise ValueError("unsupported PyTorch serialization format")
    except (
        zipfile.BadZipFile,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        OverflowError,
        struct.error,
        ValueError,
    ) as error:
        raise ValueError(f"invalid PyTorch checkpoint {path}: {error}") from error

    sources: dict[str, _WeightSource] = {}
    for key, tensor in tensors.items():
        itemsize = np.dtype(_SOURCE_DTYPES[tensor.dtype]).itemsize
        start = tensor.offset * itemsize
        strides = tuple(step * itemsize for step in tensor.stride)
        if (
            len(strides) != len(tensor.shape)
            or len(strides) > 64
            or any(step > sys.maxsize for step in strides)
        ):
            raise ValueError(f"invalid PyTorch shape or strides: {key}")
        # Logical size and physical extent can differ for slices and expanded views.
        size = extent = itemsize
        contiguous = True
        for dim, stride in zip(reversed(tensor.shape), reversed(strides), strict=True):
            if dim > 1:
                contiguous &= stride == size
                extent += (dim - 1) * stride
            size *= max(dim, 1)
            if size > sys.maxsize:
                raise ValueError(f"oversized PyTorch tensor: {key}")
        if 0 in tensor.shape:
            size = extent = 0
        storage = tensor.storage
        unit = _storage_itemsize(storage)
        base, count = 0, storage.count
        if storage.view is not None:
            _, base, count = storage.view
        if start > sys.maxsize or (size and start + extent > count * unit):
            raise ValueError(f"invalid PyTorch tensor extent: {key}")
        sources[key] = _WeightSource(
            name,
            key,
            path,
            tensor.dtype,
            tensor.shape,
            offsets[storage.key] + base * unit + start,
            size,
            state.st_size,
            state.st_mtime_ns,
            strides=None if contiguous else strides,
        )
    return sources
