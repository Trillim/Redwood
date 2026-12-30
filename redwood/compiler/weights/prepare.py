"""Compile-time access to checkpoint tensors for trusted RDL programs."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from ...rdl.core.types import DType
from .. import dtype as _codec
from .gguf_extras import _gguf_metadata
from .reader import _load_checkpoint, _read_bytes, _safetensors_sources, _unchanged
from .resolve import _LOGICAL_DTYPES
from .streaming import _chunks
from .weights_dataclasses import _SOURCE_DTYPES, _Checkpoint, _WeightSource

_DTYPES = {_LOGICAL_DTYPES[k]: k for k in _SOURCE_DTYPES}
_NATIVE = {
    np.dtype(v): k for k, v in _SOURCE_DTYPES.items() if k not in ("BF16", "F8_E4M3")
}


def _raw(source: _WeightSource) -> NDArray[np.generic]:
    _unchanged(source)
    if source.dtype not in _SOURCE_DTYPES:
        raise ValueError(f"packed tensor requires a native operation: {source.tensor}")
    dtype = np.dtype(_SOURCE_DTYPES[source.dtype])
    if source.big_endian:
        dtype = dtype.newbyteorder(">")
    if source.strides is not None or not source.size:
        data = b"".join(
            _read_bytes(source, start, count) for start, count in _chunks(source.size)
        )
        return np.frombuffer(data, dtype=dtype).reshape(source.shape)
    return np.memmap(
        source.path, dtype=dtype, mode="r", offset=source.offset, shape=source.shape
    )


class _Tensors(Mapping[str, NDArray[np.generic]]):
    def __init__(self, sources: dict[str, _WeightSource]) -> None:
        self._sources = sources

    def __iter__(self) -> Iterator[str]:
        return iter(self._sources)

    def __len__(self) -> int:
        return len(self._sources)

    def __getitem__(self, name: str) -> NDArray[np.generic]:
        source = self._sources[name]
        values = _raw(source)
        if source.dtype == "BF16":
            return _codec._bf16_values(values.astype(np.uint16, copy=False))
        return values


class _RecipeCheckpoint:
    def __init__(self, name: str, path: Path, scratch: Path) -> None:
        self.path = path
        self._checkpoint = _Checkpoint(name, {}, {})
        self._scratch = scratch
        self._outputs: dict[str, Path] = {}

    @property
    def config(self) -> dict[str, JsonValue]:
        return self._checkpoint.config

    @property
    def metadata(self) -> dict[str, object]:
        if self._checkpoint.gguf:
            return _gguf_metadata(next(iter(self._checkpoint.tensors.values())).path)
        return dict(self._checkpoint.metadata)

    def reorder(self, name: str, indices: NDArray[np.integer]) -> None:
        """Permute whole stored rows without unpacking their quantized values."""
        source = self._checkpoint.tensors[name]
        _unchanged(source)
        if not source.shape or source.strides is not None or name in self._outputs:
            raise ValueError(f"expected an unmodified contiguous matrix: {name}")
        rows = source.shape[0]
        if (
            not rows
            or not np.issubdtype(indices.dtype, np.integer)
            or not np.array_equal(np.sort(indices), np.arange(rows))
        ):
            raise ValueError(f"expected a row permutation for {name}")
        width, remainder = divmod(source.size, rows)
        if remainder or not width:
            raise ValueError(f"rows do not align to bytes: {name}")
        shape = (rows, width)
        data = np.memmap(
            source.path, mode="r", offset=source.offset, dtype=np.uint8, shape=shape
        )
        dest = self.allocate(name, shape, dtype="uint8")
        for start, count in _chunks(rows, width):
            dest[start : start + count] = data[indices[start : start + count]]
        self._checkpoint.tensors[name] = replace(
            source, path=self._outputs[name], offset=0, file_size=source.size
        )

    def load(
        self, filename: str | None = None, *, config: dict[str, JsonValue] | None = None
    ) -> _Tensors:
        name = self._checkpoint.name
        if filename is not None:
            if not filename or Path(filename).name != filename or config is not None:
                raise ValueError("expected a local safetensors filename")
            return _Tensors(_safetensors_sources(name, self.path / filename, {}))
        if self._checkpoint.tensors:
            raise ValueError("load the checkpoint before writing any tensors")
        self._checkpoint = _load_checkpoint(name, self.path, config=config)
        return _Tensors(self._checkpoint.tensors.copy())

    def raw(self, name: str) -> NDArray[np.generic]:
        return _raw(self._checkpoint.tensors[name])

    def reinterpret(self, name: str, dtype: DType) -> None:
        source = self._checkpoint.tensors[name]
        if dtype not in _DTYPES or source.dtype not in _SOURCE_DTYPES:
            raise ValueError(f"cannot reinterpret packed tensor: {name}")
        target = _DTYPES[dtype]
        if (
            np.dtype(_SOURCE_DTYPES[target]).itemsize
            != np.dtype(_SOURCE_DTYPES[source.dtype]).itemsize
        ):
            raise ValueError(f"reinterpretation must preserve element size: {name}")
        self._checkpoint.tensors[name] = replace(source, dtype=target)

    def allocate(
        self, name: str, shape: tuple[int, ...], *, dtype: DType
    ) -> NDArray[np.generic]:
        if name in self._outputs:
            raise ValueError(f"duplicate prepared weight: {name}")
        if dtype not in _DTYPES:
            raise ValueError(f"cannot allocate packed dtype {dtype}")
        target = _DTYPES[dtype]
        path = self._scratch / str(len(self._outputs))
        values = np.memmap(path, mode="w+", dtype=_SOURCE_DTYPES[target], shape=shape)
        self._outputs[name] = path
        self._checkpoint.tensors[name] = _WeightSource(
            self._checkpoint.name,
            name,
            path,
            target,
            values.shape,
            0,
            values.nbytes,
            values.nbytes,
            0,
        )
        return values

    def put(
        self, name: str, values: NDArray[np.generic], *, dtype: DType | None = None
    ) -> None:
        if dtype is None:
            if values.dtype not in _NATIVE:
                raise ValueError(f"unsupported recipe array dtype: {values.dtype}")
            dtype = _LOGICAL_DTYPES[_NATIVE[values.dtype]]
        dest = self.allocate(name, values.shape, dtype=dtype)
        dest[...] = (
            _codec._bf16_bits(values.astype(np.float32, copy=False))
            if dtype == "bf16"
            else values
        )

    def _finish(self) -> _Checkpoint:
        for name, path in self._outputs.items():
            # NFS can assign a later mtime when it writes back dirty mapped pages.
            with path.open("r+b") as output:
                os.fsync(output.fileno())
            source = self._checkpoint.tensors[name]
            self._checkpoint.tensors[name] = replace(
                source, modified_ns=path.stat().st_mtime_ns
            )
        return self._checkpoint


_Recipe = Callable[[dict[str, _RecipeCheckpoint]], None]


def _prepare(
    recipe: _Recipe,
    paths: Mapping[str, Path],
    scratch: Path,
    *,
    outputs: set[Path] | None = None,
) -> dict[str, _Checkpoint]:
    bindings: dict[str, _RecipeCheckpoint] = {}
    for i, (name, path) in enumerate(paths.items()):
        directory = scratch / str(i)
        directory.mkdir()
        bindings[name] = _RecipeCheckpoint(name, path, directory)
    recipe(bindings)
    if outputs is not None:
        for checkpoint in bindings.values():
            outputs.update(checkpoint._outputs.values())
    return {
        name: cp._finish() for name, cp in bindings.items() if cp._checkpoint.tensors
    }
