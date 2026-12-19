"""Session-local storage for large worker requests."""

from __future__ import annotations

import mmap
import os
import sys
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib import import_module
from math import prod
from secrets import token_hex

import numpy as np
from numpy.typing import NDArray

from ..compiler.artifacts.artifact_pydantic_models import _ExecutableManifest
from ..compiler.dtype import _NATIVE_DTYPES

_MIN_SHARED = 128 * 1024
# Input buffers need whole pages for Metal. The worker uses the same alignment.
_INPUT_ALIGNMENT = 65536
_COPY_CHUNK = 32 * 1024**2


def _input_span(size: int) -> int:
    return (size + _INPUT_ALIGNMENT - 1) & -_INPUT_ALIGNMENT


def _capacity(manifest: _ExecutableManifest) -> int:
    # The arena comes first, then aligned inputs and space for outputs that need conversion.
    input_sizes = [manifest.buffers[t].size for t in manifest.inputs.values()]
    output_sizes: list[int] = []
    for tensor in manifest.outputs.values():
        record = manifest.buffers[tensor]
        dtype = _NATIVE_DTYPES.get(record.dtype)
        size = prod(record.maximum_shape) * (dtype.itemsize if dtype is not None else 4)
        output_sizes.append(size)
    if sum(input_sizes) + sum(output_sizes) < _MIN_SHARED:
        return 0
    return (
        _input_span(manifest.arena_size)
        + sum(map(_input_span, input_sizes))
        + sum((size + 63) & -64 for size in output_sizes)
    )


def _anonymous_fd() -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create("redwood")
    # Unlink before spawning. Only the inherited descriptor can reach this storage.
    shm = import_module("_posixshmem")
    name = "/rw_" + token_hex(12)
    fd = int(shm.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    try:
        shm.shm_unlink(name)
    except OSError:
        os.close(fd)
        raise
    return fd


class _Transfer:
    def __init__(self, memory: mmap.mmap, threads: int) -> None:
        self.memory = memory
        self.threads = min(threads, 8)
        self.pool: ThreadPoolExecutor | None = None

    def _copy_chunk(
        self, offset: int, data: NDArray[np.uint8], to_shared: bool
    ) -> None:
        # Keep exported views out of futures and exception tracebacks.
        if to_shared:
            np.frombuffer(self.memory, np.uint8, data.size, offset)[:] = data
        else:
            data[:] = np.frombuffer(self.memory, np.uint8, data.size, offset)

    def _copy(self, offset: int, data: NDArray[np.uint8], *, to_shared: bool) -> None:
        count = min(self.threads, data.size // _COPY_CHUNK)
        if count < 2:
            self._copy_chunk(offset, data, to_shared)
            return
        if self.pool is None:
            self.pool = ThreadPoolExecutor(self.threads - 1, "redwood-copy")
        step = (data.size + count - 1) // count
        jobs = [
            self.pool.submit(
                self._copy_chunk, offset + i, data[i : i + step], to_shared
            )
            for i in range(step, data.size, step)
        ]
        self._copy_chunk(offset, data[:step], to_shared)
        for job in jobs:
            job.result()

    def send(self, offset: int, payload: NDArray[np.uint8]) -> int:
        self._copy(offset, payload, to_shared=True)
        return offset + _input_span(payload.size)

    def receive(self, offset: int, output: NDArray[np.uint8]) -> None:
        self._copy(offset, output, to_shared=False)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown()
        self.memory.close()


@contextmanager
def _transfer_memory(
    manifest: _ExecutableManifest, threads: int
) -> Generator[tuple[_Transfer | None, tuple[int, ...], str]]:
    size = _capacity(manifest)
    if not size:
        yield None, (), ""
        return
    fd = None
    try:
        if sys.platform == "win32":
            key = f"redwood_{token_hex(16)}_{size}"
            memory = mmap.mmap(-1, size, tagname=key)
        else:
            fd = _anonymous_fd()
            if fd < 3:
                import fcntl

                # Popen can replace standard descriptors when wiring the worker pipes.
                original = fd
                fd = fcntl.fcntl(original, fcntl.F_DUPFD_CLOEXEC, 3)
                os.close(original)
            os.ftruncate(fd, size)
            memory = mmap.mmap(fd, size)
            key = str(fd)
    except (OSError, ImportError, OverflowError, MemoryError):
        if fd is not None:
            os.close(fd)
        yield None, (), ""
        return
    try:
        yield _Transfer(memory, threads), (fd,) if fd is not None else (), key
    except BaseException:
        memory.close()
        raise
    finally:
        if fd is not None:
            os.close(fd)
