"""Bound payload I/O and conversion tiles independently of checkpoint size."""

from __future__ import annotations

import math
from collections.abc import Iterator

from ...rdl.core.types import DType
from .. import dtype as _codec
from .gguf import _GGUF_BLOCKS
from .weights_dataclasses import _WeightEntry

_CHUNK_BYTES = 8 * 1024**2


def _chunks(count: int, item_bytes: int = 1) -> Iterator[tuple[int, int]]:
    """Yield offsets and lengths in whole items, including the final partial batch."""
    step = max(1, _CHUNK_BYTES // item_bytes)
    for start in range(0, count, step):
        yield start, min(step, count - start)


def _matrix(shape: tuple[int, ...]) -> tuple[int, int]:
    return (shape[0], math.prod(shape[1:])) if len(shape) > 1 else (1, math.prod(shape))


def _tiles(
    entry: _WeightEntry, target: DType, packing: str = "canonical"
) -> Iterator[tuple[int, int, int, int]]:
    """Yield row, height, column and width in logical elements."""
    rows, columns = _matrix(entry.shape)
    if not rows or not columns:
        return

    group = _codec._GROUP_SIZES.get(target, 1)
    padded = columns + (-columns % group)

    # Straight casts need at most 8 bytes per element in either buffer. Allow
    # more space for decoding, and for grouped codecs with several scratch arrays.
    if group > 1:
        item_bytes = 32
    elif entry.method == "native" and target in _codec._NATIVE_DTYPES:
        item_bytes = 8
    else:
        item_bytes = 16
    capacity = _CHUNK_BYTES // item_bytes
    height = max(1, capacity // padded)
    if target == "fp8_e4m3":
        height = min(128, rows)
        group = 128
    elif packing == "row_int8_block32":
        height = group = 32

    # Split wide rows only where both the file and output can start a new block.
    source_group = (
        _GGUF_BLOCKS[entry.source.dtype][0]
        if entry.method == "gguf"
        else _codec._GROUP_SIZES.get(entry.dtype, 1)
    )
    alignment = math.lcm(group, source_group)
    width = columns
    if height * padded > capacity:
        width = max(1, capacity // height // alignment) * alignment
    for row in range(0, rows, height):
        for column in range(0, columns, width):
            yield row, min(height, rows - row), column, min(width, columns - column)
