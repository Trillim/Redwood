from __future__ import annotations

import struct
from collections.abc import Iterable
from pathlib import Path

from .. import dtype as _codec
from .packing import _validate_packing
from .reader import _unchanged
from .streaming import _CHUNK_BYTES, _chunks
from .weights_dataclasses import _ResolvedWeight, _WeightSource
from .weights_pydantic_models import _WeightManifest, _WeightRecord


def _header(records: dict[str, _WeightRecord]) -> tuple[_WeightManifest, bytes]:
    manifest = _WeightManifest(data_start=8, entries=records)
    while True:
        header = manifest.model_dump_json().encode()
        start = (8 + len(header) + 63) // 64 * 64
        if start == manifest.data_start:
            break
        manifest = manifest.model_copy(update={"data_start": start})
    length = manifest.data_start - 8
    return manifest, struct.pack("<Q", length) + header.ljust(length, b" ")


def _write_weights(
    weights: Iterable[_ResolvedWeight],
    destination: Path,
) -> _WeightManifest:
    """Stream each distinct payload to its planned offset."""
    records: dict[str, _WeightRecord] = {}
    work: dict[tuple[int, int], _ResolvedWeight] = {}
    sources: set[_WeightSource] = set()
    for weight in weights:
        record = weight.record
        records[record.name] = record
        work.setdefault((record.offset, record.size), weight)
        sources.update(weight.sources)
    manifest, header = _header(records)
    destination = destination.resolve()
    source_paths = {source.path for source in sources}
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if destination in source_paths or temporary in source_paths:
        raise ValueError("weight bundle destination overlaps a checkpoint source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("w+b", buffering=_CHUNK_BYTES) as output:
            output.write(header)
            output.truncate(manifest.data_start + manifest.payload_size)
            for (offset, _), weight in work.items():
                for position, data in weight.chunks:
                    if position < 0 or position + len(data) > weight.record.size:
                        raise RuntimeError(
                            f"resolved payload exceeds weight extent: {weight.record.name}"
                        )
                    output.seek(manifest.data_start + offset + position)
                    output.write(data)
            for source in sources:
                _unchanged(source)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def _select_weights(manifest: _WeightManifest, names: set[str]) -> _WeightManifest:
    """Lay out the live representations in their original order."""
    if names == manifest.entries.keys():
        return manifest
    records: dict[str, _WeightRecord] = {}
    offsets: dict[tuple[int, int], int] = {}
    total = 0
    for entry in sorted(manifest.entries.values(), key=lambda item: item.offset):
        if entry.name not in names:
            continue
        span = entry.offset, entry.size
        if span not in offsets:
            total = (total + 63) // 64 * 64
            offsets[span] = total
            total += entry.size
        records[entry.name] = entry.model_copy(
            update={
                "offset": offsets[span],
                "aliases": [alias for alias in entry.aliases if alias in names],
            }
        )
    return _header(records)[0]


def _compact_weights(
    bundle: Path, manifest: _WeightManifest, compact: _WeightManifest
) -> None:
    """Reuse the packed benchmark weights without converting them again."""
    if compact is manifest:
        return
    _, header = _header(compact.entries)
    offsets = {
        (manifest.entries[r.name].offset, r.size): r.offset
        for r in compact.entries.values()
    }
    # The header and offsets only shrink, so moving in source order is overlap-safe.
    with bundle.open("r+b") as file:
        file.write(header)
        for (offset, size), target in offsets.items():
            source = manifest.data_start + offset
            destination = compact.data_start + target
            if destination == source:
                continue
            for start, length in _chunks(size):
                file.seek(source + start)
                data = file.read(length)
                if len(data) != length:
                    raise ValueError("truncated weight bundle during compaction")
                file.seek(destination + start)
                file.write(data)
        file.truncate(compact.data_start + compact.payload_size)


def _read_manifest(bundle: Path) -> _WeightManifest:
    with bundle.open("rb") as file:
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated weight bundle header")
        length = struct.unpack("<Q", prefix)[0]
        if length > min(100_000_000, bundle.stat().st_size - 8):
            raise ValueError("invalid weight bundle header length")
        manifest = _WeightManifest.model_validate_json(file.read(length))
    if manifest.data_start != 8 + length or manifest.data_start % 64:
        raise ValueError("weight bundle data_start disagrees with header")
    size = bundle.stat().st_size - manifest.data_start
    for name, entry in manifest.entries.items():
        if name != entry.name or entry.offset % 64 or entry.offset + entry.size > size:
            raise ValueError(f"invalid weight bundle entry: {name}")
        expected = sum(
            length
            for _, length in _codec._payload_sections(entry.dtype, tuple(entry.shape))
        )
        _validate_packing(entry.dtype, tuple(entry.shape), entry.layout)
        if entry.size != expected:
            raise ValueError(f"invalid weight bundle representation: {name}")
        for alias in entry.aliases:
            other = manifest.entries.get(alias)
            if other is None or (
                other.offset,
                other.size,
                other.dtype,
                other.shape,
                other.layout,
            ) != (entry.offset, entry.size, entry.dtype, entry.shape, entry.layout):
                raise ValueError(f"invalid weight bundle alias: {name} -> {alias}")
    spans: dict[tuple[int, int], _WeightRecord] = {}
    for entry in manifest.entries.values():
        if entry.size == 0:
            continue
        span = entry.offset, entry.offset + entry.size
        previous = spans.setdefault(span, entry)
        if (previous.dtype, previous.shape) != (entry.dtype, entry.shape):
            raise ValueError("aliased weight bundle entries disagree")
    end = 0
    for begin, stop in sorted(spans):
        if begin < end:
            raise ValueError("overlapping weight bundle entries")
        end = stop
    if manifest.payload_size != size:
        raise ValueError("unreferenced weight bundle bytes")
    return manifest
