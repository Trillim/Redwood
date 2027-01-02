from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable
from pathlib import Path

from ...rdl.core.types import DType
from .. import dtype as _codec
from .packing import _validate_packing
from .reader import _unchanged
from .streaming import _CHUNK_BYTES, _chunks
from .weights_dataclasses import _ResolvedWeight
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


def _plan_weights(
    weights: Iterable[_ResolvedWeight],
) -> tuple[_WeightManifest, bytes, list[tuple[_ResolvedWeight, int]]]:
    records: dict[str, _WeightRecord] = {}
    work: list[tuple[_ResolvedWeight, int]] = []
    offsets: dict[tuple[str, DType, str], int] = {}
    names_by_key: dict[tuple[str, DType, str], list[str]] = {}
    total = 0
    for weight in weights:
        record = weight.record
        key = weight.identity, record.dtype, record.layout
        if record.name in records:
            raise ValueError(f"duplicate weight representation name: {record.name}")
        names_by_key.setdefault(key, []).append(record.name)
        if key not in offsets:
            total = (total + 63) // 64 * 64
            offsets[key] = total
            work.append((weight, total))
            total += record.size
        records[record.name] = record.model_copy(update={"offset": offsets[key]})
    for names in names_by_key.values():
        for name in names:
            records[name] = records[name].model_copy(
                update={"aliases": [alias for alias in names if alias != name]}
            )
    manifest, header = _header(records)
    return manifest, header, work


def _write_weights(
    weights: Iterable[_ResolvedWeight],
    destination: Path,
) -> _WeightManifest:
    weights = list(weights)
    manifest, header, work = _plan_weights(weights)
    destination = destination.resolve()
    sources = {source for weight in weights for source in weight.sources}
    source_paths = {source.path for source in sources}
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if destination in source_paths or temporary in source_paths:
        raise ValueError("weight bundle destination overlaps a checkpoint source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("w+b", buffering=_CHUNK_BYTES) as output:
            output.truncate(manifest.data_start + manifest.payload_size)
            for weight, offset in work:
                if weight.materialization is not None:
                    value = weight.materialization.take()
                    if len(value) != weight.record.size:
                        raise ValueError("unexpected materialized weight size")
                    output.seek(manifest.data_start + offset)
                    output.write(value)
                    digest = hashlib.sha256(value).hexdigest()
                    del value
                    record = manifest.entries[weight.record.name]
                    for name in (record.name, *record.aliases):
                        provenance = manifest.entries[name].provenance
                        provenance[0] = provenance[0].model_copy(
                            update={"sha256": digest}
                        )
                    continue
                for position, data in weight.chunks:
                    if position < 0 or position + len(data) > weight.record.size:
                        raise RuntimeError(
                            f"resolved payload exceeds weight extent: {weight.record.name}"
                        )
                    output.seek(manifest.data_start + offset + position)
                    output.write(data)
            if any(weight.materialization is not None for weight, _ in work):
                # SHA-256 placeholders have the same width as the final digests.
                _, header = _header(manifest.entries)
                if len(header) != manifest.data_start:
                    raise RuntimeError(
                        "weight header size changed during materialization"
                    )
            output.seek(0)
            output.write(header)
            for source in sources:
                _unchanged(source)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def _compact_weights(
    bundle: Path | None, manifest: _WeightManifest, names: set[str]
) -> _WeightManifest:
    """Keep only selected payloads in the compiler's temporary bundle."""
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
    compact, header = _header(records)
    if bundle is None:
        return compact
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
        file.truncate(compact.data_start + total)
    return compact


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
