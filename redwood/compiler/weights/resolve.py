from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from ...rdl.core.core_dataclasses import Shape
from ...rdl.core.core_pydantic_models import Weight, _ConstantArgs
from ...rdl.core.graph import Graph
from ...rdl.core.types import DType
from .. import dtype as _codec
from ..passes.walk import _walk
from .gguf import _GGUF_BLOCKS, _gguf_parts, _gguf_scales
from .packing import _repack_row_int8, _validate_packing
from .reader import (
    _load_checkpoint,
    _read_bytes,
    _unchanged,
)
from .streaming import _chunks, _matrix, _tiles
from .weights_dataclasses import (
    _SOURCE_DTYPES,
    _Checkpoint,
    _ResolvedWeight,
    _SourceDType,
    _WeightBinding,
    _WeightEntry,
    _WeightIndex,
    _WeightRequest,
    _WeightSource,
)
from .weights_pydantic_models import _CheckpointConfig, _SourceProvenance, _WeightRecord

_LOGICAL_DTYPES: dict[_SourceDType, DType] = {
    "BOOL": "bool",
    "I8": "int8",
    "U8": "uint8",
    "I16": "int16",
    "U16": "uint16",
    "I32": "int32",
    "U32": "uint32",
    "I64": "int64",
    "U64": "uint64",
    "F16": "fp16",
    "BF16": "bf16",
    "F32": "fp32",
    "F8_E4M3": "fp8_e4m3",
    "TQ1_0": "grp_ternary",
    "TQ2_0": "grp_ternary",
    "PTQ1_0": "grp_ternary",
    "Q1_0": "grp_binary",
    "Q4_0": "grp_int4",
    "Q5_0": "grp_int5",
    "Q6_K": "dubgrp_int6",
    "Q8_0": "grp_int8",
    "Q8_1": "grp_int8",
    "Q8_K": "grp_int8",
    "MXFP4": "mxfp4",
}


def _canonical_name(checkpoint: _Checkpoint, name: str) -> str:
    canonical = name
    visited = set()
    while canonical in checkpoint.aliases:
        if canonical in visited:
            raise ValueError(f"cyclic checkpoint weight aliases: {name}")
        visited.add(canonical)
        canonical = checkpoint.aliases[canonical]
    return canonical


def _entry(
    checkpoint: _Checkpoint, name: str, config: _CheckpointConfig, *, raw: bool = False
) -> _WeightEntry:
    if checkpoint.gguf and not raw:
        source = checkpoint.tensors.get(name)
        if source is None:
            raise ValueError(f"checkpoint {checkpoint.name!r} has no tensor {name!r}")
        return _WeightEntry(
            f"{checkpoint.name}.{name}",
            source.shape,
            _LOGICAL_DTYPES[source.dtype],
            source,
            "native" if source.dtype in _SOURCE_DTYPES else "gguf",
        )
    canonical = _canonical_name(checkpoint, name)
    related = {canonical}
    pending = [canonical]
    for target in pending:
        for alias, destination in checkpoint.aliases.items():
            if destination == target and alias not in related:
                related.add(alias)
                pending.append(alias)
    alias_names = tuple(alias for alias in checkpoint.aliases if alias in related)
    aliases = tuple(f"{checkpoint.name}.{alias}" for alias in alias_names)
    source = checkpoint.tensors.get(canonical)
    if source is None:
        if raw:
            raise ValueError(f"no stored tensor for raw weight {name!r}")
        stem = canonical.removesuffix(".weight")
        blocks = checkpoint.tensors.get(stem + "_blocks")
        scales = checkpoint.tensors.get(stem + "_scales")
        if blocks is None or scales is None:
            raise ValueError(f"checkpoint {checkpoint.name!r} has no tensor {name!r}")
        if (
            blocks.dtype != "U8"
            or scales.dtype != "U8"
            or len(blocks.shape) < 2
            or blocks.shape[-1] != 16
            or blocks.shape[:-1] != scales.shape
        ):
            raise ValueError(f"invalid packed MXFP4 checkpoint tensors: {name}")
        shape = (*blocks.shape[:-2], blocks.shape[-2] * 32)
        return _WeightEntry(
            f"{checkpoint.name}.{canonical}",
            shape,
            "mxfp4",
            blocks,
            "mxfp4",
            (blocks, scales),
            aliases,
        )
    tied = tuple(
        checkpoint.tensors[alias]
        for alias in alias_names
        if alias in checkpoint.tensors
    )
    if any(
        other.shape != source.shape or other.dtype != source.dtype for other in tied
    ):
        raise ValueError(f"tied checkpoint tensors disagree in shape or dtype: {name}")

    if raw:
        shape = source.shape
        dtype = _LOGICAL_DTYPES[source.dtype]
        if source.dtype == "F8_E4M3":
            dtype = "uint8"
        elif source.dtype not in _SOURCE_DTYPES:
            # GGUF records logical columns. Expose each packed row in bytes.
            group, width = _GGUF_BLOCKS[source.dtype]
            shape = (*shape[:-1], shape[-1] // group * width)
            dtype = "uint8"
        return _WeightEntry(
            f"{checkpoint.name}.{canonical}",
            shape,
            dtype,
            source,
            "raw",
            aliases=aliases,
            tied_sources=tied,
        )

    def tied_components(
        *components: _WeightSource, strip_weight: bool = False
    ) -> tuple[tuple[_WeightSource, _WeightSource], ...]:
        pairs = []
        prefix = canonical.removesuffix(".weight") if strip_weight else canonical
        for alias in alias_names:
            stem = alias.removesuffix(".weight") if strip_weight else alias
            for component in components:
                suffix = component.tensor.removeprefix(prefix)
                other = checkpoint.tensors.get(stem + suffix)
                if other is None:
                    continue
                if other.shape != component.shape or other.dtype not in {
                    "F16",
                    "BF16",
                    "F32",
                }:
                    raise ValueError(
                        f"tied checkpoint components disagree in shape or dtype: {other.tensor}"
                    )
                pairs.append((component, other))
        return tuple(pairs)

    quantization = config.quantization_config
    if source.dtype == "U32" and config.quantization is not None:
        quantization = config.quantization
        stem = canonical.removesuffix(".weight")
        scales = checkpoint.tensors.get(stem + ".scales")
        biases = checkpoint.tensors.get(stem + ".biases")
        if (
            quantization.bits != 2
            or quantization.group_size != 128
            or quantization.mode != "affine"
            or len(source.shape) != 2
            or source.shape[1] % 8
            or scales is None
            or biases is None
            or scales.dtype not in {"F16", "BF16", "F32"}
            or biases.dtype not in {"F16", "BF16", "F32"}
            or scales.shape != (source.shape[0], source.shape[1] // 8)
            or biases.shape != scales.shape
        ):
            raise ValueError(f"unsupported MLX ternary packing: {name}")
        return _WeightEntry(
            f"{checkpoint.name}.{canonical}",
            (source.shape[0], source.shape[1] * 16),
            "grp_ternary",
            source,
            "mlx_ternary",
            (scales, biases),
            aliases,
            tied,
            tied_components=tied_components(scales, biases, strip_weight=True),
        )
    if source.dtype == "F8_E4M3":
        scales = checkpoint.tensors.get(canonical + "_scale_inv")
        if (
            len(source.shape) != 2
            or quantization is None
            or quantization.quant_method != "fp8"
            or quantization.weight_block_size != [128, 128]
            or scales is None
            or scales.dtype not in {"F16", "BF16", "F32"}
            or scales.shape
            != tuple((dimension + 127) // 128 for dimension in source.shape)
        ):
            raise ValueError(
                f"FP8 weight requires E4M3 128x128 blocks and matching floating scales: {name}"
            )
        return _WeightEntry(
            f"{checkpoint.name}.{canonical}",
            source.shape,
            "fp8_e4m3",
            source,
            "fp8_e4m3",
            (scales,),
            aliases,
            tied,
            tied_components=tied_components(scales),
        )
    bitnet = (
        config.model_type == "bitnet"
        or any(
            "bitnet" in architecture.lower() for architecture in config.architectures
        )
        or quantization is not None
        and quantization.quant_method == "bitnet"
    )
    if bitnet and canonical.endswith("_proj.weight"):
        if len(source.shape) != 2:
            raise ValueError(f"BitNet projection must be a matrix: {name}")
        if source.dtype == "U8":
            scale_name = canonical.removesuffix("weight") + "weight_scale"
            scale = checkpoint.tensors.get(scale_name)
            if (
                quantization is None
                or quantization.quantization_mode != "offline"
                or quantization.linear_class not in ("bitlinear", "autobitlinear")
                or scale is None
            ):
                raise ValueError(
                    f"packed BitNet projection needs offline configuration and scalar weight_scale: {name}"
                )
            return _WeightEntry(
                f"{checkpoint.name}.{canonical}",
                (source.shape[0] * 4, source.shape[1]),
                "mat_ternary",
                source,
                "bitnet_packed",
                (scale,),
                aliases,
                tied,
                quantization.linear_class,
                tied_components=tied_components(scale),
            )
        if source.dtype not in ("BF16", "F16", "F32"):
            raise ValueError(f"unsupported BitNet latent weight dtype: {source.dtype}")
        return _WeightEntry(
            f"{checkpoint.name}.{canonical}",
            source.shape,
            "mat_ternary",
            source,
            "bitnet_absmean",
            (),
            aliases,
            tied,
        )
    return _WeightEntry(
        f"{checkpoint.name}.{canonical}",
        source.shape,
        _LOGICAL_DTYPES[source.dtype],
        source,
        aliases=aliases,
        tied_sources=tied,
    )


def _resolve_weights(
    graph: Graph,
    checkpoints: Mapping[str, Path],
) -> _WeightIndex:
    """Bind checkpoint-qualified logical identities before shape inference."""
    if graph._region is None:
        raise ValueError("weight resolution requires a completed graph")
    index = _WeightIndex()
    identities: dict[str, _WeightEntry] = {}
    configurations: dict[str, _CheckpointConfig] = {}
    custom_quantization: set[str] = set()
    for _, operator in _walk(graph._region):
        args = operator.args
        if not isinstance(args, _ConstantArgs) or not isinstance(args.value, Weight):
            continue
        weight = args.value
        checkpoint = index.checkpoints.get(weight._model_name)
        if checkpoint is None:
            location = checkpoints.get(weight._model_name)
            if location is None:
                raise ValueError(f"missing checkpoint binding: {weight._model_name}")
            checkpoint = _load_checkpoint(weight._model_name, location)
            try:
                config = _CheckpointConfig.model_validate(checkpoint.config)
            except ValidationError as error:
                # Unknown packing metadata must not block ordinary floating layers.
                invalid = {e["loc"][0] for e in error.errors() if e["loc"]}
                if not invalid <= {"quantization", "quantization_config"} or not any(
                    isinstance(op.args, _ConstantArgs)
                    and isinstance(op.args.value, Weight)
                    and op.args.value._model_name == checkpoint.name
                    and op.args.value.raw
                    for _, op in _walk(graph._region)
                ):
                    raise
                config = _CheckpointConfig.model_validate(
                    {k: v for k, v in checkpoint.config.items() if k not in invalid}
                )
                custom_quantization.add(checkpoint.name)
            configurations[weight._model_name] = config
            checkpoint.aliases = {
                key: value
                for key, value in checkpoint.metadata.items()
                if value in checkpoint.tensors and key != value
            }
            if config.tie_word_embeddings:
                candidates = {
                    "lm_head.weight": (
                        "model.embed_tokens.weight",
                        "transformer.wte.weight",
                        "model.decoder.embed_tokens.weight",
                    ),
                    "proj_out.weight": (
                        "model.decoder.embed_tokens.weight",
                        "decoder.embed_tokens.weight",
                    ),
                }
                for head, embeddings in candidates.items():
                    for embedding in embeddings:
                        if embedding in checkpoint.tensors:
                            checkpoint.aliases[head] = embedding
                            break
            index.checkpoints[weight._model_name] = checkpoint
        source = _entry(
            checkpoint,
            weight._tensor_name,
            configurations[weight._model_name],
            raw=weight.raw,
        )
        if (
            checkpoint.name in custom_quantization
            and source.method == "native"
            and source.source.dtype not in ("F16", "BF16", "F32")
        ):
            raise ValueError(
                f"unknown checkpoint quantization requires raw=True for {weight.root}"
            )
        source = identities.setdefault(source.identity, source)
        if (source.method == "raw") != weight.raw:
            raise ValueError(
                f"cannot mix raw and resolved references to {source.identity}"
            )
        if weight.shape is not None and (
            len(weight.shape.dimensions) != len(source.shape)
            or any(
                declared is not None and declared != actual
                for declared, actual in zip(weight.shape.dimensions, source.shape)
            )
        ):
            raise ValueError(
                f"declared weight shape disagrees with checkpoint: {weight.root}"
            )
        target = weight.dtype or args.dtype or source.dtype
        weight.shape = Shape(source.shape)
        operator.args = args.model_copy(update={"dtype": target})
        for tensor in operator.outputs:
            tensor.shape, tensor.dtype = weight.shape, target
            index.bindings[tensor] = _WeightBinding(weight.root, source, target)
        index.sources[weight.root] = source
        index.sources.setdefault(source.identity, source)
        for alias in source.aliases:
            index.sources.setdefault(alias, source)
    return index


def _read_values(source: _WeightSource, start: int, count: int) -> NDArray[np.generic]:
    dtype = np.dtype(_SOURCE_DTYPES[source.dtype])
    values = np.frombuffer(
        _read_bytes(source, start * dtype.itemsize, count * dtype.itemsize), dtype=dtype
    )
    if source.big_endian and dtype.itemsize > 1:
        values = values.byteswap()
    if source.dtype == "BF16":
        return np.left_shift(values, 16, dtype=np.uint32).view(np.float32)
    if source.dtype == "F8_E4M3":
        return _codec._FP8_E4M3_VALUES[values.astype(np.uint8, copy=False)]
    return cast(NDArray[np.generic], values)


def _checksum(source: _WeightSource) -> str:
    _unchanged(source)
    digest = hashlib.sha256()
    for start, size in _chunks(source.size):
        digest.update(_read_bytes(source, start, size))
    _unchanged(source)
    return digest.hexdigest()


def _provenance(source: _WeightSource, metadata_only: bool) -> _SourceProvenance:
    return _SourceProvenance(
        checkpoint=source.checkpoint,
        tensor=source.tensor,
        file=source.provenance_file or str(source.path),
        dtype=source.dtype,
        shape=list(source.shape),
        offset=source.offset,
        size=source.size,
        # Keep the serialized header size unchanged without reading the tensor.
        sha256="0" * 64 if metadata_only else _checksum(source),
    )


def _bitnet_scale(entry: _WeightEntry) -> tuple[np.float32, np.float32]:
    if entry.method == "bitnet_packed":
        scale_source = entry.components[0]
        if math.prod(scale_source.shape) != 1:
            raise ValueError(f"BitNet weight_scale must be scalar: {entry.identity}")
        scale = np.float32(_read_values(scale_source, 0, 1)[0])
        gamma = np.float32(1) / scale if entry.linear_class == "bitlinear" else scale
        inverse = np.float32(1) / gamma
    else:
        count = math.prod(entry.shape)
        total = np.float64(0)
        for start, size in _chunks(count, 16):
            values = _read_values(entry.source, start, size).astype(
                np.float32, copy=False
            )
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite BitNet latent weights: {entry.identity}")
            total += np.abs(values).sum(dtype=np.float64)
        if count == 0:
            raise ValueError("BitNet projections cannot be empty")
        mean = max(np.float32(total / count), np.float32(1e-5))
        inverse = np.float32(1) / mean
        gamma = np.float32(1) / inverse
        if entry.source.dtype == "BF16":
            gamma = np.float32(
                _codec._decode(
                    _codec._encode(np.array([gamma], dtype=np.float32), "bf16"), (1,)
                )[0]
            )
        elif entry.source.dtype == "F16":
            gamma = np.float32(np.float16(gamma))
    if not np.isfinite(inverse) or inverse <= 0 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"BitNet scale must be finite and positive: {entry.identity}")
    return inverse, gamma


def _gguf_sections(
    entry: _WeightEntry, start: int, count: int
) -> tuple[NDArray[np.uint8], ...]:
    group, width = _GGUF_BLOCKS[entry.source.dtype]
    if start % group or count % group:
        raise ValueError(f"GGUF import slices must align to groups of {group}")
    groups = count // group
    raw = _read_bytes(entry.source, start // group * width, groups * width)
    return _gguf_parts(entry.source, raw)


def _fp8_scales(entry: _WeightEntry, start: int, count: int) -> NDArray[np.float32]:
    scales = _read_values(entry.components[0], start, count).astype(
        np.float32, copy=False
    )
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError(f"FP8 scales must be finite and positive: {entry.identity}")
    return scales


def _effective(
    entry: _WeightEntry,
    start: int,
    count: int,
    scale: tuple[np.float32, np.float32] | None,
) -> NDArray[np.generic]:
    if entry.method == "native":
        return _read_values(entry.source, start, count)
    if entry.method == "gguf":
        values, scales, *extra = _gguf_sections(entry, start, count)
        if entry.dtype == "mxfp4":
            packed = _codec._pack(entry.dtype, values, scales)
            return _codec._decode(packed, (1, count)).reshape(-1)
        # Decode with unit scales so overrides retain the source scale precision.
        factors = _gguf_scales(entry.source, scales)
        units = _codec._bf16_bits(np.ones_like(factors))
        packed = _codec._pack(entry.dtype, values, units, *extra)
        codes = _codec._decode(packed, (len(factors), _codec._GROUP_SIZES[entry.dtype]))
        return (codes.astype(np.float32, copy=False) * factors).reshape(-1)
    if entry.method == "mlx_ternary":
        first, last = start // 128, (start + count + 127) // 128
        mlx_codes, mlx_scales = _mlx_ternary(entry, first, last - first)
        values = (mlx_codes.astype(np.float32) - 1) * mlx_scales[:, None]
        offset = start % 128
        return values.reshape(-1)[offset : offset + count]
    if entry.method == "fp8_e4m3":
        columns = entry.shape[1]
        groups = (columns + 127) // 128
        row, column = divmod(start, columns)
        values = _read_values(entry.source, start, count).astype(np.float32, copy=False)
        # Each contiguous read spans whole rows or one piece of a wide row.
        if count <= columns - column:
            first = (row // 128) * groups + column // 128
            scales = _fp8_scales(entry, first, (column % 128 + count + 127) // 128)
            values *= scales.repeat(128)[column % 128 : column % 128 + count]
        else:
            assert column == 0 and count % columns == 0
            height = count // columns
            bands = (row % 128 + height + 127) // 128
            grid = _fp8_scales(entry, row // 128 * groups, bands * groups)
            y = (np.arange(height) + row % 128) // 128
            x = np.arange(columns) // 128
            values.reshape(height, columns)[:] *= grid.reshape(bands, groups)[
                y[:, None], x
            ]
        return values
    if entry.method == "bitnet_absmean":
        assert scale is not None
        values = _read_values(entry.source, start, count).astype(np.float32, copy=False)
        return np.clip(np.rint(values * scale[0]), -1, 1) * scale[1]
    if entry.method == "bitnet_packed":
        assert scale is not None
        rows, columns = _matrix(entry.shape)
        result = np.empty(count, dtype=np.float32)
        quarter = rows // 4
        offset = 0
        while offset < count:
            row, column = divmod(start + offset, columns)
            length = min(count - offset, columns - column)
            packed = _read_values(
                entry.source, (row % quarter) * columns + column, length
            ).astype(np.uint8)
            codes = (packed >> ((row // quarter) * 2)) & 3
            if np.any(codes == 3):
                raise ValueError(f"invalid BitNet packed code 3: {entry.identity}")
            result[offset : offset + length] = (codes.astype(np.float32) - 1) * scale[1]
            offset += length
        return result
    if start % 32 or count % 32:
        raise ValueError("MXFP4 import slices must align to groups of 32")
    blocks, scales = entry.components
    group_start, groups = start // 32, count // 32
    packed = (
        _read_values(blocks, group_start * 16, groups * 16)
        .astype(np.uint8)
        .reshape(1, groups, 16)
    )
    exponents = (
        _read_values(scales, group_start, groups).astype(np.uint8).reshape(1, groups)
    )
    return _codec._decode(_codec._import_mxfp4(packed, exponents), (1, count)).reshape(
        -1
    )


def _mlx_ternary(
    entry: _WeightEntry, first: int, groups: int
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    packed = (
        _read_values(entry.source, first * 8, groups * 8)
        .astype(np.uint32)
        .reshape(groups, 8)
    )
    codes = (
        ((packed[..., None] >> (np.arange(16, dtype=np.uint32) * 2)) & 3)
        .astype(np.uint8)
        .reshape(groups, 128)
    )
    scales = _read_values(entry.components[0], first, groups).astype(np.float32)
    biases = _read_values(entry.components[1], first, groups).astype(np.float32)
    if (
        np.any(codes == 3)
        or not np.isfinite(scales).all()
        or np.any(scales < 0)
        or not np.array_equal(biases, -scales)
    ):
        raise ValueError(
            f"MLX weights must encode scaled ternary values: {entry.identity}"
        )
    return codes, scales


def _raw_chunks(source: _WeightSource, offset: int = 0) -> Iterator[tuple[int, bytes]]:
    width = (
        np.dtype(_SOURCE_DTYPES.get(source.dtype, "u1")).itemsize
        if source.big_endian
        else 1
    )
    for first, count in _chunks(source.size // width, width):
        start = first * width
        raw = _read_bytes(source, start, count * width)
        if width > 1:
            raw = (
                np.frombuffer(raw, dtype=_SOURCE_DTYPES[source.dtype])
                .byteswap()
                .tobytes()
            )
        yield offset + start, raw


def _tile_values(
    entry: _WeightEntry,
    row: int,
    height: int,
    column: int,
    width: int,
    scale: tuple[np.float32, np.float32] | None,
) -> NDArray[np.generic]:
    _, columns = _matrix(entry.shape)
    if width == columns or height == 1:
        return _effective(entry, row * columns + column, height * width, scale).reshape(
            height, width
        )
    tile = np.empty((height, width), dtype=np.float32)
    for i in range(height):
        tile[i] = _effective(entry, (row + i) * columns + column, width, scale)
    return tile


def _row_int8_chunks(
    entry: _WeightEntry, packing: str, scale: tuple[np.float32, np.float32] | None
) -> Iterator[tuple[int, bytes]]:
    rows, columns = _matrix(entry.shape)
    maximum = None
    for row, height, column, width in _tiles(entry, "row_int8", packing):
        if column == 0 and width < columns:
            # Every piece of a split row must use the same scale.
            maximum = np.full(height, 1e-5, dtype=np.float32)
            for start in range(0, columns, width):
                part = _tile_values(
                    entry, row, height, start, min(width, columns - start), scale
                )
                np.maximum(
                    maximum,
                    np.max(np.abs(part.astype(np.float32, copy=False)), axis=1),
                    out=maximum,
                )
            if not np.isfinite(maximum).all():
                raise ValueError("row_int8 quantization requires finite FP32 values")
        tile = _tile_values(entry, row, height, column, width, scale)
        encoded = (
            _codec._encode(tile, "row_int8")[0]
            if maximum is None
            else _codec._encode_row_int8(tile, maximum)[0]
        )
        if packing != "canonical":
            encoded = _repack_row_int8(encoded, (height, width), "canonical", packing)
        extent = height * width
        yield row * columns + height * column, encoded[:extent].tobytes()
        if column == 0:
            yield rows * columns + row * 2, encoded[extent:].tobytes()


def _fp8_chunks(
    entry: _WeightEntry, scale: tuple[np.float32, np.float32] | None
) -> Iterator[tuple[int, bytes]]:
    rows, columns = _matrix(entry.shape)
    groups = (columns + 127) // 128
    if entry.source.dtype == "F8_E4M3":
        yield from _raw_chunks(entry.source)
        for start, count in _chunks(((rows + 127) // 128) * groups, 4):
            # GGML stores unscaled codes, whereas safetensors and PT store a scale grid.
            values = (
                _fp8_scales(entry, start, count)
                if entry.method == "fp8_e4m3"
                else np.ones(count, dtype=np.float32)
            )
            yield rows * columns + start * 4, values.astype("<f4", copy=False).tobytes()
        return
    for row, height, column, width in _tiles(entry, "fp8_e4m3"):
        tile = _tile_values(entry, row, height, column, width, scale)
        encoded = _codec._encode(tile, "fp8_e4m3")[0]
        extent = height * width
        if width == columns:
            yield row * columns, encoded[:extent].tobytes()
        else:
            for i, codes in enumerate(encoded[:extent].reshape(height, width)):
                yield (row + i) * columns + column, codes.tobytes()
        yield (
            rows * columns + ((row // 128) * groups + column // 128) * 4,
            encoded[extent:].tobytes(),
        )


def _encoded_chunks(
    entry: _WeightEntry,
    target: DType,
    scales: dict[str, tuple[np.float32, np.float32]],
    packing: str = "canonical",
) -> Iterator[tuple[int, bytes]]:
    if entry.method == "raw":
        if target != entry.dtype or packing != "canonical":
            raise ValueError(
                f"raw weights cannot be converted or repacked: {entry.identity}"
            )
        yield from _raw_chunks(entry.source)
        return
    scale = None
    if entry.method in ("bitnet_absmean", "bitnet_packed"):
        if entry.identity not in scales:
            scales[entry.identity] = _bitnet_scale(entry)
        scale = scales[entry.identity]
    if (
        packing == "canonical"
        and target == "grp_ternary"
        and entry.method == "mlx_ternary"
    ):
        groups = math.prod(entry.shape) // 128
        for first, count in _chunks(groups, 128 * 8):
            codes, mlx_scales = _mlx_ternary(entry, first, count)
            yield first * 32, _codec._pack_ternary(codes).tobytes()
            yield (
                groups * 32 + first * 2,
                _codec._encode(mlx_scales, "bf16")[0].tobytes(),
            )
        return
    if packing != "canonical":
        _validate_packing(target, entry.shape, packing)
    if target == "fp8_e4m3":
        yield from _fp8_chunks(entry, scale)
        return
    if target == "row_int8":
        yield from _row_int8_chunks(entry, packing, scale)
        return
    sections = _codec._payload_sections(target, entry.shape)
    positions = []
    cursor = 0
    for _, size in sections:
        positions.append(cursor)
        cursor += size
    ends = [
        position + size for position, (_, size) in zip(positions, sections, strict=True)
    ]
    if entry.method == "native" and target == entry.dtype:
        yield from _raw_chunks(entry.source)
        return
    if entry.method == "mxfp4" and target == "mxfp4":
        for position, source in zip(positions, entry.components, strict=True):
            yield from _raw_chunks(source, position)
        return
    if entry.method == "gguf" and target == entry.dtype:
        _, columns = _matrix(entry.shape)
        for row, height, column, width in _tiles(entry, target):
            codes, factors, *extra = _gguf_sections(
                entry, row * columns + column, height * width
            )
            if target != "mxfp4":
                rounded = _codec._bf16_bits(_gguf_scales(entry.source, factors))
                if (
                    entry.source.dtype == "Q8_K"
                    and not np.isfinite(_codec._bf16_values(rounded)).all()
                ):
                    raise ValueError(f"GGUF scale overflows BF16: {entry.identity}")
                factors = rounded.view(np.uint8)
            for index, part in enumerate((codes, factors, *extra)):
                yield positions[index], part.tobytes()
                positions[index] += part.nbytes
        if positions != ends:
            raise RuntimeError(f"GGUF section lengths disagree: {entry.identity}")
        return
    gamma = scale[1] if target == "mat_ternary" and scale is not None else np.float32(0)
    if target == "mat_ternary" and scale is None:
        for row, height, column, width in _tiles(entry, target):
            scan = _tile_values(entry, row, height, column, width, scale).astype(
                np.float32, copy=False
            )
            if not np.isfinite(scan).all():
                raise ValueError("ternary quantization requires finite FP32 values")
            gamma = max(gamma, np.abs(scan).max())
    parts: tuple[NDArray[np.uint8], ...]
    for row, height, column, width in _tiles(entry, target):
        values = _tile_values(entry, row, height, column, width, scale)
        if target == "mat_ternary":
            normalized = (
                values.astype(np.float32, copy=False) / gamma
                if gamma
                else np.zeros(values.shape, dtype=np.float32)
            )
            quantized = np.clip(np.rint(normalized), -1, 1).astype(np.int8)
            encoded = _codec._import_mat_ternary(quantized, gamma)[0]
            parts = (encoded[:-4],)
        else:
            encoded = _codec._encode(values, target)[0]
            sizes = _codec._payload_sections(target, values.shape)
            splits = np.cumsum([size for _, size in sizes[:-1]])
            parts = tuple(np.split(encoded, splits))
        for index, part in enumerate(parts):
            yield positions[index], part.tobytes()
            positions[index] += part.nbytes
    if target == "mat_ternary":
        yield positions[1], np.array([gamma], dtype="<f4").tobytes()
        positions[1] += 4
    if positions != ends:
        raise RuntimeError(f"canonical section lengths disagree: {entry.identity}")


def _resolve_payloads(
    index: _WeightIndex,
    requests: Sequence[_WeightRequest] | None = None,
    *,
    metadata_only: bool = False,
) -> Iterator[_ResolvedWeight]:
    if requests is None:
        targets: dict[str, set[tuple[DType, str]]] = {}
        for binding in index.bindings.values():
            targets.setdefault(binding.logical, set()).add(
                (binding.dtype, binding.packing)
            )
        requests = [
            _WeightRequest(
                logical,
                dtype,
                packing,
                name=logical if len(dtypes) == 1 else f"{logical}@{dtype}@{packing}",
            )
            for logical, dtypes in targets.items()
            for dtype, packing in sorted(dtypes)
        ]
    fingerprints: dict[_WeightSource, _SourceProvenance] = {}
    scales: dict[str, tuple[np.float32, np.float32]] = {}
    for request in requests:
        entry = index.sources[request.logical]
        _validate_packing(request.dtype, entry.shape, request.packing)
        materialization = index.materializations.get(request.logical)
        if materialization is not None and (
            request.dtype != entry.dtype or request.packing != "canonical"
        ):
            raise ValueError("Materialize requires its original scalar representation")
        copies = (other for _, other in entry.tied_components)
        sources = tuple(
            dict.fromkeys(
                (entry.source, *entry.components, *entry.tied_sources, *copies)
            )
        )
        for source in sources:
            if source not in fingerprints:
                fingerprints[source] = _provenance(
                    source, metadata_only or materialization is not None
                )
        for tied in entry.tied_sources:
            if (
                not metadata_only
                and fingerprints[tied].sha256 != fingerprints[entry.source].sha256
            ):
                raise ValueError(
                    f"tied checkpoint weights have different values: {entry.identity}"
                )
        for component, other in entry.tied_components:
            if metadata_only or (
                component.dtype == other.dtype
                and fingerprints[component].sha256 == fingerprints[other].sha256
            ):
                continue
            count = math.prod(component.shape)
            for start, size in _chunks(count, 16):
                if not np.array_equal(
                    _read_values(component, start, size).astype(np.float32, copy=False),
                    _read_values(other, start, size).astype(np.float32, copy=False),
                ):
                    raise ValueError(
                        f"tied checkpoint components have different values: {component.tensor} and {other.tensor}"
                    )
        record = _WeightRecord(
            name=request.name or request.logical,
            logical=request.logical,
            dtype=request.dtype,
            shape=list(entry.shape),
            layout=request.packing,
            offset=0,
            size=sum(
                length
                for _, length in _codec._payload_sections(request.dtype, entry.shape)
            ),
            import_method=f"bitnet_packed:{entry.linear_class}"
            if entry.method == "bitnet_packed"
            else entry.method,
            provenance=[fingerprints[source] for source in sources],
        )
        yield _ResolvedWeight(
            entry.identity,
            record,
            sources if materialization is None else (),
            iter(())
            if metadata_only or materialization is not None
            else _encoded_chunks(entry, request.dtype, scales, request.packing),
            None if metadata_only else materialization,
        )
