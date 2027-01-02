from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue

from ...rdl.core.types import DType

if TYPE_CHECKING:
    from ...rdl.core.tensor import Tensor
    from .weights_pydantic_models import _WeightRecord

_ScalarDType = Literal[
    "BOOL",
    "I8",
    "U8",
    "I16",
    "U16",
    "I32",
    "U32",
    "I64",
    "U64",
    "F16",
    "BF16",
    "F32",
    "F8_E4M3",
]
_SourceDType = (
    _ScalarDType
    | Literal[
        "Q1_0",
        "Q4_0",
        "Q5_0",
        "Q6_K",
        "Q8_0",
        "Q8_1",
        "Q8_K",
        "MXFP4",
        "TQ1_0",
        "TQ2_0",
        "PTQ1_0",
    ]
)
_SOURCE_DTYPES: dict[_SourceDType, str] = {
    "BOOL": "?",
    "I8": "i1",
    "U8": "u1",
    "I16": "<i2",
    "U16": "<u2",
    "I32": "<i4",
    "U32": "<u4",
    "I64": "<i8",
    "U64": "<u8",
    "F16": "<f2",
    "BF16": "<u2",
    "F32": "<f4",
    "F8_E4M3": "u1",
}
_ImportMethod = Literal[
    "gguf",
    "native",
    "raw",
    "bitnet_absmean",
    "bitnet_packed",
    "mxfp4",
    "fp8_e4m3",
    "mlx_ternary",
]


@dataclass(frozen=True, slots=True)
class _TorchGlobal:
    name: str


@dataclass(frozen=True, slots=True)
class _WeightSource:
    checkpoint: str
    tensor: str
    path: Path
    dtype: _SourceDType
    shape: tuple[int, ...]
    offset: int
    size: int
    file_size: int
    modified_ns: int
    big_endian: bool = False
    strides: tuple[int, ...] | None = None
    provenance_file: str | None = None


@dataclass(slots=True)
class _Checkpoint:
    name: str
    config: dict[str, JsonValue]
    tensors: dict[str, _WeightSource]
    metadata: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    gguf: bool = False


@dataclass(frozen=True, slots=True)
class _WeightEntry:
    identity: str
    shape: tuple[int, ...]
    dtype: DType
    source: _WeightSource
    method: _ImportMethod = "native"
    components: tuple[_WeightSource, ...] = ()
    aliases: tuple[str, ...] = ()
    tied_sources: tuple[_WeightSource, ...] = ()
    linear_class: str = ""
    tied_components: tuple[tuple[_WeightSource, _WeightSource], ...] = ()


@dataclass(frozen=True, slots=True)
class _WeightBinding:
    logical: str
    source: _WeightEntry
    dtype: DType
    packing: str = "canonical"


@dataclass(slots=True)
class _Materialization:
    value: Callable[[], memoryview] | memoryview | None
    consumers: int = 0

    def take(self) -> memoryview:
        if self.value is None or self.consumers == 0:
            raise RuntimeError("materialized weight has no remaining consumers")
        result = self.value() if callable(self.value) else self.value
        self.consumers -= 1
        # Release the scalar graph on first use and the result on last use.
        self.value = result if self.consumers else None
        return result


@dataclass(slots=True)
class _WeightIndex:
    sources: dict[str, _WeightEntry] = field(default_factory=dict)
    bindings: dict[Tensor, _WeightBinding] = field(default_factory=dict)
    checkpoints: dict[str, _Checkpoint] = field(default_factory=dict)
    materializations: dict[str, _Materialization] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _WeightRequest:
    logical: str
    dtype: DType
    packing: str = "canonical"
    name: str | None = None


@dataclass(frozen=True, slots=True)
class _ResolvedWeight:
    identity: str
    record: _WeightRecord
    sources: tuple[_WeightSource, ...]
    chunks: Iterator[tuple[int, bytes]]
    materialization: _Materialization | None = None
