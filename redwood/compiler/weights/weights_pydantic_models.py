from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ...rdl.core.types import DType
from .weights_dataclasses import _ScalarDType, _SourceDType

_Nonnegative = Annotated[int, Field(ge=0, strict=True)]


class _TensorHeader(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    dtype: _ScalarDType
    shape: list[_Nonnegative]
    data_offsets: list[_Nonnegative] = Field(min_length=2, max_length=2)


class _TorchStorage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    key: str = Field(min_length=1, pattern=r"^[^/\\]+$")
    device: str = Field(min_length=1)
    dtype: _ScalarDType | None
    count: _Nonnegative
    view: tuple[str, _Nonnegative, _Nonnegative] | None = None


class _TorchTensor(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    storage: _TorchStorage
    offset: _Nonnegative
    shape: tuple[_Nonnegative, ...]
    stride: tuple[_Nonnegative, ...]
    dtype: _ScalarDType


class _CheckpointIndex(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, frozen=True)
    weight_map: dict[str, str] = Field(min_length=1)


class _GGUFMetadata(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    alignment: int = Field(32, alias="general.alignment", gt=0, multiple_of=8)
    quantization_version: int | None = Field(None, alias="general.quantization_version")
    split_no: _Nonnegative | None = Field(None, alias="split.no")
    split_count: _Nonnegative = Field(1, alias="split.count", le=65535)
    tensor_count: _Nonnegative | None = Field(None, alias="split.tensors.count")


class _GGUFTokenizer(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    model: Literal["gpt2"] = Field(alias="tokenizer.ggml.model")
    pre: Literal["qwen35"] = Field(alias="tokenizer.ggml.pre")
    tokens: list[str] = Field(alias="tokenizer.ggml.tokens")
    types: list[int] = Field(alias="tokenizer.ggml.token_type")
    merges: list[str] = Field(alias="tokenizer.ggml.merges")
    eos: _Nonnegative = Field(alias="tokenizer.ggml.eos_token_id")
    pad: _Nonnegative = Field(alias="tokenizer.ggml.padding_token_id")
    chat_template: str | None = Field(None, alias="tokenizer.chat_template")


class _QuantizationConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, frozen=True)
    quant_method: Literal["", "bitnet", "fp8", "mxfp4", "mlx"] = ""
    quantization_mode: str = ""
    linear_class: str = ""
    bits: _Nonnegative = 0
    group_size: _Nonnegative = 0
    mode: str = ""
    weight_block_size: list[_Nonnegative] | None = Field(
        default=None, min_length=2, max_length=2
    )


class _CheckpointConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, frozen=True)
    model_type: str = ""
    architectures: list[str] = Field(default_factory=list)
    tie_word_embeddings: bool = False
    quantization_config: _QuantizationConfig | None = None
    quantization: _QuantizationConfig | None = None


class _SourceProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    checkpoint: str
    tensor: str
    file: str
    dtype: _SourceDType
    shape: list[int]
    offset: int = Field(ge=0)
    size: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)


class _WeightRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1)
    logical: str = Field(min_length=1)
    dtype: DType
    shape: list[_Nonnegative]
    layout: str = "canonical"
    offset: int = Field(ge=0)
    size: int = Field(ge=0)
    aliases: list[str] = Field(default_factory=list)
    import_method: str
    provenance: list[_SourceProvenance]


class _WeightManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    format: Literal["redwood.weights"] = "redwood.weights"
    version: Literal[1] = 1
    endian: Literal["little"] = "little"
    data_start: int = Field(ge=8)
    entries: dict[str, _WeightRecord]

    @property
    def payload_size(self) -> int:
        return max(
            (entry.offset + entry.size for entry in self.entries.values()), default=0
        )
