from __future__ import annotations

from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    DirectoryPath,
    Field,
    FilePath,
    JsonValue,
    model_validator,
)

from ....rdl.core.types import DType
from ...kernels.kernel_dataclasses import _Backend

_Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class _Input(BaseModel):
    shape: tuple[Annotated[int, Field(ge=1, le=2**31 - 1)], ...] = Field(max_length=32)
    dtype: DType = "fp32"


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    target: str
    arguments: list[str]
    backend: _Backend
    variant: int = Field(ge=0)
    attrs: dict[str, JsonValue]
    sweep: str | None
    against: str | None
    parity: str | None = None
    threads: int | None = Field(ge=1, le=1024)
    seed: int = Field(ge=0)
    batch: int | None = Field(default=None, ge=1, le=1024)
    warmup: int = Field(ge=0, le=10000)
    samples: int = Field(ge=1, le=100000)
    timeout: _Positive
    flops: int | None = Field(gt=0, le=2**63 - 1)
    bandwidth: _Positive | None
    peak: _Positive | None
    no_roof: bool
    no_check: bool
    profile: bool
    trace: str | None
    html: str | None
    json_output: bool

    @model_validator(mode="after")
    def _options(self) -> Self:
        if self.parity is not None:
            if self.no_check or self.against:
                raise ValueError(
                    "--parity replaces --against and cannot be used with --no-check"
                )
            if not (self.target.endswith(".c") and self.parity.endswith(".c")):
                raise ValueError("--parity requires two C source files")
        if self.backend == "metal" and self.threads is not None:
            raise ValueError("Metal manages its own threads")
        if (self.profile or self.trace) and not self.target.endswith(".c"):
            raise ValueError("profiling requires a .c source")
        if self.trace and self.sweep:
            raise ValueError("capture a trace for one shape at a time")
        if self.flops and self.sweep:
            raise ValueError("a fixed FLOP count requires a single shape")
        if self.no_roof and (self.peak or self.bandwidth):
            raise ValueError("roof overrides cannot be used with --no-roof")
        if self.html and self.target in ("list", "calibrate"):
            raise ValueError("HTML reports require a kernel workload")
        if self.target == "list":
            if len(self.arguments) > 1:
                raise ValueError("list accepts at most one substring")
        elif self.target == "calibrate" and (self.arguments or self.no_roof):
            raise ValueError("calibrate takes no inputs and needs a roof")
        return self


class _ModelRequest(BaseModel):
    directory: DirectoryPath
    inputs: list[FilePath] = Field(min_length=1)
    threads: int | None = Field(ge=1, le=65536)
    json_output: bool


class _RunStats(BaseModel):
    execute_ns: int
    sample_count: int
    first_sample_ns: int | None = None
    decode_ns: int | None = None
    native_by_kernel: dict[str, tuple[int, int]] = Field(default_factory=dict)
