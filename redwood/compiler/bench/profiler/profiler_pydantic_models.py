from __future__ import annotations

from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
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


def _new_file(value: str) -> str:
    path = Path(value).expanduser()
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise ValueError(f"expected a new file in an existing directory: {path}")
    return value


_NewFile = Annotated[str, AfterValidator(_new_file)]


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
    cases: tuple[str, ...] = ()
    against: str | None
    reference: str | None
    random_bits: tuple[str, ...]
    ranges: tuple[str, ...]
    fixtures: tuple[str, ...] = ()
    permutations: tuple[str, ...] = ()
    parity: str | None = None
    threads: int | None = Field(ge=1, le=1024)
    seed: int = Field(ge=0)
    batch: int | None = Field(default=None, ge=1, le=1024)
    warmup: int = Field(ge=0, le=10000)
    samples: int = Field(ge=1, le=100000)
    timeout: _Positive
    flops: int | None = Field(gt=0, le=2**63 - 1)
    traffic: int | None = Field(gt=0, le=2**63 - 1)
    bandwidth: _Positive | None
    peak: _Positive | None
    no_roof: bool
    no_check: bool
    profile: bool
    trace: _NewFile | None
    output: _NewFile | None

    @model_validator(mode="after")
    def _options(self) -> Self:
        if self.target in ("list", "calibrate") and (
            self.reference
            or self.against
            or self.random_bits
            or self.ranges
            or self.fixtures
            or self.permutations
        ):
            raise ValueError("comparison and fixture options require a kernel")
        if self.reference:
            if self.no_check or self.parity:
                raise ValueError(
                    "--reference requires scalar checks and cannot be combined with --parity"
                )
            if not self.reference.endswith(".c"):
                raise ValueError("--reference requires a scalar C source file")
        if len(set(self.random_bits)) != len(self.random_bits):
            raise ValueError("duplicate --random-bits input")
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
        if self.target in ("list", "calibrate") and (self.sweep or self.cases):
            raise ValueError("--case and --sweep require a kernel")
        multiple = self.sweep is not None or len(self.cases) > 1
        if self.trace and multiple:
            raise ValueError("capture a trace for one shape at a time")
        if (self.flops or self.traffic) and multiple:
            raise ValueError("--flops and --bytes require a single shape")
        if self.no_roof and (self.peak or self.bandwidth):
            raise ValueError("roof overrides cannot be used with --no-roof")
        if (
            self.output
            and self.trace
            and Path(self.output).expanduser().resolve()
            == Path(self.trace).expanduser().resolve()
        ):
            raise ValueError("trace and report paths must differ")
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
    output: _NewFile | None
    replace: tuple[FilePath, ...] = ()
    probe_metal_weights: bool = False
    stream: bool = False
    token_input: str | None = Field(default=None, min_length=1)
    token_axis: int = Field(default=0, ge=0)
    timing_only: bool
    profile_steps: tuple[int, ...] | None
    save_outputs: Path | None
    plan: FilePath | None = None
    split_generation: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _indices(self) -> Self:
        if self.timing_only and (self.plan or self.split_generation):
            raise ValueError("--plan and --split-generation require profiling")
        if self.split_generation:
            if not self.stream:
                raise ValueError("--split-generation requires --stream")
            if self.profile_steps is not None and len(self.profile_steps) != 1:
                raise ValueError("--split-generation profiles one step")
            if self.profile_steps is None:
                self.profile_steps = (len(self.inputs) - 1,)
        if self.token_axis and self.token_input is None:
            raise ValueError("--token-axis requires --token-input")
        if self.profile_steps is not None and any(
            i < 0 or i >= len(self.inputs) for i in self.profile_steps
        ):
            raise ValueError(
                f"--profile-steps must be between 0 and {len(self.inputs) - 1}"
            )
        if (
            self.save_outputs
            and self.output
            and self.save_outputs.expanduser().resolve()
            == Path(self.output).expanduser().resolve()
        ):
            raise ValueError("output file and saved tensor directory must differ")
        return self


class _CopyStats(BaseModel):
    ns: int
    count: int
    bytes: int


class _RunStats(BaseModel):
    instruction_ns: dict[str, tuple[int, int]] = Field(default_factory=dict)
    copy_by_cache: dict[str, _CopyStats] = Field(default_factory=dict)
    execute_ns: int
    host_copy_bytes: int
    host_copy_ns: int = 0
    sample_count: int
    first_sample_ns: int | None = None
    decode_ns: int | None = None
    native_by_kernel: dict[str, tuple[int, int]] = Field(default_factory=dict)


class _SiteMap(BaseModel):
    program_id: str
    call_constructs: list[str]
