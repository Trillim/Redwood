from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pydantic import JsonValue

from ...kernels.kernel_dataclasses import _Backend, _Kernel
from ..bench_dataclasses import _ConcreteParameter, _Invocation


@dataclass(frozen=True, slots=True)
class _Environment:
    harness: dict[_Backend, Path]
    features: dict[_Backend, int]
    stock: tuple[_Kernel, ...]


@dataclass(frozen=True, slots=True)
class _Workload:
    target: _Invocation
    reference: _Invocation | None
    baseline: _Invocation | None
    operations: dict[str, int]
    input_bytes: int
    output_bytes: int
    scratch_bytes: int


@dataclass(frozen=True, slots=True)
class _Roof:
    bandwidth_gbs: float
    peak_gflops: float
    bandwidth_source: str
    peak_source: str


@dataclass(frozen=True, slots=True)
class _Measurement:
    kernel: str
    parameters: dict[str, _ConcreteParameter]
    calls_per_sample: int
    samples_us: list[float]
    timing: dict[str, float]
    correct: bool | None
    max_error: float | None


@dataclass(frozen=True, slots=True)
class _Profile:
    instrumented_us: float
    spans: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class _Result:
    inputs: dict[str, str]
    outputs: list[str]
    operations: dict[str, int]
    input_bytes: int
    output_bytes: int
    scratch_bytes: int
    reference: str | None
    target: _Measurement
    baseline: _Measurement | None
    speedup: float | None
    rates: dict[str, float | str]
    profile: _Profile | None


@dataclass(frozen=True, slots=True)
class _Hardware:
    device: str
    platform: str
    logical_cpus: int | None
    backend: _Backend
    threads: int | None
    features: list[str]


@dataclass(slots=True)
class _Report:
    version: str
    hardware: _Hardware
    request: dict[str, object]
    kernels: dict[str, list[str]] = field(default_factory=dict)
    roof: _Roof | None = None
    results: list[_Result] = field(default_factory=list)
    geomean_speedup: float | None = None


@dataclass(frozen=True, slots=True)
class _KernelTime:
    kernel: str
    calls: int
    total_us: float
    mean_us: float
    native_pct: float
    native_savings_pct_at_2x: float


@dataclass(frozen=True, slots=True)
class _InstructionTime:
    count: int
    total_us: float


@dataclass(frozen=True, slots=True)
class _CacheCopy:
    count: int
    bytes: int
    total_us: float


@dataclass(frozen=True, slots=True)
class _MetalWeights:
    control_ms: float
    map_ms: float
    bind_ms: float
    first_ms: float
    repeat_ms: float
    private_control_ms: float
    private_map_ms: float
    private_bind_ms: float
    private_first_ms: float
    private_repeat_ms: float


@dataclass(slots=True)
class _Step:
    inputs: str
    input_shapes: dict[str, tuple[int, ...]]
    wall_ms: float
    execute_ms: float
    sample_count: int
    first_sample_ms: float | None
    decode_per_second: float | None
    outputs: dict[str, str]
    host_copy_bytes: int
    streamed_tokens: int | None = None
    first_token_ms: float | None = None
    decode_tokens_per_second: float | None = None
    prompt_tokens_per_second: float | None = None
    input_tokens_seen: int | None = None
    input_tokens_per_second: float | None = None
    profiled_execute_ms: float | None = None
    profiling_slowdown_x: float | None = None
    native_calls: int | None = None
    profiled_native_us: float | None = None
    profiled_non_kernel_us: float | None = None
    instructions: dict[str, _InstructionTime] = field(default_factory=dict)
    profiled_host_copy_us: float | None = None
    profiled_outputs_match: bool | None = None
    cache_copies: dict[str, _CacheCopy] = field(default_factory=dict)
    metal_sync_sites: dict[str, int] | None = None
    compared_step: int | None = None
    wall_delta_ms: float | None = None
    kernel_call_deltas: dict[str, int] = field(default_factory=dict)
    kernel_time_deltas_us: dict[str, float] = field(default_factory=dict)
    kernels: list[_KernelTime] = field(default_factory=list)
    constructs: dict[str, _RegionTime] = field(default_factory=dict)
    prefill_profile: _Phase | None = None
    decode_delta: _Phase | None = None


@dataclass(frozen=True, slots=True)
class _ModelReport:
    version: str
    directory: str
    backend: _Backend
    threads: int | None
    arena_bytes: int
    cache_bytes: int
    weights_file_bytes: int
    constants_file_bytes: int
    runtime_open_ms: float
    device: str
    largest_weight_bytes: dict[str, int]
    caches: dict[str, dict[str, JsonValue]]
    metal_weights_probe: _MetalWeights | None
    steps: list[_Step]
    scalar_argument_sites: dict[str, int]
    replacements: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class _ConstructPlan:
    instances: int = 0
    call_sites: int = 0
    kernels: dict[str, int] = field(default_factory=dict)
    max_read_bytes: int = 0
    max_write_bytes: int = 0
    largest_output_bytes: int = 0
    largest_output_shape: list[int] = field(default_factory=list)
    largest_output_kernel: str = ""
    max_scratch_bytes: int = 0


@dataclass(slots=True)
class _CallTime:
    calls: int = 0
    total_us: float = 0


@dataclass(slots=True)
class _RegionTime(_CallTime):
    kernels: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class _Phase:
    tokens: int | None
    kernels: dict[str, _CallTime]
    constructs: dict[str, _RegionTime]
