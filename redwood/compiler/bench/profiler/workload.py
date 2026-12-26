from __future__ import annotations

import inspect
import mmap
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from ....rdl import Construct, Gelu, Permute, Silu
from ....rdl.core import Graph, Input, Output, Tensor
from ...artifacts.expressions import _byte_size
from ...artifacts.parameters import _requirements
from ...compiler_pydantic_models import _CompileRequest
from ...dtype import _NATIVE_DTYPES
from ...kernels.kernel_dataclasses import _Kernel, _KernelBindingContext
from ...passes.infer import _infer
from ...passes.match import _binding, _match
from ...passes.optimize import _optimize
from ...passes.passes_dataclasses import _KernelMatch, _MatchingState
from ...passes.walk import _walk
from ...weights.packing import _repack_row_int8
from ...weights.weights_dataclasses import _WeightIndex
from ...weights.weights_pydantic_models import _WeightManifest
from ..bench_dataclasses import _BenchmarkInput, _Invocation, _TuningState
from ..benchmark import _MAX_BYTES
from ..tune import _invocation, _reference
from .analysis import _operations
from .profiler_dataclasses import _Environment, _Workload
from .profiler_pydantic_models import _Input


def _cases(
    arguments: list[str], sweep: str | None, cases: tuple[str, ...] = ()
) -> list[dict[str, _Input]]:
    axis, points = "", [1]
    if sweep is not None:
        axis, _, values = sweep.partition("=")
        if not axis.isidentifier() or not values:
            raise ValueError("expected --sweep M=1,16,128")
        points = [int(item) for item in values.split(",")]
    bindings: list[dict[str, int]] = []
    for case in cases:
        sizes: dict[str, int] = {}
        for pair in case.split(","):
            name, _, size = pair.partition("=")
            if not name.isidentifier() or name in sizes or name == axis or not size:
                raise ValueError(f"expected unique --case dimensions, got {pair!r}")
            sizes[name] = int(size)
        bindings.append(sizes)
    result = []
    for sizes in bindings or [{}]:
        for point in points:
            if axis:
                sizes[axis] = point
            result.append(_inputs(arguments, sizes))
    return result


def _inputs(arguments: list[str], sizes: dict[str, int]) -> dict[str, _Input]:
    inputs: dict[str, _Input] = {}
    unused = set(sizes)
    for spec in arguments:
        name, _, value = spec.partition("=")
        dims, _, dtype = value.partition(":")
        if not name.isidentifier() or name in inputs or not dims:
            raise ValueError(f"expected a unique name=2x128:fp32, got {spec!r}")
        dimensions = [] if dims == "scalar" else dims.split("x")
        unused.difference_update(dimensions)
        for dim in dimensions:
            if dim.isidentifier() and dim not in sizes:
                raise ValueError(f"missing value for dimension {dim} in {spec}")
        shape = tuple(sizes[d] if d in sizes else int(d) for d in dimensions)
        inputs[name] = _Input.model_validate({"shape": shape, "dtype": dtype or "fp32"})
    if unused:
        raise ValueError(f"unused dimensions: {', '.join(sorted(unused))}")
    return inputs


def _workload(
    env: _Environment,
    kernel: _Kernel,
    inputs: dict[str, _Input],
    attrs: dict[str, JsonValue],
    threads: int,
    seed: int,
    *,
    check: bool,
    against: str | None = None,
    references: tuple[_Kernel, ...] = (),
    baselines: tuple[_Kernel, ...] = (),
    random_bits: tuple[str, ...] = (),
    ranges: tuple[str, ...] = (),
    arrays: tuple[str, ...] = (),
    permutations: tuple[str, ...] = (),
) -> _Workload:
    if kernel.capabilities & ~env.features[kernel.backend]:
        raise ValueError(f"{kernel.name} needs unavailable hardware or libraries")
    if inputs.keys() & attrs.keys():
        raise ValueError("attributes cannot replace tensor inputs")
    # Packed fixtures come straight from random bytes, bypassing float samples.
    preparation_bytes = sum(
        3 * _byte_size(spec.dtype, spec.shape)
        if name in random_bits and spec.dtype.startswith("uint")
        else 12 * prod(spec.shape)
        for name, spec in inputs.items()
    )
    if preparation_bytes > _MAX_BYTES:
        raise ValueError("input preparation exceeds benchmark memory budget")
    with Graph() as graph:
        storage = {
            name: Input(name=name, shape=item.shape, dtype=item.dtype)
            for name, item in inputs.items()
        }
        tensors = storage.copy()
        for spec in permutations:
            name, _, order = spec.partition("=")
            if name not in storage or tensors[name] is not storage[name]:
                raise ValueError(f"expected a distinct --permute input, got {name!r}")
            axes = tuple(int(axis) for axis in order.split(","))
            if sorted(axes) != list(range(len(inputs[name].shape))):
                raise ValueError(f"--permute needs every axis once, got {spec!r}")
            if name in kernel.packings:
                raise ValueError(f"cannot permute packed input {name!r}")
            tensors[name] = Permute(storage[name], axes)
        kwargs: dict[str, object] = {
            name: tuple(value) if isinstance(value, list) else value
            for name, value in attrs.items()
        }
        if "activation" in attrs:
            activation = attrs["activation"]
            if activation not in ("Silu", "Gelu"):
                raise ValueError("activation must be Silu or Gelu")
            kwargs["activation"] = Silu if activation == "Silu" else Gelu
        signature = inspect.signature(kernel.pattern)
        bound = signature.bind(**tensors, **kwargs)
        bound.apply_defaults()
        # Preserve explicit attributes for matching even when they become literals in the body.
        pattern = Construct(kernel.pattern) if attrs else kernel.pattern
        outputs = pattern(**bound.arguments)
        for i, tensor in enumerate(outputs):
            Output(tensor, name=f"output_{i}")
    assert graph._region is not None
    if graph._caches:
        raise ValueError("stateful patterns require a model session")
    inference = _infer(graph)
    operations = _operations(graph._region, inference)
    if (check or against) and _optimize(graph, inference):
        inference = _infer(graph)
        outputs = tuple(graph._outputs[f"output_{i}"] for i in range(len(outputs)))
    state = _MatchingState(inference)
    bindings = {key: _binding(value, state) for key, value in tensors.items()}
    context = _KernelBindingContext(
        bindings, tuple(_binding(t, state) for t in outputs), bound.arguments
    )
    parameters = kernel.bind(context)
    spans = _requirements(kernel.parameter_schema, parameters)
    physical = kernel.physical_inputs
    if physical is None:
        physical = tuple(name for name in bound.arguments if name in tensors)
    if (
        not outputs
        or len(physical) != len(spans.inputs)
        or len(outputs) != len(spans.outputs)
    ):
        raise ValueError("pattern does not match native buffer counts")
    anchor = outputs[0]._producer
    if anchor is None:
        raise ValueError("pattern has no computation")
    target = _KernelMatch(
        kernel,
        anchor,
        frozenset(op for _, op in _walk(graph._region)),
        tensors,
        tuple(tensors[name] for name in physical),
        outputs,
        parameters,
    )
    reference = baseline = None
    if check or against:
        if check and not references:
            references = tuple(
                k
                for k in env.stock
                if k.backend == "scalar"
                and k.library.name == "kernels.so"
                and (k.library, k.name) != (kernel.library, kernel.name)
            )
        if against and not baselines:
            baselines = tuple(
                k
                for k in env.stock
                if k.name == against and k.backend == kernel.backend
            )
        matches = _match(graph, references + baselines, inference, algebraic=False)
        full = tuple(
            m
            for group in matches.candidates.values()
            for m in group
            if m.outputs == outputs
        )

        def rejected(kernels: tuple[_Kernel, ...]) -> str:
            names = {kernel.name for kernel in kernels}
            reasons = sorted(
                {
                    f"{name}: {reason}"
                    for errors in matches.rejections.values()
                    for name, reason in errors.items()
                    if name in names
                }
            )
            return " (" + ", ".join(reasons[:3]) + ")" if reasons else ""

        if check:
            reference = _reference(
                target,
                tuple(m for m in full if any(m.kernel is k for k in references)),
            )
            if reference is None:
                raise ValueError(
                    "no matching scalar reference, pass --reference SCALAR.c or use --no-check for exploratory timings"
                    + rejected(references)
                )
        if against:
            baseline = next(
                (
                    m
                    for m in full
                    if any(m.kernel is k for k in baselines)
                    and set(m.inputs) == set(target.inputs)
                ),
                None,
            )
            if baseline is None:
                raise ValueError(
                    f"{against} does not match the full workload and inputs"
                    + rejected(baselines)
                )
    fixtures: dict[tuple[Tensor, str], bytes | _BenchmarkInput] = {}
    # Reuse the compiler's synthetic fixtures with an empty weight index.
    source = Path(inspect.getfile(kernel.pattern))
    request = (
        _CompileRequest(rdl_path=source, backend=kernel.backend)
        if kernel.backend == "metal"
        else _CompileRequest(rdl_path=source, backend=kernel.backend, threads=threads)
    )
    fixture = _TuningState(
        inference,
        _WeightIndex(),
        _WeightManifest(data_start=8, entries={}),
        kernel.library.parent,
        request,
        np.random.default_rng(seed),
    )

    # Preseed explicit inputs so every implementation sees the same physical data.
    for name in random_bits:
        if name not in inputs or not inputs[name].dtype.startswith("uint"):
            raise ValueError(f"--random-bits requires an unsigned input, got {name!r}")
        spec = inputs[name]
        size = _byte_size(spec.dtype, spec.shape)
        fixtures[storage[name], "canonical"] = fixture.rng.bytes(size)
    for item in ranges:
        name, _, bounds = item.partition("=")
        low, _, high = bounds.partition(":")
        if (
            not low
            or not high
            or name not in inputs
            or not inputs[name].dtype.startswith(("int", "uint"))
        ):
            raise ValueError(
                f"--range requires NAME=LOW:HIGH for an integer input, got {item!r}"
            )
        key = (storage[name], "canonical")
        if key in fixtures:
            raise ValueError(f"multiple fixtures for {name!r}")
        spec = inputs[name]
        fixtures[key] = fixture.rng.integers(
            int(low), int(high), size=spec.shape, dtype=np.dtype(spec.dtype)
        ).tobytes()

    for item in arrays:
        name, _, path = item.partition("=")
        if name not in inputs or not path.endswith(".npy"):
            raise ValueError(f"--fixture requires NAME=PATH.npy, got {item!r}")
        key = (storage[name], "canonical")
        if key in fixtures:
            raise ValueError(f"multiple fixtures for {name!r}")
        spec = inputs[name]
        expected = _NATIVE_DTYPES.get("uint16" if spec.dtype == "bf16" else spec.dtype)
        if expected is None:
            raise ValueError(f"unsupported fixture dtype {spec.dtype}")
        with Path(path).expanduser().open("rb") as stream:
            array = np.lib.format.read_array(stream, allow_pickle=False)
        if array.shape != spec.shape or array.dtype != expected:
            raise ValueError(
                f"{name} requires {spec.shape} {expected}, got {array.shape} {array.dtype}"
            )
        fixtures[key] = array.tobytes()

    def prepare(match: _KernelMatch) -> _Invocation:
        schema = match.kernel.parameter_schema
        alignment = mmap.PAGESIZE if match.kernel.backend == "metal" else 64
        if (
            max(
                schema.scratch_alignment,
                *schema.input_alignments,
                *schema.output_alignments,
            )
            > alignment
        ):
            raise ValueError(f"kernel requires more than {alignment}-byte alignment")
        invocation, _ = _invocation(match, 1, fixture, fixtures)
        if match is target:
            for output, span in zip(invocation.outputs, spans.outputs, strict=True):
                if span != _byte_size(output.dtype, output.shape):
                    raise ValueError(
                        "output span does not match inferred tensor storage"
                    )
        return invocation

    actual = prepare(target)
    if kernel.packings:
        payloads = list(actual.inputs)
        for i, name in enumerate(physical):
            packing = kernel.packings.get(name, "canonical")
            if packing == "canonical":
                continue
            payload = payloads[i]
            if not isinstance(payload, bytes) or inputs[name].dtype != "row_int8":
                raise ValueError(f"unsupported fixture for {packing}")
            payloads[i] = _repack_row_int8(
                np.frombuffer(payload, dtype=np.uint8),
                inputs[name].shape,
                "canonical",
                packing,
            ).tobytes()
        actual = replace(actual, inputs=tuple(payloads))
    # Some patterns reuse an input pointer for an unused optional operand.
    sizes: dict[str, int] = {}
    for name, size in zip(physical, spans.inputs, strict=True):
        sizes[name] = max(sizes.get(name, 0), size)
    return _Workload(
        actual,
        prepare(reference) if reference else None,
        prepare(baseline) if baseline else None,
        operations,
        sum(sizes.values()),
        sum(spans.outputs),
        spans.scratch,
    )
