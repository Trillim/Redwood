from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from ...rdl.core.core_dataclasses import Shape, _Region
from ...rdl.core.core_pydantic_models import (
    Weight,
    _CacheReadArgs,
    _ConstantArgs,
    _ConstructArgs,
    _IfArgs,
    _OutputArgs,
)
from ...rdl.core.graph import Graph
from ...rdl.core.operator import _Operator
from ...rdl.core.tensor import Tensor
from ..compiler_dataclasses import _DryRun
from ..dtype import _NATIVE_DTYPES, _bf16_bits
from ..weights.resolve import _LOGICAL_DTYPES
from ..weights.weights_dataclasses import (
    _SOURCE_DTYPES,
    _WeightBinding,
    _WeightEntry,
    _WeightIndex,
    _WeightSource,
)
from .optimize import _observable, _prune, _select_outputs
from .rewrite import _rebuild
from .walk import _walk


def _expression(value: Tensor, weights: _WeightIndex) -> tuple[Graph, _WeightIndex]:
    pending = [value]
    live: set[Tensor] = set()
    operators: dict[_Operator, _Operator] = {}
    nested: set[_Operator] = set()
    while pending:
        tensor = pending.pop()
        if tensor in live:
            continue
        live.add(tensor)
        op = tensor._producer
        if op is not None and isinstance(op.args, (_ConstructArgs, _IfArgs)):
            # A sibling result can depend on request data even when this one is constant.
            if isinstance(op.args, _IfArgs):
                pending.append(op.args.condition)
            index = op.outputs.index(tensor)
            pending.extend(body.outputs[index] for body in op.regions)
            if op not in operators:
                clone = copy(op)
                clone.regions = tuple(copy(body) for body in op.regions)
                clone.dependencies = ()
                operators[op] = clone
                for body in op.regions:
                    nested.update(body.operators)
        elif (
            op is None
            or _observable(op)
            or isinstance(op.args, _CacheReadArgs)
            or any(body.reads for body in op.regions)
        ):
            raise ValueError(
                "Materialize requires a constant expression independent of inputs, state and randomness"
            )
        elif op not in operators:
            operators[op] = op
            pending.extend(op.inputs)

    # Preserve the boundary for kernel matching, even when only some results survive.
    for original, clone in operators.items():
        if original is clone:
            continue
        _select_outputs(clone, live)
        for body in clone.regions:
            body.operators = tuple(
                operators[o] for o in body.operators if o in operators
            )
    roots = tuple(op for original, op in operators.items() if original not in nested)
    region = _Region((), (value,), roots, (), (), ())
    # Detach inputs too, since arguments from discarded branches may still point
    # into the request graph until rebuild refreshes captures.
    memo: dict[int, object] = {
        id(t): Tensor(shape=t.shape, dtype=t.dtype, _parameter=True)
        for _, op in _walk(region)
        for t in (*op.inputs, *op.outputs)
    }
    region = deepcopy(region, memo)
    output = _Operator(
        "output", _OutputArgs(x=region.outputs[0], name="value"), outputs=()
    )
    region.operators += (output,)
    graph = Graph()
    graph._region = region
    _rebuild(graph)
    inputs = _WeightIndex(sources=weights.sources)
    for tensor, binding in weights.bindings.items():
        clone = memo.get(id(tensor))
        if isinstance(clone, Tensor) and clone in graph._tensor_scopes:
            inputs.bindings[clone] = binding
    return graph, inputs


def _materialize(
    graph: Graph,
    weights: _WeightIndex,
    scratch: Path | None,
    compile_scalar: Callable[[Graph, _WeightIndex, Path | _DryRun], None],
) -> None:
    from ...runtime import Runtime

    prefix = "materialized"
    while prefix in weights.checkpoints:
        prefix += "x"
    assert graph._region is not None
    markers = [op for _, op in _walk(graph._region) if op.op == "materialize"]
    for i, marker in enumerate(markers):
        part, inputs = _expression(marker.inputs[0], weights)
        tensor = marker.outputs[0]
        dtype = tensor.dtype
        storage = next((k for k in _SOURCE_DTYPES if _LOGICAL_DTYPES[k] == dtype), None)
        if (
            dtype is None
            or (dtype not in _NATIVE_DTYPES and dtype != "bf16")
            or storage is None
            or tensor.shape is None
            or None in tensor.shape.dimensions
        ):
            raise ValueError(
                "Materialize requires a statically shaped, scalar-storage tensor"
            )
        shape = tuple(d for d in tensor.shape.dimensions if d is not None)
        path = (scratch or Path(prefix)) / str(i)
        size = math.prod(shape) * np.dtype(_SOURCE_DTYPES[storage]).itemsize
        modified = 0
        if scratch is None:
            compile_scalar(part, inputs, _DryRun())
        else:
            with tempfile.TemporaryDirectory(dir=scratch) as job:
                compile_scalar(part, inputs, Path(job))
                with Runtime(job, threads=1) as runtime:
                    result = runtime.run({})["value"]
                if dtype == "bf16":
                    result = _bf16_bits(result.astype(np.float32, copy=False)).reshape(
                        result.shape
                    )
                if result.shape != shape or result.dtype != np.dtype(
                    _SOURCE_DTYPES[storage]
                ):
                    raise ValueError("unexpected Materialize result shape or dtype")
                result.tofile(path)
                del result
                modified = path.stat().st_mtime_ns
        source = _WeightSource(
            prefix,
            str(i),
            path,
            storage,
            shape,
            0,
            size,
            size,
            modified,
            provenance_file="materialized",
        )
        name = f"{prefix}.{i}"
        entry = _WeightEntry(name, shape, dtype, source)
        weight = Weight(name, dtype=dtype)
        weight.shape = Shape(shape)
        marker.op = "constant"
        marker.args = _ConstantArgs(value=weight, dtype=dtype)
        marker.inputs = ()
        weights.sources[name] = entry
        weights.bindings[tensor] = _WeightBinding(name, entry, dtype)

    _prune(graph)
    weights.bindings = {
        t: b for t, b in weights.bindings.items() if t in graph._tensor_scopes
    }
