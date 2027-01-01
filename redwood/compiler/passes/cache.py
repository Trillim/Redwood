from __future__ import annotations

from collections import ChainMap
from dataclasses import replace
from math import gcd

from ...rdl.core.core_dataclasses import _Region
from ...rdl.core.core_pydantic_models import (
    _BroadcastArgs,
    _CacheAssignArgs,
    _CacheReadArgs,
    _ConstructArgs,
    _PermuteArgs,
    _ReshapeArgs,
)
from ...rdl.core.graph import Graph
from ...rdl.core.operator import _Operator
from ...rdl.core.tensor import Tensor
from ..artifacts.artifact_dataclasses import _Buffer, _Layout
from ..artifacts.expressions import _byte_size
from ..artifacts.parameters import _bind_call, _can_alias
from ..compiler_dataclasses import _ShapeExpression
from ..dtype import _QUANTIZED_DTYPES
from ..kernels.bindings import (
    _broadcast_strides,
    _contiguous_strides,
    _product,
    _reshape_strides,
)
from .infer import _constant_expression, _expression
from .passes_dataclasses import _KernelMatch
from .walk import _walk


def _fits_cache(source: _Buffer, capacity: tuple[int, ...], axis: int | None) -> bool:
    if any(
        size > limit for size, limit in zip(source.maximum_shape, capacity, strict=True)
    ):
        return False
    # Only a nonempty, shorter cache axis can change the row spacing.
    shape = list(source.shape)
    if axis is not None and max(1, shape[axis].minimum or 0) < capacity[axis]:
        shape[axis] = _constant_expression(capacity[axis])
    strides = _contiguous_strides(tuple(shape))
    return all(
        size <= 1 or actual == expected
        for size, actual, expected in zip(
            source.maximum_shape, source.strides, strides, strict=True
        )
    )


def _bind_caches(
    graph: Graph, layout: _Layout, writers: dict[Tensor, _KernelMatch]
) -> None:
    """Use persistent storage directly only when snapshot and alias safety are proved."""
    if graph._region is None:
        raise ValueError("graph is not complete")
    regions = {operator: region for region, operator in _walk(graph._region)}
    operators = [operator for operator in regions if operator in layout.positions]
    writes: dict[str, list[_Operator]] = {}
    for operator in operators:
        if isinstance(operator.args, _CacheAssignArgs):
            writes.setdefault(operator.args.cache.name, []).append(operator)
    loop_ends: dict[_Operator, list[tuple[int, int, set[str]]]] = {}

    def scopes(
        region_operators: tuple[_Operator, ...],
        enclosing: list[tuple[int, int, set[str]]],
        scope: _Region,
    ) -> None:
        for operator in region_operators:
            regions[operator] = scope
            loop_ends[operator] = enclosing
            nested = enclosing
            if operator.op == "while" and operator in layout.positions:
                first, last = layout.positions[operator]
                nested = [
                    *enclosing,
                    (
                        first,
                        last,
                        {
                            cache.name
                            for body in operator.regions
                            for cache in body.writes
                        },
                    ),
                ]
            for body in operator.regions:
                scopes(
                    body.operators,
                    nested,
                    scope if isinstance(operator.args, _ConstructArgs) else body,
                )

    scopes(graph._region.operators, [], graph._region)
    tensors_by_name = {buffer.name: tensor for tensor, buffer in layout.buffers.items()}
    consumers: dict[Tensor, dict[_Operator, _KernelMatch]] = {}
    for call in writers.values():
        for tensor in call.bindings.values():
            consumers.setdefault(tensor, {})[call.anchor] = call

    for operator in operators:
        args = operator.args
        if not isinstance(args, _CacheReadArgs) or isinstance(args, _CacheAssignArgs):
            continue
        cache = args.cache
        buffer = layout.buffers[operator.outputs[0]]
        if cache.mode == "sliding" or cache.dtype in _QUANTIZED_DTYPES:
            continue
        if any(
            layout.positions[write][0] >= buffer.first
            and layout.positions[write][0] <= buffer.last
            for write in writes.get(cache.name, ())
        ):
            continue
        if any(
            cache.name in modified and buffer.last >= end
            for _, end, modified in loop_ends[operator]
        ):
            continue
        capacity_shape = tuple(
            dimension for dimension in cache.shape.dimensions if dimension is not None
        )
        shape = tuple(_constant_expression(dimension) for dimension in capacity_shape)
        changed = {
            buffer.name: buffer.strides
            if _fits_cache(buffer, capacity_shape, cache.axis)
            else _contiguous_strides(shape)
        }
        compatible = True
        for view in regions:
            for output in view.outputs:
                alias = layout.buffers[output]
                if alias.storage != "alias" or alias.source not in changed:
                    continue
                original = layout.buffers[tensors_by_name[alias.source]]
                strides = changed[alias.source]
                if isinstance(view.args, _ReshapeArgs):
                    reshaped = _reshape_strides(original.shape, strides, alias.shape)
                    if reshaped is None:
                        compatible = False
                        break
                    strides = reshaped
                elif isinstance(view.args, _PermuteArgs):
                    strides = tuple(strides[axis] for axis in view.args.axes)
                elif isinstance(view.args, _BroadcastArgs):
                    strides = _broadcast_strides(original.shape, alias.shape, strides)
                changed[alias.name] = strides
            if not compatible:
                break
        if not compatible:
            continue
        storage_shape = (
            (shape[0], _product(shape[1:]))
            if len(shape) > 1
            else (_constant_expression(1), _product(shape))
        )
        # Matching assumed contiguous reads. Keep a snapshot if the capacity
        # strides would invalidate any selected consumer, including through views.
        proposed = {}
        affected: dict[_Operator, _KernelMatch] = {}
        for name, strides in changed.items():
            tensor = tensors_by_name[name]
            original = layout.buffers[tensor]
            if strides != original.strides or storage_shape != original.storage_shape:
                proposed[tensor] = replace(
                    original, strides=strides, storage_shape=storage_shape
                )
                affected.update(consumers.get(tensor, {}))
        if affected:
            candidate = ChainMap(proposed, layout.buffers)
            try:
                for call in affected.values():
                    _bind_call(call, candidate)
            except (ValueError, OverflowError):
                continue
        layout.buffers.update(proposed)
        buffer = layout.buffers[operator.outputs[0]]
        buffer.storage, buffer.source = "cache", cache.name

    by_name = {buffer.name: buffer for buffer in layout.buffers.values()}

    def cache_source(name: str) -> str | None:
        buffer = by_name[name]
        while buffer.storage == "alias" and buffer.source is not None:
            buffer = by_name[buffer.source]
        return buffer.source if buffer.storage == "cache" else None

    for operator in operators:
        args = operator.args
        if (
            not isinstance(args, _CacheAssignArgs)
            or args.cache.dtype in _QUANTIZED_DTYPES
            or (args.action == "append" and args.cache.mode == "sliding")
        ):
            continue
        source = args.value
        source_buffer = layout.buffers[source]
        buffer = source_buffer
        while buffer.storage == "alias" and buffer.source is not None:
            buffer = by_name[buffer.source]
        output = tensors_by_name[buffer.name]
        call = writers.get(output)
        if (
            call is None
            or buffer.last > layout.positions[operator][0]
            or regions[call.anchor] is not regions[operator]
        ):
            continue
        if (
            buffer.storage != "arena"
            or buffer.dtype != args.cache.dtype
            or source_buffer.byte_offset is not None
        ):
            continue
        capacity_shape = tuple(
            dimension
            for dimension in args.cache.shape.dimensions
            if dimension is not None
        )
        axis = args.cache.axis
        if not _fits_cache(source_buffer, capacity_shape, axis):
            continue
        schema = call.kernel.parameter_schema
        output_slot = call.outputs.index(output)
        alignment = schema.output_alignments[output_slot]
        available = 64
        if args.action == "append":
            assert axis is not None
            available = gcd(
                available, _byte_size(args.cache.dtype, capacity_shape[axis + 1 :])
            )
        if alignment > available:
            continue
        start, stop = layout.positions[call.anchor][0], layout.positions[operator][0]
        overlapping = [
            slot
            for slot, tensor in enumerate(call.inputs)
            if cache_source(layout.buffers[tensor].name) == args.cache.name
        ]
        if overlapping:
            if args.action != "assign":
                continue
            try:
                parameters, required = _bind_call(call, layout.buffers)
            except (ValueError, OverflowError):
                continue
            if required.outputs[output_slot] > _byte_size(
                args.cache.dtype, capacity_shape
            ):
                continue
            compatible = True
            for input_slot in overlapping:
                original = layout.buffers[call.inputs[input_slot]]
                if (
                    original.dtype != buffer.dtype
                    or original.shape != buffer.shape
                    or original.strides != _contiguous_strides(original.shape)
                    or original.byte_offset not in (None, _constant_expression(0))
                    or not _can_alias(schema, parameters, output_slot, input_slot)
                ):
                    compatible = False
                    break
            if not compatible:
                continue
        if any(
            other.storage == "cache"
            and other.source == args.cache.name
            and other.first <= stop
            and other.last >= start
            and (not overlapping or other.last > start)
            for other in layout.buffers.values()
        ):
            continue
        if any(
            isinstance(other.args, _CacheReadArgs)
            and not isinstance(other.args, _CacheAssignArgs)
            and other.args.cache.name == args.cache.name
            and start <= layout.positions[other][0] < stop
            for other in operators
        ):
            continue
        if any(
            start <= layout.positions[other][0] < stop
            for other in writes.get(args.cache.name, ())
            if other is not operator
        ):
            continue
        buffer.storage, buffer.source = "cache", args.cache.name
        if args.action == "append":
            assert axis is not None
            capacity = capacity_shape[axis]
            length = _ShapeExpression(
                "cache_length", cache=args.cache.name, minimum=0, maximum=capacity
            )
            buffer.byte_offset = _expression(
                "mul",
                length,
                _constant_expression(
                    _byte_size(args.cache.dtype, capacity_shape[axis + 1 :])
                ),
            )
            layout.cache_guards.setdefault(call.anchor, []).append(
                (_expression("add", length, source_buffer.shape[axis]), capacity)
            )
        layout.cache_writes[output] = available, overlapping
        layout.direct_writes.add(operator)
