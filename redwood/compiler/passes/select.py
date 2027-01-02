from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from typing import cast

from ...rdl.core.core_dataclasses import _Region
from ...rdl.core.core_pydantic_models import (
    _BroadcastArgs,
    _CacheArgs,
    _CacheAssignArgs,
    _CacheReadArgs,
    _ConstantArgs,
    _ConstructArgs,
    _IfArgs,
    _InputArgs,
    _OutputArgs,
    _PermuteArgs,
    _ReduceArgs,
    _ReshapeArgs,
    _WhileArgs,
)
from ...rdl.core.graph import Graph
from ...rdl.core.operator import _Operator
from ..compiler_dataclasses import _ShapeExpression
from ..kernels.bindings import _DTYPE_IDS
from ..kernels.native import _CAPABILITY_FLAGS, _SOFTWARE_CAPABILITIES
from .passes_dataclasses import _KernelMatch, _MatchSet, _Selection
from .walk import _ordered_operators

_CostModel = Mapping[_Operator, Mapping[str, float]] | Callable[[_KernelMatch], float]
_INTRINSICS = (
    _InputArgs,
    _OutputArgs,
    _ConstantArgs,
    _CacheArgs,
    _CacheReadArgs,
    _CacheAssignArgs,
    _ConstructArgs,
    _IfArgs,
    _WhileArgs,
    _ReduceArgs,
    _ReshapeArgs,
    _PermuteArgs,
    _BroadcastArgs,
)


def _wide_linear_blas(candidate: _KernelMatch) -> bool:
    biased = "bias" in candidate.bindings
    if candidate.bindings.keys() != (
        {"x", "weight", "bias"} if biased else {"x", "weight"}
    ):
        return False
    params = candidate.parameters
    fp32 = _DTYPE_IDS["fp32"]
    if (
        params.get("rank") != 0
        or params.get("b_dtype") != fp32
        or params.get("out_dtype") != fp32
        or (
            biased
            and (params.get("bias_dtype") != fp32 or params.get("linear_dtype") != fp32)
        )
    ):
        return False
    m, n, k, a_row, a_col, b_row, b_col = (
        value.value
        if isinstance(value, _ShapeExpression) and value.op == "const"
        else value
        for field in (
            "m",
            "n",
            "k",
            "a_row_stride",
            "a_col_stride",
            "b_row_stride",
            "b_col_stride",
        )
        for value in (params.get(field),)
    )
    if (
        not isinstance(m, int)
        or not isinstance(n, int)
        or not isinstance(k, int)
        or m < 128
        or not 128 <= n <= 4096
        or not 256 <= k <= 4096
        or (a_row, a_col, b_row, b_col) != (k, 1, 1, k)
    ):
        return False
    bf16_input = params.get("a_dtype") == _DTYPE_IDS["bf16"]
    if not biased:
        return bf16_input and k <= 1024
    return params.get("a_dtype") == fp32 or (bf16_input and m * k <= 8 * 1024 * 1024)


def _same_region(call: _KernelMatch, other: _KernelMatch) -> bool:
    """Only the implementation may change after scheduling and packing."""
    return (
        other.kernel.backend == call.kernel.backend
        and other.covered == call.covered
        and other.inputs == call.inputs
        and other.outputs == call.outputs
        and other.packings == call.packings
        and other.loop_dimensions == call.loop_dimensions
        and set(other.bindings.values()) == set(call.bindings.values())
    )


def _specialization(candidate: _KernelMatch) -> tuple[int, int, int, int, int, int]:
    kernel = candidate.kernel
    hardware = kernel.capabilities & 0xFFFFFFFF
    avx512 = kernel.backend == "x86" and bool(
        hardware & _CAPABILITY_FLAGS["x86"]["avx512f"]
    )
    blas = kernel.capabilities & (
        _SOFTWARE_CAPABILITIES["openblas"] | _SOFTWARE_CAPABILITIES["accelerate"]
    )
    varying_dtypes = sum(
        field.name.endswith("dtype") for field in kernel.parameter_schema.fields
    )
    parameters = candidate.parameters
    # BLAS convolution binders already gate on channel counts and workspace.
    priority = 0
    if blas and not hardware:
        if {"channels", "length", "output_length"} <= parameters.keys():
            priority = 2
        elif (
            parameters.get("dimensions") == 1
            and parameters.get("output_dtype") == _DTYPE_IDS["fp32"]
        ) or _wide_linear_blas(candidate):
            priority = 1
    return (
        priority,
        int(bool(hardware)),
        hardware.bit_count(),
        -varying_dtypes,
        (kernel.capabilities >> 32).bit_count(),
        int(avx512),
    )


def _anchors(region: _Region) -> Iterator[_Operator]:
    for operator in reversed(tuple(_ordered_operators(region))):
        yield operator
        for body in operator.regions:
            yield from _anchors(body)


def _cost(candidate: _KernelMatch, costs: _CostModel | None) -> float:
    if costs is None:
        return 1.0
    if callable(costs):
        evaluate = cast(Callable[[_KernelMatch], float], costs)
        result = evaluate(candidate)
    else:
        kernel_costs = costs.get(candidate.anchor)
        result = (
            1.0
            if kernel_costs is None
            else kernel_costs.get(candidate.kernel.name, 1.0)
        )
    if math.isnan(result) or result < 0:
        raise ValueError("kernel costs must be nonnegative")
    return result


def _choices(
    operator: _Operator, matches: _MatchSet, state: _Selection, costs: _CostModel | None
) -> list[tuple[_KernelMatch, float]]:
    if operator in matches.views:
        return []
    result = [
        (candidate, _cost(candidate, costs))
        for candidate in matches.candidates.get(operator, ())
        if not candidate.covered.intersection(state.covered)
    ]
    return sorted(
        ((candidate, cost) for candidate, cost in result if math.isfinite(cost)),
        key=lambda item: (
            item[1] / len(item[0].covered),
            -len(item[0].covered),
            tuple(-rank for rank in _specialization(item[0])),
        ),
    )


def _greedy(
    operators: tuple[_Operator, ...], matches: _MatchSet, costs: _CostModel | None
) -> _Selection:
    state = _Selection()
    for operator in operators:
        if operator in state.covered:
            continue
        choices = _choices(operator, matches, state, costs)
        if choices:
            candidate, cost = choices[0]
            state.calls[candidate.anchor] = candidate
            state.covered.update(candidate.covered)
            state.cost += cost
        elif operator not in matches.views and not isinstance(
            operator.args, _INTRINSICS
        ):
            error = ValueError(
                f"no executable kernel covers RDL operator {operator.op!r}"
            )
            for kernel, reason in matches.rejections.get(operator, {}).items():
                error.add_note(f"{kernel}: {reason}")
            raise error
    return state


def _select(
    graph: Graph,
    matches: _MatchSet,
    *,
    fast: bool = False,
    costs: _CostModel | None = None,
) -> _Selection:
    """Cover outer results before their implementations, retaining a complete fallback."""
    if graph._region is None:
        raise ValueError("cannot select kernels for an incomplete graph")
    operators = tuple(_anchors(graph._region))
    best = _greedy(operators, matches, costs)
    if fast:
        return best
    states = [_Selection()]
    for operator in operators:
        following: list[_Selection] = []
        for state in states:
            if operator in state.covered:
                following.append(state)
                continue
            choices = _choices(operator, matches, state, costs)
            following.extend(
                _Selection(
                    {**state.calls, candidate.anchor: candidate},
                    state.covered | candidate.covered,
                    state.cost + cost,
                )
                for candidate, cost in choices
            )
            # Only allocation can discard an available reshape copy.
            if choices and isinstance(operator.args, _ReshapeArgs):
                continue
            if operator in matches.views or isinstance(operator.args, _INTRINSICS):
                following.append(state)
        if not following:
            return best
        states = sorted(
            following,
            key=lambda state: (
                state.cost,
                -len(state.covered),
            ),
        )[:4]
    return min((best, *states), key=lambda state: (state.cost, len(state.calls)))
