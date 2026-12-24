from __future__ import annotations

import ctypes as c
from dataclasses import replace
from pathlib import Path

import numpy as np

from ...dtype import _decode
from ...kernels.bindings import _DTYPE_IDS
from ..bench_dataclasses import _Invocation
from ..benchmark import _invoke as _run_native
from .source import _batch_library


def _invoke(
    invocation: _Invocation,
    harness: Path,
    max_bytes: int,
    repeats: int,
    *,
    batch: int = 1,
    warmup: int = 0,
    profile: bool = False,
) -> tuple[tuple[float, ...], tuple[bytes, ...], int]:
    if batch > 1 or profile:
        library = c.CDLL(str(invocation.library))
        path = _batch_library()
        adapter = c.CDLL(str(path))
        configure = adapter.redwood_bench_configure
        configure.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_void_p,
            c.c_size_t,
            c.c_void_p,
        ]
        configure.restype = None
        name = invocation.kernel
        configure(
            getattr(library, name),
            getattr(library, f"{name}_parameters"),
            getattr(library, f"{name}_capabilities"),
            batch,
            library.redwood_bench_reset if profile else None,
        )
        invocation = replace(invocation, library=path, kernel="redwood_bench_batch")
    times, outputs, total = _run_native(
        invocation, harness, max_bytes, repeats + warmup
    )
    return times[warmup:], outputs, total


def _compare(
    invocation: _Invocation, outputs: tuple[bytes, ...], expected: tuple[bytes, ...]
) -> tuple[bool, float]:
    correct = True
    maximum_error = 0.0
    for actual_bytes, expected_bytes, metadata in zip(
        outputs, expected, invocation.outputs, strict=True
    ):
        actual = _decode(
            (np.frombuffer(actual_bytes, dtype=np.uint8), metadata.dtype),
            metadata.shape,
        )
        reference = _decode(
            (np.frombuffer(expected_bytes, dtype=np.uint8), metadata.dtype),
            metadata.shape,
        )
        if actual.dtype.kind in "biu":
            if not np.array_equal(actual, reference):
                correct = False
                maximum_error = float("inf")
        else:
            actual_values = actual.astype(np.float64)
            reference_values = reference.astype(np.float64)
            finite_reference = reference_values[np.isfinite(reference_values)]
            scale = max(
                float(np.finfo(np.float32).tiny),
                float(np.sqrt(np.mean(finite_reference * finite_reference)))
                if finite_reference.size
                else 1.0,
            )
            epsilon = {"bf16": 2.0**-7, "fp16": 2.0**-10}.get(metadata.dtype, 0.0)
            # Packed projections may round floating activations to INT8.
            packed = {
                _DTYPE_IDS[dtype]
                for dtype in ("grp_int4", "grp_int5", "dubgrp_int6", "grp_int8")
            }
            if any(
                name.endswith("dtype") and value in packed
                for name, value in invocation.parameters.items()
                if isinstance(value, int)
            ):
                epsilon = max(epsilon, 1 / 127)
            correct = correct and bool(
                np.allclose(
                    actual_values,
                    reference_values,
                    rtol=max(2e-4, 2 * epsilon),
                    atol=max(2e-5, 2 * epsilon) * scale,
                    equal_nan=True,
                )
            )
            if actual.size:
                same = (actual_values == reference_values) | (
                    np.isnan(actual_values) & np.isnan(reference_values)
                )
                with np.errstate(invalid="ignore"):
                    differences = np.where(
                        same, 0.0, np.abs(actual_values - reference_values)
                    )
                error = float(
                    np.max(np.nan_to_num(differences, nan=np.inf, posinf=np.inf))
                )
                maximum_error = max(maximum_error, error)
    return correct, maximum_error
