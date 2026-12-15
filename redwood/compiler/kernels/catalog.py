from __future__ import annotations

import ctypes as c
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import cast

from ... import _VERSION_ROOT
from ...rdl.core.core_dataclasses import _TensorTuple
from .build import _build_harness, _host_backend, _locked
from .kernel_dataclasses import (
    _Backend,
    _Kernel,
    _KernelBindingContext,
    _ParameterValue,
)
from .kernel_pydantic_models import _KernelIndex
from .native import (
    _load_library,
    _read_capabilities,
    _read_features,
    _read_schema,
)

_LIBRARIES: dict[tuple[Path, int, int, int], c.CDLL] = {}


@cache
def _available_capabilities(backend: _Backend) -> int:
    if backend == "metal":
        if sys.platform != "darwin" or _host_backend() != "neon":
            return 0
    elif backend != "scalar" and backend != _host_backend():
        return 0
    with _build_harness("metal" if backend == "metal" else "cpu") as path:
        return _read_features(_load_library(path), backend)


def _discover(backends: tuple[_Backend, ...] = ("scalar",)) -> tuple[_Kernel, ...]:
    result: list[_Kernel] = []
    for backend in backends:
        directory = _VERSION_ROOT / "kernels" / backend
        directory = directory.resolve()
        missing = (
            f"no installed kernels for {backend}; install the backend's kernels "
            "or run 'uv run task kernels' from a source checkout"
        )
        if not directory.is_dir():
            raise FileNotFoundError(missing)
        with _locked(directory):
            names: set[str] = set()
            found = False
            for index_name, library_name in (
                ("index.json", "kernels.so"),
                ("custom_index.json", "custom_kernels.so"),
            ):
                index_path = directory / index_name
                path = directory / library_name
                if not index_path.exists() and not path.exists():
                    continue
                if not index_path.is_file() or not path.is_file():
                    raise FileNotFoundError(
                        f"incomplete kernel store: {index_path}, {path}"
                    )
                index = _KernelIndex.model_validate_json(index_path.read_bytes())
                conflicts = names.intersection(index.symbols)
                if conflicts:
                    raise ValueError(
                        f"custom kernels conflict with shipped kernels: {', '.join(sorted(conflicts))}"
                    )
                names.update(index.symbols)
                found = True
                status = path.stat()
                identity = path, status.st_ino, status.st_mtime_ns, status.st_size
                library = _LIBRARIES.get(identity)
                if library is None:
                    library = _load_library(path)
                    _LIBRARIES[identity] = library
                for name in index.symbols:
                    capabilities = _read_capabilities(library, name)
                    schema = _read_schema(library, name)
                    rdl_function = getattr(library, f"{name}_rdl")
                    rdl_function.argtypes, rdl_function.restype = [], c.c_char_p
                    rdl = cast(bytes, rdl_function()).decode()
                    namespace: dict[str, object] = {}
                    exec(  # noqa: S102 - trusted kernel metadata
                        compile(rdl, f"<{name}>", "exec", dont_inherit=True), namespace
                    )
                    binder = cast(
                        Callable[[_KernelBindingContext], dict[str, _ParameterValue]],
                        namespace["bind"],
                    )
                    variants = namespace.get("pattern_variants", {})
                    if not isinstance(variants, dict):
                        raise TypeError(
                            f"{name}: pattern_variants must map patterns to input names"
                        )
                    packings = namespace.get("packings", {})
                    if not isinstance(packings, dict) or not all(
                        isinstance(key, str) and isinstance(value, str)
                        for key, value in packings.items()
                    ):
                        raise TypeError(
                            f"{name}: packings must map input names to formats"
                        )
                    # Patterns can share a native implementation and bind its inputs differently.
                    primary = namespace["pattern"], namespace.get("physical_inputs")
                    for pattern, physical in (primary, *variants.items()):
                        if not callable(pattern) or not callable(binder):
                            raise TypeError(
                                f"{name}: pattern and bind must be callable"
                            )
                        if physical is not None and (
                            not isinstance(physical, tuple)
                            or not all(isinstance(item, str) for item in physical)
                        ):
                            raise TypeError(
                                f"{name}: physical_inputs must be a tuple of input names"
                            )
                        result.append(
                            _Kernel(
                                name,
                                backend,
                                cast(Callable[..., _TensorTuple], pattern),
                                schema,
                                capabilities,
                                binder,
                                path,
                                cast(tuple[str, ...] | None, physical),
                                cast(dict[str, str], packings),
                            )
                        )
            if not found:
                raise FileNotFoundError(missing)
    return tuple(result)
