from __future__ import annotations

import json
import sys
import warnings
from argparse import ArgumentParser, ArgumentTypeError
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import Never

from pydantic import ValidationError

from .compiler_dataclasses import _CompileArguments, _KernelArguments
from .compiler_pydantic_models import _CompileRequest
from .kernels.kernel_pydantic_models import _KernelRequest


def _checkpoint(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise ArgumentTypeError("expected NAME=PATH with a nonempty name and path")
    return name, Path(path)


class _DryRunParser(ArgumentParser):
    def error(self, message: str) -> Never:
        print(json.dumps({"warnings": [], "errors": [message]}, indent=2))
        raise SystemExit(1)


def _parse_args(args: Sequence[str]) -> tuple[_CompileRequest, bool]:
    parser_type = _DryRunParser if "--dry-run" in args else ArgumentParser
    parser = parser_type(prog="redwood compile")
    parser.add_argument("rdl_path", type=Path)
    parser.add_argument(
        "checkpoints",
        type=_checkpoint,
        nargs="*",
        metavar="NAME=PATH",
        help="bind each RDL checkpoint name to its weights file or directory",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print JSON estimates at depth none without writing a model",
    )
    parser.add_argument("--backend", choices=("scalar", "x86", "neon", "metal"))
    parser.add_argument("--depth", choices=("none", "low", "high"), default="none")
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--max-input-size",
        type=int,
        default=4096,
        help="maximum length of each variable input dimension (default: 4096)",
    )
    arguments = parser.parse_intermixed_args(args, namespace=_CompileArguments())
    checkpoints: dict[str, Path] = {}
    for name, path in arguments.checkpoints:
        if name in checkpoints:
            parser.error(f"duplicate checkpoint name: {name}")
        checkpoints[name] = path
    values: dict[str, object] = {
        "rdl_path": arguments.rdl_path,
        "checkpoints": checkpoints,
        "output": arguments.output,
        "depth": arguments.depth,
        "max_input_size": arguments.max_input_size,
    }
    if arguments.backend is not None:
        values["backend"] = arguments.backend
    if arguments.threads is not None:
        values["threads"] = arguments.threads
    try:
        return _CompileRequest.model_validate(values), arguments.dry_run
    except ValidationError as error:
        detail = error.errors()[0]
        field = ".".join(str(item) for item in detail["loc"])
        parser.error(f"{field}: {detail['msg']}")


def _estimate(request: _CompileRequest) -> dict[str, object]:
    from .compile import _output_path, _plan, _prepare

    if request.depth != "none":
        warnings.warn("--dry-run always uses --depth none", stacklevel=2)
        request = request.model_copy(update={"depth": "none"})
    output = _output_path(request)
    if output.exists():
        warnings.warn(f"output directory already exists: {output}", stacklevel=2)

    plan = _plan(_prepare(request))
    model = plan.executable
    memory = {
        "weights": plan.weights.payload_size,
        "constants": len(plan.constants),
        "cache": model.cache_size,
        "arena": model.arena_size,
    }
    compiled = plan.disk_size
    result: dict[str, object] = {
        "backend": model.backend,
        "threads": model.threads,
        "disk": {"compiled": compiled, "peak": compiled},
        "memory": {**memory, "total": sum(memory.values())},
        "processing": model.processing.model_dump() if model.processing else None,
    }
    for key, tensors in (("inputs", model.inputs), ("outputs", model.outputs)):
        result[key] = {
            name: model.buffers[buffer].model_dump(include={"dtype", "maximum_shape"})
            for name, buffer in tensors.items()
        }
    return result


def _compile(args: Sequence[str]) -> None:
    from .compile import _compile_model

    request, dry_run = _parse_args(args)
    if not dry_run:
        _compile_model(request, progress=print)
        return
    errors: list[str] = []
    with warnings.catch_warnings(record=True) as caught, redirect_stdout(sys.stderr):
        try:
            result = _estimate(request)
        except Exception as error:  # noqa: BLE001 - RDL can raise arbitrary exceptions.
            errors.append(str(error) or type(error).__name__)
            result = {}
    result["warnings"] = [str(item.message) for item in caught]
    result["errors"] = errors
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


def _parse_kernel_args(args: Sequence[str] | None = None) -> _KernelRequest:
    parser = ArgumentParser(prog="redwood kernels")
    parser.add_argument(
        "sources",
        type=Path,
        nargs="+",
        metavar="SOURCE.c",
        help="compile or update custom kernels from these source files",
    )
    parser.add_argument("--backend", choices=("scalar", "x86", "neon", "metal"))
    arguments = parser.parse_intermixed_args(args, namespace=_KernelArguments())
    try:
        return _KernelRequest.model_validate(
            {"sources": tuple(arguments.sources), "backend": arguments.backend}
        )
    except ValidationError as error:
        parser.error(error.errors()[0]["msg"])
