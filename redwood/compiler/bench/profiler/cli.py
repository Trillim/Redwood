from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import sys
from argparse import SUPPRESS, ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
from itertools import pairwise
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from .... import _VERSION_ROOT
from ...toolchain import _host_backend
from .profiler_dataclasses import _Report
from .profiler_pydantic_models import _ModelRequest, _Request


def _parse(arguments: list[str]) -> _Request:
    parser = ArgumentParser(
        prog="redwood bench",
        description="Profile a single kernel with synthetic inputs or replay a compiled model.",
        epilog="Use redwood bench model DIR STEP.npz to rank kernels in a compiled model.",
    )
    parser.add_argument("target", metavar="KERNEL|FILE.c|list|calibrate|plan|model")
    parser.add_argument(
        "arguments",
        nargs="*",
        metavar="NAME=SHAPE[:DTYPE]",
        help="e.g. a=2x64:bf16 or a substring for list",
    )
    parser.add_argument(
        "--backend", choices=("scalar", "neon", "x86", "metal"), default=_host_backend()
    )
    parser.add_argument(
        "--variant", type=int, default=0, help="zero-based pattern index"
    )
    parser.add_argument(
        "--attrs", type=json.loads, default={}, help="JSON object of pattern attributes"
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        default=[],
        metavar="L=4096,B=1024",
        help="bind related dimensions together, repeat for more cases",
    )
    parser.add_argument("--sweep", help="substitute a dimension, e.g. M=1,8,64")
    parser.add_argument(
        "--against", help="also time a matching symbol or C file on the same backend"
    )
    parser.add_argument(
        "--reference",
        metavar="SCALAR.c",
        help="check against a local scalar implementation",
    )
    parser.add_argument(
        "--permute",
        metavar="NAME=AXES",
        dest="permutations",
        action="append",
        default=[],
        help="view an input with reordered axes, e.g. x=2,0,1 for HWC storage read as CHW",
    )
    parser.add_argument(
        "--fixture",
        metavar="NAME=PATH.npy",
        dest="fixtures",
        action="append",
        default=[],
        help="supply a NumPy array for one input, repeat for more inputs",
    )
    parser.add_argument(
        "--random-bits",
        metavar="NAME",
        action="append",
        default=[],
        help="fill an unsigned input with random bits, repeat for more inputs",
    )
    parser.add_argument(
        "--parity",
        metavar="BASE.c",
        help="time a prior source version and require bitwise agreement in place of scalar validation",
    )
    parser.add_argument(
        "--range",
        dest="ranges",
        metavar="NAME=LOW:HIGH",
        action="append",
        default=[],
        help="sample integer inputs from [LOW, HIGH), e.g. ids=0:256",
    )
    parser.add_argument("--threads", type=int, help="CPU pool size (default 1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--batch", type=int, help="calls per sample, synchronize after the group"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument(
        "--timeout", type=float, default=120, help="whole command timeout in seconds"
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="skip scalar validation and suppress speedups",
    )
    parser.add_argument("--flops", type=int, help="override logical FLOPs per call")
    parser.add_argument(
        "--bytes",
        dest="traffic",
        type=int,
        metavar="N",
        help="override estimated bytes transferred per call, e.g. for a sparse gather",
    )
    parser.add_argument("--peak", type=float, help="override measured FP32 GFLOP/s")
    parser.add_argument("--bandwidth", type=float, help="override measured GB/s")
    parser.add_argument("--no-roof", action="store_true", help="skip calibration")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="collect named host spans in a separate build",
    )
    parser.add_argument(
        "--trace", metavar="PATH", help="enable profiling and save Chrome trace JSON"
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write JSON to a new file (default stdout)",
    )
    return _Request.model_validate(vars(parser.parse_intermixed_args(arguments)))


def _worker(pipe: Connection, req: _Request, directory: Path) -> None:
    # Native diagnostics must not corrupt a JSON report on stdout.
    os.dup2(2, 1)
    from .run import _run

    with pipe:
        try:
            pipe.send(_run(req, directory))
        except (
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            ArithmeticError,
            LookupError,
            AttributeError,
            MemoryError,
        ) as error:
            pipe.send(str(error) or type(error).__name__)


def _isolated(req: _Request, directory: Path) -> _Report:
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(child, req, directory))
    process.start()
    child.close()
    try:
        if not parent.poll(req.timeout):
            raise TimeoutError(f"benchmark exceeded {req.timeout:g} seconds")
        try:
            result = parent.recv()
        except EOFError:
            process.join(0.5)
            raise RuntimeError(
                f"benchmark worker exited without results (exit {process.exitcode})"
            ) from None
        if not isinstance(result, _Report):
            raise RuntimeError(str(result))  # noqa: TRY004 - worker failure
        return result
    finally:
        parent.close()
        process.join(0.2)
        if process.is_alive():
            process.kill()
            process.join()


def _write(data: dict[str, object], output: str | None) -> None:
    text = json.dumps(data, allow_nan=False) + "\n"
    if output is None:
        print(text, end="")
    else:
        with Path(output).expanduser().open("x", encoding="utf-8") as stream:
            stream.write(text)


def _call_sites(program: object) -> Counter[str]:
    counts: Counter[str] = Counter()
    if isinstance(program, list):
        for item in program:
            counts.update(_call_sites(item))
    elif isinstance(program, dict):
        name = program.get("kernel")
        if program.get("op") == "call" and isinstance(name, str):
            counts[name] += 1
        elif program.get("op") == "while":
            counts.update(_call_sites(program["condition"]))
            counts.update(_call_sites(program["body"]))
        elif "branches" in program:
            counts.update(_call_sites(program["branches"]))
        elif "program" in program:
            counts.update(_call_sites(program["program"]))
    return counts


def _plan(arguments: list[str]) -> None:
    from ...cli import _checkpoint
    from ...compile import _compile_model
    from ...compiler_dataclasses import _DryRun
    from ...compiler_pydantic_models import _CompileRequest

    parser = ArgumentParser(
        prog="redwood bench plan",
        description="Inspect depth-none kernel selection without writing weights or running inference.",
    )
    parser.add_argument("rdl_path", type=Path, metavar="MODEL.rdl")
    parser.add_argument("checkpoints", type=_checkpoint, nargs="*", metavar="NAME=PATH")
    parser.add_argument(
        "--backend", choices=("scalar", "x86", "neon", "metal"), default=_host_backend()
    )
    parser.add_argument("--max-input-size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=SUPPRESS)
    parser.add_argument("-o", "--output", metavar="PATH")
    args = vars(parser.parse_intermixed_args(arguments))
    output = args.pop("output")
    checkpoints = args.pop("checkpoints")
    if len(dict(checkpoints)) != len(checkpoints):
        parser.error("duplicate checkpoint name")
    request = _CompileRequest.model_validate({**args, "checkpoints": dict(checkpoints)})
    size = _DryRun()
    phases: list[tuple[str, int]] = []

    def started(stage: str) -> None:
        phases.append((stage, perf_counter_ns()))

    with redirect_stdout(sys.stderr):
        manifest = _compile_model(request, dry_run=size, progress=started)
    started("")
    _write(
        {
            "backend": manifest.backend,
            "arena_bytes": manifest.arena_size,
            "cache_bytes": manifest.cache_size,
            "weight_bytes": size.weights,
            "constant_bytes": size.constants,
            "top_level_loops": [
                {
                    "maximum_iterations": op["maximum_iterations"],
                    "streams_tokens": bool(op.get("token_stream")),
                }
                for op in manifest.program
                if op["op"] == "while"
            ],
            "planning_ms": {
                name: (end - start) / 1e6
                for (name, start), (_, end) in pairwise(phases)
            },
            "selected_kernels": dict(_call_sites(manifest.program).most_common()),
        },
        output,
    )


def _bench(arguments: list[str]) -> None:
    # Existing callers used --json before it became the only report format.
    arguments = [arg for arg in arguments if arg != "--json"]
    if arguments[:1] == ["plan"]:
        _plan(arguments[1:])
        return
    if arguments[:1] == ["model"]:
        from .model import _replay

        parser = ArgumentParser(
            prog="redwood bench model",
            description="Replay NPZ inputs and measure the kernels called by a compiled model.",
        )
        parser.add_argument("directory", type=Path)
        parser.add_argument("inputs", nargs="+", type=Path, metavar="STEP.npz")
        parser.add_argument("--threads", type=int)
        parser.add_argument(
            "--stream",
            action="store_true",
            help="measure first token and decode speed for an RDL generation loop",
        )
        parser.add_argument(
            "--token-input",
            metavar="NAME",
            help="count replayed input tokens along one axis of this tensor",
        )
        parser.add_argument(
            "--token-axis", type=int, default=0, help="token dimension (default 0)"
        )
        parser.add_argument(
            "--probe-metal-weights",
            action="store_true",
            help="after replay, time first and repeated GPU reads of a fresh weights mapping",
        )
        parser.add_argument(
            "--replace",
            metavar="FILE.c",
            action="append",
            default=[],
            help="replay with a compatible implementation of a selected kernel (repeatable)",
        )
        profiling = parser.add_mutually_exclusive_group()
        profiling.add_argument(
            "--profile-steps",
            metavar="I,J",
            type=lambda value: tuple(int(i) for i in value.split(",")),
            help="collect per-kernel timings only for these zero-based steps",
        )
        parser.add_argument(
            "--save-outputs",
            type=Path,
            metavar="DIR",
            help="save the unprofiled outputs as numbered NPZ files in a new directory",
        )
        profiling.add_argument(
            "--timing-only",
            action="store_true",
            help="skip the second, synchronized profiling pass",
        )
        parser.add_argument(
            "-o",
            "--output",
            metavar="PATH",
            help="write JSON to a new file (default stdout)",
        )
        model = _ModelRequest.model_validate(vars(parser.parse_args(arguments[1:])))
        _write(asdict(_replay(model)), model.output)
        return
    req = _parse(arguments)
    root = _VERSION_ROOT / "bench"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="run-", dir=root) as folder:
        report = _isolated(req, Path(folder))
        if req.trace:
            with (
                (Path(folder) / "trace.json").open("rb") as src,
                Path(req.trace).expanduser().open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst)
    _write(asdict(report), req.output)
    if any(
        item.correct is False
        for case in report.results
        for item in (case.target, case.baseline)
        if item
    ):
        raise SystemExit(1)
