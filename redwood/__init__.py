from __future__ import annotations

import os as _os
import sys as _sys
from importlib.metadata import version as _version
from pathlib import Path as _Path

_VERSION = _version("redwood-trillim")
_VERSION_ROOT = (
    _Path(_os.environ.get("REDWOOD_HOME", "~/.redwood")).expanduser().resolve()
    / _VERSION
)


def _main() -> None:
    from argparse import ArgumentParser

    arguments = _sys.argv[1:]
    commands = ("compile", "run", "kernels", "bench", "version")
    if not arguments or arguments[0] not in commands:
        parser = ArgumentParser(prog="redwood")
        parser.add_argument("command", choices=commands)
        parser.parse_args(arguments)
        return
    try:
        from ._setup import _setup

        try:
            _setup()
        except (OSError, RuntimeError) as error:
            print(f"Setup failed: {error}", file=_sys.stderr)
            raise SystemExit(1) from None
        if arguments[0] == "version":
            parser = ArgumentParser(prog="redwood version")
            parser.parse_args(arguments[1:])
            print(_VERSION)
            return
        if arguments[0] == "bench":
            from .compiler.bench.profiler.cli import _bench

            try:
                _bench(arguments[1:])
            except (OSError, ValueError, RuntimeError) as error:
                print(f"Benchmark failed: {error}", file=_sys.stderr)
                for note in getattr(error, "__notes__", ()):
                    print(note, file=_sys.stderr)
                raise SystemExit(1) from None
        elif arguments[0] == "compile":
            from .compiler.cli import _compile

            try:
                _compile(arguments[1:])
            except (OSError, ValueError, RuntimeError) as error:
                print(f"Compilation failed: {error}", file=_sys.stderr)
                raise SystemExit(1) from None
        elif arguments[0] == "run":
            from .runtime.cli import _run
            from .runtime.errors import CancelledError

            try:
                _run(arguments[1:])
            except CancelledError:
                print("Execution cancelled.", file=_sys.stderr)
                raise SystemExit(130) from None
            except (OSError, ValueError, RuntimeError) as error:
                print(f"Execution failed: {error}", file=_sys.stderr)
                raise SystemExit(1) from None
        else:
            from .compiler.cli import _parse_kernel_args
            from .compiler.kernels.build import _build

            try:
                _build(_parse_kernel_args(arguments[1:]), progress=print)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"Kernel compilation failed: {error}", file=_sys.stderr)
                raise SystemExit(1) from None
    except KeyboardInterrupt:
        print(
            "Execution cancelled."
            if arguments[0] == "run"
            else "Benchmark cancelled."
            if arguments[0] == "bench"
            else "Compilation cancelled.",
            file=_sys.stderr,
        )
        raise SystemExit(130) from None
