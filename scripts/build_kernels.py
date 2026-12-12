from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import cast


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from redwood.compiler.kernels.build import _build_builtin
    from redwood.compiler.kernels.kernel_dataclasses import _Backend

    parser = ArgumentParser(description="Build built-in kernels from this checkout")
    parser.add_argument("--backend", choices=("scalar", "x86", "neon", "metal"))
    arguments = parser.parse_args()
    try:
        _build_builtin(cast(_Backend | None, arguments.backend), progress=print)
    except KeyboardInterrupt:
        print("Kernel compilation cancelled.", file=sys.stderr)
        raise SystemExit(130) from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Kernel compilation failed: {error}") from None


if __name__ == "__main__":
    main()
