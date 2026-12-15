from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "redwood"
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("cpu", "metal"))
    backend = parser.parse_args().backend
    sys.path.insert(0, str(root.parent))
    from redwood import _VERSION_ROOT
    from redwood.compiler.kernels.build import _backend_sources, _host_backend
    from redwood.compiler.toolchain import _compilers

    if backend == "metal" and (sys.platform != "darwin" or _host_backend() != "neon"):
        raise SystemExit("Metal requires an Apple Silicon Mac")

    flags = [
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        "-ffp-contract=off",
        "-municode" if sys.platform == "win32" else "-pthread",
    ]
    libraries = ["-ldl"] if sys.platform == "linux" else []
    name = "worker.exe" if sys.platform == "win32" else "worker"
    output = _VERSION_ROOT / "backends" / backend / name
    output.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    try:
        compilers = (("clang++",),) if backend == "metal" else _compilers(cxx=True)
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    status = 1
    for compiler in compilers:
        print(f"Building {backend} worker with {' '.join(compiler)}", flush=True)
        try:
            with TemporaryDirectory(prefix=".build-", dir=output.parent) as temporary:
                executable = Path(temporary) / name
                environment = os.environ.copy()
                if Path(compiler[0]).stem.lower() == "zig":
                    environment["ZIG_GLOBAL_CACHE_DIR"] = str(
                        Path(temporary) / ".zig/global"
                    )
                    environment["ZIG_LOCAL_CACHE_DIR"] = str(
                        Path(temporary) / ".zig/local"
                    )
                subprocess.run(
                    [
                        *compiler,
                        *flags,
                        "-I",
                        str(root / "kernels"),
                        *_backend_sources(backend),
                        *libraries,
                        "-o",
                        str(executable),
                    ],
                    check=True,
                    env=environment,
                )
                executable.replace(output)
        except (subprocess.CalledProcessError, OSError) as error:
            failures.append(f"{' '.join(compiler)}: {error}")
            status = (
                error.returncode
                if isinstance(error, subprocess.CalledProcessError)
                else 1
            )
            continue
        print(f"Built {backend} worker: {output}")
        return
    print("all C++ compilers failed:\n" + "\n".join(failures), file=sys.stderr)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
