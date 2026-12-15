from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from hatchling.builders.wheel import WheelBuilder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from redwood.compiler.kernels.build import (
    _FLAGS,
    _KERNEL_ROOT,
    _backend_sources,
    _embed_metal,
    _kernel_symbol,
    _run,
)
from redwood.compiler.kernels.kernel_pydantic_models import _KernelIndex

TARGETS = {
    "linux-x86_64": ("x86_64-linux-gnu.2.28", "manylinux_2_28_x86_64", "x86"),
    "linux-arm64": ("aarch64-linux-gnu.2.28", "manylinux_2_28_aarch64", "neon"),
    "macos-x86_64": ("x86_64-macos.13.0", "macosx_13_0_x86_64", "x86"),
    "macos-arm64": ("aarch64-macos.13.0", "macosx_13_0_arm64", "neon"),
    "windows-x86_64": ("x86_64-windows-gnu", "win_amd64", "x86"),
    "windows-arm64": ("aarch64-windows-gnu", "win_arm64", "neon"),
}
COMPILE_TIMEOUT = 60
# Cold cross-target links may build the target's libc and C++ standard library.
LINK_TIMEOUT = 600


def compile_kernel(
    source: Path, backend: str, compiler: list[str], workspace: Path, macos: bool
) -> tuple[str, Path]:
    directory = Path(mkdtemp(prefix=f"{source.stem}-", dir=workspace))
    compiled_source = source
    if backend != "scalar" and source.is_relative_to(_KERNEL_ROOT / "scalar"):
        compiled_source = directory / "source.c"
        compiled_source.write_text(
            source.read_text().replace("redwood_scalar_", f"redwood_{backend}_scalar_")
        )
    assembly, output = directory / "kernel.s", directory / "kernel.o"
    _run(
        [
            *compiler,
            *_FLAGS,
            "-fno-verbose-asm",
            "-Wno-unused-command-line-argument",
            "-I",
            str(_KERNEL_ROOT),
            "-S",
            str(compiled_source),
            "-o",
            str(assembly),
        ],
        workspace=workspace,
        timeout=COMPILE_TIMEOUT,
    )
    symbol = _kernel_symbol(source, assembly.read_bytes(), leading_underscore=macos)
    if backend == "metal":
        _embed_metal(source, symbol, assembly)
    _run(
        [*compiler, "-c", str(assembly), "-o", str(output)],
        workspace=workspace,
        timeout=COMPILE_TIMEOUT,
    )
    return symbol, output


def main() -> None:
    os.chdir(ROOT)
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Worktree must be clean before shipping")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    bump = os.environ.get("BUMP", "patch")
    if bump not in {"major", "minor", "patch"}:
        raise ValueError("BUMP must be major, minor or patch")
    if not os.environ.get("UV_PUBLISH_TOKEN"):
        raise RuntimeError("UV_PUBLISH_TOKEN is required in .env or the environment")
    zig = shutil.which("zig")
    if zig is None:
        raise RuntimeError("Zig is required for shipping")
    sdk = Path(
        subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True
        ).strip()
    )
    jobs = min(os.cpu_count() or 1, 8)
    version = subprocess.check_output(
        ["uv", "version", "--bump", bump, "--dry-run", "--short"], text=True
    ).strip()
    release_tag = f"v{version}"
    if subprocess.check_output(
        ["git", "tag", "--list", release_tag], text=True
    ).strip():
        raise RuntimeError(f"Release tag already exists: {release_tag}")
    subprocess.run(["uv", "version", "--bump", bump], check=True)
    dist = ROOT / "dist"
    if dist.exists():
        shutil.rmtree(dist)
    dist.mkdir()
    wheels: list[str] = []
    for name, (target, tag, backend) in TARGETS.items():
        macos, windows = "macos" in target, "windows" in target
        print(f"Shipping {name}", flush=True)
        with TemporaryDirectory(prefix=".ship-", dir=dist) as temporary:
            workspace = Path(temporary)
            native = workspace / "native"
            # Zig 0.17.1 can leak its stderr lock when terminal progress is canceled.
            compiler = [
                zig,
                "cc",
                "-target",
                target,
                "-mcpu=baseline",
                "-fno-color-diagnostics",
            ]
            if macos:
                compiler.extend(
                    [
                        "-isysroot",
                        str(sdk),
                        "-isystem",
                        str(sdk / "usr/include"),
                        "-iframework",
                        str(sdk / "System/Library/Frameworks"),
                    ]
                )
            apple_silicon = name == "macos-arm64"
            kernels = ["scalar", backend]
            workers = ["cpu"]
            if apple_silicon:
                kernels.append("metal")
                workers.append("metal")
            for selected in kernels:
                cc = (
                    ["clang", "-target", "arm64-apple-macos13.0"]
                    if selected == "metal"
                    else compiler
                )
                sources = sorted((_KERNEL_ROOT / selected).glob("*.c"))
                if selected not in ("scalar", "metal"):
                    sources.extend(sorted((_KERNEL_ROOT / "scalar").glob("*.c")))
                with ThreadPoolExecutor(max_workers=jobs) as pool:
                    results = list(
                        pool.map(
                            partial(
                                compile_kernel,
                                backend=selected,
                                compiler=cc,
                                workspace=workspace,
                                macos=macos,
                            ),
                            sources,
                        )
                    )
                index = _KernelIndex(
                    symbols=tuple(sorted(symbol for symbol, _ in results))
                )
                response = workspace / "objects.rsp"
                response.write_text(
                    "\n".join(
                        '"' + path.as_posix().replace('"', '\\"') + '"'
                        for _, path in sorted(results)
                    )
                )
                directory = native / "kernels" / selected
                directory.mkdir(parents=True)
                _run(
                    [
                        *cc,
                        "-s",
                        "-dynamiclib" if macos else "-shared",
                        f"@{response}",
                        "-lm",
                        *(["-ldl"] if "linux" in target else []),
                        "-o",
                        str(directory / "kernels.so"),
                    ],
                    workspace=workspace,
                    timeout=LINK_TIMEOUT,
                )
                (directory / "index.json").write_text(index.model_dump_json() + "\n")
                print(f"  Built {len(index.symbols)} {selected} kernels", flush=True)
            for kind in workers:
                cxx = [zig, "c++", *compiler[2:]]
                if kind == "metal":
                    cxx = [
                        zig,
                        "c++",
                        "-target",
                        target,
                        "-mcpu=baseline",
                        "--sysroot",
                        str(sdk),
                        "-L",
                        "/usr/lib",
                        "-isystem",
                        str(sdk / "usr/include"),
                        "-F",
                        "/System/Library/Frameworks",
                    ]
                worker = (
                    native / "backends" / kind / ("worker.exe" if windows else "worker")
                )
                worker.parent.mkdir(parents=True)
                harness = native / "bench" / f"{kind}.so"
                harness.parent.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        *cxx,
                        "-O3",
                        "-s",
                        "-std=c++20",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wpedantic",
                        "-ffp-contract=off",
                        "-municode" if windows else "-pthread",
                        "-I",
                        str(_KERNEL_ROOT),
                        *_backend_sources(kind),
                        *(["-ldl"] if "linux" in target else []),
                        "-o",
                        str(worker),
                    ],
                    workspace=workspace,
                    timeout=LINK_TIMEOUT,
                )
                _run(
                    [
                        *cxx,
                        *(flag for flag in _FLAGS if flag != "-std=c11"),
                        "-s",
                        "-std=c++20",
                        *([] if windows else ["-pthread"]),
                        "-dynamiclib" if macos else "-shared",
                        "-I",
                        str(_KERNEL_ROOT),
                        *_backend_sources(kind, harness=True),
                        *(["-ldl"] if "linux" in target else []),
                        "-o",
                        str(harness),
                    ],
                    workspace=workspace,
                    timeout=LINK_TIMEOUT,
                )
            for path in native.rglob("*"):
                if path.suffix in {".lib", ".pdb"}:
                    path.unlink()
            builder = WheelBuilder(str(ROOT))
            data = builder.get_default_build_data()
            builder.set_build_data_defaults(data)
            data.update(tag=f"py3-none-{tag}", pure_python=False)
            data["force_include"][str(native)] = "redwood/_native"
            with builder.config.set_build_data(data):
                wheel = builder.build_standard(str(dist), **data)
            destination = dist / name
            if destination.exists():
                shutil.rmtree(destination)
            native.replace(destination)
            wheels.append(wheel)
            print(f"Built {wheel}", flush=True)

    host = (
        "macos-arm64"
        if platform.machine().lower() in {"arm64", "aarch64"}
        else "macos-x86_64"
    )
    subprocess.run(
        ["uv", "run", "task", "check"],
        check=True,
        env={
            **os.environ,
            "REDWOOD_CPU_WORKER": str(dist / host / "backends/cpu/worker"),
        },
    )
    changes = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if current != head or any(
        line[3:] not in {"pyproject.toml", "uv.lock"} for line in changes.splitlines()
    ):
        raise RuntimeError("Worktree changed while shipping; refusing to publish")
    subprocess.run(["uv", "publish", *wheels], check=True)
    subprocess.run(["git", "add", "pyproject.toml", "uv.lock"], check=True)
    subprocess.run(["git", "commit", "-m", f"chore: release {release_tag}"], check=True)
    subprocess.run(
        ["git", "tag", "-a", release_tag, "-m", f"Release {release_tag}"], check=True
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Shipping cancelled.") from None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Shipping failed: {error}") from None
