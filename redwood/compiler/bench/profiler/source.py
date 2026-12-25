from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from .... import _VERSION_ROOT
from ...kernels import build, catalog
from ...kernels.kernel_dataclasses import _Backend, _Kernel
from ...kernels.kernel_pydantic_models import _KernelRequest
from ...toolchain import _compilers
from .profiler_pydantic_models import _Request


def _source_text(backend: _Backend, path: Path) -> str:
    text = path.read_text()
    # The stock build renames scalar fallbacks by path. Bench copies lose that path.
    if backend in ("neon", "x86"):
        return text.replace("redwood_scalar_", f"redwood_{backend}_scalar_")
    return text


def _build_source(backend: _Backend, path: Path, root: Path) -> Path:
    request = _KernelRequest(sources=(path,), backend=backend)
    source = request.sources[0]
    root.mkdir()
    local = root / source.name
    local.write_text(
        "#define REDWOOD_BENCH_BEGIN(name) ((void)0)\n"
        "#define REDWOOD_BENCH_END(name) ((void)0)\n" + _source_text(backend, source)
    )
    compilers = (("clang",),) if backend == "metal" else _compilers()
    toolchain = []
    for cc in compilers:
        binary = shutil.which(cc[0])
        toolchain.append(
            (cc, binary, Path(binary).stat().st_mtime_ns if binary else None)
        )
    key = (
        platform.platform(),
        backend,
        source.name,
        toolchain,
        os.getenv("SDKROOT"),
        os.getenv("DEVELOPER_DIR"),
        os.getenv("CPATH"),
    )
    digest = hashlib.sha256(repr(key).encode())
    for dependency in (local, build._HEADER_ROOT / "common.h", Path(build.__file__)):
        digest.update(dependency.read_bytes())
    dest = _VERSION_ROOT / "bench" / "sources" / digest.hexdigest()

    # Publish complete libraries so a cancelled compile cannot poison the cache.
    previous = build._VERSION_ROOT
    try:
        with build._locked(dest):
            if not dest.exists():
                build._VERSION_ROOT = root / "build"
                build._build_backend(backend, (local,), compilers, lambda _: None)
                build._VERSION_ROOT.rename(dest)
        return dest
    finally:
        build._VERSION_ROOT = previous


def _source(req: _Request, path: str, root: Path) -> tuple[_Kernel, ...]:
    previous = catalog._VERSION_ROOT
    try:
        catalog._VERSION_ROOT = _build_source(req.backend, Path(path), root)
        return catalog._discover((req.backend,))
    finally:
        catalog._VERSION_ROOT = previous


def _compile(
    source: Path, output: Path, *, metal: str | None = None, profile: bool = False
) -> None:
    compilers = (("clang",),) if metal else _compilers()
    failures = []
    for cc in compilers:
        try:
            flags = [*cc, *build._FLAGS, "-I", str(build._HEADER_ROOT)]
            if profile:
                flags.extend(("-include", str(Path(__file__).with_name("profile.h"))))
            obj = output.with_suffix(".o")
            if metal:
                assembly = output.with_suffix(".s")
                build._run([*flags, "-S", str(source), "-o", str(assembly)])
                build._embed_metal(source, metal, assembly)
                build._run([*cc, "-c", str(assembly), "-o", str(obj)])
            else:
                build._run([*flags, "-c", str(source), "-o", str(obj)])
            build._link_kernels(
                cc,
                [obj],
                output,
                workspace=output.parent,
                macos=sys.platform == "darwin",
                linux=sys.platform == "linux",
            )
            return
        except (OSError, subprocess.CalledProcessError) as error:
            failures.append(str(error))
    raise RuntimeError("benchmark compilation failed: " + "\n".join(failures))


def _instrument(req: _Request, name: str, directory: Path) -> Path:
    output = directory / "instrumented.so"
    source = directory / "instrumented.c"
    source.write_text(_source_text(req.backend, Path(req.target).expanduser()))
    _compile(
        source,
        output,
        metal=name if req.backend == "metal" else None,
        profile=True,
    )
    return output


@cache
def _batch_library() -> Path:
    source = Path(__file__).with_name("batch.c")
    digest = hashlib.sha256(platform.machine().encode())
    digest.update(source.read_bytes())
    digest.update((build._HEADER_ROOT / "common.h").read_bytes())
    dest = _VERSION_ROOT / "bench" / f"batch-{digest.hexdigest()[:16]}.so"
    with build._locked(dest):
        if not dest.exists():
            with TemporaryDirectory(dir=dest.parent) as folder:
                staged = Path(folder) / dest.name
                _compile(source, staged)
                staged.replace(dest)
    return dest
