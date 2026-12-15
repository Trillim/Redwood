from __future__ import annotations

import ctypes as c
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ... import _VERSION_ROOT
from ..toolchain import _compilers
from .kernel_dataclasses import _Backend
from .kernel_pydantic_models import _KernelIndex, _KernelRequest
from .native import _CAPABILITY_FLAGS, _load_library, _read_capabilities, _read_schema

_KERNEL_ROOT = Path(__file__).resolve().parents[2] / "kernels"
_HEADER_ROOT = (
    _KERNEL_ROOT
    if (_KERNEL_ROOT / "common.h").is_file()
    else _KERNEL_ROOT.parent / "include"
)
_FLAGS = (
    "-O3",
    "-std=c11",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
    "-fPIC",
    "-fvisibility=hidden",
)


@contextmanager
def _locked(destination: Path) -> Generator[None]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".{destination.name}.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.write(b"\0")
            lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _run(
    command: list[str], *, workspace: Path | None = None, timeout: float | None = None
) -> None:
    with ExitStack() as temporary:
        environment = None
        if Path(command[0]).stem.lower() == "zig":
            environment = os.environ.copy()
            # Zig progress IPC refers to a descriptor we do not pass to children.
            environment.pop("ZIG_PROGRESS", None)
            directory = workspace or Path(
                temporary.enter_context(
                    tempfile.TemporaryDirectory(prefix="redwood-build-")
                )
            )
            environment["ZIG_GLOBAL_CACHE_DIR"] = str(directory / ".zig/global")
            environment["ZIG_LOCAL_CACHE_DIR"] = str(directory / ".zig/local")
        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP
        process = subprocess.Popen(
            command,
            start_new_session=sys.platform != "win32",
            creationflags=creation_flags,
            env=environment,
        )
        try:
            status = process.wait(timeout=timeout)
            if status:
                raise subprocess.CalledProcessError(status, command)
        except BaseException:
            if process.poll() is None:
                try:
                    if sys.platform == "win32":
                        process.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        os.killpg(process.pid, signal.SIGTERM)
                except OSError:
                    pass
                try:
                    process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    try:
                        if sys.platform == "win32":
                            process.kill()
                        else:
                            os.killpg(process.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    process.wait()
            raise


def _host_backend() -> _Backend:
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64", "i386", "i686"}:
        return "x86"
    if machine in {"aarch64", "arm64", "armv7l", "armv8l"}:
        return "neon"
    return "scalar"


def _kernel_symbol(source: Path, assembly: bytes, *, leading_underscore: bool) -> str:
    defined: set[bytes] = set(re.findall(rb"^([A-Za-z_]\w*):", assembly, re.MULTILINE))
    exported: set[str] = {
        name.decode("ascii")
        for name in re.findall(
            rb"^\s*\.(?:globl|global)\s+([A-Za-z_]\w*)", assembly, re.MULTILINE
        )
        if name in defined
    }
    if leading_underscore:
        exported = {name.removeprefix("_") for name in exported}
    suffixes = ("", "_rdl", "_parameters", "_capabilities")
    roots = [
        name[:-4]
        for name in exported
        if name.endswith("_rdl")
        and {name[:-4] + suffix for suffix in suffixes} == exported
    ]
    if len(roots) != 1:
        raise ValueError(f"{source}: expected one kernel with four exported functions")
    return roots[0]


def _embed_metal(source: Path, name: str, assembly: Path) -> None:
    # Link just the ABI metadata before the shader symbols exist.
    metadata = assembly.with_suffix(".metadata.dylib")
    _run(
        [
            "clang",
            "-dynamiclib",
            "-Wl,-dead_strip",
            f"-Wl,-exported_symbol,_{name}_capabilities",
            str(assembly),
            "-o",
            str(metadata),
        ]
    )
    required = _read_capabilities(_load_library(metadata), name)
    metal31 = required & _CAPABILITY_FLAGS["metal"]["metal_bf16"]
    tools = os.environ.get("REDWOOD_METAL_TOOLCHAIN")
    shader = assembly.with_suffix(".metal")
    air = assembly.with_suffix(".air")
    library = assembly.with_suffix(".metallib")
    shutil.copyfile(source, shader)
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    compiler = (
        [str(Path(tools) / "metal")] if tools else ["xcrun", "-sdk", "macosx", "metal"]
    )
    linker = (
        [str(Path(tools) / "metallib")]
        if tools
        else ["xcrun", "-sdk", "macosx", "metallib"]
    )
    _run(
        [
            *compiler,
            "-std=metal3.1" if metal31 else "-std=metal3.0",
            "-mmacosx-version-min=14.0" if metal31 else "-mmacosx-version-min=13.0",
            "-isysroot",
            sdk,
            "-O3",
            "-c",
            str(shader),
            "-o",
            str(air),
        ]
    )
    _run([*linker, str(air), "-o", str(library)])
    # Append the library to the host assembly so each kernel still produces one object.
    path = json.dumps(str(library.resolve()), ensure_ascii=False)
    start, end = f"_{name}_metal_start", f"_{name}_metal_end"
    with assembly.open("a") as stream:
        stream.write(
            f"\n.section __TEXT,__const\n.p2align 4\n"
            f".private_extern {start}\n{start}:\n"
            f".incbin {path}\n"
            f".private_extern {end}\n{end}:\n"
        )


def _build(request: _KernelRequest, *, progress: Callable[[str], None]) -> None:
    backend = request.backend or _host_backend()
    compilers = (("clang",),) if backend == "metal" else _compilers()
    destination = _build_backend(backend, request.sources, compilers, progress)
    progress(f"Built {backend} custom kernels in {destination}")


def _build_builtin(
    backend: _Backend | None = None, *, progress: Callable[[str], None]
) -> None:
    backends: tuple[_Backend, ...] = (
        (backend,)
        if backend is not None
        else tuple(dict.fromkeys(("scalar", _host_backend())))
    )
    compilers = (("clang",),) if backend == "metal" else _compilers()
    for selected_backend in backends:
        sources = tuple(
            sorted((_KERNEL_ROOT / selected_backend).rglob("*.c"))
            + (
                sorted((_KERNEL_ROOT / "scalar").rglob("*.c"))
                if selected_backend not in ("scalar", "metal")
                else []
            )
        )
        destination = _build_backend(
            selected_backend, sources, compilers, progress, builtin=True
        )
        progress(f"Built {selected_backend} kernels in {destination}")


def _build_backend(
    backend: _Backend,
    sources: tuple[Path, ...],
    compilers: tuple[tuple[str, ...], ...],
    progress: Callable[[str], None],
    *,
    builtin: bool = False,
) -> Path:
    if backend == "metal":
        if sys.platform != "darwin" or _host_backend() != "neon":
            raise ValueError("Metal kernels require an Apple Silicon Mac")
    elif backend != "scalar" and backend != _host_backend():
        raise ValueError(
            f"cannot build {backend} kernels on a {platform.machine()} host"
        )
    if not sources:
        raise ValueError(f"no kernel sources for {backend}")
    parent = _VERSION_ROOT / "kernels"
    destination = parent / backend
    with _locked(destination):
        destination.mkdir(exist_ok=True)
        directory = destination.resolve()
        reserved: set[str] = set()
        if (
            not builtin
            and (directory / "index.json").is_file()
            != (directory / "kernels.so").is_file()
        ):
            raise ValueError(f"incomplete built-in kernel installation: {destination}")
        if not builtin and (directory / "index.json").is_file():
            reserved.update(
                _KernelIndex.model_validate_json(
                    (directory / "index.json").read_bytes()
                ).symbols
            )
        installed: _KernelIndex | None = None
        if (directory / "custom_index.json").is_file():
            custom = _KernelIndex.model_validate_json(
                (directory / "custom_index.json").read_bytes()
            )
            if builtin:
                reserved.update(custom.symbols)
            else:
                installed = custom
                conflicts = reserved.intersection(custom.symbols)
                if conflicts:
                    raise ValueError(
                        f"custom kernels conflict with built-in kernels: {', '.join(sorted(conflicts))}"
                    )
        library_name = "kernels.so" if builtin else "custom_kernels.so"
        index_name = "index.json" if builtin else "custom_index.json"
        library_new = directory / f".{library_name}.new"
        index_new = directory / f".{index_name}.new"
        failures: list[str] = []
        for compiler in compilers:
            progress(f"Building {backend} kernels with {' '.join(compiler)}")
            # Zig can emit literal NUL bytes in verbose assembly comments.
            emit_flags = [*_FLAGS, "-fno-verbose-asm"]
            if Path(compiler[0]).stem.lower() == "zig":
                # Zig reports an internal -c as unused in assembly-output mode.
                emit_flags.append("-Wno-unused-command-line-argument")
            temporary = Path(tempfile.mkdtemp(prefix=".build-", dir=directory))
            objects = temporary / "objects" if builtin else directory / "custom"
            had_objects = objects.is_dir()
            try:
                symbols = set(installed.symbols if installed is not None else ())
                updated: set[str] = set()
                for source in sources:
                    compiled_source = source
                    if backend != "scalar" and source.is_relative_to(
                        _KERNEL_ROOT / "scalar"
                    ):
                        compiled_source = temporary / "source.c"
                        compiled_source.write_text(
                            source.read_text().replace(
                                "redwood_scalar_", f"redwood_{backend}_scalar_"
                            )
                        )
                    assembly = temporary / "kernel.s"
                    _run(
                        [
                            *compiler,
                            *emit_flags,
                            "-I",
                            str(_HEADER_ROOT),
                            "-S",
                            str(compiled_source),
                            "-o",
                            str(assembly),
                        ],
                        workspace=temporary,
                    )
                    name = _kernel_symbol(
                        source,
                        assembly.read_bytes(),
                        leading_underscore=sys.platform == "darwin"
                        or (sys.platform == "win32" and c.sizeof(c.c_void_p) == 4),
                    )
                    if name in reserved:
                        other = "custom" if builtin else "built-in"
                        raise RuntimeError(
                            f"kernel '{name}' conflicts with {other} kernels; "
                            "use a unique symbol"
                        )
                    if name in updated:
                        raise ValueError(f"duplicate kernel symbol: {name}")
                    if backend == "metal":
                        _embed_metal(source, name, assembly)
                    objects.mkdir(exist_ok=True)
                    output = objects / f".{name}.new.o"
                    updated.add(name)
                    _run(
                        [*compiler, "-c", str(assembly), "-o", str(output)],
                        workspace=temporary,
                    )
                    symbols.add(name)
                (temporary / "source.c").unlink(missing_ok=True)
                (temporary / "kernel.s").unlink()
                index = _KernelIndex(symbols=tuple(sorted(symbols)))
                backend_object = temporary / "backend.o"
                _run(
                    [
                        *compiler,
                        "-r",
                        *(
                            str(
                                objects
                                / (f".{name}.new.o" if name in updated else f"{name}.o")
                            )
                            for name in index.symbols
                        ),
                        "-o",
                        str(backend_object),
                    ],
                    workspace=temporary,
                )
                _run(
                    [
                        *compiler,
                        "-dynamiclib" if sys.platform == "darwin" else "-shared",
                        str(backend_object),
                        "-lm",
                        "-o",
                        str(library_new),
                    ],
                    workspace=temporary,
                )
                library = _load_library(library_new)
                for name in index.symbols:
                    _read_capabilities(library, name)
                    _read_schema(library, name)
                index_new.write_text(index.model_dump_json() + "\n")
                shutil.rmtree(temporary / ".zig", ignore_errors=True)
                backend_object.unlink(missing_ok=True)
            except BaseException as error:
                shutil.rmtree(temporary)
                for name in updated:
                    (objects / f".{name}.new.o").unlink(missing_ok=True)
                library_new.unlink(missing_ok=True)
                index_new.unlink(missing_ok=True)
                if not had_objects and objects.is_dir() and not any(objects.iterdir()):
                    objects.rmdir()
                if not isinstance(
                    error, (OSError, ValueError, subprocess.CalledProcessError)
                ):
                    raise
                failures.append(f"{' '.join(compiler)}: {error}")
                continue
            break
        else:
            raise RuntimeError("all C compilers failed:\n" + "\n".join(failures))
        targets = (
            []
            if builtin
            else [
                (objects / f".{name}.new.o", objects / f"{name}.o")
                for name in sorted(updated)
            ]
        ) + [
            (library_new, directory / library_name),
            (index_new, directory / index_name),
        ]
        backups: dict[Path, Path] = {}
        try:
            for i, (_, target) in enumerate(targets):
                if target.exists():
                    backup = temporary / f"backup-{i}"
                    os.link(target, backup)
                    backups[target] = backup
            try:
                for staged, target in targets:
                    staged.replace(target)
            except BaseException:
                for _, target in reversed(targets):
                    if target in backups:
                        backups[target].replace(target)
                    else:
                        target.unlink(missing_ok=True)
                raise
            if not builtin:
                for path in objects.glob("*.o"):
                    if path.stem not in symbols:
                        path.unlink()
        finally:
            for staged, _ in targets:
                staged.unlink(missing_ok=True)
            shutil.rmtree(temporary)
            if not had_objects and objects.is_dir() and not any(objects.iterdir()):
                objects.rmdir()
    return destination


def _backend_sources(backend: str, *, harness: bool = False) -> list[str]:
    root = _KERNEL_ROOT.parent / "backends"
    common = root / "common"
    sources = [common / "execution.cpp"] if harness else sorted(common.glob("*.cpp"))
    sources.extend(sorted((root / backend).glob("*.cpp")))
    arguments = [str(source) for source in sources]
    if backend == "metal":
        arguments.extend(
            [
                "-isystem",
                str(root / "metal/vendor"),
                "-fblocks",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
            ]
        )
    return arguments


@contextmanager
def _build_harness(backend: str) -> Generator[Path]:
    installed = _VERSION_ROOT / "bench" / f"{backend}.so"
    if installed.is_file():
        yield installed
        return
    source = _KERNEL_ROOT.parent / "backends" / backend / "native.cpp"
    if not source.is_file():
        raise FileNotFoundError(
            f"{backend} benchmark library not found: {installed}. "
            "Run 'redwood version' to initialize the installed wheel or "
            "force reinstall the package if the executables are deleted."
        )
    flags = (
        *(flag for flag in _FLAGS if flag != "-std=c11"),
        "-std=c++20",
        *(("-pthread",) if sys.platform != "win32" else ()),
        "-dynamiclib" if sys.platform == "darwin" else "-shared",
    )
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="redwood-benchmark-") as name:
        directory = Path(name)
        output = directory / "native.so"
        for compiler in (("clang++",),) if backend == "metal" else _compilers(cxx=True):
            try:
                _run(
                    [
                        *compiler,
                        *flags,
                        "-I",
                        str(_HEADER_ROOT),
                        *_backend_sources(backend, harness=True),
                        *(["-ldl"] if sys.platform == "linux" else []),
                        "-o",
                        str(output),
                    ],
                    workspace=directory,
                )
            except (OSError, subprocess.CalledProcessError) as error:
                failures.append(f"{' '.join(compiler)}: {error}")
                continue
            yield output
            return
    raise RuntimeError(
        f"all C++ compilers failed for {backend} benchmark helper:\n"
        + "\n".join(failures)
    )
