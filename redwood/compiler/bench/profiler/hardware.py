from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .... import _VERSION_ROOT
from ...kernels import build
from ...kernels.build import _HEADER_ROOT, _KERNEL_ROOT, _build_harness, _locked
from ...kernels.catalog import _available_capabilities, _discover
from ...kernels.kernel_dataclasses import _Backend
from ...kernels.native import _CAPABILITY_FLAGS
from ...toolchain import _require_backend
from ..benchmark import _MAX_BYTES
from .measure import _invoke
from .profiler_dataclasses import _Environment, _Hardware, _Roof
from .profiler_pydantic_models import _Input, _Request
from .workload import _workload


def _harness(kind: str) -> Path:
    installed = _VERSION_ROOT / "bench" / f"{kind}.so"
    if installed.is_file():
        return installed
    # A source checkout otherwise rebuilds the C++ harness on every edit.
    source = _KERNEL_ROOT.parent / "backends"
    digest = hashlib.sha256(str((platform.machine(), os.getenv("CXX"))).encode())
    for path in [_HEADER_ROOT / "common.h", *sorted(source.rglob("*"))]:
        if path.suffix in (".h", ".hpp", ".cpp"):
            digest.update(path.read_bytes())
    path = installed.parent / digest.hexdigest()[:16] / "bench" / installed.name
    with _locked(path):
        if not path.exists():
            with (
                _build_harness(kind) as built,
                TemporaryDirectory(dir=path.parent) as folder,
            ):
                staged = Path(folder) / path.name
                shutil.copyfile(built, staged)
                staged.replace(path)
    return path


def _environment(req: _Request) -> _Environment:
    _require_backend(req.backend)
    backends: list[_Backend] = [req.backend]
    if (
        req.backend != "scalar"
        and not req.no_check
        and not req.parity
        and req.target not in ("list", "calibrate")
    ):
        backends.append("scalar")
    harness: dict[_Backend, Path] = {}
    features: dict[_Backend, int] = {}
    for backend in backends:
        path = _harness("metal" if backend == "metal" else "cpu")
        harness[backend] = path
        # Prime the matcher’s capability cache from the same harness we time.
        previous = build._VERSION_ROOT
        try:
            build._VERSION_ROOT = path.parents[1]
            features[backend] = _available_capabilities(backend)
        finally:
            build._VERSION_ROOT = previous
    if (
        req.target.endswith(".c")
        and (not req.against or req.against.endswith(".c"))
        and (req.no_roof or (req.bandwidth and req.peak))
        and (req.no_check or req.parity or req.reference or req.backend != "scalar")
    ):
        backends.remove(req.backend)
    if req.reference and req.backend != "scalar":
        backends.remove("scalar")
    return _Environment(harness, features, _discover(tuple(backends)))


def _device() -> str:
    device = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        device = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                device = line.partition(":")[2].strip()
                break
    return device


def _hardware(env: _Environment, req: _Request) -> _Hardware:
    return _Hardware(
        _device(),
        platform.platform(),
        os.cpu_count(),
        req.backend,
        None if req.backend == "metal" else req.threads or 1,
        [
            name
            for name, bit in _CAPABILITY_FLAGS[req.backend].items()
            if bit & env.features[req.backend]
        ],
    )


def _calibrate(env: _Environment, req: _Request) -> _Roof:
    """Measure sustained FP32 rates through the same backend and pool."""
    available = {
        k.name: k
        for k in reversed(env.stock)
        if k.backend == req.backend
        and k.library.name == "kernels.so"
        and not k.capabilities & ~env.features[req.backend]
    }

    def probe(
        names: tuple[str, ...], dimension: int, matrix: bool
    ) -> tuple[float, str]:
        for name in names:
            kernel = available.get(f"redwood_{req.backend}_{name}")
            if kernel is None:
                continue
            size = dimension
            if name == "scalar_matmul" or (
                name == "matmul" and req.backend == "scalar"
            ):
                size = 128
            shape = (size, size) if matrix else (size,)
            inputs = {key: _Input(shape=shape) for key in ("a", "b")}
            job = _workload(env, kernel, inputs, {}, req.threads or 1, 0, check=False)
            batch = req.batch or 1
            samples, _, _ = _invoke(
                job.target, env.harness[req.backend], _MAX_BYTES, repeats=7, batch=batch
            )
            work = 2 * size**3 if matrix else 12 * size
            rate = work * batch / median(samples[2:]) / 1e9
            return rate, f"{kernel.name} fp32 {shape}"
        raise ValueError(
            "missing calibration kernels, set --peak and --bandwidth or use --no-roof"
        )

    additions = {
        "x86": ("add_avx2", "scalar_add"),
        "metal": ("add",),
        "neon": ("add",),
        "scalar": ("add",),
    }
    products = {
        "x86": ("scalar_blas_matmul", "matmul_blocked_avx2", "scalar_matmul"),
        "neon": ("matmul_blas", "matmul"),
        "scalar": ("blas_matmul", "matmul"),
        "metal": ("matmul",),
    }
    bandwidth, source = (
        (req.bandwidth, "override")
        if req.bandwidth
        else probe(additions[req.backend], 8 * 1024**2, False)
    )
    peak, compute = (
        (req.peak, "override") if req.peak else probe(products[req.backend], 512, True)
    )
    return _Roof(bandwidth, peak, source, compute)
