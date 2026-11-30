from __future__ import annotations

import csv
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _VERSION_ROOT


def _setup() -> None:
    package = Path(__file__).parent
    native = package / "_native"
    if not native.is_dir():
        return
    worker = "worker.exe" if sys.platform == "win32" else "worker"
    backends = sorted(path.name for path in (native / "kernels").iterdir())
    paths = [Path("backends/cpu") / worker, Path("bench/native.so")]
    for backend in backends:
        paths.extend(
            Path("kernels") / backend / name for name in ("kernels.so", "index.json")
        )
        (_VERSION_ROOT / "kernels" / backend / "custom").mkdir(
            parents=True, exist_ok=True
        )
    (_VERSION_ROOT / "compiled").mkdir(parents=True, exist_ok=True)
    moves = [(native / relative, _VERSION_ROOT / relative) for relative in paths]
    # RECORD retains skill names after their directories have moved.
    record = distribution("redwood-trillim").read_text("RECORD") or ""
    skills = set()
    for name, _, _ in csv.reader(record.splitlines()):
        path = Path(name)
        if (
            len(path.parts) == 4
            and path.parts[:2] == ("redwood", "skills")
            and path.name == "SKILL.md"
        ):
            skills.add(path.parts[2])
    moves.extend(
        (package / "skills" / name, Path.cwd() / ".agents/skills" / name)
        for name in sorted(skills)
    )
    for source, destination in moves:
        if destination.exists():
            continue
        if not source.exists():
            raise RuntimeError(
                f"missing bundled asset: {source.relative_to(package)}. "
                "Force-reinstall Redwood to restore moved assets."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Shipped files are immutable. A first-use race may require a forced reinstall.
        with TemporaryDirectory(prefix=".setup-", dir=destination.parent) as temporary:
            staged = Path(temporary) / source.name
            shutil.move(str(source), staged)
            if source.name == worker and sys.platform != "win32":
                staged.chmod(staged.stat().st_mode | 0o111)
            staged.replace(destination)
