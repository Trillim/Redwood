from __future__ import annotations

import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _VERSION_ROOT


def _setup() -> None:
    package = Path(__file__).parent
    native = package / "_native"
    if not native.is_dir():
        return
    worker = "worker.exe" if sys.platform == "win32" else "worker"
    moves = [
        (source, _VERSION_ROOT / source.relative_to(native))
        for source in sorted(native.rglob("*"))
        if source.is_file()
    ]
    moves.extend(
        (source.parent, Path.cwd() / ".agents/skills" / source.parent.name)
        for source in sorted((package / "skills").glob("*/SKILL.md"))
    )
    if not moves:
        return
    for backend in sorted((native / "kernels").glob("*")):
        if backend.is_dir():
            (_VERSION_ROOT / "kernels" / backend.name / "custom").mkdir(
                parents=True, exist_ok=True
            )
    (_VERSION_ROOT / "compiled").mkdir(parents=True, exist_ok=True)
    for source, destination in moves:
        if destination.exists():
            valid = destination.is_file() if source.is_file() else destination.is_dir()
            if not valid:
                raise RuntimeError(f"invalid setup destination: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Shipped files are immutable. A first-use race may require a forced reinstall.
        with TemporaryDirectory(prefix=".setup-", dir=destination.parent) as temporary:
            staged = Path(temporary) / source.name
            shutil.move(str(source), staged)
            if source.name == worker and sys.platform != "win32":
                staged.chmod(staged.stat().st_mode | 0o111)
            staged.replace(destination)
