from __future__ import annotations

import shutil
import tarfile
from pathlib import Path

from .reader import _TORCH_SUFFIXES

_NATIVE = _TORCH_SUFFIXES | {".safetensors", ".gguf"}


def _extract_nemo(source: Path, destination: Path) -> Path:
    """Stage a NeMo state dict and optional SentencePiece model for the usual readers."""
    if source.is_dir():
        candidates = []
        for path in source.iterdir():
            if path.suffix.lower() == ".nemo" and path.is_file():
                candidates.append(path)
            elif (
                Path(path.name.removesuffix(".index.json")).suffix.lower() in _NATIVE
                and path.is_file()
            ):
                return source
        if not candidates:
            return source
        if len(candidates) > 1:
            raise ValueError(f"specify a single NeMo archive in {source}")
        source = candidates[0]
    elif source.suffix.lower() != ".nemo":
        return source

    destination.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    try:
        with tarfile.open(source) as archive:
            for member in archive:
                name = member.name.removeprefix("./")
                if name == "model_weights.ckpt":
                    target = "model.pt"
                elif name == "tokenizer.model" or (
                    "/" not in name and name.endswith("_tokenizer.model")
                ):
                    target = "tokenizer.model"
                else:
                    continue

                # Never extract archive paths, links, or code from the checkpoint.
                if target in written or not member.isfile() or member.issparse():
                    raise ValueError(f"invalid or duplicate NeMo member: {member.name}")
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"cannot read NeMo member: {member.name}")
                with stream, (destination / target).open("xb") as output:
                    shutil.copyfileobj(stream, output, length=1 << 20)
                written.add(target)
    except (tarfile.TarError, EOFError) as error:
        raise ValueError(f"invalid NeMo checkpoint {source}: {error}") from error
    if "model.pt" not in written:
        raise ValueError(f"missing model_weights.ckpt in {source}")
    return destination
