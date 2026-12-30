from __future__ import annotations

import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from redwood.compiler.weights.nemo import _extract_nemo
from redwood.compiler.weights.reader import _load_checkpoint

from .helpers import FIXTURES


def test_nemo_stages_only_state_dict_and_tokenizer(tmp_path: Path) -> None:
    with tarfile.open(tmp_path / "model.nemo", "w") as archive:
        archive.add(FIXTURES / "views.pth", arcname="./model_weights.ckpt")
        tokenizer = tarfile.TarInfo(
            "./705f11d22dc04b169effc35ce5cd1361_tokenizer.model"
        )
        tokenizer.size = 3
        archive.addfile(tokenizer, BytesIO(b"spm"))
        archive.addfile(tarfile.TarInfo("../escape"))
        archive.addfile(tarfile.TarInfo("model_config.yaml"))

    staged = _extract_nemo(tmp_path, tmp_path / "staged")
    assert {p.name for p in staged.iterdir()} == {"model.pt", "tokenizer.model"}
    assert not (tmp_path / "escape").exists()
    assert (staged / "tokenizer.model").read_bytes() == b"spm"
    assert _load_checkpoint("Model", staged).tensors["weight"].shape == (2, 5)


@pytest.mark.parametrize("name", ["model_weights.ckpt", "tokenizer.model"])
def test_nemo_rejects_links(name: str, tmp_path: Path) -> None:
    source = tmp_path / "model.nemo"
    with tarfile.open(source, "w") as archive:
        link = tarfile.TarInfo(name)
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside"
        archive.addfile(link)

    with pytest.raises(ValueError, match="invalid or duplicate NeMo member"):
        _extract_nemo(source, tmp_path / "staged")


def test_nemo_rejects_malformed_archive(tmp_path: Path) -> None:
    source = tmp_path / "model.nemo"
    source.write_bytes(b"not a tar archive")
    with pytest.raises(ValueError, match="invalid NeMo checkpoint"):
        _extract_nemo(source, tmp_path / "staged")


def test_nemo_requires_top_level_weights(tmp_path: Path) -> None:
    source = tmp_path / "model.nemo"
    with tarfile.open(source, "w") as archive:
        archive.add(FIXTURES / "views.pth", arcname="../model_weights.ckpt")

    with pytest.raises(ValueError, match="missing model_weights.ckpt"):
        _extract_nemo(source, tmp_path / "staged")
    assert not (tmp_path / "model_weights.ckpt").exists()
