from pathlib import Path

import numpy as np
import pytest

from redwood.compiler.compile import _compile_model
from redwood.compiler.compiler_pydantic_models import _CompileRequest
from redwood.compiler.weights.prepare import _prepare, _RecipeCheckpoint
from redwood.compiler.weights.resolve import _entry
from redwood.compiler.weights.weights_pydantic_models import _CheckpointConfig

from .helpers import checkpoint, raw


def test_recipe_preserves_original_weights_and_packed_bits(tmp_path: Path) -> None:
    file = checkpoint(
        tmp_path / "model.safetensors",
        {
            "x": ("BF16", (2,), bytes.fromhex("803f00c0")),
            "bits": ("F8_E4M3", (2,), bytes([127, 255])),
        },
    )
    original = file.read_bytes()

    def prepare(checkpoints: dict[str, _RecipeCheckpoint]) -> None:
        cp = checkpoints["base"]
        src = cp.load()
        cp.reinterpret("bits", "uint8")
        cp.put("y", src["x"].astype(np.float32) * 2, dtype="bf16")
        joined = cp.allocate("table", (4,), dtype="bf16")
        joined[:2] = cp.raw("x")
        joined[2:] = cp.raw("x")[::-1]

    result = _prepare(prepare, {"base": file}, tmp_path)["base"]

    def contents(key: str) -> bytes:
        return raw(_entry(result, key, _CheckpointConfig()))

    assert contents("x") == bytes.fromhex("803f00c0")
    assert contents("y") == bytes.fromhex("004080c0")
    assert contents("table") == bytes.fromhex("803f00c000c0803f")
    assert contents("bits") == bytes([127, 255])
    assert file.read_bytes() == original


def test_recipe_rejects_incompatible_reinterpretation(tmp_path: Path) -> None:
    file = checkpoint(tmp_path / "model.safetensors", {"x": ("U8", (1,), b"x")})
    cp = _RecipeCheckpoint("base", file, tmp_path)
    cp.load()
    with pytest.raises(ValueError, match="element size"):
        cp.reinterpret("x", "fp32")


def test_failed_recipe_cleans_scratch_and_output(tmp_path: Path) -> None:
    rdl = tmp_path / "example.rdl"
    rdl.write_text("""from redwood.rdl import *
from pathlib import Path

def prepare(checkpoints):
    cp = checkpoints["base"]
    array = cp.allocate("x", (2,), dtype="fp32")
    (cp.path / "observed").write_text(str(array.filename))
    raise ValueError("bad source shape")

with Graph() as graph:
    Output(Constant(Model("base")["x"]), name="value")
""")
    request = _CompileRequest(
        rdl_path=rdl, checkpoints={"base": tmp_path}, output=tmp_path / "bundle"
    )
    with pytest.raises(ValueError, match="bad source shape"):
        _compile_model(request)
    assert not Path((tmp_path / "observed").read_text()).parent.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["example.rdl", "observed"]
