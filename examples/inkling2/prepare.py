"""Expose the checkpoint's packed expert bytes and decoding tables to RDL."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, TypeAdapter
from safetensors import safe_open


class _Tensor(BaseModel):
    dtype: str
    shape: list[int]
    data_offsets: tuple[int, int]


def _tables() -> dict[str, NDArray[np.float32]]:
    code = np.arange(256)
    fp4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    fp4 = np.concatenate([fp4, -fp4])
    pairs = np.stack((fp4[code % 16], fp4[code // 16]), axis=1)
    exponent = (code // 8) % 16
    mantissa = (code % 8) / 8 + (exponent != 0)
    fp8 = np.ldexp(mantissa, np.maximum(exponent, 1) - 7)
    fp8[128:] *= -1
    fp8[[127, 255]] = np.nan
    e8m0 = np.exp2(code - 127)
    e8m0[255] = np.nan
    return {
        "e2m1": pairs,
        "e4m3": fp8.astype(np.float32)[:, None],
        "e8m0": e8m0.astype(np.float32)[:, None],
    }


def prepare(source: Path, target: Path) -> None:
    with safe_open(source, framework="numpy") as checkpoint:
        if checkpoint.get_slice(
            "model.llm.middle_cycle_cross_pass_queries"
        ).get_shape() != [24, 2304]:
            raise ValueError("Expected an Inkling 2 Mini checkpoint")
    with source.open("rb") as weights:
        size = int.from_bytes(weights.read(8), "little")
        header = json.loads(weights.read(size))
        header.pop("__metadata__", None)
        tensors = TypeAdapter(dict[str, _Tensor]).validate_python(header)
        for name, tensor in tensors.items():
            if ".mlp.experts." in name and tensor.dtype == "F8_E4M3":
                tensor.dtype = "U8"

        offset = source.stat().st_size - size - 8
        tables = _tables()
        for name, table in tables.items():
            tensors[name] = _Tensor(
                dtype="F32",
                shape=list(table.shape),
                data_offsets=(offset, offset + table.nbytes),
            )
            offset += table.nbytes
        data = TypeAdapter(dict[str, _Tensor]).dump_json(tensors)
        data += b" " * (-len(data) % 8)
        target.mkdir(parents=True)
        for filename in (
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            shutil.copyfile(source.parent / filename, target / filename)
        with (target / "model.safetensors").open("xb") as result:
            result.write(len(data).to_bytes(8, "little"))
            result.write(data)
            shutil.copyfileobj(weights, result, length=8 << 20)
            for table in tables.values():
                result.write(table.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
