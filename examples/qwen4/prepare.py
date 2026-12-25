"""Expose packed tensors unchanged and join the 16 PLE head tables."""

import argparse
import json
import shutil
import struct
from pathlib import Path

from safetensors import safe_open

SIZES = (
    10000019,
    10000079,
    10000103,
    10000121,
    10000139,
    10000141,
    10000169,
    10000189,
    10000223,
    10000229,
    10000247,
    10000253,
    10000261,
    10000271,
    10000303,
    10000339,
)


def concatenate(source: Path, target: Path) -> None:
    spans: dict[str, tuple[Path, int, int]] = {}
    for shard in source.glob("*.safetensors"):
        with shard.open("rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_size))
        for name, tensor in header.items():
            if ".ple.ple_embedding.ngram_embedding." in name:
                suffix = name.split(".ngram_embedding.")[1]
                head, part = suffix.split(".")
                dtype, columns = ("U32", 16) if part == "weight" else ("BF16", 2)
                if tensor["dtype"] != dtype or tensor["shape"] != [
                    SIZES[int(head)],
                    columns,
                ]:
                    raise ValueError(f"unexpected layout for {name}")
                first, last = tensor["data_offsets"]
                width = 4 if part == "weight" else 2
                if first < 0 or last - first != SIZES[int(head)] * columns * width:
                    raise ValueError(f"invalid tensor span for {name}")
                spans[suffix] = (shard, 8 + header_size + first, last - first)

    tensors = {}
    order = []
    offset = 0
    for part, dtype, columns in [
        ("weight", "U32", 16),
        ("scales", "BF16", 2),
        ("biases", "BF16", 2),
    ]:
        start = offset
        for head in range(16):
            span = spans[f"{head}.{part}"]
            order.append(span)
            offset += span[2]
        tensors[f"ngram.{part}"] = {
            "dtype": dtype,
            "shape": [sum(SIZES), columns],
            "data_offsets": [start, offset],
        }
    data = json.dumps(tensors).encode()
    data += b" " * (-len(data) % 8)
    with target.open("xb") as out:
        out.write(struct.pack("<Q", len(data)))
        out.write(data)
        for shard, position, size in order:
            with shard.open("rb") as f:
                f.seek(position)
                while size:
                    chunk = f.read(min(8 << 20, size))
                    if not chunk:
                        raise EOFError(str(shard))
                    out.write(chunk)
                    size -= len(chunk)
    with safe_open(str(target), framework="numpy") as table:
        if set(table.keys()) != set(tensors):
            raise ValueError("incomplete PLE table")


def prepare(source: Path, dest: Path) -> None:
    config = json.loads((source / "config.json").read_text())
    if config["quantization"] != {"bits": 4, "mode": "affine", "group_size": 64}:
        raise ValueError("expected 4-bit group-64 affine checkpoint")
    if config["text_config"]["vocab_size"] != 248320:
        raise ValueError("model vocabulary differs from Qwen4-35B-A3B")
    index_name = "model.safetensors.index.json"
    index = json.loads((source / index_name).read_text())
    dest.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(dest).free < 12_000_000_000:
        raise OSError("need 12 GB free to stage PLE weights")
    for shard in set(index["weight_map"].values()):
        if Path(shard).name != shard:
            raise ValueError("shard names must be local basenames")
        (dest / shard).symlink_to((source / shard).resolve(strict=True))
    concatenate(source, dest / "ngram.safetensors")
    for suffix in ("weight", "scales", "biases"):
        index["weight_map"]["ngram." + suffix] = "ngram.safetensors"
    index["metadata"]["total_size"] += sum(SIZES) * 72
    (dest / index_name).write_text(json.dumps(index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dest)
