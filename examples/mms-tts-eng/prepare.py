"""Fold the VITS WaveNet weight normalization and remove training-only tensors."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def prepare(source: Path, destination: Path) -> None:
    checkpoint = load_file(source / "model.safetensors")
    weights = {}
    for name, value in checkpoint.items():
        if name.startswith(
            (
                "posterior_encoder.",
                "duration_predictor.post_",
                "duration_predictor.flows.1.",
            )
        ):
            continue
        if name.endswith(".weight_g"):
            continue
        if name.endswith(".weight_v"):
            name = name.removesuffix("_v")
            scale = checkpoint[name + "_g"]
            value = value * (scale / np.linalg.norm(value, axis=(1, 2), keepdims=True))
        weights[name] = value

    destination.mkdir(parents=True)
    save_file(weights, destination / "model.safetensors")
    for asset in (
        "config.json",
        "vocab.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        shutil.copyfile(source / asset, destination / asset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
