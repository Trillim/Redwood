"""Fold positional convolution weight normalization for facebook/wav2vec2-base-960h."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    tensors = load_file(args.checkpoint / "model.safetensors")
    name = "wav2vec2.encoder.pos_conv_embed.conv.weight"
    g = tensors.pop(f"{name}_g")
    v = tensors.pop(f"{name}_v")
    norms = np.linalg.norm(v, axis=(0, 1), keepdims=True)
    tensors[name] = v * (g / norms)
    tensors["wav2vec2.feature_extractor.zero_bias"] = np.zeros(512, dtype=np.float32)
    args.output.mkdir(parents=True, exist_ok=False)
    save_file(tensors, args.output / "model.safetensors")


if __name__ == "__main__":
    main()
