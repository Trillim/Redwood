"""Convert the pinned facebook/convnext-tiny-224 checkpoint to safetensors."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile

import torch
from safetensors.torch import save_file


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--fp16", action="store_true", help="Store linear weights in FP16"
    )
    args = parser.parse_args()
    state: dict[str, torch.Tensor] = torch.load(
        args.source / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    if args.fp16:
        for name, tensor in state.items():
            if tensor.ndim == 2:
                state[name] = tensor.half()

    args.destination.mkdir(parents=True, exist_ok=True)
    save_file(state, args.destination / "model.safetensors")
    copyfile(args.source / "config.json", args.destination / "config.json")


if __name__ == "__main__":
    main()
