"""Classify one or more photos using a compiled ConvNeXt Tiny bundle."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import TypeAdapter
from scipy.special import softmax

from redwood.processing import TensorInputs, TensorOutputs
from redwood.runtime import Model


def preprocess(path: Path) -> TensorInputs:
    with Image.open(path) as image:
        width, height = image.size
        short = min(width, height)
        size = (256 * width // short, 256 * height // short)
        resized = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    left, top = (size[0] - 224) // 2, (size[1] - 224) // 2
    crop = resized.crop((left, top, left + 224, top + 224))
    rgb = np.asarray(crop, dtype=np.float32) / 255
    rgb -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    rgb /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return {"pixel_values": np.ascontiguousarray(rgb.transpose(2, 0, 1))}


def top_five(outputs: TensorOutputs) -> list[tuple[int, float]]:
    probabilities = softmax(np.asarray(outputs["logits"], dtype=np.float32))
    return [(int(i), float(probabilities[i])) for i in (-probabilities).argsort()[:5]]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    config = TypeAdapter(dict[str, object]).validate_json(args.config.read_bytes())
    labels = TypeAdapter(dict[int, str]).validate_python(config["id2label"])
    with Model(args.bundle, preprocess=preprocess, postprocess=top_five) as model:
        for path in args.images:
            print(path)
            for index, probability in model.run(path):
                print(f"{probability:7.2%}  {labels[index]}")


if __name__ == "__main__":
    main()
