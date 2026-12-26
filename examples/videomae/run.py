"""Classify a video clip with a compiled VideoMAE bundle."""

import json
from argparse import ArgumentParser
from functools import partial
from itertools import islice
from pathlib import Path

import av
import numpy as np
from PIL import Image
from pydantic import TypeAdapter

from redwood.processing import TensorInputs, TensorOutputs
from redwood.runtime import Model


def _preprocess(path: Path, *, stride: int) -> TensorInputs:
    frames = []
    with av.open(str(path)) as video:
        for frame in islice(video.decode(video=0), 0, stride * 16, stride):
            image = frame.to_image()
            w, h = image.size
            short = min(w, h)
            size = (w * 224 // short, h * 224 // short)
            image = image.resize(size, Image.Resampling.BILINEAR)
            left, top = (image.width - 224) // 2, (image.height - 224) // 2
            frames.append(image.crop((left, top, left + 224, top + 224)))

    if len(frames) < 16:
        raise ValueError(f"Need at least {15 * stride + 1} frames at stride {stride}")

    pixels = np.asarray(frames, dtype=np.float32) / 255
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = (pixels - mean) / std
    return {"pixel_values": np.ascontiguousarray(normalized.transpose(0, 3, 1, 2))}


def _postprocess(outputs: TensorOutputs, *, labels: dict[int, str]) -> list[str]:
    logits = np.asarray(outputs["logits"][0], dtype=np.float32)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite classification logits")
    scores = np.exp(logits - logits.max())
    probabilities = scores / scores.sum()
    return [
        f"{labels[int(i)]}  {probabilities[i]:.2%}"
        for i in np.argsort(-probabilities)[:5]
    ]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("config", type=Path, help="Checkpoint config.json")
    parser.add_argument("video", type=Path)
    parser.add_argument("--stride", type=int, default=4, help="Frame sampling interval")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")

    labels = TypeAdapter(dict[int, str]).validate_python(
        json.loads(args.config.read_bytes())["id2label"]
    )
    with Model(
        args.bundle,
        preprocess=partial(_preprocess, stride=args.stride),
        postprocess=partial(_postprocess, labels=labels),
    ) as model:
        for prediction in model.run(args.video):
            print(prediction)


if __name__ == "__main__":
    main()
