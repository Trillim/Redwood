"""Synthesize a short English utterance with the compiled MMS model."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf

from redwood.processing import Audio, TensorInputs, utils
from redwood.runtime import Model


def preprocess(text: str, *, tokenizer: Path, seed: int) -> TensorInputs:
    tokens = utils.tokenize(text, assets=tokenizer, chat=False)
    if not 3 <= tokens.size <= 257 or tokens.max() >= 38:
        raise ValueError("Enter 1 to 128 English characters after normalization.")
    rng = np.random.default_rng(seed)
    return {
        "tokens": tokens,
        "duration_noise": rng.standard_normal((2, tokens.size), dtype=np.float32),
        "noise": rng.standard_normal((512, 192), dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("text")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    inputs = partial(
        preprocess, tokenizer=args.bundle / "processing/tokenizer", seed=args.seed
    )
    with Model[str, Audio](
        args.bundle, preprocess=inputs, threads=args.threads
    ) as model:
        audio = model.run(args.text)
    sf.write(args.output, audio.samples, audio.sample_rate, format="WAV")


if __name__ == "__main__":
    main()
