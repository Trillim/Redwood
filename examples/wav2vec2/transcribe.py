"""Transcribe an English audio file with a compiled Wav2Vec2 model."""

import argparse
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from redwood.processing import TensorInputs, TensorOutputs
from redwood.processing.utils import load_audio
from redwood.runtime import Model


def preprocess(path: Path) -> TensorInputs:
    samples = load_audio(path, sample_rate=16000).samples
    if not 400 <= samples.size <= 480000:
        raise ValueError("expected 25 ms to 30 seconds of audio")
    samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    return {"samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("vocab", type=Path)
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    vocab = TypeAdapter(dict[str, int]).validate_json(args.vocab.read_bytes())
    letters = {index: token for token, index in vocab.items()}
    letters[vocab["|"]] = " "

    def postprocess(outputs: TensorOutputs) -> str:
        return "".join(letters[int(i)] for i in outputs["tokens"]).strip()

    with Model[Path, str](
        args.bundle, preprocess=preprocess, postprocess=postprocess
    ) as model:
        for path in args.audio:
            print(model.run(path))


if __name__ == "__main__":
    main()
