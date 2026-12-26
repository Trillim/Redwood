"""Prepare or transcribe one Voxtral Realtime audio request."""

import argparse
from base64 import b64decode
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import TypeAdapter
from transformers.audio_utils import mel_filter_bank, spectrogram, window_function
from typing_extensions import TypedDict

from redwood.processing import Audio, TensorOutputs
from redwood.processing.utils import load_audio
from redwood.runtime import Model

SAMPLES_PER_TOKEN = 1280
LEFT, DELAY, BUFFER = 32, 6, 10
MAX_AUDIO_TOKENS = 450


def prepare(
    audio: Path | Audio, *, max_gen_tokens: int | None = None
) -> dict[str, NDArray[np.generic]]:
    samples = load_audio(audio).samples
    length = (samples.size + SAMPLES_PER_TOKEN - 1) // SAMPLES_PER_TOKEN
    if length > MAX_AUDIO_TOKENS:
        raise ValueError("Use audio up to 36 seconds long")
    if max_gen_tokens is not None and max_gen_tokens < 1:
        raise ValueError("max_gen_tokens must be positive")
    right = (length + DELAY + 1 + BUFFER) * SAMPLES_PER_TOKEN - samples.size
    padded = np.pad(samples, (LEFT * SAMPLES_PER_TOKEN, right))
    bank = mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney", mel_scale="slaney")
    log_mel = spectrogram(
        padded,
        window_function(400),
        400,
        160,
        power=2.0,
        mel_filters=bank,
        log_mel="log10",
    )[:, :-1]
    mel = (np.maximum(log_mel, -6.5) + 4.0) / 4.0
    tokens = np.full(1 + LEFT + DELAY, 32, dtype=np.int32)
    tokens[0] = 1
    available = length + BUFFER
    return {
        "mel": np.ascontiguousarray(mel, dtype=np.float32),
        "tokens": tokens,
        "max_gen_tokens": np.array(
            min(max_gen_tokens or available, available), dtype=np.int64
        ),
    }


class _Token(TypedDict):
    token_bytes: str


class _Config(TypedDict):
    default_num_special_tokens: int


class _Tekken(TypedDict):
    config: _Config
    vocab: list[_Token]


@lru_cache(maxsize=1)
def _vocabulary(tokenizer: Path) -> list[bytes]:
    model = TypeAdapter(_Tekken).validate_json(tokenizer.read_bytes())
    special = model["config"]["default_num_special_tokens"]
    return [b""] * special + [
        b64decode(token["token_bytes"]) for token in model["vocab"]
    ]


def decode(outputs: TensorOutputs, *, tokenizer: Path) -> str:
    vocab = _vocabulary(tokenizer)
    text = b"".join(vocab[token] for token in outputs["tokens"].tolist())
    return text.decode("utf-8", errors="replace").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--max-gen-tokens", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save-input", type=Path)
    mode.add_argument("--bundle", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    preprocess = partial(prepare, max_gen_tokens=args.max_gen_tokens)
    if args.save_input:
        np.savez(args.save_input, allow_pickle=False, **preprocess(args.audio))
        return
    if args.tokenizer is None:
        parser.error(
            "When using --bundle, pass --tokenizer with the path to tekken.json"
        )
    with Model(
        args.bundle,
        preprocess=preprocess,
        postprocess=partial(decode, tokenizer=args.tokenizer),
        threads=args.threads,
    ) as model:
        print(model.run(args.audio))


if __name__ == "__main__":
    main()
