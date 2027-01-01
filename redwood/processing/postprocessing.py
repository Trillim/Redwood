"""Built-in output conversions, independent of runtime execution."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import JsonValue

from .processing_dataclasses import Audio, TensorOutputs
from .processing_pydantic_models import _Alphabet, _TekkenVocabulary
from .utils import decode_tokens, image_from_tensor


def _complete(outputs: TensorOutputs) -> None:
    truncated = outputs.get("truncated")
    if truncated is not None and bool(truncated.item()):
        raise ValueError(
            "model output was truncated; increase the RDL generation capacity or shorten the request"
        )


def text(
    outputs: TensorOutputs,
    *,
    assets: Mapping[str, Path],
    options: Mapping[str, JsonValue],
) -> str:
    """Decode generated tokens; the launch RDLs exclude prompt tokens from output."""
    _complete(outputs)
    return decode_tokens(
        outputs["tokens"],
        assets=assets["tokenizer"],
        skip_special_tokens=options.get("skip_special_tokens", True) is True,
    )


def audio(
    outputs: TensorOutputs,
    *,
    assets: Mapping[str, Path],
    options: Mapping[str, JsonValue],
) -> Audio:
    """Return a waveform and its model-declared sample rate."""
    _complete(outputs)
    rate = options.get("sample_rate")
    if not isinstance(rate, int) or isinstance(rate, bool) or rate <= 0:
        raise ValueError("audio postprocessing requires a positive sample_rate option")
    samples = np.asarray(outputs["audio"], dtype=np.float32).reshape(-1)
    if not np.isfinite(samples).all():
        raise ValueError("audio output contains non-finite samples")
    return Audio(samples, rate)


def image(
    outputs: TensorOutputs,
    *,
    assets: Mapping[str, Path],
    options: Mapping[str, JsonValue],
) -> Image.Image:
    """Return a PIL RGB image."""
    return image_from_tensor(outputs["image"])


def array(
    outputs: TensorOutputs,
    *,
    assets: Mapping[str, Path],
    options: Mapping[str, JsonValue],
) -> NDArray[np.generic]:
    """Return a single numeric output such as a depth map or embedding."""
    _complete(outputs)
    (value,) = outputs.values()
    if not np.isfinite(value).all():
        raise ValueError("non-finite model output")
    return value


def characters(
    outputs: TensorOutputs,
    *,
    assets: Mapping[str, Path],
    options: Mapping[str, JsonValue],
) -> str:
    """Decode a probability sequence with a blank at index zero."""
    vocab = _Alphabet.model_validate_json(
        (assets["features"] / "preprocessor_config.json").read_bytes()
    ).character_list
    scores = outputs["probabilities"]
    if (
        scores.ndim != 2
        or scores.shape[-1] != len(vocab)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid character probabilities")
    ids = np.argmax(scores, axis=1)
    keep = (ids != 0) & (ids != np.roll(ids, 1))
    keep[0] = ids[0] != 0
    return "".join(vocab[int(i)] for i in ids[keep])


def transcript(
    outputs: TensorOutputs,
    *,
    assets: Mapping[str, Path],
    options: Mapping[str, JsonValue],
) -> str:
    """Decode an already collapsed CTC path, preserving repeated letters."""
    from pydantic import TypeAdapter

    vocab = TypeAdapter(dict[str, int]).validate_json(
        (assets["tokenizer"] / "vocab.json").read_bytes()
    )
    symbols = {v: k for k, v in vocab.items()}
    return (
        "".join(symbols[i] for i in outputs["tokens"] if i > 3)
        .replace("|", " ")
        .strip()
    )


@lru_cache(maxsize=2)
def _tekken(path: Path) -> tuple[int, list[bytes]]:
    data = _TekkenVocabulary.model_validate_json(path.read_bytes())
    return data.config.default_num_special_tokens, [
        base64.b64decode(entry.token_bytes, validate=True) for entry in data.vocab
    ]


def tekken(
    outputs: TensorOutputs,
    *,
    assets: Mapping[str, Path],
    options: Mapping[str, JsonValue],
) -> str:
    """Join the token bytes before decoding multi-token UTF-8 characters."""
    _complete(outputs)
    first, vocabulary = _tekken(assets["tokenizer"] / "tekken.json")
    data = b"".join(vocabulary[int(i) - first] for i in outputs["tokens"] if i >= first)
    return data.decode("utf-8", errors="replace").strip()


__all__ = ["array", "audio", "characters", "image", "tekken", "text", "transcript"]
