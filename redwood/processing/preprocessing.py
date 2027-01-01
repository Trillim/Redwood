"""Built-in preprocessors return the named inputs declared by model RDL."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import ImageOps
from pydantic import JsonValue, ValidationError

from ._media import (
    _rgb,
    captions,
    classification,
    depth,
    mms,
    printed_text,
    sentences,
    series,
    text_line,
    video,
    voice,
    voiced_text,
    voxtral,
    waveform,
    woof,
)
from .processing_dataclasses import Audio, TensorInputs
from .processing_pydantic_models import (
    _GENERATION_LIMIT,
    _AudioRequest,
    _ImageEditRequest,
    _ImageRequest,
    _PocketTTSRequest,
    _TextRequest,
    _WhisperRequest,
)
from .utils import _Tokenizer, load_audio, log_mel, tokenize


def text(
    value: object, *, assets: Mapping[str, Path], options: Mapping[str, JsonValue]
) -> TensorInputs:
    """Encode the complete history and supply the graph's generation controls."""
    request = _TextRequest.model_validate(
        {"text": value} if isinstance(value, str) else value
    )
    content = (
        request.text
        if request.text is not None
        else [message.model_dump() for message in request.messages or []]
    )
    tokens = tokenize(
        content,
        assets=assets["tokenizer"],
        chat=options.get("chat", True) is True,
        enable_thinking=cast(bool | None, options.get("enable_thinking")),
        assistant_prefix=cast(str, options.get("assistant_prefix", "")),
    )
    inputs: dict[str, NDArray[np.generic]] = {"tokens": tokens}
    if options.get("include_reset", True) is True:
        inputs["reset"] = np.asarray(request.reset, dtype=np.bool_)
    elif request.reset:
        raise ValueError("this model does not accept reset")
    if "max_gen_tokens" in options:
        default = _GENERATION_LIMIT.validate_python(options["max_gen_tokens"])
        inputs["max_gen_tokens"] = np.asarray(
            request.max_gen_tokens or default, dtype=np.int64
        )
    elif request.max_gen_tokens is not None:
        raise ValueError("this model does not accept max_gen_tokens")
    if options.get("vision") is True:
        inputs.update(
            {
                "vision.patches": np.empty((0, 3, 2, 16, 16), dtype=np.float32),
                "vision.coordinates": np.empty((0, 2), dtype=np.int32),
                "vision.interpolation": np.empty((0, 2), dtype=np.float32),
                "vision.segments": np.empty((0,), dtype=np.int32),
                "vision.token_features": np.full(tokens.size, -1, dtype=np.int32),
                "positions": np.repeat(
                    np.arange(tokens.size, dtype=np.int32)[:, None], 3, axis=1
                ),
                "rope_delta": np.asarray(0, dtype=np.int32),
            }
        )
    return inputs


@lru_cache(maxsize=8)
def _whisper_features(directory: Path) -> object:
    from transformers import WhisperFeatureExtractor

    return WhisperFeatureExtractor.from_pretrained(
        str(directory), local_files_only=True
    )


@lru_cache(maxsize=8)
def _whisper_prefix(directory: Path, language: str, task: str) -> tuple[int, ...]:
    from transformers import AutoTokenizer

    # HF prompt construction mutates tokenizers; cache only the resulting IDs.
    tokenizer = cast(
        _Tokenizer,
        AutoTokenizer.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False
        ),
    )
    return (
        tokenizer.convert_tokens_to_ids("<|startoftranscript|>"),
        *(
            token
            for _, token in tokenizer.get_decoder_prompt_ids(
                language=language, task=task, no_timestamps=True
            )
        ),
    )


def whisper(
    value: object, *, assets: Mapping[str, Path], options: Mapping[str, JsonValue]
) -> TensorInputs:
    """Accept an audio path or {path, language, task}; one Whisper window per call."""
    from transformers import WhisperFeatureExtractor

    request = (
        value
        if isinstance(value, Audio)
        else _WhisperRequest.model_validate(
            {"path": value} if isinstance(value, str) else value
        )
    )
    audio = load_audio(request if isinstance(request, Audio) else request.path)
    if audio.samples.size > 30 * audio.sample_rate:
        raise ValueError(
            "Whisper input exceeds 30 seconds; split longer audio into utterances"
        )
    features = cast(WhisperFeatureExtractor, _whisper_features(assets["features"]))
    mel = np.asarray(
        features(audio.samples, sampling_rate=audio.sample_rate, return_tensors="np")[
            "input_features"
        ],
        dtype=np.float32,
    )[0]
    prefix = _whisper_prefix(
        assets["tokenizer"],
        "en" if isinstance(request, Audio) else request.language,
        "transcribe" if isinstance(request, Audio) else request.task,
    )
    inputs: dict[str, NDArray[np.generic]] = {
        "mel": mel,
        "tokens": np.asarray(prefix, dtype=np.int32),
    }
    if options.get("include_reset", True):
        inputs["reset"] = np.asarray(True)
    return inputs


def parakeet(
    value: object, *, assets: Mapping[str, Path], options: Mapping[str, JsonValue]
) -> TensorInputs:
    """Accept an audio path, {path}, or Audio; produce unpadded Parakeet features."""
    request = (
        value
        if isinstance(value, Audio)
        else _AudioRequest.model_validate(
            {"path": value} if isinstance(value, str) else value
        )
    )
    audio = load_audio(request if isinstance(request, Audio) else request.path)
    return {"mel": log_mel(audio)}


def pocket_tts(
    value: object, *, assets: Mapping[str, Path], options: Mapping[str, JsonValue]
) -> TensorInputs:
    """Accept a string or {text} and use PocketTTS's bundled SentencePiece tokenizer."""
    try:
        request = _PocketTTSRequest.model_validate(
            {"text": value} if isinstance(value, str) else value
        )
    except ValidationError as error:
        raise ValueError(f"PocketTTS requires nonempty plain text. {error}") from error
    prompt = " ".join(request.text.split())
    prompt = prompt[0].upper() + prompt[1:]
    core = prompt.rstrip("\"'”’)]» ")
    if core and core[-1] not in ".!?…":
        if core[-1] in ",;:-–—":
            prompt = core.rstrip(",;:-–— ") + "." + prompt[len(core) :]
        else:
            prompt += "."
    return {"tokens": tokenize(prompt, assets=assets["tokenizer"], chat=False)}


def image(
    value: object, *, assets: Mapping[str, Path], options: Mapping[str, JsonValue]
) -> TensorInputs:
    """Prepare FLUX.2 Klein prompt, four-axis positions and an Euler sigma schedule."""
    request = _ImageRequest.model_validate(
        {"prompt": value} if isinstance(value, str) else value
    )
    return dict(_image_inputs(request, assets))


def _image_inputs(
    request: _ImageRequest, assets: Mapping[str, Path]
) -> dict[str, NDArray[np.generic]]:
    tokens = tokenize(request.prompt, assets=assets["tokenizer"], enable_thinking=False)
    if tokens.size > 512:
        raise ValueError("image prompt exceeds 512 tokens")
    rows, columns = request.height // 16, request.width // 16
    text_coordinates = np.zeros((tokens.size, 4), dtype=np.int32)
    text_coordinates[:, 3] = np.arange(tokens.size, dtype=np.int32)
    image_coordinates = np.zeros((rows * columns, 4), dtype=np.int32)
    image_coordinates[:, 1] = np.repeat(np.arange(rows, dtype=np.int32), columns)
    image_coordinates[:, 2] = np.tile(np.arange(columns, dtype=np.int32), rows)
    length = rows * columns
    long_schedule = 0.00016927 * length + 0.45666666
    short_schedule = 8.73809524e-05 * length + 1.89833333
    shift = (
        long_schedule
        if length > 4300
        else long_schedule
        + (request.steps - 200) * (long_schedule - short_schedule) / 190
    )
    schedule = np.linspace(1, 1 / request.steps, request.steps, dtype=np.float64)
    schedule = np.exp(shift) / (np.exp(shift) + (1 / schedule - 1))
    sigmas = np.concatenate((schedule, [0])).astype(np.float32)
    return {
        "tokens": tokens,
        "coordinates": np.concatenate((text_coordinates, image_coordinates)),
        "sigmas": sigmas,
        "height": np.asarray(request.height, dtype=np.int32),
        "width": np.asarray(request.width, dtype=np.int32),
        "seed": np.asarray(request.seed, dtype=np.uint64),
    }


def image_edit(
    value: object, *, assets: Mapping[str, Path], options: Mapping[str, JsonValue]
) -> TensorInputs:
    """Prepare a FLUX edit with one reference image and an optional earlier frame."""
    request = _ImageEditRequest.model_validate(value)
    width, height = 1024, 576
    base = _image_inputs(
        _ImageRequest(prompt=request.prompt, height=height, width=width), assets
    )
    tokens = base["tokens"]
    mask = np.full(512, -10000, dtype=np.float32)
    mask[: len(tokens)] = 0
    text = np.zeros((512, 4), dtype=np.int32)
    text[:, 3] = np.arange(512)
    target = base["coordinates"][len(tokens) :]
    coordinates = [text, target]

    def reference(source: object, time: int) -> NDArray[np.uint8]:
        positions = target.copy()
        positions[:, 0] = time
        coordinates.append(positions)
        pixels = ImageOps.fit(_rgb(source), (width, height))
        return np.ascontiguousarray(
            np.asarray(pixels, dtype=np.uint8).transpose(2, 0, 1)
        )

    pixels = reference(request.image, 10)
    history = (
        np.zeros_like(pixels)
        if request.history is None
        else reference(request.history, 20)
    )
    return {
        "tokens": np.pad(tokens, (0, 512 - len(tokens)), constant_values=151643),
        "mask": mask,
        "pixels": pixels,
        "history": history,
        "use_history": np.asarray(request.history is not None, dtype=np.int32),
        "noise": np.random.default_rng(request.seed).standard_normal(
            (len(target), 128), dtype=np.float32
        ),
        "coordinates": np.concatenate(coordinates),
        "sigmas": base["sigmas"],
        "times": np.asarray(base["sigmas"][:-1], dtype=np.float32) * 1000,
    }


__all__ = [
    "captions",
    "classification",
    "depth",
    "image",
    "image_edit",
    "mms",
    "parakeet",
    "pocket_tts",
    "printed_text",
    "sentences",
    "series",
    "text",
    "text_line",
    "video",
    "voice",
    "voiced_text",
    "voxtral",
    "waveform",
    "whisper",
    "woof",
]
