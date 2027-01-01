"""Input conversions for fixed-size vision, speech and time series graphs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from pydantic import JsonValue, TypeAdapter

from .processing_dataclasses import Audio, TensorInputs
from .processing_pydantic_models import _CaptionRequest, _SpeechRequest, _VoiceRequest
from .utils import load_audio, tokenize

type _Assets = Mapping[str, Path]
type _Options = Mapping[str, JsonValue]


def _rgb(value: object) -> Image.Image:
    if isinstance(value, Image.Image):
        return ImageOps.exif_transpose(value).convert("RGB")
    if isinstance(value, (str, Path)):
        with Image.open(value) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    raise ValueError("expected an image path or a PIL image")


def _pixels(
    image: Image.Image, size: int, mean: tuple[float, ...], std: tuple[float, ...]
) -> NDArray[np.float32]:
    scaled = (
        np.asarray(
            image.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32
        )
        / 255
    )
    normalized = (scaled - np.asarray(mean, dtype=np.float32)) / np.asarray(
        std, dtype=np.float32
    )
    return np.ascontiguousarray(normalized.transpose(2, 0, 1), dtype=np.float32)


def _imagenet(image: Image.Image, size: int) -> NDArray[np.float32]:
    return _pixels(image, size, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def classification(
    value: object, *, assets: _Assets, options: _Options
) -> TensorInputs:
    image = ImageOps.fit(_rgb(value), (256, 256), Image.Resampling.BICUBIC)
    return {"pixel_values": _imagenet(image.crop((16, 16, 240, 240)), 224)}


def video(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    if not isinstance(value, (list, tuple)) or len(value) != 16:
        raise ValueError("provide 16 frames in temporal order")
    frames = [
        _imagenet(ImageOps.fit(_rgb(frame), (224, 224), Image.Resampling.BILINEAR), 224)
        for frame in value
    ]
    return {"pixel_values": np.stack(frames)}


def depth(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    return {"pixels": _imagenet(_rgb(value), 518)}


def printed_text(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    return {
        "pixels": _pixels(_rgb(value), 384, (0.5,) * 3, (0.5,) * 3),
        "max_gen_tokens": np.asarray(512, dtype=np.int64),
    }


def text_line(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    image = _rgb(value)
    width = min(320, (image.width * 48 + image.height - 1) // image.height)
    resized = image.resize((width, 48), Image.Resampling.BILINEAR)
    pixels = np.zeros((3, 48, 320), dtype=np.float32)
    pixels[:, :, :width] = (
        np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[::-1] / 127.5
    ) - 1
    return {"pixels": pixels}


def captions(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    from tokenizers import Tokenizer

    request = _CaptionRequest.model_validate(value)
    image = ImageOps.fit(_rgb(request.image), (224, 224), Image.Resampling.BICUBIC)
    pixels = _pixels(
        image,
        224,
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711),
    )
    tokenizer = Tokenizer.from_file(str(assets["tokenizer"] / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ids = np.zeros((4, 16), dtype=np.int32)
    for row, encoding in enumerate(tokenizer.encode_batch(request.captions)):
        if len(encoding.ids) > 16:
            raise ValueError("caption exceeds 16 tokens")
        ids[row, : len(encoding.ids)] = encoding.ids
    return {"pixels": pixels, "tokens": ids}


def sentences(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    batch = TypeAdapter(list[str]).validate_python(value, strict=True)
    if len(batch) != 4:
        raise ValueError("provide four sentences")
    rows = [tokenize(s, assets=assets["tokenizer"], chat=False) for s in batch]
    if len({len(r) for r in rows}) != 1 or len(rows[0]) > 256:
        raise ValueError("provide four sequences of equal length up to 256 tokens")
    return {"tokens": np.stack(rows, axis=1)}


def series(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    x = np.asarray(value, dtype=np.float32)
    if x.shape != (2048,) or not np.isfinite(x).all():
        raise ValueError("provide 2048 finite observations")
    return {"series": x}


def _samples(value: object, rate: int) -> NDArray[np.float32]:
    if not isinstance(value, (str, Path, Audio)):
        raise TypeError("expected audio or an audio file path")
    return load_audio(value, sample_rate=rate).samples


def waveform(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    x = _samples(value, 16000)
    if not 400 <= x.size <= 480000:
        raise ValueError("provide between 25 ms and 30 s of audio")
    return {"samples": (x - x.mean()) / np.sqrt(x.var() + np.float32(1e-7))}


def voice(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    x = _samples(value, 24000)
    if not 0 < x.size <= 240000:
        raise ValueError("provide up to 10 s of reference audio")
    return {"audio": np.pad(x, (0, -x.size % 1920))[None, :]}


def voiced_text(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    from .preprocessing import pocket_tts

    request = _VoiceRequest.model_validate(value)
    embedding = np.asarray(request.voice, dtype=np.float32)
    if (
        embedding.ndim != 2
        or embedding.shape[1] != 1024
        or not 1 <= len(embedding) <= 512
        or not np.isfinite(embedding).all()
    ):
        raise ValueError("voice must be an embedding from the Pocket TTS encoder")
    return {
        **pocket_tts(request.text, assets=assets, options=options),
        "voice": embedding,
    }


def mms(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    request = _SpeechRequest.model_validate(
        {"text": value} if isinstance(value, str) else value
    )
    vocab = TypeAdapter(dict[str, int]).validate_json(
        (assets["tokenizer"] / "vocab.json").read_bytes()
    )
    symbols = [vocab[c] for c in " ".join(request.text.lower().split()) if c in vocab]
    if not 1 <= len(symbols) <= 128:
        raise ValueError("expected 1 to 128 supported characters")
    ids = np.zeros(2 * len(symbols) + 1, dtype=np.int32)
    ids[1::2] = symbols
    rng = np.random.default_rng(request.seed)
    return {
        "tokens": ids,
        "duration_noise": rng.standard_normal((2, len(ids)), dtype=np.float32),
        "noise": rng.standard_normal((512, 192), dtype=np.float32),
    }


def woof(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    request = _SpeechRequest.model_validate(
        {"text": value} if isinstance(value, str) else value
    )
    chars = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:'\"-()&/%$€£@#+=*_<>[]…—"
    vocab = {char: i for i, char in enumerate(chars, 3)}
    if len(request.text) > 1023:
        raise ValueError("expected up to 1023 characters")
    ids = np.array([1, *(vocab.get(c, 2) for c in request.text)], dtype=np.int32)
    noise = np.random.default_rng(request.seed).standard_normal(
        (750, 32), dtype=np.float32
    )
    return {
        "tokens": ids,
        "noise": noise * 0.5,
        "max_frames": np.asarray(750, dtype=np.int64),
    }


def voxtral(value: object, *, assets: _Assets, options: _Options) -> TensorInputs:
    """Encode a single clip for the 480 ms delay Voxtral Realtime graph."""
    from transformers.audio_utils import mel_filter_bank, spectrogram, window_function

    x = _samples(value, 16000)
    # One decoder step consumes eight 10 ms frames. Include the left context
    # and the final silence needed to flush delayed transcription.
    steps = (x.size + 1279) // 1280
    if not 1 <= steps <= 450:
        raise ValueError("provide up to 36 seconds of audio")
    padded = np.pad(x, (32 * 1280, (steps + 17) * 1280 - x.size))
    bank = mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney", mel_scale="slaney")
    power = spectrogram(padded, window_function(400), 400, 160, power=2.0)
    mel = np.log10(np.maximum(bank.T @ power[:, :-1], 1e-10))
    prefix = np.full(39, 32, dtype=np.int32)
    prefix[0] = 1
    return {
        "mel": np.asarray((np.maximum(mel, -6.5) + 4) / 4, dtype=np.float32, order="C"),
        "tokens": prefix,
        "max_gen_tokens": np.asarray(steps + 10, dtype=np.int64),
    }
