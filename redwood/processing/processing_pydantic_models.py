from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    model_validator,
)

_GenerationLimit = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
_GENERATION_LIMIT = TypeAdapter(_GenerationLimit)


class _ProcessingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    pre: (
        Literal[
            "text",
            "whisper",
            "parakeet",
            "pocket_tts",
            "image",
            "image_edit",
            "series",
            "voice",
            "voiced_text",
            "mms",
            "woof",
            "sentences",
            "captions",
            "classification",
            "video",
            "depth",
            "printed_text",
            "text_line",
            "waveform",
            "voxtral",
        ]
        | None
    ) = None
    post: (
        Literal["text", "audio", "image", "array", "characters", "transcript", "tekken"]
        | None
    ) = None
    assets: dict[str, str] = Field(default_factory=dict)
    options: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_defaults(self) -> _ProcessingSpec:
        tokenizer = self.pre in {
            "text",
            "whisper",
            "pocket_tts",
            "image",
            "image_edit",
            "voiced_text",
            "mms",
            "sentences",
            "captions",
        } or self.post in {"text", "transcript", "tekken"}
        if tokenizer and "tokenizer" not in self.assets:
            raise ValueError("text processing requires tokenizer assets")
        if (
            self.pre == "whisper" or self.post == "characters"
        ) and "features" not in self.assets:
            raise ValueError("processing requires feature-extractor assets")
        allowed: set[str] = set()
        if self.pre == "text":
            allowed.update(
                (
                    "chat",
                    "vision",
                    "max_gen_tokens",
                    "include_reset",
                    "enable_thinking",
                    "assistant_prefix",
                )
            )
            if not isinstance(self.options.get("assistant_prefix", ""), str):
                raise ValueError("assistant_prefix must be text")
            if "max_gen_tokens" in self.options:
                _GENERATION_LIMIT.validate_python(self.options["max_gen_tokens"])
        if self.pre == "whisper":
            allowed.add("include_reset")
        if self.post == "text":
            allowed.add("skip_special_tokens")
        if self.post == "audio":
            allowed.add("sample_rate")
            rate = self.options.get("sample_rate")
            if not isinstance(rate, int) or isinstance(rate, bool) or rate <= 0:
                raise ValueError("audio postprocessing requires a positive sample_rate")
        if set(self.options) - allowed:
            raise ValueError(
                f"unsupported processing options: {sorted(set(self.options) - allowed)}"
            )
        for name in (
            "chat",
            "vision",
            "include_reset",
            "skip_special_tokens",
            "enable_thinking",
        ):
            if name in self.options and not isinstance(self.options[name], bool):
                raise ValueError(f"{name} must be boolean")
        return self


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: str
    content: str


class _TextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str | None = None
    messages: list[_Message] | None = None
    reset: bool = False
    max_gen_tokens: _GenerationLimit | None = None

    @model_validator(mode="after")
    def _validate_content(self) -> _TextRequest:
        if (self.text is None) == (self.messages is None) or self.messages == []:
            raise ValueError("provide text or a nonempty messages list")
        return self


class _PocketTTSRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    text: str = Field(min_length=1)


class _ImageEditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str
    image: object
    history: object | None = None
    seed: int = Field(default=0, ge=0, le=2**64 - 1)


class _ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str
    height: int = Field(default=1024, ge=16, le=1920, multiple_of=16)
    width: int = Field(default=1024, ge=16, le=1920, multiple_of=16)
    seed: int = Field(default=0, ge=0, le=2**64 - 1)
    steps: int = Field(default=4, ge=1, le=1000)


class _AudioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    path: str


class _WhisperRequest(_AudioRequest):
    language: str = "en"
    task: Literal["transcribe", "translate"] = "transcribe"


class _SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    text: str = Field(min_length=1)
    seed: int = Field(default=0, ge=0, le=2**64 - 1)


class _VoiceRequest(_PocketTTSRequest):
    voice: object


class _CaptionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    image: object
    captions: list[str] = Field(min_length=4, max_length=4)


class _EditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    image: object
    history: object | None = None
    prompt: str = Field(min_length=1)
    seed: int = Field(default=0, ge=0, le=2**64 - 1)


class _Alphabet(BaseModel):
    character_list: list[str]


class _TekkenConfig(BaseModel):
    default_num_special_tokens: int = Field(ge=0)


class _TekkenToken(BaseModel):
    token_bytes: str


class _TekkenVocabulary(BaseModel):
    config: _TekkenConfig
    vocab: list[_TekkenToken]
