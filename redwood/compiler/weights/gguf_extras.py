"""Opt-in GGUF metadata and embedded tokenizer extraction for RDL recipes."""

from __future__ import annotations

import struct
from pathlib import Path

from .gguf import _Header
from .weights_pydantic_models import _GGUFTokenizer

# GGUF metadata type IDs in file order. Strings and arrays have variable length.
_SCALARS = ("B", "b", "H", "h", "I", "i", "f", "?", "", "", "Q", "q", "d")


def _field(header: _Header, kind: int) -> object:
    if kind == 8:
        size = header.uint(8)
        if size > header.size - header.data.tell():
            raise ValueError("truncated GGUF metadata string")
        return header.read(size).decode("utf-8")
    if kind == 9:
        item = header.uint(4)
        count = header.uint(8)
        if item == 9 or count > header.size - header.data.tell():
            raise ValueError("invalid GGUF metadata array")
        return [_field(header, item) for _ in range(count)]
    if kind >= len(_SCALARS):
        raise ValueError(f"invalid GGUF metadata type: {kind}")
    order = ">" if header.order == "big" else "<"
    fmt = order + _SCALARS[kind]
    (value,) = struct.unpack(fmt, header.read(struct.calcsize(fmt)))
    return value


def _gguf_metadata(path: Path) -> dict[str, object]:
    fields: dict[str, object] = {}
    with path.open("rb") as data:
        header = _Header(data, path.stat().st_size)
        header.uint(8)  # tensor count
        for _ in range(header.uint(8)):
            name = header.name(65535)
            if name in fields or not name.isascii():
                raise ValueError(f"duplicate or invalid GGUF metadata key: {name}")
            fields[name] = _field(header, header.uint(4))
    return fields


def _gguf_tokenizer(path: Path, destination: Path) -> None:
    from tokenizers import AddedToken
    from transformers.models.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer

    meta = _GGUFTokenizer.model_validate(_gguf_metadata(path))
    tokens = meta.tokens
    if max(meta.eos, meta.pad) >= len(tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("invalid GGUF tokenizer vocabulary")
    pairs = list(zip(tokens, meta.types, strict=True))
    vocab = {token: i for i, (token, kind) in enumerate(pairs) if kind != 5}
    merges = [tuple(merge.split(" ")) for merge in meta.merges]
    if any(len(pair) != 2 for pair in merges):
        raise ValueError("invalid GGUF BPE merge")
    tokenizer = Qwen3_5Tokenizer(
        vocab=vocab,
        # Transformers annotates list[str], but the BPE constructor requires pairs.
        merges=merges,  # ty: ignore[invalid-argument-type]
        eos_token=tokens[meta.eos],
        pad_token=tokens[meta.pad],
        chat_template=meta.chat_template,
    )
    # GGML token classes 3 and 4 are control and user-defined tokens respectively.
    for kind in (3, 4):
        added = [
            AddedToken(token, normalized=False, special=kind == 3)
            for token, token_type in pairs
            if token_type == kind
        ]
        tokenizer.add_tokens(added, special_tokens=kind == 3)
    tokenizer.save_pretrained(str(destination))
