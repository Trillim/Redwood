"""Generate a text answer with one call to the Qwen4 RDL loop."""

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from redwood.runtime import Runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--save-inputs", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    chat = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{args.prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    ids = tokenizer.encode(chat, add_special_tokens=False).ids
    if not 1 <= args.limit <= 512:
        parser.error("--limit must be between 1 and 512")
    if len(ids) > 131072:
        parser.error("the formatted prompt exceeds 131072 tokens")
    inputs = {
        "tokens": np.asarray(ids, dtype=np.int32),
        "cap": np.asarray(args.limit, dtype=np.int64),
    }
    if args.save_inputs:
        with args.save_inputs.open("xb") as stream:
            np.savez(stream, tokens=inputs["tokens"], cap=inputs["cap"])
    with Runtime(args.bundle) as model:
        output = model.run(inputs)
    print(tokenizer.decode(output["tokens"].tolist()))


if __name__ == "__main__":
    main()
