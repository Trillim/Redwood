"""Generate a text answer with a compiled Muse Glimmer bundle."""

import argparse
import sys
from pathlib import Path

import numpy as np
from transformers import TokenizersBackend

from redwood.runtime import Runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-gen-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    tokenizer = TokenizersBackend.from_pretrained(
        args.bundle / "processing" / "tokenizer", local_files_only=True
    )
    tokens = np.asarray(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            reasoning_effort="low",
            tokenize=True,
            return_dict=False,
        ),
        dtype=np.int32,
    )
    with Runtime(args.bundle, threads=args.threads) as session:
        result = session.run(
            {
                "tokens": tokens,
                "reset": np.asarray(True),
                "max_gen_tokens": np.asarray(args.max_gen_tokens, dtype=np.int64),
            }
        )
    output = result["tokens"]
    message = tokenizer.parse_response(output, prefix=tokens)
    if content := message.get("content"):
        print(content)
    if output[-1] not in (200001, 200008):
        print("Generation reached the token limit.", file=sys.stderr)
    elif not message.get("content"):
        raise SystemExit("Generation ended without a user-facing answer.")


if __name__ == "__main__":
    main()
