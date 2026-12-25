"""Run a single Inkling-2-Mini text chat request."""

import argparse
from pathlib import Path

import numpy as np
from transformers import PreTrainedTokenizerFast

from redwood.runtime import Runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-gen-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        args.bundle / "processing/tokenizer", local_files_only=True
    )
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        reasoning_effort="none",
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )
    with Runtime(args.bundle, threads=args.threads) as runtime:
        outputs = runtime.run(
            {
                "tokens": np.asarray(ids, dtype=np.int32),
                "reset": True,
                "max_gen_tokens": args.max_gen_tokens,
            }
        )
    response = tokenizer.parse_response(outputs["tokens"], prefix=ids)
    if not response.get("content"):
        parser.exit(1, "No final answer was generated. Try a larger token limit.\n")
    print(response["content"])


if __name__ == "__main__":
    main()
