import argparse
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field, TypeAdapter

from redwood.processing import TensorInputs
from redwood.processing.utils import tokenize
from redwood.runtime import Model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a text reply with Ornith 1.5 9B."
    )
    parser.add_argument("bundle", type=Path)
    parser.add_argument("prompt")
    limit = TypeAdapter(Annotated[int, Field(ge=1, le=4096)])
    parser.add_argument(
        "--max-gen-tokens", type=limit.validate_python, default=256, metavar="1..4096"
    )
    parser.add_argument(
        "--thinking", action="store_true", help="Enable thinking in the chat template."
    )
    args = parser.parse_args()
    bundle = Path(args.bundle).expanduser()
    max_gen_tokens: int = args.max_gen_tokens

    def preprocess(prompt: str) -> TensorInputs:
        tokens = tokenize(
            prompt,
            assets=bundle / "processing" / "tokenizer",
            enable_thinking=args.thinking,
        )
        if tokens.size + max_gen_tokens > 262144:
            raise ValueError(
                "The prompt and requested output exceed the 262144-token context."
            )
        return {
            "tokens": tokens,
            "reset": np.asarray(True),
            "max_gen_tokens": np.asarray(max_gen_tokens, dtype=np.int32),
        }

    with Model[str, str](bundle, preprocess=preprocess) as model:
        model.run(args.prompt, on_text=lambda text: print(text, end="", flush=True))
    print()


if __name__ == "__main__":
    main()
