"""Run a single chat turn using a compiled LFM2.5-350M bundle."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from redwood.processing import TensorInputs, preprocessing
from redwood.runtime import Model


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-gen-tokens", type=int, default=128)
    args = parser.parse_args()
    bundle = Path(args.bundle).expanduser()
    assets = {"tokenizer": bundle / "processing" / "tokenizer"}
    limit = np.asarray(args.max_gen_tokens, dtype=np.int64)

    def prepare(prompt: str) -> TensorInputs:
        inputs = preprocessing.text(prompt, assets=assets, options={})
        return {**inputs, "max_gen_tokens": limit}

    with Model[str, str](bundle, preprocess=prepare) as model:
        model.run(args.prompt, on_text=lambda text: print(text, end="", flush=True))
        print()


if __name__ == "__main__":
    main()
