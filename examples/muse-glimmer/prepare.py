"""Download the text-only subset of Meta's packed INT4 checkpoint."""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from pydantic import TypeAdapter

REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
INDEX = "model.safetensors.index.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    checkpoint: Path = parser.parse_args().checkpoint
    if (checkpoint / "config.json").exists():
        parser.error("Choose a separate directory for the text-only checkpoint.")
    index = hf_hub_download(REPO, INDEX, revision=REVISION)
    weights = TypeAdapter(dict[str, str]).validate_python(
        json.loads(Path(index).read_text())["weight_map"]
    )
    text = {
        name: shard
        for name, shard in weights.items()
        if name.startswith(("lm_head.", "model.language_model."))
    }
    snapshot_download(
        REPO,
        revision=REVISION,
        local_dir=checkpoint,
        allow_patterns=[
            *sorted(set(text.values())),
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
            "packed_quant_config.json",
            "LICENSE",
            "USAGE_POLICY.md",
        ],
    )
    (checkpoint / INDEX).write_text(json.dumps({"weight_map": text}, indent=2) + "\n")


if __name__ == "__main__":
    main()
