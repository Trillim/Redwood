# Ornith 1.5 9B

Generate text with [Ornith 1.5 9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B). This example runs the 32 text layers and the separate output head. It skips the vision encoder and multi-token prediction weights.

## Prepare the checkpoint

[Build Redwood](../../docs/installation.md) for your backend, then run these commands from the repository root. Allow about 20 GB for the download and 18 GB for each BF16 bundle.

```sh
root="${REDWOOD_HOME:-$HOME/.redwood}/$(uv run redwood version)/ornith-1.5-9b"
example=examples/ornith-1.5-9b
uv run hf download ornith-ai/Ornith-1.5-9B \
  --revision 489cb97981b8654bcfcf30ce1f94ed1b62e07b53 \
  --include '*.safetensors' --include model.safetensors.index.json \
  --include config.json --include tokenizer.json \
  --include tokenizer_config.json --include chat_template.jinja \
  --local-dir "$root/checkpoint"
```

## Compile and run

```sh
uv run redwood compile "$example/model.rdl" checkpoint="$root/checkpoint" \
  --backend metal --depth none --output "$root/metal"
uv run python "$example/run.py" "$root/metal" \
  "What is the capital of France? Reply with only the city name." --max-gen-tokens 32
```

For an Arm CPU, use `--backend neon --threads 20` and change the bundle path to `"$root/neon"` in both commands. Adjust the thread count for your machine.

The driver applies the checkpoint's chat template with thinking disabled. Add `--thinking` to enable it. The RDL processes up to 2,048 prompt tokens per iteration, then streams greedy output until an end marker or the token limit. The default limit is 256. Choose a value from 1 through 4,096 with `--max-gen-tokens`.

The prompt including the chat template and the requested output must fit in 262,144 tokens. The full context reserves about 8.6 GB for caches even with a short prompt. To reserve less memory, lower `CAPACITY` in `model.rdl` and recompile. The graph sets the prompt bound to `CAPACITY - 1`, which takes precedence over `--max-input-size`.
