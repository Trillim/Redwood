# Inkling 2 Mini text generation

This example runs [Thinking Machines' Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on a single text conversation. The graph takes a rendered prompt, generates greedily, and streams tokens through EOS (200006) or the requested limit. The driver sets thinking effort to `none` and uses the checkpoint’s response template to print only the final answer. The model may still spend part of its token budget before starting an answer. Images, tools and the optional speculative decoder are outside this example.

## Prepare the model

Run these commands from the Redwood checkout with its workers and kernels built. Keep the original download, prepared weights and compiled bundle in separate directories. Each takes about 20 GB.

```sh
example=examples/inkling2
work="${REDWOOD_HOME:-$HOME/.redwood}/$(uv run redwood version)/inkling2"
uv run hf download thinkingmachines/Inkling-2-Mini \
  model-00001-of-00001.safetensors tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir "$work/original"
uv run python "$example/prepare.py" "$work/original/model-00001-of-00001.safetensors" "$work/checkpoint"
```

Preparation exposes the raw expert data as bytes and appends three small decoding tables. The original expert codes and scales stay intact. Layers 0–19 use NVFP4 with a shared E4M3 scale per 16 weights and an outer scale per expert. Layers 20–23 use MXFP8 with an E8M0 scale per 32 E4M3 weights. The graph uses weight-only quantization, with BF16 activations and FP32 accumulation in the expert projections. It omits the activation quantization described in the checkpoint's hardware recipe.

## Compile and run

```sh
uv run redwood compile "$example/model.rdl" checkpoint="$work/checkpoint" \
  --backend metal --depth none --output "$work/metal"
uv run python "$example/run.py" "$work/metal" "What is the capital of Italy?" --max-gen-tokens 256
```

The example accepts up to 32,768 prompt tokens, including the chat template, and 1–512 generated tokens. Every visit to a layer has its own KV and convolution state, including all three passes through layers 6–17. Local layers retain the preceding 1,023 entries. Global layers keep the full history and apply logarithmic query scaling after position 8,192.

Prefill uses 256-token chunks by default. On Metal, try setting `CHUNK` to 2,048 in a copy of `model.rdl` and compiling that copy. The larger chunks let the GPU reuse expert weights across more tokens. They increase temporary storage from 266 MiB to 2.03 GiB. With eight experts per token, 2,048 tokens fill the grouped kernel’s limit of 16,384 expert selections. Larger chunks fall back to processing selections individually.
