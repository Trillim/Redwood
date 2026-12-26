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

For Metal, use a larger prefill chunk to let tokens share expert weights. The commands below create a copy of the graph with a 4,096-token chunk. Keep the original 256-token setting for CPU builds to bound the size of temporary attention matrices.

```sh
sed 's/^CHUNK = 256$/CHUNK = 4096/' "$example/model.rdl" > "$work/metal.rdl"
uv run redwood compile "$work/metal.rdl" checkpoint="$work/checkpoint" \
  --backend metal --depth none --output "$work/metal"
uv run python "$example/run.py" "$work/metal" "What is the capital of Italy?" --max-gen-tokens 256
```

The example accepts up to 32,768 prompt tokens, including the chat template, and 1–512 generated tokens. The graph runs prefill and greedy decoding through EOS or the requested limit. Each of the 48 layer visits has its own KV and convolution state, including all three passes through layers 6–17.

Local attention sees the current token and at most 1,023 earlier positions. Before a prompt chunk would use the space reserved for generation, the graph keeps the last 1,023 positions and discards older local entries. This lets decode append without copying a window per token. Global attention retains the full history and scales queries logarithmically beyond position 8,192. Rewinding a prompt replays it from the start because the short convolution histories have already advanced.

## Metal prefill experiments

For long prompts on a Mac with memory to spare, try replacing `4096` with `8192` in the compile command above. The chunk limit controls how many prompt tokens can share expert weights in one pass. It leaves the attention window and generation limit unchanged.

On an M3 Ultra, the 8,192-token build improved prefill on prompts over 31,000 tokens. It reserved 8.36 GiB for intermediate buffers and caches, compared with 4.82 GiB at 4,096. These figures exclude weights. A 4,096-token prompt fits in a single chunk with either build.
