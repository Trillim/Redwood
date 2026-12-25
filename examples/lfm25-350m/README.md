# LFM2.5-350M chat

Run [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M) with its own tokenizer and chat template. These commands assume a Redwood checkout with the target worker and kernels installed.

## Prepare and run

From the repository root, download the pinned checkpoint once. Pick `metal` on Apple GPUs, `neon` on Arm CPUs or `x86` on x86 CPUs.

```sh
example=examples/lfm25-350m
root="${REDWOOD_HOME:-$HOME/.redwood}/$(uv run redwood version)/lfm25-350m"
backend=metal
uv run hf download LiquidAI/LFM2.5-350M \
    --revision 9921cd4d82c0e3986887aa4b376f9446729ef8a3 \
    --local-dir "$root/checkpoint" \
    model.safetensors config.json generation_config.json \
    tokenizer.json tokenizer_config.json chat_template.jinja
uv run redwood compile "$example/model.rdl" checkpoint="$root/checkpoint" \
    --backend "$backend" --max-input-size 128000 --output "$root/$backend-bf16"
uv run python "$example/chat.py" "$root/$backend-bf16" \
    "How does a lighthouse work?" --max-gen-tokens 128
```

## Quantize the projections

Choose `grp_int4` or `grp_int8`. Redwood converts the attention, feed-forward and convolution projections during compilation. Each group of 32 weights has a BF16 scale. The tied embedding and output matrix, normalization weights, depthwise filters and caches stay BF16. Packed projection kernels can also quantize activations internally. Check response quality on your prompts before switching precision.

```sh
dtype=grp_int4
sed "s/^PROJECTION_DTYPE = .*/PROJECTION_DTYPE = \"$dtype\"/" \
    "$example/model.rdl" > "$root/$dtype.rdl"
uv run redwood compile "$root/$dtype.rdl" checkpoint="$root/checkpoint" \
    --backend "$backend" --max-input-size 128000 --output "$root/$backend-$dtype"
uv run python "$example/chat.py" "$root/$backend-$dtype" "What is a solar eclipse?"
```

## Request format

Pass a nonempty, chat-formatted `tokens` vector (int32), a scalar `reset` flag (bool) and `max_gen_tokens` (int64, 1–4096). A request includes the entire conversation. With `reset=false`, the graph can reuse a cached prefix when the new conversation extends it. Replacing earlier tokens requires replaying the convolution state.

The graph processes the prompt in chunks and decodes greedily until it generates `<|im_end|>` (ID 7), reaches the requested output length or fills the 128,000-token context. Leave room for at least one generated token. The returned `tokens` vector includes the stop token when generated. The text driver hides special tokens.
