# Muse Glimmer 1.5 30B

Run the text decoder from [Meta’s INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf). The example accepts one text prompt. It omits the image and video encoder and the optional speculative decoder.

## Run

From a Redwood checkout on a Mac with Metal BF16 support, reserve about 30 GB for the three text shards and one compiled bundle.

```sh
example=examples/muse-glimmer
work="${REDWOOD_HOME:-$HOME/.redwood}/$(uv run redwood version)/muse-glimmer"
uv run task build-metal
uv run task kernels --backend metal
uv run python "$example/prepare.py" "$work/checkpoint"
uv run redwood compile "$example/model.rdl" checkpoint="$work/checkpoint" \
    --backend metal --depth none --output "$work/metal"
uv run python "$example/run.py" "$work/metal" "What is the capital of Japan?" \
    --max-gen-tokens 128
```

For a CPU with NEON or AVX2 and FMA, build the worker with `uv run task build-cpu`, then use the `neon` or `x86` backend for both the kernel build and compilation. Pass `--threads` to the driver to set the CPU thread count.

The preparation script creates a separate text checkpoint with a filtered index. It keeps the original weight files unchanged. The RDL decodes the packed tensors directly, so the prepared directory omits the upstream loader’s quantization configuration.

## Request

The driver uses Meta’s chat template with low reasoning effort and prints the parsed user-facing answer. The graph uses greedy decoding. The limit counts all generated tokens, including formatting, reasoning and the final stop token. Increase it if generation stops before an answer appears.

| Input | Value |
| --- | --- |
| `tokens` | Nonempty int32 prompt of up to 32,768 tokens, including chat formatting |
| `reset` | Boolean scalar. Use true for a fresh prompt or false to reuse a matching prefix in the same session. |
| `max_gen_tokens` | Int64 scalar from 1 through 1,024 |

The graph processes prompts in chunks of at most 4,096 tokens. It begins generating after the last chunk. The 32,768-token prompt limit keeps the BF16 cache under 1.8 GB.

The `tokens` output contains only generated IDs. Generation stops on `<|end_of_text|>` (200001), `<|eot|>` (200008) or the requested limit. Prefix reuse expects the complete prompt on every request.

The decoder keeps the original unsigned 4-bit codes and FP16 scales and offsets. For each group of 256 weights it computes `(code + offset) * scale` in FP32 and rounds to BF16. Activations and all KV caches use BF16. This differs from [Meta’s quantization-aware training recipe](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/qat_quantization_spec.json), which also quantizes activations to INT8 and global KV entries to INT4.
