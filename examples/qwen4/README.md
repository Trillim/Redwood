# Qwen4 text generation

This example uses [mlx-community/Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209). It expects group-64 affine weights with BF16 scales and biases. The graph keeps activations and KV in FP32. It handles text only.

## Prepare the weights

Run from the repository root. Set `CHECKPOINT` to the local snapshot. The preparation script links the original shards and joins the 16 n-gram tables in lookup order. Keep the snapshot in place until compilation finishes. Allow about 12 GB for staging and 32 GB per compiled model in addition to the checkpoint.

```sh
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen4.XXXXXX")
uv run python examples/qwen4/prepare.py "$CHECKPOINT" "$work/weights"
```

## Compile for one backend

The static `METAL` flag chooses the computation layout when tracing. Keep it aligned with the compile target. Metal uses paired projections and computes the block means on the GPU. Arm caches completed block means and uses dense attention until block selection can discard a block.

For Metal, use the source as written.

```sh
uv run task build-metal
uv run task kernels --backend metal
uv run redwood compile examples/qwen4/model.rdl qwen="$work/weights" \
    --backend metal --max-input-size 131072 --depth none --output "$work/metal"
bundle="$work/metal"
```

For Arm NEON, make a local copy with the Arm layout. Choose a thread count for the machine.

```sh
uv run task build-cpu
uv run task kernels --backend neon
sed 's/^METAL = True$/METAL = False/' examples/qwen4/model.rdl > "$work/neon.rdl"
uv run redwood compile "$work/neon.rdl" qwen="$work/weights" \
    --backend neon --threads 20 --max-input-size 131072 --depth none --output "$work/neon"
bundle="$work/neon"
```

## Generate an answer

```sh
uv run python examples/qwen4/run.py "$CHECKPOINT" "$bundle" \
    "Explain how tides work." --limit 128 --save-inputs "$work/request.npz"
```

Each call starts a fresh history. The driver formats and tokenizes one prompt and calls the runtime once. The RDL loop handles chunks of up to 4,096 input tokens, including a shorter final chunk. It carries convolution state, attention caches and the previous two token IDs across chunks. It selects the first token after the last chunk and then advances one token at a time. Greedy generation stops at EOS, the requested limit (1–512), or the end of the cache.

For direct runtime use, pass `tokens` as a one-dimensional int32 array and `cap` as a scalar int64 array. The 131,072-position limit includes the prompt and all generated tokens fed back into the model. A full prompt can still predict one token. An empty prompt returns no tokens. The output includes the EOS ID when reached.
