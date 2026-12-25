# Qwen4 text generation

This example uses [mlx-community/Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209). It expects group-64 affine weights with BF16 scales and biases. Activations and the default KV cache use FP32. It handles text only.

## Prepare the weights

Run from the repository root. Set `CHECKPOINT` to the local snapshot. The preparation script links the original shards and joins the 16 n-gram tables in lookup order. Keep the snapshot in place until compilation finishes. Allow about 12 GB for staging and 32 GB per compiled model in addition to the checkpoint.

```sh
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen4.XXXXXX")
uv run python examples/qwen4/prepare.py "$CHECKPOINT" "$work/weights"
```

## Compile for one backend

The static `METAL` flag chooses the computation layout when tracing. Keep it aligned with the compile target. Metal uses paired projections and computes the block means on the GPU. The CPU layout caches completed block means and uses dense attention until block selection can discard a block.

For Metal, use the source as written. To try a smaller cache, set `METAL_KV_DTYPE = "fp16"` in a local copy and compile that file. This halves the storage for attention keys, values and index keys. The score accumulation and recurrent state stay in FP32. The change can alter which experts and tokens are selected.

```sh
uv run task build-metal
uv run task kernels --backend metal
uv run redwood compile examples/qwen4/model.rdl qwen="$work/weights" \
    --backend metal --max-input-size 131072 --depth none --output "$work/metal"
bundle="$work/metal"
```

For Arm NEON or x86, make a local copy with the CPU layout. Set `backend` to `neon` or `x86` and choose a thread count for the machine. The optimized x86 path requires AVX2, FMA and OpenBLAS. Keep OpenBLAS single-threaded during compilation and generation so Redwood can distribute projections across its own thread pool.

```sh
backend=x86
export OPENBLAS_NUM_THREADS=1
uv run task build-cpu
uv run task kernels --backend "$backend"
sed 's/^METAL = True$/METAL = False/' examples/qwen4/model.rdl > "$work/cpu.rdl"
bundle="$work/$backend"
uv run redwood compile "$work/cpu.rdl" qwen="$work/weights" \
    --backend "$backend" --threads 8 --max-input-size 131072 --depth none --output "$bundle"
```

## Generate an answer

```sh
uv run python examples/qwen4/run.py "$CHECKPOINT" "$bundle" \
    "Explain how tides work." --limit 128 --save-inputs "$work/request.npz"
```

Each call starts a fresh history. The driver formats and tokenizes one prompt and calls the runtime once. The RDL loop handles chunks of up to 4,096 input tokens, including a shorter final chunk. It carries convolution state, attention caches and the previous two token IDs across chunks. It emits the first token after the last chunk and then advances one token at a time. On Metal the graph also evaluates the output head on intermediate chunks and discards those predictions. This avoids a GPU wait on every decode step. Greedy generation stops at EOS, the requested limit (1–512), or the end of the cache.

For direct runtime use, pass `tokens` as a one-dimensional int32 array and `cap` as a scalar int64 array. The 131,072-position limit includes the prompt and all generated tokens fed back into the model. A full prompt can still predict one token. An empty prompt returns no tokens. The output includes the EOS ID when reached.
