# VideoMAE on Kinetics-400

Classify one clip with [MCG-NJU/videomae-base-finetuned-kinetics](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics). The checkpoint has a CC BY-NC 4.0 license.

## Prepare and compile

From the Redwood checkout, download the original FP32 weights, label map and [sample video](https://huggingface.co/datasets/nateraw/video-demo). No checkpoint conversion is needed.

```sh
dir="${REDWOOD_HOME:-$HOME/.redwood}/$(uv run redwood version)/videomae"
uv run hf download MCG-NJU/videomae-base-finetuned-kinetics \
  --revision 488eb9a0565f257b32866000305c8178965eb9f6 \
  --local-dir "$dir/checkpoint" model.safetensors config.json
uv run hf download nateraw/video-demo archery.mp4 --repo-type dataset \
  --revision 8e566ce5b7c2fd05f61fb2b2fe4f2520706607d1 --local-dir "$dir"
uv run redwood compile examples/videomae/model.rdl weights="$dir/checkpoint" \
  --backend metal --output "$dir/bundle"
```

Use `--backend neon` for Arm CPUs or `--backend x86` for x86 CPUs. Add `--threads N` to choose a CPU thread count.

To try smaller weights, change `MATRIX_DTYPE` in a copy of `model.rdl` to `"fp16"` and compile that copy to another directory. This stores the projection and classifier weights in FP16. Activations, biases, normalization parameters and logits stay in FP32.

## Run

```sh
uv run --with av python examples/videomae/run.py \
  "$dir/bundle" "$dir/checkpoint/config.json" "$dir/archery.mp4"
```

The driver prints the top five labels and softmax probabilities. The sample should rank **archery** first. It samples frames 0, 4, …, 60 from the first video stream. For a shorter clip, use `--stride 1` to read the first 16 consecutive frames.

The driver resizes the shorter side to 224 pixels, takes a center crop and applies ImageNet normalization. The graph accepts one FP32 `pixel_values` tensor shaped `[16, 3, 224, 224]`. It projects 2 × 16 × 16 blocks, runs 12 transformer layers, averages the 1,568 tokens and returns FP32 `logits` shaped `[1, 400]`.
