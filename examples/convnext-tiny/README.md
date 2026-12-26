# ConvNeXt Tiny

Classify an image into 1,000 ImageNet classes with
[facebook/convnext-tiny-224](https://huggingface.co/facebook/convnext-tiny-224).
The example takes one RGB image per request and prints the five most likely labels
and probabilities. Multiple files share one model session.

## Prepare and run

From a Redwood checkout with the stock kernels and worker installed, run the
following commands. PyTorch is only needed to convert the original checkpoint.

```sh
example=examples/convnext-tiny
data="${REDWOOD_HOME:-$HOME/.redwood}/$(uv run redwood version)/convnext-tiny"
uv run hf download facebook/convnext-tiny-224 config.json pytorch_model.bin \
    --revision 6166b7613034066690a621d8bf25ffdf181a34f0 --local-dir "$data/original"
uv run --with torch python "$example/prepare.py" "$data/original" "$data/fp32"
uv run redwood compile "$example/model.rdl" checkpoint="$data/fp32" \
    --backend metal --output "$data/metal"
uv run python "$example/classify.py" "$data/metal" "$data/fp32/config.json" photo.jpg
```

Use `--backend neon` on Arm CPUs or `--backend x86` on x86 CPUs. Choose a new
output directory for each build.

The default conversion preserves FP32 weights. For a smaller checkpoint, add
`--fp16` to the preparation command and choose a new destination. Only the
pointwise linear layers and classifier matrices are rounded to FP16. All
convolutions, layer scales, biases, normalization, activations and logits remain
FP32. Bind the new checkpoint when compiling.

## Image input

The driver resizes the short edge to 256 pixels using bicubic interpolation,
center-crops to 224 × 224 and applies the checkpoint's RGB normalization.
The graph takes `pixel_values` with shape `(3, 224, 224)` and returns
`logits` with shape `(1000,)`. The driver applies softmax and maps class
indices to names from the checkpoint configuration.
