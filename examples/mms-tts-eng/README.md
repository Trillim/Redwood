# English speech with MMS

Synthesize a short English sentence with [facebook/mms-tts-eng](https://huggingface.co/facebook/mms-tts-eng). The checkpoint uses the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/). This example uses one speaker and produces a mono WAV file at 16 kHz.

## Prepare and compile

From the Redwood checkout, download the pinned checkpoint and choose a new directory for the prepared weights. Preparation folds WaveNet weight normalization and removes weights used only for training or skipped by the reverse duration flow.

```sh
example=examples/mms-tts-eng
work="${REDWOOD_HOME:-$HOME/.redwood}/$(uv version --short)/mms-tts-eng"
uvx --from huggingface_hub hf download facebook/mms-tts-eng \
  model.safetensors config.json vocab.json tokenizer_config.json special_tokens_map.json \
  --revision c71de0fe7204c83f1c10820a7d696d0b450048ba --local-dir "$work/source"
uv run python "$example/prepare.py" "$work/source" "$work/prepared"
uv run redwood compile "$example/model.rdl" checkpoint="$work/prepared" \
  --backend metal --output "$work/metal"
```

For an Arm CPU use `--backend neon` and a separate output directory.

## Speak

```sh
uv run python "$example/run.py" "$work/metal" "Hello, world!" "$work/hello.wav"
```

The driver uses the bundled tokenizer. It supplies the token IDs and two standard normal noise tensors. Set `--seed` to vary the duration and sound of the speech. The default seed is 42. The graph computes the duration for each token, expands the prior, runs the inverse flows and generates the waveform with HiFi-GAN. All model weights and floating-point operations use FP32.

Use up to 128 characters after normalization. Spaces count toward this limit. The tokenizer lowercases the text and removes unsupported characters, so spell out numbers. The graph allows 512 frames of 256 samples each, or 8.192 seconds. If the speech exceeds the limit the driver asks you to shorten the request.
