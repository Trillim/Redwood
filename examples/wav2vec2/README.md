# Wav2Vec2 English transcription

This example runs [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) with its original FP32 weights. It transcribes one utterance at a time. The model looks at the whole utterance, so use clips between 25 milliseconds and 30 seconds long.

## Prepare and compile

Run from the Redwood checkout. Preparation folds weight normalization into the positional convolution and adds a shared zero bias so the feature convolutions can use optimized kernels. It writes a separate FP32 checkpoint and leaves the download unchanged. Choose a fresh output directory for each build.

```sh
version=$(uv run python -c 'from importlib.metadata import version; print(version("redwood-trillim"))')
root="${REDWOOD_HOME:-$HOME/.redwood}/$version/wav2vec2"
uv run hf download facebook/wav2vec2-base-960h model.safetensors vocab.json \
  --revision 22aad52d435eb6dbaf354bdad9b0da84ce7d6156 --local-dir "$root/download"
uv run python examples/wav2vec2/prepare.py "$root/download" "$root/prepared"
uv run redwood compile examples/wav2vec2/model.rdl checkpoint="$root/prepared" \
  --backend metal --depth none --output "$root/metal"
```

Use `--backend neon` on Arm CPUs or `--backend x86` on x86 CPUs and change the output directory accordingly.

## Transcribe

```sh
uv run python examples/wav2vec2/transcribe.py "$root/metal" "$root/download/vocab.json" speech.wav
```

Pass additional filenames to reuse the loaded model. The driver mixes channels to mono, resamples to 16 kHz and normalizes the waveform. RDL runs the convolutional feature extractor, the bidirectional encoder and greedy CTC decoding. It merges consecutive predictions before removing blanks, preserving doubled letters separated by a blank. The driver maps the resulting token IDs to text and replaces word separators with spaces.
