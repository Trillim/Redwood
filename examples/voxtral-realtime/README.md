# Voxtral Mini 4B Realtime

Transcribe one recording up to 36 seconds long per request. This example uses
the BF16 [Mistral checkpoint](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602)
with its default 480 ms transcription delay. It processes a complete file and
resets decoder state for every request. Live microphone input and continuous
sessions are outside this example.

## Prepare and run

From the repository root, install Redwood and build the stock kernels and
worker for your backend. The following commands use Metal on Apple silicon.

```sh
example=examples/voxtral-realtime
work=${REDWOOD_HOME:-$HOME/.redwood}/$(uv run redwood version)/examples/voxtral-realtime
mkdir -p "$work"
uvx --from huggingface_hub hf download mistralai/Voxtral-Mini-4B-Realtime-2602 \
    model.safetensors tekken.json \
    --revision 8160ae27f7475eb76809dc4ac296817a05fc60e8 \
    --local-dir "$work/checkpoint"
uv run redwood compile "$example/model.rdl" \
    checkpoint="$work/checkpoint/model.safetensors" \
    --backend metal --output "$work/metal"
uv run python "$example/transcribe.py" recording.wav \
    --bundle "$work/metal" --tokenizer "$work/checkpoint/tekken.json"
```

For a CPU build, change the backend and bundle directory to `neon` or `x86`
and supply the same `--threads` value to the compiler and driver.

Use `--max-gen-tokens N` to stop early. Each generated token covers 80 ms,
including special tokens that produce no visible text. To save the exact
request for replay, run the driver with `--save-input "$work/request.npz"`
in place of `--bundle` and `--tokenizer`.

## Request format

The driver loads mono 16 kHz samples and applies the checkpoint's silence
padding and 128-bin log-mel transform. It prepares a 39-token prefix with
BOS followed by 38 streaming padding tokens.

The graph runs the causal convolutions and audio encoder with a 750-frame
attention window. It projects groups of four frames into text embeddings,
adds the corresponding audio vector at each text position and uses the
delay embedding to modulate the decoder. Greedy decoding stops at EOS or
the generation limit, capped to the audio length plus ten trailing tokens.
The output includes special tokens. The driver removes them and decodes
the remaining bytes with the Tekken vocabulary.
