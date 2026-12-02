# Redwood

Redwood is an open source inference engine from [Trillim](https://trillim.com). Our goal is to run any model at peak inference performance on any target hardware.

Provide an RDL program and the model's checkpoint files. RDL describes the architecture and full inference procedure; the compiler selects optimized kernels and plans memory for the target hardware. Run the compiled model from Python or the `redwood` CLI.

Download a `.rdl` file from the [RDL library](https://trillim.com/docs/rdl-library/bitnet-2b/). Save it anywhere and pass its path to `redwood compile` with the matching checkpoint directory. Alternatively, you can write [RDL from scratch](https://trillim.com/docs/rdl/)

```sh
uv add redwood-trillim
uv run redwood compile model.rdl checkpoint=/path/to/model --output /path/to/compiled-model
uv run redwood run /path/to/compiled-model
```

Start with the [documentation overview](docs/overview.md), [installation](docs/installation.md) or [quick start](docs/quick-start.md).

Licensed under the [Redwood Attribution License](LICENSE).
