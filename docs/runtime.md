---
title: "Runtime"
description: "Execute a compiled model using named numerical tensors."
section: "Use Redwood"
order: 4
---

`Runtime` runs the model's tensor computation directly. Use it when the application already handles preprocessing and postprocessing.

```python
import numpy as np

from redwood.runtime import Runtime

with Runtime("/path/to/compiled-llm", threads=4) as runtime:
    outputs = runtime.run({
        "tokens": np.asarray([1, 2, 3], dtype=np.int32),
        "reset": np.asarray(True, dtype=np.bool_),
    })
    generated = outputs["tokens"]
```

The names and shapes above assume an LLM declaring `tokens` and `reset`. Another RDL program can have entirely different inputs.

## Reference

```text
Runtime(directory, *, threads=None)
```

`directory` is a compiled model directory. `threads` overrides the CPU worker's thread count. Opening the runtime verifies the bundle and prepares native resources. Use a context manager to release them.

### `inputs` and `outputs`

Both return mappings from graph names to `TensorSpec`:

| Field | Meaning |
| --- | --- |
| `dtype` | Logical Redwood dtype |
| `shape` | Fixed dimensions and `None` for runtime dimensions |
| `maximum_shape` | Maximum dimensions used to plan storage |

```python
from redwood.runtime import Runtime

with Runtime("/path/to/compiled-model") as runtime:
    for name, spec in runtime.inputs.items():
        print(name, spec.dtype, spec.shape, spec.maximum_shape)
```

### `run(inputs, *, on_token=None)`

Supply a mapping of input names to numerical arrays or supported JSON values. Return a dictionary of output names to NumPy arrays.

Use explicitly typed NumPy arrays when controlling dtype matters. Inputs must satisfy the compiled shape and value constraints. A missing input or incompatible value is an error.

When opening a session, the runtime chooses how to transfer tensors using the model's combined maximum input and output size. Below 128 KiB it uses pipes. At 128 KiB or more it uses shared memory and falls back to pipes if either process cannot set up the mapping. The choice stays the same across calls, even when input shapes vary.

Output arrays are independently owned. They remain valid across later calls, even as the backend reuses intermediate buffers.

### `cancel()` and `close()`

`cancel()` requests cancellation without waiting for an active native kernel to complete. `close()` also releases the session's resources. After cancellation or native execution failure, close the instance and create a new one. Entering a `with` block on a closed or failed `Runtime` raises `RuntimeError`.

## Stream tokens

```python
import numpy as np

from redwood.runtime import Runtime, TokenEvent


def receive(event: TokenEvent) -> None:
    print(event.output, event.index, event.token)


with Runtime("/path/to/compiled-llm") as runtime:
    outputs = runtime.run(
        {
            "tokens": np.asarray([1, 2, 3], dtype=np.int32),
            "reset": np.asarray(True, dtype=np.bool_),
        },
        on_token=receive,
    )
```

Streaming applies to a rank-one integer output named `tokens`. On CPU and Metal, the compiler identifies loops that append tokens without revising earlier ones. For these loops, the callback receives tokens during generation. If the compiler cannot establish that earlier tokens are final, the worker sends them after execution finishes.

`TokenEvent` contains `output`, `index` and `token`. The callback runs on the requesting thread and should return promptly. An exception from it aborts execution and invalidates the active session. The final output arrays are still returned when execution completes normally.

## Errors

`ExecutionError` covers native execution failures and has two subclasses. `BusyError` means another session is executing. You can retry the rejected request on the same session. `CancelledError` reports cancellation and requires a fresh session.

Invalid arguments and bundle problems can also raise ordinary Python validation or filesystem errors.

Create a fresh session after failed native execution. See [sessions and cancellation](sessions.md) for recovery and custom processing behavior.

## Backend boundary

The compiled manifest selects the CPU or Metal worker. The CPU worker owns its thread pool. The Metal worker owns its GPU buffers, command queue and compute pipelines. Omit `threads` when opening a Metal model.

If `weights.bin` exceeds the device’s Metal buffer limit, the worker maps it into multiple shared buffers without copying the weights. Each weight tensor must still fit in a single buffer, including any padding needed for page alignment. The device still needs enough memory for the whole working set.

A bundle requires compatible instructions, software capabilities and native ABI. See [files and versions](files-and-versions.md).
