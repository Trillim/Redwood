---
title: "Installation"
description: "Install from source and build the native CPU components."
section: "Install"
order: 1
---

The current source setup requires Python 3.12 or newer, uv, and a C/C++ toolchain. Run these commands from a Redwood checkout:

```sh
uv sync
uv run task build-cpu
uv run task kernels
uv run redwood version
```

`uv sync` installs the Python package and development dependencies. `build-cpu` builds the executable that runs the model. `task kernels` builds the scalar and host-backend libraries as `kernels.so` and `index.json` in the active version directory.

The build tasks install the native components in your Redwood data directory.

## Toolchains

Redwood tries available toolchains, starting with Zig, followed by GCC and Clang. Windows also has MinGW candidates. You can explicitly select C and C++ compilers with `CC` and `CXX`.

| Platform | Source-build setup |
| --- | --- |
| Linux | Install Zig, GCC or Clang, including C++ support |
| macOS | Install a compatible toolchain; Apple platforms can use Accelerate for BLAS kernels |
| Windows | Use a compatible Zig or MinGW toolchain |

Build `scalar` or the current machine's `x86` or `neon` backend.

Some kernels require OpenBLAS or Accelerate. The compiler considers each kernel when its hardware and software requirements are available.

## Choose a data directory

Redwood writes generated data under:

```text
~/.redwood/<installed-version>/
```

Set `REDWOOD_HOME` before building or running Redwood to use another location. In a POSIX shell:

```sh
export REDWOOD_HOME=/path/to/redwood-data
uv run task build-cpu
uv run task kernels
```

In PowerShell, set `$env:REDWOOD_HOME` instead. Set the variable to the base directory. Redwood appends the installed package version.

After changing the variable, build or supply the native components in the selected location. See [files and versions](files-and-versions.md).

To build only one backend, use `uv run task kernels --backend scalar` or select the host backend. The task runs `scripts/build_kernels.py` from the checkout and replaces that backend's built-in library and index. Custom kernels remain separate.

## Check the setup

```sh
uv run redwood version
uv run redwood compile --help
uv run redwood run --help
```

These check the command installation. The [quick start](quick-start.md) exercises compilation and inference.

When working inside the uv project, prefix commands with `uv run`. Outside it, `redwood` must be installed in the active Python environment.
