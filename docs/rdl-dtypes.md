---
title: "Dtypes and quantization"
description: "Choose logical tensor types while leaving physical packing to compilation."
section: "Extend Redwood"
order: 6
---

A logical dtype describes the tensor's stored numerical representation. A physical packing describes how a kernel arranges those values in bytes for efficient access. Model authors choose logical dtypes; the compiler handles compatible physical packing.

## Supported names

Use these strings wherever an RDL function accepts `DType`:

| Category | Names |
| --- | --- |
| Boolean | `bool` |
| Signed integers | `int8`, `int16`, `int32`, `int64` |
| Unsigned integers | `uint8`, `uint16`, `uint32`, `uint64` |
| Floating point | `fp16`, `bf16`, `fp32` |
| Scaled INT8 | `row_int8`, `grp_int8` |
| Grouped low-bit integers | `grp_int4`, `grp_int5`, `dubgrp_int6` |
| Binary/ternary | `grp_binary`, `grp_ternary`, `mat_ternary` |
| Low-bit floating point | `mxfp4`, `fp8_e4m3` |

Operations need compatible kernels for their selected dtypes.

## Choose storage explicitly

```python
W = Model("checkpoint")
weight = Weight(f"{W.root}.projection.weight", dtype="bf16")
```

Without an explicit weight dtype, the compiler uses source-resolution information. With one, it resolves/converts the checkpoint tensor into the requested representation where supported.

```python
low_precision = Cast(x, "bf16")
quantized = Cast(x, "row_int8")
```

`Cast` converts logical values. Quantizing can lose information.

## Custom quantization

Use `Weight(..., raw=True)` to describe your own packing in RDL without changing Redwood. Each reference names one stored tensor. You can use a custom representation in one layer and request a built-in dtype in another.

For example, suppose each byte stores two unsigned four-bit codes, low nibble first. This layer has four input features. The checkpoint provides `codes` as a `uint8` matrix of shape `[rows, 2]` and one multiplier per row in `gain` of shape `[rows, 1]`.

```python
from redwood.rdl import *

W = Model("checkpoint")
with Graph() as graph:
    codes = Constant(Weight(f"{W.root}.codes", raw=True))
    scale = Constant(W["gain"])
    pairs = Stack((Mod(codes, 16), FloorDiv(codes, 16)), axis=2, rank=2)
    values = Reshape(Cast(pairs, "fp32"), (Dim(codes, 0), -1))
    weights = Mul(values, Cast(scale, "fp32"))
    x = Input(name="x", shape=(1, 4), dtype="fp32")
    Output(Matmul(x, Permute(weights, (1, 0))), name="y")
```

The compiler can use separate kernels for decoding and multiplication when a cover exists. A [custom kernel](kernels.md) can match the entire computation and read packed codes directly, avoiding the expanded matrix. Installing the kernel requires no change to the model RDL.

### What raw weights preserve

- Ordinary tensors retain their stored shape and scalar type. For example, packed `uint32` words stay `uint32`. E4M3 tensors expose the individual codes as `uint8`.
- For supported block-quantized GGUF tensors, the last dimension counts bytes per packed row, including the block metadata. The model must interpret the block layout and byte order.
- The compiler still reads PyTorch views in logical element order and normalizes the byte order of ordinary scalar tensors.
- The checkpoint reader must recognize the container and the underlying storage types. Unknown quantization metadata can be bypassed. An unknown physical tensor type still requires a reader or external repacking.

Use `raw=True` consistently for every reference to the same tensor, including aliases. Omit `dtype` on both `Weight` and `Constant`. Use RDL operations to interpret the stored bits before casting the decoded values. A cast on a packed word converts the integer itself.

## Promotion and accumulation

The compiler resolves operation dtypes and inserts required conversions. Common cases include:

- Same-type ordinary numeric tensors generally keep their dtype
- Mixed floating tensor types promote to FP32
- Boolean numeric arithmetic treats booleans as zero/one; adding two boolean tensors produces int64
- Signed/unsigned integer combinations may require a wider type or an explicit common cast
- Quantized tensors in generic arithmetic are promoted to floating computation

Scalar literals and operation-specific rules also affect promotion. Use an explicit `Cast` when the model needs a particular result representation.

A kernel can use a wider accumulator internally. For example, INT8 products may accumulate in INT32 before producing a scaled floating result. Kernels choose accumulator precision to implement the described computation.

## BitLinear and shared activation codes

`BitLinear(x, weight)` quantizes activations, applies the projection and returns FP32. When several projections share the same input, quantize once explicitly:

```python
codes, scale = QuantizeInt8(x)
q = QuantizedLinear(codes, W["q.weight"], scale, dtype="bf16")
k = QuantizedLinear(codes, W["k.weight"], scale, dtype="bf16")
v = QuantizedLinear(codes, W["v.weight"], scale, dtype="bf16")
```

`QuantizeInt8` returns INT8 codes and an FP32 per-row multiplier used during quantization. `QuantizedLinear` divides by that multiplier to undo activation scaling.

Choose weight and activation dtypes according to the model.

## Cache precision

A BF16 cache can receive a floating activation; conversion happens at the write boundary. An activation's dtype and a persistent cache's storage dtype remain separate decisions.

Changing cache dtype can change numerical quality and kernel availability.

## Numerical expectations

Redwood describes inference mathematically. Results can vary between kernels because of floating-point reduction order and intermediate precision.

Quantized representations introduce their own approximation. Validate a chosen representation against the model's expected behavior; avoid assuming that every low-bit checkpoint uses the same scale convention just because its container dtype is an integer.
