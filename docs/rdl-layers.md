---
title: "Higher-level compositions"
description: "Use reusable model blocks before reaching for core tensor operations."
section: "Extend Redwood"
order: 7
---

Compositions describe familiar operations using core RDL. They can map to a fused kernel or compile into smaller operations. Prefer them when their mathematical behavior matches the model.

Examples on this page are graph-building fragments. `x`, weights and caches must be declared in the surrounding model.

## Linear and MLP

```text
Linear(x, weight, *, bias=None)
FFN(x, *, up, down, gate=None, up_bias=None, down_bias=None,
    gate_bias=None, activation=Silu)
```

`Linear` accepts a Tensor or Weight for its weights/bias. Weights have logical shape `[out,in]`; input is `[...,in]`, output is `[...,out]`. A fused kernel can consume the original weight layout directly.

`FFN` projects up, applies an activation, then projects down. With a gate, the hidden value is `up(x) * activation(gate(x))`. Match the activation and bias choices to the checkpoint.

```python
hidden = RMSNorm(x, weight=W["norm.weight"])
y = FFN(
    hidden, up=W["mlp.up.weight"], gate=W["mlp.gate.weight"],
    down=W["mlp.down.weight"], activation=Silu,
)
x = Add(x, y)
```

`BitLinear`, `QuantizeInt8` and `QuantizedLinear` provide explicit activation-quantization compositions. See [dtypes](rdl-dtypes.md#bitlinear-and-shared-activation-codes).

## Residual streams

A transformer block often needs both the sum for the next skip connection and a normalized copy for the next projection. Pass the same normalization options you would pass to `RMSNorm` or `LayerNorm`.

```python
stream, hidden = ResidualRMSNorm(update, stream, weight=W["norm.weight"])
stream, hidden = ResidualLayerNorm(update, stream, weight=gamma, bias=beta)
```

Use `GatedResidualRMSNorm(stream, gate, update, weight, eps=1e-6)` to add a gated update before normalization. For blocks with a separate normalization on the update itself, use `DualRMSNorm(update, weight, stream, next_weight, eps=1e-8, next_eps=1e-5)`. Both return the updated stream and its normalized copy. In `DualRMSNorm`, `weight_offset` and `dtype` apply to both normalizations.

## Signed rotations

`SignedHadamard(x, signs, block_size=512)` multiplies each row by a sign vector, then applies a normalized Hadamard transform to consecutive blocks. Use a power-of-two block size that divides the row width. The input and result are matrices of the same shape.

## Codebook projections

`RoutedLookup(x, indices, codes, scales, values, factors=None)` selects one weight matrix per token and route. Use indices shaped `[tokens, routes, 1]` and vectors shaped `[tokens, routes, 1, width]`. Set the vector route dimension to one to share inputs across routes.

Each entry in `codes[experts, rows, packed_width]` indexes one row of the `values` table. The decoded row width must equal `width`. Each scale in `scales[experts, rows, groups]` multiplies a consecutive group of decoded values. Supply a single-column `factors` table when scales are indices. Otherwise the scales are used directly.

```python
projected = RoutedLookup(vectors, routes, codes, scales, values)
```

The result has shape `[tokens, routes, 1, rows]`. Combine the routes separately using the model’s routing weights.

## Attention

```text
Attention(q, k, v, *, causal=True, scale=None, mask=None,
          query_positions=None, key_positions=None, window=None,
          softcap=None, sinks=None, softmax=True, dtype="fp32")
```

Use token-major tensors: Q `[queries,query_heads,key_dim]`, K `[keys,kv_heads,key_dim]`, V `[keys,kv_heads,value_dim]`. Query heads must group compatibly with KV heads. The result is `[queries,query_heads,value_dim]`.

For causal attention over selected blocks, use `BlockSparseAttention(q, k, v, scores, block=4, keep=512)`. Supply one score per query and key block. Each query can see the highest-scoring completed blocks and the visible part of the unfinished block.

`Attention` accepts these options.

| Option | Meaning |
| --- | --- |
| `causal` | Hide keys after each query's position |
| `scale` | Score multiplier; default is `1/sqrt(key_dim)` |
| `mask` | Values added to scores; use 0 to keep a score and `-inf` to mask it |
| `query_positions`, `key_positions` | Absolute one-dimensional positions |
| `window` | Restrict visible score distances |
| `softcap` | Apply tanh score capping before softmax |
| `sinks` | Extra softmax denominator terms |
| `softmax` | Whether to normalize scores |
| `dtype` | Returned tensor's logical dtype |

Default positions align the queries with the right end of the keys, which fits cached decode. Supply explicit positions when the algorithm uses another alignment.

`SplitHeads(x, heads=..., head_dim=None)` views `[T,H*D]` as `[T,H,D]`; `MergeHeads` reverses it. `RelativeAttention` implements Transformer-XL-style relative scores with relative keys `[2T-1,H,D]` and content/position biases.

## Normalization and activations

| Composition | Use |
| --- | --- |
| `LayerNorm` | Center and normalize selected axes, with optional weight/bias |
| `RMSNorm` | Normalize RMS on the last axis; optional weight offset/output dtype |
| `L2Norm` | Normalize vector length on an axis |
| `BatchNorm` | Inference using saved mean and variance on channel-first input |
| `GroupNorm` | Normalize channel groups |
| `AdaptiveLayerNorm` | Apply a supplied shift/scale after layer normalization |
| `VarianceNorm` | Scale by variance without subtracting the mean from the output |

The activation functions are `Relu`, `ReluSquared`, `Sigmoid`, `Silu`, `SiluMul`, `SwiGLU`, `Tanh`, `Gelu`, `Elu` and `Softplus`. Choose the exact activation from the architecture, including approximation options where provided.

Use `PackedSwiGLU(x, offset=0, split=width, dtype="bf16")` when a projection stores the gate and up values side by side. In a two-dimensional input, the gate occupies columns from `offset` up to `split` and the equally wide up projection follows it. The product uses FP32 and is cast to `dtype`. Pass `prefix=attention` to prepend the attention features to each result row.

Normalization epsilon and affine parameters affect the model. Batch normalization uses saved statistics during inference.

## Embeddings and positions

`Embedding(tokens, weight, token_rank=1, padding_idx=None)` selects learned rows, optionally zeroing a padding token. `InterpolatedEmbedding(positions, weight, grid_size=...)` bilinearly interpolates a learned square grid using `[N,2]` coordinates.

`Sinusoidal` generates positional features. `Rotary` rotates Q/K features using positions. Other variants include `RotaryFromAngles`, `YaRN`, `AxialRotary` and Qwen's `MRope`.

Match position conventions, rotary sections and scaling to the model's architecture.

## Spatial operations

`Conv` accepts one channel-first input `[C,spatial...]`, with weights `[out,in/groups,spatial...]`. Give `kernel` explicitly and set `stride`, `padding`, `dilation` and `groups` as required.

`ConvTranspose` uses checkpoint weights `[in,out/groups,spatial...]` and supports `output_padding`. `Pool` selects max or average windows; `AdaptivePool` targets an output size. `Resize` supports nearest, linear and cubic spatial interpolation. For bilinear interpolation on a channel-first image, use `Resize(x, sizes=(height, width), mode="linear", align_corners=True)` to preserve the corner pixels. Leave `align_corners` off for half-pixel sampling.

Follow the model's channel order and interpolation rules in processing and RDL.

## Recurrent and expert operations

| Composition | Main state/layout |
| --- | --- |
| `GatedDelta` | Q/K `[T,H,K]`, V `[T,H,V]`, state `[H,K,V]` |
| `CausalConvSilu` | Pass a time-major input, a convolution weight and explicit history `[C,K-1]` with `kernel=(K,)` and `groups=C`. Optional channel bias is added before SiLU. Returns the activated output and next history. |
| `StridedCausalConv` | Pass a channel-first input `[C,T]`, weight and optional bias with `taps=K` and `stride=S`. Left padding gives one output for each complete stride. |
| `CausalConv` | Input `[T,C]`, history `[C,K-1]` by default or `[K-1,C]` with `time_major=True` |
| `Mamba` | Input/delta `[T,D]`, state `[D,N]` |
| `Mamba2` | Input `[T,H,P]`, state `[H,P,N]` |
| `LSTMCell` | One step with input/forget/candidate/output gate order |
| `MoE` | Route to supplied pure tensor functions |
| `GptOssMoE` | GPT-oss expert-bank projection and gating conventions |

Persistent state uses explicit caches. Specialized routing kernels can reduce the expert work performed by a generic MoE composition.

Keep model-specific stacks and orchestration in the RDL file. Add a new reusable composition when it simplifies repeated mathematical computation, with `@Construct` preserving its core body.
