---
title: "Profile kernels and models"
description: "Measure an individual kernel or the time spent in each kernel of a compiled model."
section: "Extend Redwood"
order: 15
---

Use `redwood bench` for two kinds of measurements.

* **Kernel profiling** runs a C file or installed symbol on synthetic inputs. It reports latency, variation, throughput and distance to an estimated roofline. You can [trace phases](#time-a-phase) in an instrumented build.
* **Model profiling** replays requests on a compiled model. It reports step latency and the time spent in each kernel.

Every command writes a single JSON object to stdout. Use `-o PATH` or `--output PATH` to write it to a new file and leave stdout empty. Use a different name for each run. Diagnostics go to stderr.

The compiler times and selects kernels independently. It never reads profiler reports.

## Profile a model

During model development, inspect the kernel list before writing a bundle.

```sh
redwood bench plan model.rdl weights=./checkpoint --backend metal --max-input-size 512
```

This uses the compiler's dry run at depth `none`. It reads checkpoint metadata and reports the planned arena, cache, weight and constant sizes in bytes and the number of call sites per kernel in `selected_kernels`. Counts include every branch and each loop condition and body once, regardless of the number of iterations. Check `top_level_loops` for the iteration bounds and whether the compiler recognized a token stream for `bench model --stream`. The `planning_ms` object times each dry-run phase. It excludes queue wait, weight writes and inference. Use the checkpoint names from your model. A kernel in a conditional branch may only run for certain inputs. Other compile depths can select different kernels. Verify the executed calls on a real replay. When selection fails, check stderr for the reasons each candidate was rejected.

For an ordinary compiled bundle, save the tensors you pass to `Runtime.run` with `numpy.savez("step.npz", **inputs)`. Use one file per request. Archive names, shapes and dtypes must match the model inputs. Pickle and object arrays are disabled.

```sh
redwood bench model ./bundle prefill.npz decode.npz -o before.json
```

Bench runs the sequence in order in a single session, so later requests see earlier cache writes. It then opens a fresh session and replays the sequence with per-kernel profiling. Use deterministic inputs, including any sampling draws. If an output's bytes, shape or dtype change on the second pass, `profiled_outputs_match` is false. The two runs may have followed different paths. This check measures repeatability. It cannot assess prediction quality.

For models that generate an answer inside an RDL loop, time the whole request with streaming enabled. Repeat the same input on the same worker to measure warm performance. Use the model's reset input when you want to prefill the full prompt again.

```sh
redwood bench model ./bundle request.npz request.npz --stream --token-input tokens --timing-only
```

`--stream` requires a compiled loop that streams the `tokens` output during generation. Each step reports `streamed_tokens` and the time from the start of the request to the first callback in `first_token_ms`. With `--token-input`, `prompt_tokens_per_second` divides the input count by that time, including selection of the first token. `decode_tokens_per_second` measures the remaining tokens between the first and last callbacks. Rates without a measurable interval are null. A replay with one request per token also pays for input binding and output transfer each time. Check improvements on the full loop before drawing conclusions about generation speed.

For a long sequence, profile representative steps by zero-based index. The first pass times every request. The second pass replays the prefix up to the last selected step, collecting per-kernel timings only at the requested positions. Skipped steps have empty kernel lists and null profile fields.

```sh
redwood bench model ./bundle steps/*.npz --token-input tokens --profile-steps 2,11 -o profile.json
redwood bench model ./bundle steps/*.npz --timing-only --save-outputs candidate -o timing.json
```

Use `--token-input tokens` when each row along axis 0 represents a new token. For a batch of one with shape [1, length], add `--token-axis 1`. Each step then reports `input_tokens_seen` across the whole replay and `input_tokens_per_second` for that request. Counts include padding and repeated inputs. They do not account for prefix reuse or eviction.

Use zero-padded filenames so the shell passes requests in order. `--timing-only` skips the second pass. `--save-outputs DIR` writes first-pass tensors to a new directory as `000000.npz`, `000001.npz` and so on. To measure numerical drift, replay identical tokens and compare logits at the same positions.

* `arena_bytes` and `cache_bytes` come from the compiled memory plan. Weight and constant sizes are file lengths. `largest_weight_bytes` lists the five largest named weight buffers in the base plan. These may share storage. These numbers do not measure peak resident memory.
* Each step records input shapes, host copy volume and `wall_ms` around `Runtime.run`, excluding input loading, hashing and saving outputs. Use `steps[i].execute_ms` for the unprofiled worker time, including output materialization. Each pass starts with a fresh worker and empty session state. The OS file cache may still be warm. You can include an initial request to warm the model if the resulting cache state suits your workload.
* For models with sampling events, `first_sample_ms` measures time to the first event. `decode_per_second` measures subsequent sample intervals. Both are null when the required events are absent.
* `profiled_native_us` sums the kernel intervals. `profiled_non_kernel_us` is the rest of the profiled worker time, including argument binding, output materialization and profiling overhead. Compare both on the first step after a shape change and again on a steady step.
* `instructions` groups worker instructions by operation with a count and total microseconds. A control-flow instruction excludes nested instructions. A `call` includes its kernel. A cache write can include a transfer kernel. These are two views of the same time, so never add instruction and kernel totals. For example, if 3,500 calls take 31 ms and the kernels account for 21 ms, investigate the remaining 10 ms before declaring the kernels saturated. On Metal, per-call fences can dominate the profile.
* `kernels` lists the executed kernels by total profiled time. Each row includes the call count, total and mean microseconds per call, and share of profiled native time (`native_pct`). Each step also gives the total `native_calls` and `profiling_slowdown_x` (profiled worker time divided by ordinary worker time). Per-call synchronization can exaggerate short Metal dispatches. When the ratio is large, compare call counts and confirm any change using unprofiled time.
* `native_savings_pct_at_2x` estimates the percentage of profiled native time saved if just that kernel took half as long. A kernel with a 30% share would save 15% of native time. The estimate excludes time outside kernels. Use the unprofiled step time to measure end-to-end changes.
* After recompiling, replay the same files and compare the output fingerprints in `steps[i].outputs` and the selected kernel names. A fingerprint change calls for a numerical or task-specific comparison.

### Find decomposed constructs and separate decode from prefill

Save a plan using the same source, checkpoint, kernel library and input bounds as a depth `none` build. The plan records which RDL construct owns each selected call. It includes constructs that write caches and get inlined. The compiled bundle alone has no construct names.

```sh
redwood bench plan model.rdl weights=./checkpoint --backend metal -o plan.json
redwood bench model ./bundle warmup.npz request.npz --plan plan.json \
  --stream --token-input tokens --split-generation max_gen_tokens -o profile.json
```

Start with `plan.json`. For each outermost construct, compare `instances` with `call_sites`. Two instances might lower to 248 calls across six kernels. A complete fusion could reduce that to two calls. Nested constructs count toward their outer owner once. A call outside a construct uses the operator at which the compiler selected the kernel.

Check `largest_output_shape`, `largest_output_kernel` and `max_scratch_bytes` for large intermediates. The read and write byte fields sum the logical tensor sizes at their maximum shapes, once per call site. They include both sides of branches and repeated operand reads. Actual traffic depends on executed paths, packing, reuse and caches.

With `--plan`, each profiled step reports `constructs` with actual call counts, kernel counts and synchronized microseconds summed across all instances. The profiler assigns names in a temporary copy of the executable plan. It checks the sequence of kernel names, input and output tensor IDs, dtypes, shape bounds and input packings before replay and leaves the original bundle intact. Internal transfers appear under `runtime`. A native kernel call may submit multiple GPU dispatches.

For a deterministic streaming model, `--split-generation` names the integer scalar input that limits generated tokens. It profiles the last request by default. Pick a different one with a single `--profile-steps` index. After the ordinary and profiled runs, bench replays the same preceding inputs in a fresh session and sets that limit to one. It checks that exactly one matching token arrived.

* `prefill_profile` covers the request through its first generated token.
* `decode_delta` subtracts that profile from the full request. Divide the counts or times by `decode_delta.tokens` for a per-token estimate. Early stops use the actual generated length. A one-token response has no decode delta.

The subtraction includes any changes in control flow or finalization. Noise can produce negative times. Metal synchronization can dominate both profiles. Use uninstrumented `first_token_ms` and `decode_tokens_per_second` to confirm the impact of a change.

### Try a kernel edit in a model

If only the implementation changed, replay the original model with the edited C file. This skips graph compilation and weight conversion.

```sh
redwood bench model ./bundle steps/*.npz --timing-only --save-outputs original -o base.json
redwood bench model ./bundle steps/*.npz --timing-only --replace ./edited.c \
  --save-outputs candidate -o edited.json
```

Use a trusted source file with the same symbol, parameter schema, layouts, aliasing rules and memory requirements. You can change the required hardware features to test a specialized implementation. The worker checks the new requirements against the actual device. Bench builds it for the bundle backend and uses a temporary manifest with links to the existing files. For Arm and x86 bundles, pass scalar fallback sources as written. Bench applies the same backend prefix to `redwood_scalar_` symbols as the stock build. Creating symbolic links must be allowed. Repeat `--replace` for different kernels. The `replacements` field maps kernel names to source paths. Check the profiled steps to see whether the changed calls executed.

The worker checks the native schema and buffer requirements. It cannot tell whether the math, pattern or binding changed. Check the candidate against scalar first and compare the saved outputs on identical inputs. Recompile when matching, binding or allocation changes, and confirm final results with a fresh build.

### Compare execution paths

To find operations that get slower as the cache grows, profile two full chunks with identical input shapes, one early and one late. `compared_step` identifies the preceding profiled step of that shape. `wall_delta_ms` compares ordinary request times. `kernel_time_deltas_us` lists changes in instrumented totals in descending order of absolute change, even when the call counts stay fixed. Positive values mean more time. Missing calls count as zero. Per-call synchronization can alter the ranking, so verify changes with unprofiled runs.

Use `--timing-only` first. If latency changes at a context boundary, profile steps with the same input shapes on both sides and one more step after it. Include the prefix in both runs. On each profiled step, `compared_step` points to the previous profiled step with matching input names and shapes. `kernel_call_deltas` gives signed changes, including kernels that disappeared. Matching shapes can still have different data and cache lengths. A change in call count identifies a change in work. Measure its cost separately.

* `caches` lists the compiled dtype, capacity shape, size in bytes and update mode by RDL name. A kernel name alone can be misleading about storage precision.
* `cache_copies` gives the profiled host copy count, bytes and total copy time in microseconds by `read:NAME` or `write:NAME`. These count nonempty copies. The worker's broader `profiled_host_copy_us` includes cache instruction overhead. Use the ordinary pass's `host_copy_bytes` to check whether the same volume moved without profiling.
* Both plan and model reports include `scalar_argument_sites`. This maps each tensor ID to the number of direct scalar reads in kernel argument keys in the compiled program. For example, 520 references to one length tensor can force repeated host reads on Metal even when the kernel bindings are reused. Look up the ID in `executable.json` to find its producer. The count includes both sides of a branch and counts each loop body once. It does not measure waits.
* On Metal, `metal_sync_sites` counts executed `if_predicates` and nonempty `cache_snapshots`. Both paths request synchronization before host access. These counts cover two potential sources of waits. A request may find an empty queue, and several requests can share a single wait. The counts exclude the profiler's per-call fences, loop conditions and other synchronization. Copy time alone cannot tell you how long the GPU stalled.

### Isolate first use

`runtime_open_ms` measures construction of the first runtime, including worker startup. Compare it with `steps[0].wall_ms` and later steps of the same shape. A new worker can pay for its first use of a large mapped buffer inside the first request.

```sh
redwood bench model ./metal steps/*.npz --timing-only --probe-metal-weights
```

After replay, this optional macOS probe runs a Clang-built helper in a separate process for each mapping. It measures a read-only shared mapping first, then a writable private mapping with the same fields prefixed by `private_`.

* `map_ms` times the file mapping and `bind_ms` times the creation of a Metal buffer over those pages.
* `control_ms` times a four-byte copy from a small buffer. `first_ms` and `repeat_ms` time the first and second four-byte copies from the mapped weights. Copy times cover submission through completion.

Compare the sum of mapping, binding and first copy for each mode. On the same machine the private mapping overhead can move between `mmap` and the first GPU access. Check which mapping the installed worker uses. The probe runs independently, and file residency can vary. Never subtract the probe from model latency.

Bundles requiring a custom weight loader need their own model driver. You can still time their C files with the kernel commands below.

## Profile a kernel

From a [source checkout](installation.md), build the scalar and host libraries once with `uv run task kernels`. Prefix the examples with `uv run` in a checkout. Wheels include the installed libraries and timing harness. Building a source file needs a C compiler and Metal builds need the [Metal tools](installation.md#metal-on-apple-silicon).

Find symbols and pattern argument names available on the host.

```sh
redwood bench list dense_ffn
redwood bench list matmul --backend metal
```

On Arm, compare a local fused feed-forward kernel with an installed implementation across decode and prefill sizes.

```sh
redwood bench redwood/kernels/neon/dense_ffn_neon.c \
  x=Mx256 gate=512x256 up=512x256 down=256x512 \
  --sweep M=1,8,32,64,128 --threads 4 \
  --against redwood_neon_dense_ffn_blas \
  -o ffn.json
```

On x86 with AVX2, use `redwood/kernels/x86/dense_ffn_avx2.c` and `--against redwood_x86_dense_ffn`. Bench caches private source builds under the versioned Redwood home. Editing the C source triggers a new build. You can reuse an installed symbol to compare your edit with its original implementation. The installed store stays intact.

You can also run installed kernels directly.

```sh
redwood bench redwood_neon_packed_linear x=2x256 weight=128x256:grp_int4
redwood bench redwood_neon_attention q=1x4x64 k=128x2x64 v=128x2x64 --attrs '{"causal":true}'
redwood bench redwood_metal_matmul a=Mx256 b=256x256 --backend metal --sweep M=1,64,256
```

Supply each input as `name=shape:dtype`. Use positive dimensions separated by `x`, or `scalar` for rank zero. The default dtype is `fp32`. One sweep variable can appear in multiple dimensions or inputs. Use `--variant N` for a zero-based pattern index and `--attrs` for a JSON object of keyword arguments. JSON arrays become tuples.

Use repeated `--case` arguments when dimensions must change together. For example, four-token blocks require 7,854 scores at length 31,415. Bench applies the query sweep to each pair in order, reusing the same build and calibration.

```sh
redwood bench block_attention.c q=Mx16x256 k=Lx2x256 v=Lx2x256 scores=MxB \
  --attrs '{"block":4,"keep":512}' --backend neon --threads 20 \
  --case L=4096,B=1024 --case L=31415,B=7854 --sweep M=1,512 --no-check
```

Use a source supporting those lengths. This timing example assumes separate correctness checks.

The CLI traces the chosen pattern to infer output shapes and binds the native kernel directly. It supports concrete, contiguous inputs and infers physical pointer order from metadata. Stateful patterns, model-specific input distributions and noncontiguous views need model-level checks. Run only trusted kernels. The subprocess isolates crashes and applies a timeout but executes native code and Python metadata.

Use `--permute x=2,0,1` with `x=56x56x96` to benchmark a convolution that reads channels-last storage as a logical `96x56x56` tensor. The shape and any fixture describe the physical input. Bench applies the RDL view before binding the kernel and its reference. The kernel receives the original bytes, with no timed transpose. Repeat the option for other inputs.

For packed unsigned inputs, use `--random-bits weight` to exercise all bits in each word. The preparation budget uses the packed byte count for these inputs, including space for copies. For indices, use e.g. `--range ids=0:256` to sample integers from 0 through 255. Repeat either option for other inputs. Keep the seed fixed between revisions.

To preserve uneven expert routing, save the actual indices with `np.save("routes.npy", indices)` and use `--fixture ids=routes.npy` alongside the usual input specification. Repeat for other inputs. Every implementation receives the same array. The shape and dtype must match exactly. This accepts native NumPy integers, booleans, float16 and float32. For a declared `bf16` input, save the raw BF16 words as a native `uint16` array. For example, `scales=32x4:bf16 --fixture scales=scales.npy` preserves the checkpoint bits. Keep the words unchanged when exporting. A numeric conversion to uint16 would change the data. Avoid combining multiple fixture options for the same input. Compare real routing with uniform and skewed cases at other sizes.

## Compare two source revisions

Use `--against original/project.c` to time a previous source file alongside the edited one. If the scalar implementation is also under development, pass `--reference scalar/project.c` to check both on the same inputs with the compiler's tolerances. These files can live outside the installed library.

When a custom fusion has no scalar kernel, use a trusted earlier version as a reference. Keep both files under their original name in different directories.

```sh
redwood bench edited/project.c x=Mx512 bank=4784x128 --backend metal \
  --sweep M=1,7,512 --parity original/project.c --batch 8
```

`--parity` builds both versions privately, uses the same variant and seed, and requires identical input buffers and output layouts. Both timed runs must match the bytes from a single call to the earlier version. A mismatch returns exit code 1 and suppresses the speedup. This detects changes, including signed zeros and NaN payloads. A shared bug can pass. Use the default scalar check whenever it covers the workload.

`--batch N` times N calls per sample on the same buffers and reports the time per call. On Metal the harness waits after the group, which amortizes CPU and GPU synchronization. Compare that throughput with `--batch 1` for single-call latency. The backend can submit intermediate command buffers. Use the same batch size for comparable roofline measurements. Profiling still traces one call. Batching builds a small C helper on first use, including for automatic batching of short CPU calls.

For gated feed-forward kernels, pass `--attrs '{"activation":"Silu"}'` or `--attrs '{"activation":"Gelu"}'` to select the RDL activation.

## Decide whether a change helped

* Start with `--no-roof` for a quick comparison. Use `--threads N` to set the CPU pool size, which defaults to one. Omit it for Metal. Run without competing jobs.
* Bench uses the compiler's fixture generation and error tolerances. It checks the final outputs against a matching stock scalar implementation on the same inputs. Integer and boolean results must match exactly. Change `--seed` from its default of zero to exercise other inputs. A successful check covers just that fixture.
* `--against SYMBOL` times a matching installed kernel on the same backend. Speedup is baseline median divided by target median. A mismatch returns exit code 1 and suppresses the speedup. If no independent scalar reference covers the full pattern, use `--no-check` for explicitly unchecked timings. Those runs cannot earn speedups.
* Defaults are five warmups and 31 samples. Set `--warmup`, `--samples` and `--timeout` (120 seconds for the whole worker). Timing excludes building, allocating and comparing. Metal samples include dispatch and synchronization. Below 10 µs median, CPU measurements repeat groups of calls and report time per call. Each sample reuses the same buffers.
* Read the median alongside p95 and median absolute deviation (MAD) as a percentage of the median. Repeat noisy runs and small wins. A sweep reports the geometric mean speedup when every comparison passes.
* The report includes the request, hardware, calibration sources, per-shape inputs, outputs, parameters, sample times in microseconds, checks and analysis. Read `results[i].target.correct` as true, false or null for unchecked. Inspect `results[i].speedup` and `geomean_speedup` only when present and non-null. Choose a new file for each report or trace.
* Finally, recompile the model, verify selection in `executable.json` and check end-to-end latency. An isolated win can disappear with real weights, cache traffic and other work.

## Read the roofline

```sh
redwood bench calibrate --threads 4
redwood bench redwood_neon_matmul a=64x512 b=512x512 --threads 4 --bandwidth 100 --peak 1200
```

By default, each command measures an FP32 add over 8,388,608 elements and a square FP32 matrix product on the chosen backend. Each probe uses the median of five calls after two warmups. The report identifies the kernels and sizes. These are sustained rates for two workloads. BLAS, caches, thread scheduling and other precisions can produce very different rates. Override either probe with `--bandwidth` in decimal GB/s or `--peak` in GFLOP/s.

The [Roofline model](https://escholarship.org/uc/item/5tz795vq) relates work to data movement. Bench follows the [empirical approach](https://docs.nersc.gov/tools/performance/roofline/) with estimates for both quantities.

* Logical floating-point work counts two operations per multiply-accumulate, one per addition in a sum and one per supported elementwise arithmetic or transcendental operation. Counts include intermediate work inside RDL compositions. A fused or masked implementation can skip that work. Override the count with `--flops N` for one shape.
* Estimated traffic counts the largest span of each named input and each output once. This can overcount sparse operations such as looking up a few rows of an embedding table. Use `--bytes N` for a single shape to set the total bytes transferred per call. The rates use `rates.traffic_bytes` and the report keeps the original input and output sizes. Scratch is reported separately. The tool does not measure DRAM transactions. Effective bandwidth can exceed calibration when data stays in cache.
* Check `rates.traffic_source` and `rates.flops_source` before interpreting a sparse kernel. The defaults are `full_input_output_spans` and `logical_rdl`. Each flag changes its corresponding source to `override`. For example, one token routed to 8 distinct experts in a bank of 256 reads only 1/32 of the bank if the kernel loads only those experts. Count their packed weights, scales and biases, then add the activations, indices and outputs. Count the matrix products for the 8 active routes. For a batch, distinguish distinct experts loaded from the total number of token-expert pairs.
* Intensity is FLOPs divided by estimated bytes. The memory time is bytes divided by bandwidth. Compute time is FLOPs divided by peak throughput. The larger time sets the modeled limit. Roof percentage is that time divided by measured time, multiplied by 100. Values above 100% expose a mismatch between the estimates and the workload. Without a work estimate, bench omits the compute comparison.

`rates.roof_us` is the larger of the two modeled times. `rates.headroom_x` divides the median by `roof_us`. A 12 µs median and a 4 µs roof give 3× to the roof. This is an optimistic ratio. It ignores fixed costs such as dispatch and synchronization, so it can be very large for small kernels. Bench omits the ratio when the measurement beats the roof or either estimate is missing.

## Time a phase

Work on a copy of the C file. Place paired markers in the same host scope. Give each phase a C identifier. For example, wrap the first projection in a copy of `redwood/kernels/neon/dense_ffn_neon.c`.

```c
#ifdef REDWOOD_BENCH_BEGIN
REDWOOD_BENCH_BEGIN(gate_up);
#endif
status = dense_glu_run(glu_outputs, glu_inputs, workspace, &glu, context);
#ifdef REDWOOD_BENCH_END
REDWOOD_BENCH_END(gate_up);
#endif
```

```sh
redwood bench ./dense_ffn_neon.c \
  x=32x256 gate=512x256 up=512x256 down=256x512 \
  --threads 4 --trace phases.json
```

`--profile` builds a second library and records one instrumented call after warmup. The guards let ordinary builds omit the markers. The clean timing build defines them as no-ops. Phase totals include nested work and can overlap across threads. First-call costs and clock reads can distort short spans. Metal markers time host work only. Use `--trace PATH` to include profiling and write a Chrome trace with one lane per host thread. Capture one shape and at most 65,536 spans per trace.

The correctness gate and direct feedback loop draw on [KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html).
