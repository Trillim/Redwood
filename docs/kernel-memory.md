---
title: "Kernel memory and threading"
description: "Manage buffers, scratch, worker tasks and cancellation."
section: "Extend Redwood"
order: 13
---

The compiler plans memory and execution order. The backend allocates that memory and passes pointers to a kernel. The kernel uses those buffers for the current invocation.

## Requirements

The schema's `requirements` callback has this signature:

```c
RedwoodStatus requirements(
    const void *parameters,
    size_t *input_bytes,
    size_t *output_bytes,
    size_t *scratch_bytes
);
```

Fill one byte count per declared input/output and one scratch count. Report the physical span accessed, including strides or packing. Guard size arithmetic against overflow and return `REDWOOD_ERROR` for unsupported parameters.

The compiler allocates from bounds. Required scratch must be safe for every supported workload in those bounds, including a smaller shape taking a different implementation path. The allocated storage stays fixed during execution.

Use the supplied scratch and fixed-size stack temporaries. Do not allocate heap buffers or size stack arrays from runtime dimensions. Declare the alignment required by each input, output and scratch buffer.

## Output and scratch lifetimes

Intermediate outputs and scratch share planned temporary memory. An output remains live until its last consumer finishes, after which its storage can be reused.

Do not retain pointers after returning. Returned metadata strings and schemas have a different lifetime: they must remain valid while the library is loaded, so static storage is appropriate.

## Input/output overlap

`can_alias(parameters, output_index, input_index)` declares whether an output may overwrite an input. The compiler still checks layout and whether the old input is needed later.

A kernel can refuse overlap. When granting it, account for the whole algorithm, including parallel tasks and reads that happen after earlier writes.

The compiler may ask for shape-independent permission by passing `NULL` parameters. Handle that query safely or return false. An absent alias callback also grants no overwrite permission.

## Views and caches

Inputs can be strided views or broadcasts. Accept the layouts your kernel supports and reject the others in `bind`.

Cache storage can be an input or output pointer. A projection can write straight into an appropriate cache destination when the graph, matching and memory plan permit it. Parameters must carry needed position, capacity and stride information.

Follow the cache update policy declared in RDL and stay within its fixed capacity.

## Thread pool

Use the backend-owned `RedwoodThreadPool` for parallel CPU work. Do not spawn threads. Submit tasks through its `run` function.

```c
return context->thread_pool->run(
    context->thread_pool->context,
    task_count,
    task,
    task_data
);
```

A task callback receives its data, task index and worker index. Tasks are dynamically assigned; faster workers can receive more tasks.

The call waits until its tasks stop. Stack-owned task data can therefore remain local until `run` returns. Partition output writes and scratch between tasks to avoid races. If more work follows the call, check its status and return immediately on cancellation or failure.

Coordinate BLAS threading with Redwood's pool to avoid oversubscribing the CPU. If a path requires changing a library threading setting, check both callbacks first and use a fallback if the change fails. Restore the previous setting on every exit, including failure and cancellation.

## Metal dispatch

The worker registers the model's arena, caches, weights and constants once. It registers each request's inputs before execution. Pass pointers into this storage as [Metal bindings](kernels.md#metal-kernels). The backend copies inline constants when encoding a dispatch, so a layout struct can live on the stack.

A successful dispatch can return while GPU work is pending. Treat tensor, cache and scratch pointers as addresses for shader bindings. Reading or writing their contents in C can race with an earlier dispatch. Prepare inline constants from parameters or local values.

The worker preserves dispatch order, waits before host access and finishes pending work before delivering tokens or results. On cancellation it discards unsubmitted work and waits for submitted work to finish before releasing storage.

### Shader errors

If a shader can detect an error such as an invalid gather index, add `{NULL, 0}` to the host bindings. This binds the worker's shared error flag. For a fifth binding, declare `device atomic_uint *error [[buffer(4)]]` in the shader. Check the index before accessing memory.

```metal
if (index >= count) {
    atomic_store_explicit(error, 1u, memory_order_relaxed);
    return;
}
```

Leave the flag set. The worker checks and clears it at synchronization and reports `REDWOOD_ERROR`. A successful dispatch only means that the worker accepted the work. Other threads can still be running, so each must guard its own accesses.

## Cancellation and failure

On CPU, check `context->is_cancelled(context->cancellation_context)` at entry and between bounded chunks, including inside long-running pool tasks. Keep checks outside tight arithmetic loops when practical. Bound external calls too, since cancellation is observed at the next check.

On Metal, the worker checks cancellation at dispatch. Propagate each dispatch's status before encoding more work. Poll the same cancellation callback during lengthy host-side preparation. A shader already submitted to the GPU can run to completion.

Return `REDWOOD_CANCELLED` when stopped, `REDWOOD_ERROR` on failure and `REDWOOD_OK` on success. Propagate failures and cancellation from worker tasks.

CPU tasks must stop using invocation buffers before the kernel returns any status. The runtime treats a failed or cancelled session as unusable, since its outputs or caches may already be partly written.
