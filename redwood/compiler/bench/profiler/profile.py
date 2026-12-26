from __future__ import annotations

import ctypes as c
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import cast

from ..bench_dataclasses import _Invocation
from ..benchmark import _MAX_BYTES
from .measure import _invoke
from .profiler_dataclasses import _Profile


class _Event(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("thread", c.c_size_t),
        ("start", c.c_double),
        ("end", c.c_double),
    ]


def _profile(
    invocation: _Invocation, instrumented: Path, harness: Path, warmup: int
) -> tuple[_Profile, list[dict[str, object]]]:
    library = c.CDLL(str(instrumented))
    read = library.redwood_bench_events
    read.argtypes = [c.POINTER(c.c_size_t)]
    read.restype = c.POINTER(_Event)
    count = c.c_size_t()

    times, _, _ = _invoke(
        replace(invocation, library=instrumented),
        harness,
        _MAX_BYTES,
        repeats=1,
        warmup=warmup,
        profile=True,
    )
    events = cast("c._Pointer[_Event]", read(c.byref(count)))
    if count.value > 65536:
        raise ValueError("more than 65536 spans, instrument coarser regions")
    if not count.value:
        raise ValueError(
            "no spans recorded, add REDWOOD_BENCH_BEGIN(name) and REDWOOD_BENCH_END(name)"
        )
    start = min(events[i].start for i in range(count.value))
    threads: dict[int, int] = {}
    trace: list[dict[str, object]] = []
    values: dict[str, list[float]] = defaultdict(list)
    for i in range(count.value):
        event = events[i]
        name = event.name.decode()
        elapsed = (event.end - event.start) * 1e6
        values[name].append(elapsed)
        trace.append(
            {
                "name": name,
                "ph": "X",
                "pid": 1,
                "tid": threads.setdefault(event.thread, len(threads)),
                "ts": (event.start - start) * 1e6,
                "dur": elapsed,
            }
        )
    return _Profile(
        times[0] * 1e6,
        {
            name: {
                "calls": len(durations),
                "sum_us": sum(durations),
                "median_us": median(durations),
                "max_us": max(durations),
            }
            for name, durations in sorted(
                values.items(), key=lambda item: -sum(item[1])
            )
        },
    ), trace
