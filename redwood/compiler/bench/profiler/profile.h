#ifndef _WIN32
#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif
#include <time.h>
#else
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include <stdatomic.h>

#define REDWOOD_BENCH_BEGIN(name) const double redwood_start_##name = redwood_bench_time()
#define REDWOOD_BENCH_END(name) redwood_bench_record(#name, redwood_start_##name)
#include "common.h"

typedef struct {
    const char *name;
    uintptr_t thread;
    double start, end;
} RedwoodBenchEvent;

static RedwoodBenchEvent redwood_events[65536];
static atomic_size_t redwood_event_count;
static _Thread_local char redwood_thread;

static inline double redwood_bench_time(void) {
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    QueryPerformanceCounter(&counter);
    QueryPerformanceFrequency(&frequency);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec now;
#ifdef __APPLE__
    clock_gettime(CLOCK_MONOTONIC_RAW, &now);
#else
    clock_gettime(CLOCK_MONOTONIC, &now);
#endif
    return (double)now.tv_sec + now.tv_nsec * 1e-9;
#endif
}

static inline void redwood_bench_record(const char *name, double start) {
    double end = redwood_bench_time();
    size_t index = atomic_fetch_add_explicit(&redwood_event_count, 1, memory_order_relaxed);
    if (index < sizeof(redwood_events) / sizeof(*redwood_events)) {
        redwood_events[index] = (RedwoodBenchEvent){name, (uintptr_t)&redwood_thread, start, end};
    }
}

REDWOOD_KERNEL void redwood_bench_reset(void) {
    atomic_store(&redwood_event_count, 0);
}

/* Read only after the kernel and all pool tasks have returned. */
REDWOOD_KERNEL const RedwoodBenchEvent *redwood_bench_events(size_t *count) {
    *count = atomic_exchange(&redwood_event_count, 0);
    return redwood_events;
}
