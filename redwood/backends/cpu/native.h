#ifndef REDWOOD_CPU_NATIVE_H
#define REDWOOD_CPU_NATIVE_H

#include "common.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <signal.h>

struct RedwoodCpuContext;
struct RedwoodCpuWorker {
    alignas(64) std::atomic_size_t generation;
    RedwoodStatus status;
    RedwoodCpuContext *backend;
    std::thread thread;
    size_t index;
};

struct RedwoodCpuContext {
    RedwoodThreadPool pool;
    RedwoodKernelContext context;
    RedwoodCpuWorker *workers;
    std::mutex mutex;
    std::condition_variable work_ready;
    std::atomic_bool cancelled;
    std::atomic_bool shutdown;
    size_t sleepers;
    alignas(64) std::atomic_size_t generation;
    alignas(64) std::atomic_size_t next_task;
    size_t task_count;
    RedwoodTask task;
    void *task_context;
#ifdef _WIN32
    void (*previous_interrupt)(int);
    void (*previous_terminate)(int);
#else
    struct sigaction previous_interrupt;
    struct sigaction previous_terminate;
#endif
};

REDWOOD_KERNEL RedwoodCpuContext *redwood_cpu_create(size_t workers);
REDWOOD_KERNEL uint64_t redwood_cpu_features(void);
REDWOOD_KERNEL void redwood_cpu_destroy(RedwoodCpuContext *context);
REDWOOD_KERNEL void redwood_cpu_cancel(RedwoodCpuContext *context);
REDWOOD_KERNEL bool redwood_cpu_cancelled(RedwoodCpuContext *context);
REDWOOD_KERNEL RedwoodStatus redwood_cpu_invoke(
    RedwoodCpuContext *context, RedwoodKernel kernel,
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters
);
REDWOOD_KERNEL RedwoodStatus redwood_cpu_enter(RedwoodCpuContext *context);
REDWOOD_KERNEL void redwood_cpu_leave(RedwoodCpuContext *context);
REDWOOD_KERNEL RedwoodStatus redwood_cpu_run(
    RedwoodCpuContext *context, RedwoodKernel kernel,
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, size_t samples, double *seconds
);

#endif
