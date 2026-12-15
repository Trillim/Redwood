#ifndef REDWOOD_CPU_NATIVE_H
#define REDWOOD_CPU_NATIVE_H

#include "../common/backend.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

struct RedwoodBlasProvider {
    RedwoodBlas functions;
    uint64_t capabilities;
};

const RedwoodBlasProvider &blas_provider();

struct RedwoodCpuContext;
struct RedwoodCpuWorker {
    alignas(64) std::atomic_size_t generation;
    RedwoodStatus status;
    RedwoodCpuContext *backend;
    std::thread thread;
    size_t index;
};

struct RedwoodCpuContext : RedwoodBackend {
    RedwoodCpuServices services;
    RedwoodCpuWorker *workers;
    std::mutex mutex;
    std::condition_variable work_ready;
    std::atomic_bool shutdown;
    size_t sleepers;
    alignas(64) std::atomic_size_t generation;
    alignas(64) std::atomic_size_t next_task;
    size_t task_count;
    RedwoodTask task;
    void *task_context;
};

#endif
