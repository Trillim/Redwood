#ifndef REDWOOD_CPU_NATIVE_H
#define REDWOOD_CPU_NATIVE_H

#include "../common/backend.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

struct RedwoodBlasProvider {
    RedwoodBlas functions;
    uint64_t capabilities;
};

const RedwoodBlasProvider &blas_provider();

struct RedwoodCpuContext : RedwoodBackend {
    RedwoodCpuServices services;
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable work_ready;
    std::atomic_bool shutdown;
    size_t sleepers;
    size_t task_count;
    RedwoodTask task;
    void *task_context;
    std::atomic_bool failed;
    alignas(128) std::atomic_size_t unclaimed;
    alignas(128) std::atomic_size_t pending;
};

#endif
