#ifndef REDWOOD_BACKEND_H
#define REDWOOD_BACKEND_H

#include "common.h"
#include <atomic>
#include <signal.h>

struct RedwoodRange {
    void *data;
    size_t size;
};

struct RedwoodBackend {
    size_t alignment = 64;
    size_t max_buffer_length = SIZE_MAX;
    bool (*bind)(RedwoodBackend *, const RedwoodRange *, size_t, bool) = nullptr;
    RedwoodStatus (*synchronize)(RedwoodBackend *) = nullptr;
    RedwoodKernelContext context;
    std::atomic_bool cancelled;
#ifdef _WIN32
    void (*previous_interrupt)(int);
    void (*previous_terminate)(int);
#else
    struct sigaction previous_interrupt;
    struct sigaction previous_terminate;
#endif
};

bool is_cancelled(void *context);
uint64_t monotonic_nanoseconds();

REDWOOD_KERNEL RedwoodBackend *redwood_create(size_t workers);
REDWOOD_KERNEL uint64_t redwood_features(void);
REDWOOD_KERNEL void redwood_destroy(RedwoodBackend *context);
void redwood_cancel(RedwoodBackend *context);
RedwoodStatus redwood_invoke(
    RedwoodBackend *context, RedwoodKernel kernel,
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters
);
RedwoodStatus redwood_enter(RedwoodBackend *context);
void redwood_leave(RedwoodBackend *context);
REDWOOD_KERNEL RedwoodStatus redwood_run(
    RedwoodBackend *context, RedwoodKernel kernel,
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, size_t samples, double *seconds
);

#endif
