#include "backend.h"

#include <cstring>
#include <memory>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <time.h>
#endif

static_assert(ATOMIC_BOOL_LOCK_FREE == 2, "cancellation requires lock-free atomics");
static std::atomic_bool signal_cancelled;
static std::atomic_flag executing = ATOMIC_FLAG_INIT;

static void cancel_signal(int signal_number) {
    (void)signal_number;
    std::atomic_store_explicit(&signal_cancelled, true, std::memory_order_relaxed);
}

bool is_cancelled(void *context) {
    auto *backend = static_cast<RedwoodBackend *>(context);
    return std::atomic_load_explicit(&signal_cancelled, std::memory_order_relaxed) ||
        std::atomic_load_explicit(&backend->cancelled, std::memory_order_relaxed);
}

uint64_t monotonic_nanoseconds(void) {
#ifdef _WIN32
    LARGE_INTEGER now, frequency;
    if (!QueryPerformanceFrequency(&frequency) || frequency.QuadPart <= 0 ||
        !QueryPerformanceCounter(&now)) {
        return 0;
    }
    uint64_t ticks = (uint64_t)now.QuadPart;
    uint64_t rate = (uint64_t)frequency.QuadPart;
    return (ticks / rate) * UINT64_C(1000000000) +
        (uint64_t)((long double)(ticks % rate) * 1000000000.0L / rate);
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return 0;
    }
    return (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec;
#endif
}

void redwood_cancel(RedwoodBackend *context) {
    std::atomic_store_explicit(&context->cancelled, true, std::memory_order_relaxed);
}

RedwoodStatus redwood_enter(RedwoodBackend *context) {
    if (std::atomic_flag_test_and_set(&executing)) {
        return REDWOOD_ERROR;
    }
    std::atomic_store_explicit(&signal_cancelled, false, std::memory_order_relaxed);
#ifdef _WIN32
    context->previous_interrupt = signal(SIGINT, cancel_signal);
    if (context->previous_interrupt == SIG_ERR) {
        std::atomic_flag_clear(&executing);
        return REDWOOD_ERROR;
    }
    context->previous_terminate = signal(SIGTERM, cancel_signal);
    if (context->previous_terminate == SIG_ERR) {
        signal(SIGINT, context->previous_interrupt);
        std::atomic_flag_clear(&executing);
        return REDWOOD_ERROR;
    }
#else
    struct sigaction action;
    memset(&action, 0, sizeof(action));
    action.sa_handler = cancel_signal;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &context->previous_interrupt) != 0) {
        std::atomic_flag_clear(&executing);
        return REDWOOD_ERROR;
    }
    if (sigaction(SIGTERM, &action, &context->previous_terminate) != 0) {
        sigaction(SIGINT, &context->previous_interrupt, nullptr);
        std::atomic_flag_clear(&executing);
        return REDWOOD_ERROR;
    }
#endif
    return REDWOOD_OK;
}

void redwood_leave(RedwoodBackend *context) {
#ifdef _WIN32
    signal(SIGINT, context->previous_interrupt);
    signal(SIGTERM, context->previous_terminate);
#else
    sigaction(SIGINT, &context->previous_interrupt, nullptr);
    sigaction(SIGTERM, &context->previous_terminate, nullptr);
#endif
    std::atomic_flag_clear(&executing);
}

RedwoodStatus redwood_invoke(
    RedwoodBackend *backend, RedwoodKernel kernel,
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters
) {
    if (is_cancelled(backend)) {
        return REDWOOD_CANCELLED;
    }
    const auto status = kernel(outputs, inputs, scratch, parameters, &backend->context);
    return status == REDWOOD_OK && is_cancelled(backend) ? REDWOOD_CANCELLED : status;
}

RedwoodStatus redwood_run(
    RedwoodBackend *backend, RedwoodKernel kernel,
    void *const *outputs, const void *const *inputs, void *scratch,
    const void *parameters, size_t samples, double *seconds
) {
    const auto entered = redwood_enter(backend);
    if (entered != REDWOOD_OK) {
        return entered;
    }
    const std::unique_ptr<RedwoodBackend, decltype(&redwood_leave)> execution(backend, redwood_leave);
    for (size_t index = 0; index < samples; ++index) {
        uint64_t start = monotonic_nanoseconds();
        if (start == 0) {
            return REDWOOD_ERROR;
        }
        RedwoodStatus status = redwood_invoke(backend, kernel, outputs, inputs, scratch, parameters);
        if (backend->synchronize) {
            const auto completed = backend->synchronize(backend);
            if (status == REDWOOD_OK) {
                status = completed;
            }
        }
        if (status != REDWOOD_OK) {
            return status;
        }
        uint64_t end = monotonic_nanoseconds();
        if (end == 0 || end < start) {
            return REDWOOD_ERROR;
        }
        seconds[index] = (double)(end - start) * 1e-9;
    }
    return is_cancelled(backend) ? REDWOOD_CANCELLED : REDWOOD_OK;
}
