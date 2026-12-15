#include "native.h"

#include <new>
#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#if defined(__linux__) && defined(__x86_64__)
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

static uint64_t hardware_features() {
    uint64_t features = 0;
#if defined(__x86_64__) || defined(__i386__)
    unsigned int a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1U << 27)) || !(c & (1U << 28))) {
        return 0;
    }
    unsigned int xcr0, high;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0), "=d"(high) : "c"(0));
    (void)high;
    if ((xcr0 & 6) != 6) return 0;
    if (__builtin_cpu_is("intel")) features |= REDWOOD_CAP_X86_INTEL;
    if (__builtin_cpu_is("amd")) features |= REDWOOD_CAP_X86_AMD;
    if (c & (1U << 12)) features |= REDWOOD_CAP_X86_FMA;
    if (c & (1U << 29)) features |= REDWOOD_CAP_X86_F16C;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return features;
    if (b & (1U << 5)) features |= REDWOOD_CAP_X86_AVX2;
#if defined(ARCH_GET_XCOMP_PERM) && defined(ARCH_REQ_XCOMP_PERM)
    constexpr unsigned amx_bf16 = (1U << 24) | (1U << 22);
    constexpr unsigned tile_data = 18;
    unsigned long state;
    if ((d & amx_bf16) == amx_bf16 &&
        syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &state) == 0 &&
        ((state & (1UL << tile_data)) || syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, tile_data) == 0)) {
        features |= REDWOOD_CAP_X86_AMX_BF16;
    }
#endif
    if ((xcr0 & 0xe6) == 0xe6) {
        if (b & (1U << 16)) features |= REDWOOD_CAP_X86_AVX512F;
        if (b & (1U << 30)) features |= REDWOOD_CAP_X86_AVX512BW;
        if (b & (1U << 17)) features |= REDWOOD_CAP_X86_AVX512DQ;
        if (b & (1U << 31)) features |= REDWOOD_CAP_X86_AVX512VL;
        if (c & (1U << 11)) features |= REDWOOD_CAP_X86_AVX512_VNNI;
    }
    if (a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1U << 4))) {
        features |= REDWOOD_CAP_X86_AVX_VNNI;
    }
#elif defined(__aarch64__)
#if defined(__APPLE__)
    auto has = [](const char *name) {
        int value = 0;
        size_t size = sizeof(value);
        return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && size == sizeof(value) && value != 0;
    };
    if (has("hw.optional.neon")) features |= REDWOOD_CAP_NEON;
    if (has("hw.optional.arm.FEAT_DotProd")) features |= REDWOOD_CAP_NEON_DOTPROD;
    if (has("hw.optional.arm.FEAT_FP16")) features |= REDWOOD_CAP_NEON_FP16;
    if (has("hw.optional.arm.FEAT_FHM")) features |= REDWOOD_CAP_NEON_FHM;
    if (has("hw.optional.arm.FEAT_BF16")) features |= REDWOOD_CAP_NEON_BF16;
    if (has("hw.optional.arm.FEAT_I8MM")) features |= REDWOOD_CAP_NEON_I8MM;
#elif defined(__linux__)
    const unsigned long hwcap = getauxval(AT_HWCAP);
    if (hwcap & HWCAP_ASIMD) features |= REDWOOD_CAP_NEON;
    if (hwcap & HWCAP_ASIMDDP) features |= REDWOOD_CAP_NEON_DOTPROD;
#ifdef HWCAP_ASIMDHP
    if (hwcap & HWCAP_ASIMDHP) features |= REDWOOD_CAP_NEON_FP16;
#endif
#ifdef HWCAP_ASIMDFHM
    if (hwcap & HWCAP_ASIMDFHM) features |= REDWOOD_CAP_NEON_FHM;
#endif
#if defined(HWCAP2_BF16) || defined(HWCAP2_I8MM)
    const unsigned long hwcap2 = getauxval(AT_HWCAP2);
#ifdef HWCAP2_BF16
    if (hwcap2 & HWCAP2_BF16) features |= REDWOOD_CAP_NEON_BF16;
#endif
#ifdef HWCAP2_I8MM
    if (hwcap2 & HWCAP2_I8MM) features |= REDWOOD_CAP_NEON_I8MM;
#endif
#endif
#elif defined(_WIN32)
    if (IsProcessorFeaturePresent(19)) features |= REDWOOD_CAP_NEON;
    if (IsProcessorFeaturePresent(43)) features |= REDWOOD_CAP_NEON_DOTPROD;
#endif
#endif
    return features;
}

uint64_t redwood_features(void) {
    return hardware_features() | REDWOOD_CAP_LIBM | blas_provider().capabilities;
}

static void spin_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static RedwoodStatus execute_tasks(
    RedwoodCpuWorker *worker, RedwoodTask task,
    void *task_context, size_t task_count, bool parallel
) {
    RedwoodCpuContext *backend = worker->backend;
    size_t completed = 0;
    RedwoodStatus status = REDWOOD_OK;
    while (!is_cancelled(backend)) {
        size_t index = parallel
            ? std::atomic_fetch_add_explicit(&backend->next_task, 1, std::memory_order_relaxed)
            : completed;
        if (index >= task_count) {
            break;
        }
        status = task(task_context, index, worker->index);
        ++completed;
        if (status != REDWOOD_OK) {
            std::atomic_store_explicit(&backend->cancelled, true, std::memory_order_relaxed);
            break;
        }
    }
    return status == REDWOOD_OK || status == REDWOOD_CANCELLED ? status : REDWOOD_ERROR;
}

static void worker_main(void *context) {
    auto *worker = static_cast<RedwoodCpuWorker *>(context);
    RedwoodCpuContext *backend = worker->backend;
    size_t generation = 0;
    for (;;) {
        uint64_t start = monotonic_nanoseconds();
        size_t next = std::atomic_load_explicit(&backend->generation, std::memory_order_acquire);
        while (!std::atomic_load_explicit(&backend->shutdown, std::memory_order_relaxed)
               && generation == next) {
            for (size_t pause = 0; pause < 1024 && generation == next; ++pause) {
                spin_pause();
                next = std::atomic_load_explicit(&backend->generation, std::memory_order_acquire);
            }
            if (generation != next) {
                break;
            }
            uint64_t now = monotonic_nanoseconds();
            if (now == 0 || now - start >= 10000000) {
                /* Register and recheck under the dispatcher's wake-up mutex. */
                std::unique_lock lock(backend->mutex);
                ++backend->sleepers;
                while (!std::atomic_load_explicit(&backend->shutdown, std::memory_order_relaxed)
                       && generation == std::atomic_load_explicit(
                           &backend->generation, std::memory_order_acquire)) {
                    backend->work_ready.wait(lock);
                }
                --backend->sleepers;
                next = std::atomic_load_explicit(&backend->generation, std::memory_order_acquire);
            }
        }
        if (std::atomic_load_explicit(&backend->shutdown, std::memory_order_relaxed)) {
            break;
        }
        generation = next;
        RedwoodTask task = backend->task;
        void *task_context = backend->task_context;
        size_t task_count = backend->task_count;
        worker->status = execute_tasks(worker, task, task_context, task_count, true);
        /* Publish task status and output writes before acknowledging this dispatch. */
        std::atomic_store_explicit(&worker->generation, generation, std::memory_order_release);
    }
}

static RedwoodStatus run(
    void *context, size_t task_count, RedwoodTask task, void *task_context
) {
    auto *backend = static_cast<RedwoodCpuContext *>(context);
    if (task_count == 0) {
        return REDWOOD_OK;
    }
    backend->mutex.lock();
    /* Every worker can claim one index past the end. */
    if (backend->task != nullptr || task == nullptr ||
        std::atomic_load_explicit(&backend->shutdown, std::memory_order_relaxed) ||
        task_count > SIZE_MAX - backend->services.pool.worker_count) {
        backend->mutex.unlock();
        return REDWOOD_ERROR;
    }
    if (is_cancelled(backend)) {
        backend->mutex.unlock();
        return REDWOOD_CANCELLED;
    }
    std::atomic_store_explicit(&backend->next_task, 0, std::memory_order_relaxed);
    backend->task_count = task_count;
    backend->task = task;
    backend->task_context = task_context;
    bool parallel = task_count > 1 && backend->services.pool.worker_count > 1;
    size_t generation = 0;
    if (parallel) {
        generation = std::atomic_load_explicit(&backend->generation, std::memory_order_relaxed) + 1;
        std::atomic_store_explicit(&backend->generation, generation, std::memory_order_release);
        if (backend->sleepers != 0) {
            backend->work_ready.notify_all();
        }
    }
    backend->mutex.unlock();
    RedwoodStatus status = execute_tasks(
        &backend->workers[0], task, task_context, task_count, parallel);
    if (parallel) {
        /* Cancellation still drains every worker before releasing borrowed task data. */
        for (size_t index = 1; index < backend->services.pool.worker_count; ++index) {
            RedwoodCpuWorker *worker = &backend->workers[index];
            while (std::atomic_load_explicit(&worker->generation, std::memory_order_acquire) != generation) {
                spin_pause();
            }
            if (worker->status == REDWOOD_ERROR) {
                status = REDWOOD_ERROR;
            } else if (status == REDWOOD_OK && worker->status == REDWOOD_CANCELLED) {
                status = REDWOOD_CANCELLED;
            }
        }
    }
    if (status == REDWOOD_OK && is_cancelled(backend)) {
        status = REDWOOD_CANCELLED;
    }
    backend->mutex.lock();
    backend->task = nullptr;
    backend->task_context = nullptr;
    backend->mutex.unlock();
    return status;
}

RedwoodBackend *redwood_create(size_t worker_count) {
    if (worker_count == 0 || worker_count > SIZE_MAX / sizeof(RedwoodCpuWorker)) {
        return nullptr;
    }
    RedwoodCpuContext *backend = nullptr;
    try {
        backend = new RedwoodCpuContext{};
        backend->services = {{backend, 0, run}, &blas_provider().functions};
        backend->context = {&backend->services.pool, is_cancelled, backend, nullptr};
        backend->workers = new RedwoodCpuWorker[worker_count]{};
        for (size_t index = 0; index < worker_count; ++index) {
            auto &worker = backend->workers[index];
            worker.backend = backend;
            worker.index = index;
            if (index != 0) {
                worker.thread = std::thread(worker_main, &worker);
            }
            ++backend->services.pool.worker_count;
        }
    } catch (...) {
        if (backend) {
            redwood_destroy(backend);
        }
        return nullptr;
    }
    return backend;
}

void redwood_destroy(RedwoodBackend *context) {
    auto *backend = static_cast<RedwoodCpuContext *>(context);
    backend->mutex.lock();
    backend->shutdown.store(true, std::memory_order_relaxed);
    backend->cancelled.store(true, std::memory_order_relaxed);
    backend->work_ready.notify_all();
    backend->mutex.unlock();
    for (size_t index = 1; index < backend->services.pool.worker_count; ++index) {
        backend->workers[index].thread.join();
    }
    delete[] backend->workers;
    delete backend;
}
