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
    if (a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d)) {
        if (a & (1U << 4)) features |= REDWOOD_CAP_X86_AVX_VNNI;
        if ((features & REDWOOD_CAP_X86_AVX512F) && (a & (1U << 5))) features |= REDWOOD_CAP_X86_AVX512_BF16;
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

static void execute_tasks(RedwoodCpuContext *backend, size_t worker) {
    size_t completed = 0;
    size_t available = backend->unclaimed.load(std::memory_order_relaxed);
    while (available) {
        /* A late worker can join a newer dispatch. Claim before reading its borrowed data. */
        if (!backend->unclaimed.compare_exchange_weak(
                available, available - 1, std::memory_order_acquire, std::memory_order_relaxed)) {
            continue;
        }
        ++completed;
        const size_t index = backend->task_count - available;
        const auto status = is_cancelled(backend)
            ? REDWOOD_CANCELLED
            : backend->task(backend->task_context, index, worker);
        if (status != REDWOOD_OK) {
            if (status != REDWOOD_CANCELLED) {
                backend->failed.store(true, std::memory_order_relaxed);
            }
            redwood_cancel(backend);
            /* Retire unclaimed tasks now. Other workers still own their in-flight tasks. */
            completed += backend->unclaimed.exchange(0, std::memory_order_relaxed);
            break;
        }
        available = backend->unclaimed.load(std::memory_order_relaxed);
    }
    if (completed) {
        /* Publish all of this worker's writes once, after its last use of the task data. */
        backend->pending.fetch_sub(completed, std::memory_order_release);
    }
}

static void worker_main(RedwoodCpuContext *backend, size_t worker) {
    uint64_t idle_since = monotonic_nanoseconds();
    size_t spins = 0;
    while (!backend->shutdown.load(std::memory_order_relaxed)) {
        if (backend->unclaimed.load(std::memory_order_relaxed)) {
            execute_tasks(backend, worker);
            idle_since = monotonic_nanoseconds();
            spins = 0;
            continue;
        }
        spin_pause();
        if (++spins < 1024) {
            continue;
        }
        spins = 0;
        const uint64_t now = monotonic_nanoseconds();
        if (now && now - idle_since < 10000000) {
            continue;
        }
        std::unique_lock lock(backend->mutex);
        ++backend->sleepers;
        backend->work_ready.wait(lock, [backend] {
            return backend->shutdown.load(std::memory_order_relaxed) ||
                   backend->unclaimed.load(std::memory_order_relaxed);
        });
        --backend->sleepers;
    }
}

static RedwoodStatus run(
    void *context, size_t task_count, RedwoodTask task, void *task_context
) {
    auto *backend = static_cast<RedwoodCpuContext *>(context);
    if (task_count == 0) {
        return REDWOOD_OK;
    }
    std::unique_lock lock(backend->mutex);
    if (backend->task != nullptr || task == nullptr || backend->shutdown.load(std::memory_order_relaxed)) {
        return REDWOOD_ERROR;
    }
    if (is_cancelled(backend)) {
        return REDWOOD_CANCELLED;
    }
    backend->task_count = task_count;
    backend->task = task;
    backend->task_context = task_context;
    const bool parallel = task_count > 1 && backend->services.pool.worker_count > 1;
    if (parallel) {
        backend->pending.store(task_count, std::memory_order_relaxed);
        backend->unclaimed.store(task_count, std::memory_order_release);
        if (backend->sleepers != 0) {
            backend->work_ready.notify_all();
        }
    }
    lock.unlock();
    RedwoodStatus status = REDWOOD_OK;
    if (parallel) {
        execute_tasks(backend, 0);
        while (backend->pending.load(std::memory_order_acquire)) {
            spin_pause();
        }
        if (backend->failed.load(std::memory_order_relaxed)) {
            status = REDWOOD_ERROR;
        }
    } else {
        for (size_t index = 0; index < task_count && !is_cancelled(backend); ++index) {
            status = task(task_context, index, 0);
            if (status != REDWOOD_OK) {
                redwood_cancel(backend);
                break;
            }
        }
    }
    if (status == REDWOOD_OK && is_cancelled(backend)) {
        status = REDWOOD_CANCELLED;
    }
    lock.lock();
    backend->task = nullptr;
    backend->task_context = nullptr;
    return status == REDWOOD_OK || status == REDWOOD_CANCELLED ? status : REDWOOD_ERROR;
}

RedwoodBackend *redwood_create(size_t worker_count) {
    if (worker_count == 0) {
        return nullptr;
    }
    RedwoodCpuContext *backend = nullptr;
    try {
        backend = new RedwoodCpuContext{};
        backend->services = {{backend, worker_count, run}, &blas_provider().functions};
        backend->context = {&backend->services.pool, is_cancelled, backend, nullptr};
        backend->workers.reserve(worker_count - 1);
        for (size_t index = 1; index < worker_count; ++index) {
            backend->workers.emplace_back(worker_main, backend, index);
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
    for (auto &worker : backend->workers) {
        worker.join();
    }
    delete backend;
}
