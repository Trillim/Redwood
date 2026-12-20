#include "native.h"

#include <cstring>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
#ifdef _WIN32
using Library = HMODULE;
constexpr const char *providers[] = {"libopenblas.dll", "openblas.dll"};
#elif defined(__APPLE__)
using Library = void *;
constexpr const char *providers[] = {"/System/Library/Frameworks/Accelerate.framework/Accelerate"};
#else
using Library = void *;
constexpr const char *providers[] = {"libopenblas.so.0", "libopenblas.so"};
#endif

template <typename Function>
Function lookup(Library library, const char *name) {
#ifdef _WIN32
    const auto address = GetProcAddress(library, name);
#else
    const auto address = dlsym(library, name);
#endif
    Function function;
    static_assert(sizeof(function) == sizeof(address));
    std::memcpy(&function, &address, sizeof(function));
    return function;
}

RedwoodBlasProvider load_blas() {
    for (const auto *name : providers) {
#ifdef _WIN32
        auto library = LoadLibraryA(name);
#else
        auto library = dlopen(name, RTLD_LOCAL | RTLD_LAZY);
#endif
        if (!library) continue;
        RedwoodBlas api{};
#ifdef __APPLE__
        api.sgemm = lookup<decltype(api.sgemm)>(library, "cblas_sgemm$NEWLAPACK");
#endif
        if (!api.sgemm) api.sgemm = lookup<decltype(api.sgemm)>(library, "cblas_sgemm");
        if (!api.sgemm) {
#ifdef _WIN32
            FreeLibrary(library);
#else
            dlclose(library);
#endif
            continue;
        }
        uint64_t capabilities = REDWOOD_CAP_PLATFORM_BLAS;
#ifdef __APPLE__
        api.set_threading = lookup<decltype(api.set_threading)>(library, "BLASSetThreading");
        if (api.set_threading) {
            api.get_threading = lookup<decltype(api.get_threading)>(library, "BLASGetThreading");
        }
        api.vector_exp = lookup<decltype(api.vector_exp)>(library, "vvexpf");
        api.matmul_workspace = lookup<decltype(api.matmul_workspace)>(library, "BNNSMatMulWorkspaceSize");
        api.matmul = lookup<decltype(api.matmul)>(library, "BNNSMatMul");
#else
        // OpenBLAS configuration is process-wide. Never change it from a pool task.
        static const auto threads = lookup<int (*)()>(library, "openblas_get_num_threads");
        if (threads) {
            api.get_threading = []() -> unsigned { return threads() == 1 ? 1 : 0; };
        }
#if defined(__x86_64__) || defined(__i386__)
        const auto core_name = lookup<const char *(*)()>(library, "openblas_get_corename");
        const char *core = core_name ? core_name() : nullptr;
        if (core && (std::strcmp(core, "Haswell") == 0 || std::strcmp(core, "Zen") == 0)) {
            capabilities |= REDWOOD_CAP_OPENBLAS_PACKED;
        }
#endif
#endif
        // Keep the selected library loaded for the lifetime of the worker.
        return {api, capabilities};
    }
    return {};
}
}

const RedwoodBlasProvider &blas_provider() {
    static const auto provider = load_blas();
    return provider;
}
