#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "native.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <unistd.h>

uint64_t redwood_features() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device.get()) return 0;
    uint64_t features = REDWOOD_CAP_METAL;
    // The Metal 3.1 shaders use BF16 SIMD-group matrix operations.
    if (__builtin_available(macOS 14.0, *)) {
        if (device->supportsFamily(MTL::GPUFamilyApple7)) features |= REDWOOD_CAP_METAL_BF16;
    }
    return features;
}

bool redwood_bind(RedwoodBackend *context, const RedwoodRange *ranges, size_t count, bool inputs) {
    auto &backend = *static_cast<RedwoodMetalContext *>(context);
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    const size_t mask = backend.alignment - 1;
    try {
        std::vector<MetalBuffer> buffers;
        for (size_t i = 0; i < count; ++i) {
            const auto [data, size] = ranges[i];
            if (!size) continue;
            const auto base = reinterpret_cast<uintptr_t>(data);
            if (!data || (base & mask) || size > SIZE_MAX - mask) return false;
            const size_t length = (size + mask) & ~mask;
            if (length > backend.max_buffer_length) return false;
            auto buffer = NS::TransferPtr(backend.device->newBuffer(
                data, length, MTL::ResourceStorageModeShared, nullptr
            ));
            if (!buffer) return false;
            buffers.push_back({base, size, std::move(buffer)});
        }
        (inputs ? backend.inputs : backend.storage) = std::move(buffers);
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

static MTL::ComputePipelineState *pipeline(
    RedwoodMetalContext &backend, const unsigned char *bytes, size_t size, const char *entry
) {
    auto &module = backend.libraries[bytes];
    auto &state = module.pipelines[entry];
    if (state) return state.get();

    NS::Error *error = nullptr;
    if (!module.library) {
        auto data = dispatch_data_create(bytes, size, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        if (!data) return nullptr;
        module.library = NS::TransferPtr(backend.device->newLibrary(data, &error));
        dispatch_release(data);
    }
    if (module.library) {
        auto name = NS::String::string(entry, NS::UTF8StringEncoding);
        auto function = NS::TransferPtr(module.library->newFunction(name));
        if (function) {
            state = NS::TransferPtr(backend.device->newComputePipelineState(function.get(), &error));
        }
    }
    if (!state) {
        std::fprintf(stderr, "Metal pipeline %s: %s\n", entry,
            error ? error->localizedDescription()->utf8String() : "missing shader function");
    }
    return state.get();
}

static bool bind_buffer(
    MTL::ComputeCommandEncoder *encoder, size_t index, const RedwoodMetalBinding &binding,
    const RedwoodMetalContext &backend
) {
    if (!binding.data) {
        if (binding.constant_bytes) return false;
        encoder->setBuffer(backend.error.get(), 0, index);
        return true;
    }
    if (binding.constant_bytes) {
        if (binding.constant_bytes > 4096) return false;
        encoder->setBytes(binding.data, binding.constant_bytes, index);
        return true;
    }
    const auto address = reinterpret_cast<uintptr_t>(binding.data);
    for (const auto *buffers : {&backend.storage, &backend.inputs}) {
        for (const auto &buffer : *buffers) {
            if (address >= buffer.base && address - buffer.base < buffer.size) {
                encoder->setBuffer(buffer.buffer.get(), address - buffer.base, index);
                return true;
            }
        }
    }
    return false;
}

static void submit(RedwoodMetalContext &backend) {
    backend.encoder->endEncoding();
    backend.encoder.reset();
    backend.dispatches = 0;
    if (is_cancelled(&backend)) {
        backend.command.reset();
        return;
    }
    backend.command->commit();
    backend.pending[backend.pending_count++] = std::move(backend.command);
}

static RedwoodStatus synchronize(RedwoodBackend *context) {
    auto &backend = *static_cast<RedwoodMetalContext *>(context);
    if (!backend.command && !backend.pending_count) {
        return is_cancelled(context) ? REDWOOD_CANCELLED : REDWOOD_OK;
    }
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    if (backend.command) submit(backend);

    // Submitted commands must release the worker's buffers even on failure or cancellation.
    RedwoodStatus status = REDWOOD_OK;
    for (size_t i = 0; i < backend.pending_count; ++i) {
        auto command = std::move(backend.pending[i]);
        command->waitUntilCompleted();
        if (command->status() != MTL::CommandBufferStatusCompleted) {
            if (auto error = command->error()) {
                std::fprintf(stderr, "Metal dispatch: %s\n", error->localizedDescription()->utf8String());
            }
            status = REDWOOD_ERROR;
        }
    }
    backend.pending_count = 0;
    auto &error = *static_cast<uint32_t *>(backend.error->contents());
    if (error) {
        error = 0;
        return REDWOOD_ERROR;
    }
    return status == REDWOOD_OK && is_cancelled(context) ? REDWOOD_CANCELLED : status;
}

static RedwoodStatus dispatch(
    void *context, const unsigned char *library, size_t size, const char *entry,
    const RedwoodMetalBinding *bindings, size_t count, RedwoodMetalGrid grid
) {
    auto &backend = *static_cast<RedwoodMetalContext *>(context);
    if (is_cancelled(&backend)) return REDWOOD_CANCELLED;
    if (!grid.threads[0] || !grid.threads[1] || !grid.threads[2]) return REDWOOD_OK;
    if (!library || !size || !entry || count > 31 || (count && !bindings)) return REDWOOD_ERROR;
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    MTL::ComputePipelineState *state;
    try {
        state = pipeline(backend, library, size, entry);
    } catch (const std::bad_alloc &) {
        return REDWOOD_ERROR;
    }
    if (!state) return REDWOOD_ERROR;

    size_t limit = state->maxTotalThreadsPerThreadgroup();
    if (!grid.group[0]) grid.group[0] = std::min<size_t>(limit, 256);
    for (size_t dimension : grid.group) {
        if (!dimension || dimension > limit) return REDWOOD_ERROR;
        limit /= dimension;
    }
    if (!backend.command) {
        backend.command = NS::RetainPtr(backend.queue->commandBuffer());
        if (!backend.command) return REDWOOD_ERROR;
        backend.encoder = NS::RetainPtr(backend.command->computeCommandEncoder());
        if (!backend.encoder) {
            backend.command.reset();
            return REDWOOD_ERROR;
        }
    }
    auto encoder = backend.encoder.get();
    encoder->setComputePipelineState(state);
    for (size_t i = 0; i < count; ++i) {
        if (!bind_buffer(encoder, i, bindings[i], backend)) {
            return REDWOOD_ERROR;
        }
    }
    encoder->dispatchThreads(
        MTL::Size(grid.threads[0], grid.threads[1], grid.threads[2]),
        MTL::Size(grid.group[0], grid.group[1], grid.group[2])
    );
    // Start the GPU early, then amortize submission over larger batches.
    const size_t batch = backend.pending_count ? 64 : 16;
    if (++backend.dispatches == batch) {
        submit(backend);
        if (backend.pending_count == std::size(backend.pending)) return synchronize(&backend);
    }
    return REDWOOD_OK;
}

RedwoodBackend *redwood_create(size_t) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    std::unique_ptr<RedwoodMetalContext> backend(new (std::nothrow) RedwoodMetalContext{});
    if (!backend) return nullptr;
    backend->device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!backend->device) return nullptr;
    backend->queue = NS::TransferPtr(backend->device->newCommandQueue());
    if (!backend->queue) return nullptr;
    backend->error = NS::TransferPtr(backend->device->newBuffer(sizeof(uint32_t), MTL::ResourceStorageModeShared));
    if (!backend->error) return nullptr;
    *static_cast<uint32_t *>(backend->error->contents()) = 0;
    backend->alignment = static_cast<size_t>(getpagesize());
    backend->max_buffer_length = backend->device->maxBufferLength() & ~(backend->alignment - 1);
    backend->bind = redwood_bind;
    backend->synchronize = synchronize;
    backend->metal = {backend.get(), dispatch};
    backend->context = {nullptr, is_cancelled, backend.get(), &backend->metal};
    return backend.release();
}

void redwood_destroy(RedwoodBackend *context) {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    redwood_cancel(context);
    synchronize(context);
    delete static_cast<RedwoodMetalContext *>(context);
}
