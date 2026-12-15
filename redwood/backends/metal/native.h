#ifndef REDWOOD_METAL_NATIVE_H
#define REDWOOD_METAL_NATIVE_H

#include "../common/backend.h"
#include <Metal.hpp>
#include <string>
#include <unordered_map>
#include <vector>

struct MetalBuffer {
    uintptr_t base;
    size_t size;
    NS::SharedPtr<MTL::Buffer> buffer;
};

struct MetalLibrary {
    NS::SharedPtr<MTL::Library> library;
    std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines;
};

struct RedwoodMetalContext : RedwoodBackend {
    RedwoodMetal metal;
    NS::SharedPtr<MTL::Device> device;
    NS::SharedPtr<MTL::CommandQueue> queue;
    NS::SharedPtr<MTL::Buffer> error;
    std::unordered_map<const unsigned char *, MetalLibrary> libraries;
    std::vector<MetalBuffer> storage;
    std::vector<MetalBuffer> inputs;
    NS::SharedPtr<MTL::CommandBuffer> command;
    NS::SharedPtr<MTL::ComputeCommandEncoder> encoder;
    NS::SharedPtr<MTL::CommandBuffer> pending[32];
    size_t pending_count = 0;
    size_t dispatches = 0;
};

REDWOOD_KERNEL bool redwood_bind(
    RedwoodBackend *context, const RedwoodRange *ranges, size_t count, bool inputs
);

#endif
