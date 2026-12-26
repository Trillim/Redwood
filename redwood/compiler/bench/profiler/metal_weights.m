#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double read_word(id<MTLCommandQueue> queue, id<MTLBuffer> src, id<MTLBuffer> dst) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLBlitCommandEncoder> encoder = [command blitCommandEncoder];
    if (!encoder) return -1;
    [encoder copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:4];
    [encoder endEncoding];
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) return -1;
    return (clock_gettime_nsec_np(CLOCK_MONOTONIC) - start) / 1e6;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 3) return 1;
        int shared = strcmp(argv[2], "shared") == 0;
        int fd = open(argv[1], O_RDONLY);
        struct stat info;
        if (fd < 0 || fstat(fd, &info) || info.st_size < 4) return 1;
        size_t mask = getpagesize() - 1;
        size_t size = (info.st_size + mask) & ~mask;
        int protection = shared ? PROT_READ : PROT_READ | PROT_WRITE;
        uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        void *data = mmap(NULL, size, protection, shared ? MAP_SHARED : MAP_PRIVATE, fd, 0);
        double map_ms = (clock_gettime_nsec_np(CLOCK_MONOTONIC) - start) / 1e6;
        close(fd);
        if (data == MAP_FAILED) return 1;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> small = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!small || !dst || !queue) return 1;
        double control = read_word(queue, small, dst);
        start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        id<MTLBuffer> weights = [device newBufferWithBytesNoCopy:data length:size
            options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) { munmap(p, n); }];
        double bind_ms = (clock_gettime_nsec_np(CLOCK_MONOTONIC) - start) / 1e6;
        if (!weights) return 1;
        double first = read_word(queue, weights, dst);
        double repeat = read_word(queue, weights, dst);
        if (control < 0 || first < 0 || repeat < 0) return 1;
        printf("%.6f %.6f %.6f %.6f %.6f\n", control, map_ms, bind_ms, first, repeat);
        return 0;
    }
}
