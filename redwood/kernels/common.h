#ifndef REDWOOD_KERNEL_COMMON_H
#define REDWOOD_KERNEL_COMMON_H
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define REDWOOD_KERNEL_ABI_VERSION 1

#define REDWOOD_CAP_X86_AVX2 (UINT64_C(1) << 0)
#define REDWOOD_CAP_X86_AVX512F (UINT64_C(1) << 1)
#define REDWOOD_CAP_X86_AVX512BW (UINT64_C(1) << 2)
#define REDWOOD_CAP_X86_AVX512DQ (UINT64_C(1) << 3)
#define REDWOOD_CAP_X86_AVX512VL (UINT64_C(1) << 4)
#define REDWOOD_CAP_X86_AVX_VNNI (UINT64_C(1) << 5)
#define REDWOOD_CAP_X86_AVX512_VNNI (UINT64_C(1) << 6)
#define REDWOOD_CAP_X86_FMA (UINT64_C(1) << 7)
#define REDWOOD_CAP_X86_F16C (UINT64_C(1) << 9)
#define REDWOOD_CAP_X86_AMX_BF16 (UINT64_C(1) << 11)
#define REDWOOD_CAP_X86_INTEL (UINT64_C(1) << 12)
#define REDWOOD_CAP_X86_AMD (UINT64_C(1) << 13)
#define REDWOOD_CAP_X86_AVX512_BF16 (UINT64_C(1) << 14)

#define REDWOOD_CAP_NEON (UINT64_C(1) << 0)
#define REDWOOD_CAP_NEON_DOTPROD (UINT64_C(1) << 1)
#define REDWOOD_CAP_NEON_FP16 (UINT64_C(1) << 2)
#define REDWOOD_CAP_NEON_FHM (UINT64_C(1) << 3)
#define REDWOOD_CAP_NEON_BF16 (UINT64_C(1) << 4)
#define REDWOOD_CAP_NEON_I8MM (UINT64_C(1) << 5)

#define REDWOOD_CAP_METAL (UINT64_C(1) << 8)
#define REDWOOD_CAP_METAL_BF16 (UINT64_C(1) << 10)

#define REDWOOD_CAP_LIBM (UINT64_C(1) << 32)
#define REDWOOD_CAP_OPENBLAS (UINT64_C(1) << 33)
#define REDWOOD_CAP_ACCELERATE (UINT64_C(1) << 34)
#define REDWOOD_CAP_OPENBLAS_PACKED (UINT64_C(1) << 35)
#ifdef __APPLE__
#define REDWOOD_CAP_PLATFORM_BLAS REDWOOD_CAP_ACCELERATE
#else
#define REDWOOD_CAP_PLATFORM_BLAS REDWOOD_CAP_OPENBLAS
#endif

#if defined(_WIN32)
#define REDWOOD_EXPORT __declspec(dllexport)
#else
#define REDWOOD_EXPORT __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
#define REDWOOD_KERNEL extern "C" REDWOOD_EXPORT
#define REDWOOD_ALIGNOF(type) alignof(type)
extern "C" {
#else
#define REDWOOD_KERNEL REDWOOD_EXPORT
#define REDWOOD_ALIGNOF(type) _Alignof(type)
#endif
typedef int32_t RedwoodStatus;
enum { REDWOOD_OK = 0, REDWOOD_CANCELLED = 1, REDWOOD_ERROR = 2 };
typedef struct {
    const char *name;
    const char *type;
    size_t offset;
    const char *length;
} RedwoodParameter;
typedef struct {
    size_t size;
    size_t alignment;
    size_t field_count;
    const RedwoodParameter *fields;
    size_t input_count;
    size_t output_count;
    RedwoodStatus (*requirements)(const void *, size_t *, size_t *, size_t *);
    /* NULL parameters ask for size-independent alias permission after layout checks. */
    bool (*can_alias)(const void *, size_t, size_t);
    const size_t *input_alignments;
    const size_t *output_alignments;
    size_t scratch_alignment;
} RedwoodParameterSchema;
typedef struct {
    uint32_t abi_version;
    uint64_t required;
} RedwoodCapabilities;
typedef RedwoodStatus (*RedwoodTask)(void *, size_t, size_t);
typedef struct {
    void *context;
    size_t worker_count;
    RedwoodStatus (*run)(void *, size_t, RedwoodTask, void *);
} RedwoodThreadPool;

typedef struct {
    void (*sgemm)(int, int, int, int, int, int, float, const float *, int,
                  const float *, int, float, float *, int);
    unsigned (*get_threading)(void);
    int (*set_threading)(unsigned);
    void (*vector_exp)(float *, const float *, const int *);
    /* BNNS signatures use SDK types. Cast these at the point of use. */
    void (*matmul_workspace)(void);
    void (*matmul)(void);
} RedwoodBlas;

/* The v1 thread pool is the initial member of the CPU backend's services. */
typedef struct {
    RedwoodThreadPool pool;
    const RedwoodBlas *blas;
} RedwoodCpuServices;

typedef struct {
    const void *data; // {NULL, 0} binds the worker's atomic error flag. Store a nonzero value on failure.
    size_t constant_bytes; // Zero binds GPU-only tensor or scratch data. Otherwise copy inline bytes.
} RedwoodMetalBinding;

typedef struct {
    size_t threads[3];
    size_t group[3]; // Use {0, 1, 1} for an automatic one-dimensional group.
} RedwoodMetalGrid;

typedef struct {
    void *context;
    RedwoodStatus (*dispatch)(
        void *context, const unsigned char *library, size_t library_size, const char *entry,
        const RedwoodMetalBinding *bindings, size_t binding_count, RedwoodMetalGrid grid
    );
} RedwoodMetal;

#define REDWOOD_METAL_LIBRARY(name) \
    extern const unsigned char name##_metal_start[], name##_metal_end[]

#define REDWOOD_METAL_DISPATCH(ctx, name, entry, bindings, grid) \
    (ctx)->metal->dispatch((ctx)->metal->context, name##_metal_start, \
        (uintptr_t)name##_metal_end - (uintptr_t)name##_metal_start, entry, \
        bindings, sizeof(bindings) / sizeof((bindings)[0]), grid)

typedef struct {
    const RedwoodThreadPool *thread_pool;
    bool (*is_cancelled)(void *);
    void *cancellation_context;
    const RedwoodMetal *metal;
} RedwoodKernelContext;

static inline const RedwoodBlas *redwood_blas(const RedwoodKernelContext *context) {
    return ((const RedwoodCpuServices *)context->thread_pool)->blas;
}

typedef struct {
    const RedwoodBlas *blas;
    RedwoodTask task;
    void *data;
} RedwoodBlasTask;

static inline RedwoodStatus redwood_blas_task(void *opaque, size_t index, size_t worker) {
    const RedwoodBlasTask *job = (const RedwoodBlasTask *)opaque;
    const RedwoodBlas *blas = job->blas;
    unsigned previous = blas->get_threading();
    if (previous != 1 && blas->set_threading(1) != 0) {
        return REDWOOD_ERROR;
    }
    RedwoodStatus status = job->task(job->data, index, worker);
    if (previous != 1 && blas->set_threading(previous) != 0) {
        return REDWOOD_ERROR;
    }
    return status;
}

static inline RedwoodStatus redwood_run_blas(
    const RedwoodKernelContext *context, size_t count, RedwoodTask task, void *data
) {
    const RedwoodThreadPool *pool = context->thread_pool;
    const RedwoodBlas *blas = redwood_blas(context);
    if (blas->get_threading && blas->set_threading) {
        // Accelerate's threading mode is local to each calling thread.
        RedwoodBlasTask job = {blas, task, data};
        return pool->run(pool->context, count, redwood_blas_task, &job);
    }
    if (blas->get_threading && blas->get_threading() == 1) {
        return pool->run(pool->context, count, task, data);
    }
    // Leave parallelism to BLAS when its thread count is unknown or greater than one.
    for (size_t i = 0; i < count; ++i) {
        if (context->is_cancelled(context->cancellation_context)) {
            return REDWOOD_CANCELLED;
        }
        RedwoodStatus status = task(data, i, 0);
        if (status != REDWOOD_OK) {
            return status;
        }
    }
    return REDWOOD_OK;
}

typedef RedwoodStatus (*RedwoodKernel)(void *const *, const void *const *, void *, const void *, const RedwoodKernelContext *);
#ifdef __cplusplus
}
#endif

typedef enum {
    REDWOOD_BOOL,
    REDWOOD_INT8,
    REDWOOD_UINT8,
    REDWOOD_INT16,
    REDWOOD_UINT16,
    REDWOOD_INT32,
    REDWOOD_UINT32,
    REDWOOD_INT64,
    REDWOOD_UINT64,
    REDWOOD_FP16,
    REDWOOD_BF16,
    REDWOOD_FP32,
    REDWOOD_ROW_INT8,
    REDWOOD_MAT_TERNARY,
    REDWOOD_GRP_INT8,
    REDWOOD_GRP_INT4,
    REDWOOD_GRP_INT5,
    REDWOOD_DUBGRP_INT6,
    REDWOOD_GRP_BINARY,
    REDWOOD_GRP_TERNARY,
    REDWOOD_MXFP4,
    REDWOOD_FP8_E4M3,
} RedwoodDType;

typedef union {
    uint64_t u;
    int64_t i;
    float f;
} RedwoodValue;

static inline size_t redwood_itemsize(uint32_t dtype) {
    static const size_t sizes[] = {1, 1, 1, 2, 2, 4, 4, 8, 8, 2, 2, 4};
    return dtype < sizeof(sizes) / sizeof(sizes[0]) ? sizes[dtype] : 0;
}

static inline bool redwood_float(uint32_t dtype) {
    return dtype >= REDWOOD_FP16 && dtype <= REDWOOD_FP32;
}

static inline float redwood_fp8_e4m3(uint8_t code) {
    uint32_t magnitude = code & 127;
    if (magnitude == 127) {
        return NAN;
    }
    uint32_t exponent = magnitude >> 3;
    float value;
    if (exponent == 0) {
        value = (float)(magnitude & 7) * 0.001953125f;
    } else {
        uint32_t bits = ((exponent + 120) << 23) | ((magnitude & 7) << 20);
        memcpy(&value, &bits, sizeof(value));
    }
    return (code & 128) ? -value : value;
}

static inline float redwood_fp8_e4m3_scale(float maximum) {
    if (maximum == 0.0f) {
        return 1.0f;
    }
    float scale = maximum / 448.0f;
    return scale == 0.0f ? 0x1p-149f : scale;
}

static inline uint8_t redwood_to_fp8_e4m3(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint8_t sign = (uint8_t)((bits >> 24) & 128);
    uint32_t magnitude = bits & UINT32_C(0x7fffffff);
    int32_t exponent = (int32_t)(magnitude >> 23) - 127;
    uint32_t fraction = magnitude & UINT32_C(0x7fffff);
    if (exponent == 128 && fraction != 0) {
        return (uint8_t)(sign | 127);
    }
    if (fabsf(value) >= 448.0f) {
        return (uint8_t)(sign | 126);
    }
    if (exponent < -10) {
        return sign;
    }
    if (exponent < -6) {
        uint32_t mantissa = fraction | UINT32_C(0x800000);
        uint32_t shift = (uint32_t)(14 - exponent);
        uint32_t half = UINT32_C(1) << (shift - 1);
        return (uint8_t)(sign | ((mantissa + half - 1 + ((mantissa >> shift) & 1)) >> shift));
    }
    uint32_t rounded = fraction + UINT32_C(0x7ffff) + ((fraction >> 20) & 1);
    return (uint8_t)(sign | (((uint32_t)(exponent + 7) << 3) + (rounded >> 20)));
}

static inline bool redwood_unsigned(uint32_t dtype) {
    return dtype == REDWOOD_BOOL || dtype == REDWOOD_UINT8 || dtype == REDWOOD_UINT16 || dtype == REDWOOD_UINT32 || dtype == REDWOOD_UINT64;
}

static inline float redwood_bf16(uint16_t bits) {
    uint32_t raw = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &raw, sizeof(value));
    return value;
}

static inline uint16_t redwood_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000)) {
        return (uint16_t)((bits >> 16) | 64);
    }
    return (uint16_t)((bits + UINT32_C(0x7fff) + ((bits >> 16) & 1)) >> 16);
}

static inline float redwood_fp16(uint16_t value) {
    uint32_t sign = (uint32_t)(value & 0x8000) << 16;
    uint32_t exponent = (value >> 10) & 31;
    uint32_t fraction = value & 1023;
    uint32_t bits;
    if (exponent == 0) {
        if (fraction == 0) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((fraction & 1024) == 0) {
                fraction <<= 1;
                --e;
            }
            bits = sign | (uint32_t)(e + 127) << 23 | (fraction & 1023) << 13;
        }
    } else if (exponent == 31) {
        bits = sign | UINT32_C(0x7f800000) | fraction << 13;
    } else {
        bits = sign | (exponent + 112) << 23 | fraction << 13;
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static inline uint16_t redwood_to_fp16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000;
    uint32_t fraction = bits & 0x7fffff;
    int32_t exponent = (int32_t)((bits >> 23) & 255) - 127;
    if (exponent == 128) {
        return (uint16_t)(sign | 0x7c00 | (fraction ? ((fraction >> 13) | 0x200) : 0));
    }
    if (exponent > 15) {
        return (uint16_t)(sign | 0x7c00);
    }
    if (exponent < -25) {
        return (uint16_t)sign;
    }
    if (exponent < -14) {
        uint32_t mantissa = fraction | 0x800000;
        uint32_t shift = (uint32_t)(-exponent - 1);
        uint32_t half = UINT32_C(1) << (shift - 1);
        return (uint16_t)(sign | ((mantissa + half - 1 + ((mantissa >> shift) & 1)) >> shift));
    }
    uint32_t rounded = fraction + 0xfff + ((fraction >> 13) & 1);
    return (uint16_t)(sign | (((uint32_t)(exponent + 15) << 10) + (rounded >> 13)));
}

static inline RedwoodValue redwood_load(const void *data, size_t index, uint32_t dtype) {
    RedwoodValue value;
    value.u = 0;
    const uint8_t *p = (const uint8_t *)data + index * redwood_itemsize(dtype);
    switch (dtype) {
        case REDWOOD_BOOL: case REDWOOD_UINT8: {
            uint8_t v;
            memcpy(&v, p, 1);
            value.u = v;
            break;
        }
        case REDWOOD_INT8: {
            int8_t v;
            memcpy(&v, p, 1);
            value.i = v;
            break;
        }
        case REDWOOD_UINT16: {
            uint16_t v;
            memcpy(&v, p, 2);
            value.u = v;
            break;
        }
        case REDWOOD_INT16: {
            int16_t v;
            memcpy(&v, p, 2);
            value.i = v;
            break;
        }
        case REDWOOD_UINT32: {
            uint32_t v;
            memcpy(&v, p, 4);
            value.u = v;
            break;
        }
        case REDWOOD_INT32: {
            int32_t v;
            memcpy(&v, p, 4);
            value.i = v;
            break;
        }
        case REDWOOD_UINT64: memcpy(&value.u, p, 8);
        break;
        case REDWOOD_INT64: memcpy(&value.i, p, 8);
        break;
        case REDWOOD_FP16: {
            uint16_t v;
            memcpy(&v, p, 2);
            value.f = redwood_fp16(v);
            break;
        }
        case REDWOOD_BF16: {
            uint16_t v;
            memcpy(&v, p, 2);
            value.f = redwood_bf16(v);
            break;
        }
        case REDWOOD_FP32: memcpy(&value.f, p, 4);
        break;
        default: break;
    }
    return value;
}

static inline void redwood_store(void *data, size_t index, uint32_t dtype, RedwoodValue value) {
    uint8_t *p = (uint8_t *)data + index * redwood_itemsize(dtype);
    switch (dtype) {
        case REDWOOD_BOOL: {
            uint8_t v = value.u != 0;
            memcpy(p, &v, 1);
            break;
        }
        case REDWOOD_UINT8: case REDWOOD_INT8: {
            uint8_t v = (uint8_t)value.u;
            memcpy(p, &v, 1);
            break;
        }
        case REDWOOD_UINT16: case REDWOOD_INT16: {
            uint16_t v = (uint16_t)value.u;
            memcpy(p, &v, 2);
            break;
        }
        case REDWOOD_UINT32: case REDWOOD_INT32: {
            uint32_t v = (uint32_t)value.u;
            memcpy(p, &v, 4);
            break;
        }
        case REDWOOD_UINT64: case REDWOOD_INT64: memcpy(p, &value.u, 8);
        break;
        case REDWOOD_FP16: {
            uint16_t v = redwood_to_fp16(value.f);
            memcpy(p, &v, 2);
            break;
        }
        case REDWOOD_BF16: {
            uint16_t v = redwood_to_bf16(value.f);
            memcpy(p, &v, 2);
            break;
        }
        case REDWOOD_FP32: memcpy(p, &value.f, 4);
        break;
        default: break;
    }
}

static inline bool redwood_span(size_t rank, const size_t *shape, const size_t *strides, size_t *span) {
    if (rank != 0 && (shape == NULL || strides == NULL)) {
        return false;
    }
    size_t result = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] == 0) {
            *span = 0;
            return true;
        }
        if (strides[i] != 0 && shape[i] - 1 > (SIZE_MAX - result) / strides[i]) {
            return false;
        }
        result += (shape[i] - 1) * strides[i];
    }
    *span = result;
    return true;
}

static inline size_t redwood_offset(size_t flat, size_t rank, const size_t *shape, const size_t *strides) {
    size_t result = 0;
    for (size_t axis = rank; axis > 0; --axis) {
        size_t i = axis - 1;
        result += (flat % shape[i]) * strides[i];
        flat /= shape[i];
    }
    return result;
}

static inline bool redwood_contiguous(size_t rank, const size_t *shape, const size_t *strides) {
    size_t stride = 1;
    for (size_t axis = rank; axis > 0; --axis) {
        size_t i = axis - 1;
        if ((shape[i] > 1 && strides[i] != stride) || (shape[i] != 0 && stride > SIZE_MAX / shape[i])) {
            return false;
        }
        stride *= shape[i];
    }
    return true;
}

static inline bool redwood_packed_payload_size(size_t rows, size_t columns, uint32_t dtype, size_t *bytes) {
    size_t itemsize = redwood_itemsize(dtype);
    if (columns != 0 && rows > SIZE_MAX / columns) {
        return false;
    }
    size_t count = rows * columns;
    if (dtype == REDWOOD_FP8_E4M3) {
        size_t block_rows = rows / 128 + (rows % 128 != 0);
        size_t block_columns = columns / 128 + (columns % 128 != 0);
        if (block_rows != 0 && block_columns > (SIZE_MAX - count) / sizeof(float) / block_rows) {
            return false;
        }
        *bytes = count + block_rows * block_columns * sizeof(float);
        return true;
    }
    if (itemsize != 0) {
        if (count > SIZE_MAX / itemsize) {
            return false;
        }
        *bytes = count * itemsize;
        return true;
    }
    if (dtype == REDWOOD_ROW_INT8) {
        if (rows > (SIZE_MAX - count) / 2) {
            return false;
        }
        *bytes = count + rows * 2;
        return true;
    }
    size_t group;
    size_t record;
    switch (dtype) {
    case REDWOOD_MAT_TERNARY: group = 128; record = 32; break;
    case REDWOOD_GRP_INT8: group = 32; record = 34; break;
    case REDWOOD_GRP_INT4: group = 32; record = 18; break;
    case REDWOOD_GRP_INT5: group = 32; record = 22; break;
    case REDWOOD_DUBGRP_INT6: group = 256; record = 210; break;
    case REDWOOD_GRP_BINARY: group = 128; record = 18; break;
    case REDWOOD_GRP_TERNARY: group = 128; record = 34; break;
    case REDWOOD_MXFP4: group = 32; record = 17; break;
    default: return false;
    }
    size_t groups = columns / group + (columns % group != 0);
    if (rows != 0 && groups > SIZE_MAX / record / rows) {
        return false;
    }
    *bytes = rows * groups * record;
    if (dtype == REDWOOD_MAT_TERNARY) {
        if (*bytes > SIZE_MAX - sizeof(float)) {
            return false;
        }
        *bytes += sizeof(float);
    }
    return true;
}

static inline float redwood_mxfp4_scale(uint8_t exponent) {
    uint32_t bits = exponent == 0 ? UINT32_C(0x00400000) : (uint32_t)exponent << 23;
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return exponent == 255 ? NAN : scale;
}

static inline float redwood_packed_read_float(
    const void *data, size_t index, uint32_t dtype, size_t rows, size_t columns
) {
    if (redwood_itemsize(dtype) != 0) {
        RedwoodValue value = redwood_load(data, index, dtype);
        if (redwood_float(dtype)) {
            return value.f;
        }
        return redwood_unsigned(dtype) ? (float)value.u : (float)value.i;
    }
    const uint8_t *values = (const uint8_t *)data;
    size_t row = index / columns;
    size_t column = index % columns;
    if (dtype == REDWOOD_FP8_E4M3) {
        size_t groups = columns / 128 + (columns % 128 != 0);
        float scale;
        memcpy(&scale, values + rows * columns + ((row / 128) * groups + column / 128) * sizeof(float), sizeof(scale));
        return redwood_fp8_e4m3(values[index]) * scale;
    }
    if (dtype == REDWOOD_ROW_INT8) {
        uint16_t bits;
        int8_t code;
        memcpy(&bits, values + rows * columns + row * 2, 2);
        memcpy(&code, values + index, 1);
        return (float)code * redwood_bf16(bits);
    }
    size_t group = dtype == REDWOOD_DUBGRP_INT6 ? 256 :
        ((dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_BINARY ||
          dtype == REDWOOD_GRP_TERNARY) ? 128 : 32);
    size_t groups = columns / group + (columns % group != 0);
    size_t total = rows * groups;
    size_t block = row * groups + column / group;
    size_t offset = column % group;
    if (dtype == REDWOOD_MAT_TERNARY || dtype == REDWOOD_GRP_TERNARY) {
        size_t code = (values[block * 32 + offset % 32] >> (6 - (offset / 32) * 2)) & 3;
        float scale;
        if (dtype == REDWOOD_MAT_TERNARY) {
            memcpy(&scale, values + total * 32, sizeof(scale));
        } else {
            uint16_t bits;
            memcpy(&bits, values + total * 32 + block * 2, 2);
            scale = redwood_bf16(bits);
        }
        return code == 3 ? NAN : (float)((int32_t)code - 1) * scale;
    }
    if (dtype == REDWOOD_MXFP4) {
        static const float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        uint8_t code = (values[block * 16 + offset / 2] >> ((offset % 2) * 4)) & 15;
        uint8_t exponent = values[total * 16 + block];
        float value = magnitudes[code & 7];
        if ((code & 8) != 0) {
            value = -value;
        }
        return value * redwood_mxfp4_scale(exponent);
    }
    size_t value_width = dtype == REDWOOD_GRP_INT8 ? 32 :
        (dtype == REDWOOD_DUBGRP_INT6 ? 128 : 16);
    size_t scale_start = total * value_width;
    uint16_t bits;
    memcpy(&bits, values + scale_start + block * 2, 2);
    float scale = redwood_bf16(bits);
    if (dtype == REDWOOD_GRP_INT8) {
        int8_t code;
        memcpy(&code, values + block * 32 + offset, 1);
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_BINARY) {
        int32_t code = ((values[block * 16 + offset / 8] >> (7 - offset % 8)) & 1) ? 1 : -1;
        return (float)code * scale;
    }
    if (dtype == REDWOOD_GRP_INT4 || dtype == REDWOOD_GRP_INT5) {
        int32_t code = (values[block * 16 + offset % 16] >> ((offset / 16) * 4)) & 15;
        if (dtype == REDWOOD_GRP_INT5) {
            code |= ((values[scale_start + total * 2 + block * 4 + offset / 8] >> (offset % 8)) & 1) << 4;
        }
        return (float)(code - (dtype == REDWOOD_GRP_INT4 ? 8 : 16)) * scale;
    }
    size_t half = offset / 128;
    size_t lane = (offset % 128) / 32;
    size_t low = block * 128 + half * 64 + (lane / 2) * 32 + offset % 32;
    size_t high = scale_start + total * 2 + block * 64 + half * 32 + offset % 32;
    int32_t code = (values[low] >> ((lane % 2) * 4)) & 15;
    code |= ((values[high] >> (lane * 2)) & 3) << 4;
    int8_t subscale;
    memcpy(&subscale, values + scale_start + total * (2 + 64) + block * 16 + offset / 16, 1);
    return (float)((code - 32) * subscale) * scale;
}
#endif
