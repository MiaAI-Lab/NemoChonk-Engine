#pragma once
// Minimal fake CUDA and vision declarations for compiling src/vision_stream.cpp on the host.

#include <cstddef>
#include <cstdint>

struct __nv_bfloat16 { unsigned short storage; };

using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaStreamCaptureStatus = int;

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorUnknown = 999,
};

enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
};

constexpr unsigned int cudaHostAllocDefault = 0;
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaEventDisableTiming = 2;
constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusNone = 0;

namespace vision_stream_host_stub {

inline int mem_info_calls = 0;
inline int malloc_calls = 0;
inline cudaError_t mem_info_result = cudaErrorUnknown;
inline cudaError_t malloc_result = cudaErrorMemoryAllocation;
inline size_t free_bytes = 0;
inline size_t total_bytes = 0;

inline void reset() {
    mem_info_calls = 0;
    malloc_calls = 0;
    mem_info_result = cudaErrorUnknown;
    malloc_result = cudaErrorMemoryAllocation;
    free_bytes = 0;
    total_bytes = 0;
}

inline void* dummy_pointer() {
    static unsigned char value = 0;
    return &value;
}

} // namespace vision_stream_host_stub

inline cudaError_t cudaGetDevice(int* device) {
    *device = 0;
    return cudaSuccess;
}

inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }

inline const char* cudaGetErrorString(cudaError_t e) {
    return e == cudaErrorMemoryAllocation ? "injected malloc failure" : "injected CUDA failure";
}

inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    using namespace vision_stream_host_stub;
    ++mem_info_calls;
    if (mem_info_result == cudaSuccess) {
        *free_b = free_bytes;
        *total_b = total_bytes;
    }
    return mem_info_result;
}

inline cudaError_t cudaMalloc(void** p, size_t) {
    using namespace vision_stream_host_stub;
    ++malloc_calls;
    if (malloc_result == cudaSuccess) *p = dummy_pointer();
    return malloc_result;
}

inline cudaError_t cudaFree(void*) { return cudaSuccess; }

inline cudaError_t cudaHostAlloc(void** p, size_t, unsigned int) {
    *p = vision_stream_host_stub::dummy_pointer();
    return cudaSuccess;
}

inline cudaError_t cudaFreeHost(void*) { return cudaSuccess; }

inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int) {
    *stream = vision_stream_host_stub::dummy_pointer();
    return cudaSuccess;
}

inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) {
    return cudaSuccess;
}

inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
    *event = vision_stream_host_stub::dummy_pointer();
    return cudaSuccess;
}

inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }

inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) {
    return cudaSuccess;
}

inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* status) {
    *status = cudaStreamCaptureStatusNone;
    return cudaSuccess;
}

namespace nc {

enum class WeightQuantMode : uint8_t { BF16 };

struct LinearWeight {
    void* data = nullptr;
    int N = 0;
    int K = 0;
    WeightQuantMode mode = WeightQuantMode::BF16;
};

struct VisionLayerWeights {
    __nv_bfloat16* attn_norm = nullptr;
    LinearWeight wqkv;
    LinearWeight wo;
    LinearWeight w13;
    LinearWeight w2;
    __nv_bfloat16* ffn_norm = nullptr;
};

struct VisionStreamReport {
    bool active = false;
    int layers = 0;
    uint64_t layer_bytes = 0;
    uint64_t device_bytes = 0;
    uint64_t pinned_bytes = 0;
    uint64_t passes = 0;
    uint64_t abandoned = 0;
    uint64_t layers_loaded = 0;
    uint64_t bytes_read = 0;
    uint64_t read_failures = 0;
    uint64_t acquire_wait_us = 0;
    uint64_t max_acquire_wait_us = 0;
};

} // namespace nc
