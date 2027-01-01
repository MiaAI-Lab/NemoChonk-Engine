// Host-only checks for the real CUDA backend's slot-allocation pre-checks.
#include "../src/vision_stream.cpp"
#include "vision_stream_alloc_size.h"

#include <cstdio>
#include <limits>
#include <string>

namespace {

int failures = 0;
int checks = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++checks;                                                                     \
        if (!(cond)) {                                                                \
            ++failures;                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                             \
    } while (0)

void test_overflow_rejected_before_mem_info_and_malloc() {
    using namespace vision_stream_host_stub;
    reset();
    nc::CudaStreamBackend backend;
    std::string err;
    const uint64_t slot_b = static_cast<uint64_t>(
        std::numeric_limits<size_t>::max() / static_cast<size_t>(nc::vstream::kSlots)) + 1;
    CHECK(!backend.init(slot_b, 0, err));
    CHECK(err.find("exceed free device memory") != std::string::npos);
    CHECK(mem_info_calls == 0);
    CHECK(malloc_calls == 0);
    CHECK(backend.slots == nullptr);
}

void test_oversized_big_layout_rejected_at_free_boundary() {
    using namespace vision_stream_host_stub;
    reset();
    const uint64_t gb10_slot_b = nc::vstream::LayerLayout::of(131072, 131072).slot_bytes;
    const size_t gb10_request = static_cast<size_t>(nc::vstream::kSlots) * static_cast<size_t>(gb10_slot_b);
    const size_t capacity = gb10_request + 1;
    const uint64_t big = nc::vstream::oversized_square_dimension(capacity);
    const uint64_t exact = nc::vstream::oversized_square_dimension(gb10_request);
    const uint64_t zero = nc::vstream::oversized_square_dimension(0);
    const uint64_t excessive = nc::vstream::oversized_square_dimension(std::numeric_limits<size_t>::max());
    const uint64_t slot_b = nc::vstream::LayerLayout::of(big, big).slot_bytes;
    const size_t request = static_cast<size_t>(nc::vstream::kSlots) * static_cast<size_t>(slot_b);
    const uint64_t exact_slot_b = nc::vstream::LayerLayout::of(exact, exact).slot_bytes;
    const size_t exact_request = static_cast<size_t>(nc::vstream::kSlots) * static_cast<size_t>(exact_slot_b);
    CHECK(big > 131072 && request >= capacity && exact_request >= gb10_request && zero == 0 && excessive == 0);
    mem_info_result = cudaSuccess;
    free_bytes = request; // equality must be rejected, not only request > free
    total_bytes = request;
    nc::CudaStreamBackend backend;
    std::string err;
    CHECK(!backend.init(slot_b, 0, err));
    CHECK(err.find("exceed free device memory") != std::string::npos);
    CHECK(mem_info_calls == 1);
    CHECK(malloc_calls == 0);
    CHECK(backend.slots == nullptr);
}

void test_smaller_request_still_reaches_malloc() {
    using namespace vision_stream_host_stub;
    reset();
    constexpr uint64_t slot_b = 4096;
    const size_t request = static_cast<size_t>(nc::vstream::kSlots) * static_cast<size_t>(slot_b);
    mem_info_result = cudaSuccess;
    free_bytes = request + 1;
    total_bytes = free_bytes;
    nc::CudaStreamBackend backend;
    std::string err;
    CHECK(!backend.init(slot_b, 0, err));
    CHECK(mem_info_calls == 1);
    CHECK(malloc_calls == 1);
    CHECK(err.find("injected malloc failure") != std::string::npos);
}

void test_mem_info_failure_preserves_malloc_fallback() {
    using namespace vision_stream_host_stub;
    reset();
    mem_info_result = cudaErrorUnknown;
    nc::CudaStreamBackend backend;
    std::string err;
    CHECK(!backend.init(4096, 0, err));
    CHECK(mem_info_calls == 1);
    CHECK(malloc_calls == 1);
    CHECK(err.find("injected malloc failure") != std::string::npos);
}

} // namespace

int main() {
    test_overflow_rejected_before_mem_info_and_malloc();
    test_oversized_big_layout_rejected_at_free_boundary();
    test_smaller_request_still_reaches_malloc();
    test_mem_info_failure_preserves_malloc_fallback();
    std::printf("test_vision_stream_alloc: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
