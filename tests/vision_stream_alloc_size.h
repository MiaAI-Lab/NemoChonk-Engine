#pragma once
// Test-only size selection for the oversized slot-allocation case.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "nc_vision_stream.h"

namespace nc {
namespace vstream {

// Return a square dimension whose final two-slot request is at least capacity_b.
// Zero means that no safe dimension can be selected and the caller must skip.
inline uint64_t oversized_square_dimension(size_t capacity_b) {
    if (capacity_b == 0) return 0;
    constexpr uint64_t tested_gb10_dimension = 131072;
    const long double estimate = std::ceil(std::sqrt(static_cast<long double>(capacity_b) / 28.0L));
    // The layout needs 28 * D^2 bytes plus linear and alignment terms. Bounding
    // 32 * D^2 leaves headroom for those earlier layout calculations as well.
    const uint64_t max_dimension = static_cast<uint64_t>(
        std::sqrt(static_cast<long double>(std::numeric_limits<uint64_t>::max()) / 32.0L));
    if (estimate > static_cast<long double>(max_dimension)) return 0;
    uint64_t dimension = estimate > static_cast<long double>(tested_gb10_dimension)
        ? static_cast<uint64_t>(estimate)
        : tested_gb10_dimension;
    if (dimension > max_dimension) return 0;
    for (;;) {
        const uint64_t slot_b = LayerLayout::of(dimension, dimension).slot_bytes;
        if (slot_b > std::numeric_limits<size_t>::max() / static_cast<size_t>(kSlots)) return 0;
        const size_t request = static_cast<size_t>(kSlots) * static_cast<size_t>(slot_b);
        if (request >= capacity_b) return dimension;
        if (dimension >= max_dimension) return 0;
        ++dimension;
    }
}

} // namespace vstream
} // namespace nc
