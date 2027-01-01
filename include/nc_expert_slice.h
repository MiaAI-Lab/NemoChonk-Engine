#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace nc {

// Where this rank's part of one expert tensor lies inside the tensor as it is stored:
// `rows` pieces of `row_bytes` bytes, the first at `offset`, each `stride` bytes after the one before.
struct ExpertSlice {
    size_t offset    = 0;
    size_t stride    = 0;
    size_t rows      = 0;
    size_t row_bytes = 0;
    // The stored tensor holds one rank's part only. Never set when the whole tensor has that shape too.
    bool   cut       = false;

    bool contiguous() const { return stride == row_bytes; }
};

// Expert tensors are U8 matrices, so a shape counts bytes. `full` is the shape of the whole tensor and
// `local` the shape of one rank's part; they differ in the dimension that is split, or not at all.
struct ExpertShape {
    int64_t rows = 0;
    int64_t cols = 0;
};

// Choose the read position from the stored shape: a whole tensor is read at this rank's place, a tensor
// that was already cut to this rank's part is read from 0. Returns false for any other shape or size,
// for a negative rank, and for a part that would end past the stored bytes.
// Where `full` and `local` are the same shape (one rank, or a tensor that is not split), the tensor
// counts as whole. The rank's part follows from the two shapes alone, so any rank count works.
// A cut tensor does not say which rank it was cut for; the caller has to have the right set.
inline bool find_expert_slice(const std::vector<int64_t>& stored, uint64_t stored_bytes,
                              ExpertShape full, ExpertShape local, int rank, ExpertSlice& out)
{
    if (stored.size() != 2 || rank < 0) return false;
    const bool is_full = stored[0] == full.rows && stored[1] == full.cols;
    const bool is_cut  = !is_full && stored[0] == local.rows && stored[1] == local.cols;
    if (!is_cut && !is_full) return false;
    if (stored_bytes != static_cast<uint64_t>(stored[0]) * static_cast<uint64_t>(stored[1])) return false;

    ExpertSlice s;
    s.stride    = static_cast<size_t>(stored[1]);
    s.rows      = static_cast<size_t>(local.rows);
    s.row_bytes = static_cast<size_t>(local.cols);
    s.cut       = is_cut;
    if (!is_cut) {
        const size_t first_row = local.rows == full.rows ? 0 : static_cast<size_t>(rank) * s.rows;
        const size_t first_col = local.cols == full.cols ? 0 : static_cast<size_t>(rank) * s.row_bytes;
        s.offset = first_row * s.stride + first_col;
    }
    // The part must end inside the stored tensor: a rank at or above the rank count has no part.
    const size_t end = s.rows == 0 ? s.offset : s.offset + (s.rows - 1) * s.stride + s.row_bytes;
    if (end > stored_bytes) return false;
    out = s;
    return true;
}

// Copy the rank's part of the stored tensor `src` to `dst`, without gaps.
inline void copy_expert_slice(uint8_t* dst, const uint8_t* src, const ExpertSlice& s)
{
    if (s.contiguous()) {
        std::memcpy(dst, src + s.offset, s.rows * s.row_bytes);
        return;
    }
    for (size_t r = 0; r < s.rows; ++r)
        std::memcpy(dst + r * s.row_bytes, src + s.offset + r * s.stride, s.row_bytes);
}

} // namespace nc
