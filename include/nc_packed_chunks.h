#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace nc {

// Read `rows` rows of `row_bytes` bytes, each `stride` bytes after the one before, as one sequence without gaps.
// The sequence goes through one host buffer of at most `max_chunk` bytes: send(offset, data, bytes) gets the piece
// that starts at `offset`. The buffer is filled again as soon as send() returns, so send() must be done with it.
// `max_chunk` must be above 0.
template <typename Send>
void for_each_packed_chunk(const uint8_t* src, size_t row_bytes, size_t rows, size_t stride, size_t max_chunk, Send send)
{
    const size_t total = rows * row_bytes;
    if (total == 0) return;
    if (stride == row_bytes) row_bytes = total; // no gaps: one long row
    const std::unique_ptr<uint8_t[]> buf(new uint8_t[std::min(total, max_chunk)]);
    for (size_t off = 0; off < total; off += max_chunk) {
        const size_t bytes = std::min(max_chunk, total - off);
        for (size_t done = 0; done < bytes;) {
            const size_t in_row = (off + done) % row_bytes;
            const size_t n = std::min(row_bytes - in_row, bytes - done);
            std::memcpy(buf.get() + done, src + (off + done) / row_bytes * stride + in_row, n);
            done += n;
        }
        send(off, buf.get(), bytes);
    }
}

} // namespace nc
