// Standalone CPU unit tests for for_each_packed_chunk: rows of a mapped file that reach the device packed, through one
// bounded host buffer.
#undef NDEBUG
#include "nc_packed_chunks.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;

// Cut `rows` rows of `row_bytes` bytes that lie `stride` bytes apart into pieces of at most `max_chunk` bytes and
// return the size of every piece. The bytes between the rows are pseudo-random, so a piece that holds them differs from
// what is wanted.
std::vector<size_t> cut(size_t row_bytes, size_t rows, size_t stride, size_t max_chunk) {
    assert(stride >= row_bytes);
    // The source ends with the last row: nothing behind it may be read.
    Bytes src((rows - 1) * stride + row_bytes);
    uint32_t x = 0x9e3779b9u;
    for (auto& b : src) {
        x = x * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(x >> 24);
    }
    Bytes want;
    for (size_t r = 0; r < rows; ++r) want.insert(want.end(), src.begin() + r * stride, src.begin() + r * stride + row_bytes);
    assert(want.size() == rows * row_bytes);

    Bytes got;
    std::vector<size_t> pieces;
    nc::for_each_packed_chunk(src.data(), row_bytes, rows, stride, max_chunk,
                              [&](size_t off, const uint8_t* data, size_t bytes) {
        assert(off == got.size()); // in order, each piece starts where the one before ended
        assert(bytes > 0);         // none empty
        assert(bytes <= max_chunk); // none larger than the limit
        got.insert(got.end(), data, data + bytes);
        pieces.push_back(bytes);
    });
    assert(got == want); // together the rows' bytes and nothing else

    // Every piece but the last one is full.
    assert(pieces.size() == (want.size() + max_chunk - 1) / max_chunk);
    for (size_t i = 0; i + 1 < pieces.size(); ++i) assert(pieces[i] == max_chunk);
    return pieces;
}

// Case 1: rows without gaps (stride == row_bytes).
void test_rows_without_gaps() {
    // Smaller than a row, across rows, exactly one row, two rows, and ending exactly at the end.
    for (size_t max_chunk : {size_t{1}, size_t{5}, size_t{12}, size_t{15}, size_t{24}, size_t{84}}) cut(12, 7, 12, max_chunk);
}

// Case 2: rows with bytes between them (stride > row_bytes); the bytes between must not arrive.
void test_rows_with_bytes_between() {
    for (size_t max_chunk : {size_t{1}, size_t{5}, size_t{12}, size_t{15}, size_t{24}, size_t{48}, size_t{84}})
        cut(12, 7, 48, max_chunk);
    cut(1, 9, 2, 4);
}

// Case 3: a source smaller than one piece arrives as one piece of its own size.
void test_source_smaller_than_one_piece() {
    for (size_t stride : {size_t{12}, size_t{48}}) {
        const std::vector<size_t> pieces = cut(12, 7, stride, size_t{1} << 20);
        assert(pieces.size() == 1 && pieces[0] == 84);
    }
    const std::vector<size_t> one_row = cut(1000, 1, 1000, 4096);
    assert(one_row.size() == 1 && one_row[0] == 1000);
}

// Case 4: a source of several pieces whose last piece is not full.
void test_several_pieces_last_not_full() {
    for (size_t stride : {size_t{12}, size_t{48}}) {
        const std::vector<size_t> pieces = cut(12, 7, stride, 32);
        assert(pieces.size() == 3);
        assert(pieces[0] == 32 && pieces[1] == 32 && pieces[2] == 20);
    }
}

// Case 5: an empty source: send is not called and the source is not read, so its pointer may be null.
void test_empty_source() {
    int calls = 0;
    const auto count = [&](size_t, const uint8_t*, size_t) { ++calls; };
    nc::for_each_packed_chunk(nullptr, 0, 1, 0, 8, count);   // rows of no bytes
    nc::for_each_packed_chunk(nullptr, 0, 5, 16, 8, count);  // rows of no bytes that lie apart
    nc::for_each_packed_chunk(nullptr, 12, 0, 12, 8, count); // no rows
    nc::for_each_packed_chunk(nullptr, 12, 0, 48, 8, count);
    assert(calls == 0);
}

} // namespace

int main() {
    test_rows_without_gaps();
    test_rows_with_bytes_between();
    test_source_smaller_than_one_piece();
    test_several_pieces_last_not_full();
    test_empty_source();
    std::puts("packed chunks: ok");
    return 0;
}
