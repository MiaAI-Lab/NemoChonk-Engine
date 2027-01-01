// Standalone CPU coverage for reading expert tensors from the mapped checkpoint: stored whole, or already cut to
// one rank's part, for 2, 4 and 8 ranks, and whole at one rank.
#undef NDEBUG
#include "nc_expert_slice.h"
#include <cassert>
#include <cstdio>
#include <random>

using Bytes = std::vector<uint8_t>;
using Shape = std::vector<int64_t>;

static const int RANK_COUNTS[] = {2, 4, 8};

static Bytes random_bytes(size_t n) {
    static std::mt19937 rng(7);
    Bytes b(n);
    for (auto& x : b) x = static_cast<uint8_t>(rng());
    return b;
}

static nc::ExpertShape local_shape(int64_t rows, int64_t cols, bool split_rows, int tp) {
    return {split_rows ? rows / tp : rows, split_rows ? cols : cols / tp};
}

// What a rank must get, taken byte by byte from the whole tensor. Independent of the code under test.
static Bytes part(const Bytes& whole, int64_t rows, int64_t cols, bool split_rows, int tp, int rank) {
    Bytes out;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < cols; ++c)
            if ((split_rows ? r / (rows / tp) : c / (cols / tp)) == rank)
                out.push_back(whole[static_cast<size_t>(r * cols + c)]);
    return out;
}

static Bytes read(const Bytes& stored, const Shape& shape, nc::ExpertShape full, nc::ExpertShape local, int rank,
                  bool want_cut) {
    nc::ExpertSlice s;
    assert(nc::find_expert_slice(shape, stored.size(), full, local, rank, s));
    assert(s.cut == want_cut);
    assert(s.offset + (s.rows - 1) * s.stride + s.row_bytes <= stored.size());
    Bytes out(static_cast<size_t>(local.rows * local.cols));
    nc::copy_expert_slice(out.data(), stored.data(), s);
    return out;
}

static void test_layouts_agree(int64_t rows, int64_t cols, bool split_rows, int tp) {
    const nc::ExpertShape full{rows, cols};
    const nc::ExpertShape local = local_shape(rows, cols, split_rows, tp);
    const Bytes whole = random_bytes(static_cast<size_t>(rows * cols));
    for (int rank = 0; rank < tp; ++rank) {
        const Bytes want = part(whole, rows, cols, split_rows, tp, rank);
        assert(want.size() == whole.size() / static_cast<size_t>(tp));
        assert(read(whole, {rows, cols}, full, local, rank, false) == want);
        assert(read(want, {local.rows, local.cols}, full, local, rank, true) == want);
    }
}

// One rank alone: the whole shape is also the cut shape. The tensor is read as whole and never counts as cut.
static void test_one_rank_is_whole(int64_t rows, int64_t cols) {
    const nc::ExpertShape full{rows, cols};
    const Bytes whole = random_bytes(static_cast<size_t>(rows * cols));
    assert(read(whole, {rows, cols}, full, full, 0, false) == whole);
}

static void test_other_shapes_are_refused(int64_t rows, int64_t cols, bool split_rows, int tp) {
    const nc::ExpertShape full{rows, cols};
    const nc::ExpertShape local = local_shape(rows, cols, split_rows, tp);
    std::vector<Shape> wrong = {
        {},
        {rows * cols},                                                   // not a matrix
        {rows, cols, 1},
        {cols, rows},                                                    // transposed
        {split_rows ? rows : rows / tp, split_rows ? cols / tp : cols},  // cut in the other dimension
        {rows / tp, cols / tp},
        {local.rows + 1, local.cols},
        {0, 0},
    };
    for (int other : RANK_COUNTS) {                                      // cut for another rank count
        if (other == tp) continue;
        const nc::ExpertShape o = local_shape(rows, cols, split_rows, other);
        wrong.push_back({o.rows, o.cols});
    }
    for (int rank = 0; rank < tp; ++rank) {
        nc::ExpertSlice s;
        for (const Shape& shape : wrong) {
            uint64_t bytes = 1;
            for (int64_t n : shape) bytes *= static_cast<uint64_t>(n);
            assert(!nc::find_expert_slice(shape, bytes, full, local, rank, s));
        }
        // The right shape with another number of bytes: not one byte per element, or a damaged header.
        const uint64_t local_bytes = static_cast<uint64_t>(local.rows * local.cols);
        assert(!nc::find_expert_slice({rows, cols}, local_bytes, full, local, rank, s));
        assert(!nc::find_expert_slice({local.rows, local.cols}, local_bytes * 2, full, local, rank, s));
    }
    // A whole tensor has no part for a rank outside the rank count; no rank is negative.
    nc::ExpertSlice s;
    const uint64_t full_bytes = static_cast<uint64_t>(rows * cols);
    const uint64_t local_bytes = static_cast<uint64_t>(local.rows * local.cols);
    assert(nc::find_expert_slice({rows, cols}, full_bytes, full, local, tp - 1, s));
    assert(!nc::find_expert_slice({rows, cols}, full_bytes, full, local, tp, s));
    assert(!nc::find_expert_slice({rows, cols}, full_bytes, full, local, -1, s));
    assert(!nc::find_expert_slice({local.rows, local.cols}, local_bytes, full, local, -1, s));
}

int main() {
    // Hidden 7168 and latent 1536 as in Flash: w1 and its scale are split by rows, w2 and its scale by columns.
    const struct { int64_t rows, cols; bool split_rows; } tensors[] = {
        {7168, 1536 / 2, true}, {7168, 1536 / 32, true}, {1536, 7168 / 2, false}, {1536, 7168 / 32, false},
        {24, 16, true}, {24, 16, false},
    };
    for (const auto& t : tensors) {
        for (int tp : RANK_COUNTS) {
            test_layouts_agree(t.rows, t.cols, t.split_rows, tp);
            test_other_shapes_are_refused(t.rows, t.cols, t.split_rows, tp);
        }
        test_one_rank_is_whole(t.rows, t.cols);
    }
    std::puts("expert slice: ok");
    return 0;
}
