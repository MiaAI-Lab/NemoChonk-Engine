#include "nc_dsa_shared_split.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

struct HostBatch {
    int num_lanes = 0;
    int max_rows = 0;
    int total_rows = 0;
    int score_stride = 0;
    int kv_layer_stride_rows = 0;
    int row0[32] = {};
    int rows[32] = {};
    int start_pos[32] = {};
    uint8_t* kv_cache[32] = {};
    uint8_t* idx_cache[32] = {};
    const uint32_t* page_table[32] = {};
};

struct alignas(8) CompactSplit {
    uint32_t owner_mask;
    int32_t rank;
    int32_t valid;
    int32_t num_lanes;
    int32_t total_rows;
    int32_t xfer_rows;
    int32_t count[2];
    uint8_t rows[2][32];
};

// Independent mirrors: these are deliberately not aliases of the types under
// test, so the layout assertions check the actual wire contract.
struct alignas(8) MirrorCompactSplit {
    uint32_t owner_mask;
    int32_t rank;
    int32_t valid;
    int32_t num_lanes;
    int32_t total_rows;
    int32_t xfer_rows;
    int32_t count[2];
    uint8_t rows[2][32];
};

struct MirrorHints {
    uint16_t pair_lcp[8][8];
    uint16_t page_count[8];
    uint16_t valid_mask;
    uint16_t mode;
    uint32_t page_tokens;
    uint32_t reserved[2];
};

struct MirrorCombined {
    nc::DsaSharedPlan8 shared;
    MirrorCompactSplit split;
    MirrorHints hints;
};

using Combined = nc::DsaSharedSplitPlan8<CompactSplit>;

static_assert(sizeof(CompactSplit) == 96, "compact split size");
static_assert(sizeof(MirrorCompactSplit) == 96, "mirror compact split size");
static_assert(alignof(CompactSplit) == 8, "compact split alignment");
static_assert(alignof(MirrorCompactSplit) == 8, "mirror compact alignment");
static_assert(offsetof(CompactSplit, rows) == 32, "compact rows offset");
static_assert(offsetof(MirrorCompactSplit, rows) == 32, "mirror rows offset");
static_assert(sizeof(nc::DsaShared8Hints) == 160, "hints size");
static_assert(sizeof(MirrorHints) == 160, "mirror hints size");
static_assert(sizeof(Combined) == 4112, "combined size");
static_assert(sizeof(MirrorCombined) == 4112, "mirror combined size");
static_assert(alignof(Combined) == 8, "combined alignment must be 8");
static_assert(alignof(MirrorCombined) == 8, "mirror combined alignment must be 8");
static_assert(alignof(Combined) <= alignof(nc::DsaSharedPlan8),
              "combined alignment must not exceed legacy shared plan");
static_assert(alignof(MirrorCombined) <= alignof(nc::DsaSharedPlan8),
              "mirror alignment must not exceed legacy shared plan");
static_assert(offsetof(Combined, shared) == 0, "shared offset");
static_assert(offsetof(Combined, split) == 3856, "split offset");
static_assert(offsetof(Combined, hints) == 3952, "hints offset");
static_assert(offsetof(MirrorCombined, shared) == 0, "mirror shared offset");
static_assert(offsetof(MirrorCombined, split) == 3856, "mirror split offset");
static_assert(offsetof(MirrorCombined, hints) == 3952, "mirror hints offset");
static_assert(sizeof(nc::DsaSharedPlan8) == 3856, "shared plan size");

int checks = 0;
int failures = 0;

void expect(bool condition, const char* what) {
    ++checks;
    if (!condition) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

template <typename T>
bool is_zero(const T& value) {
    std::array<uint8_t, sizeof(T)> zero{};
    return std::memcmp(&value, zero.data(), sizeof(T)) == 0;
}

struct Fixture {
    HostBatch batch{};
    std::array<std::vector<uint32_t>, 8> pages{};
    std::array<std::array<uint8_t, 32>, 8> idx{};

    Fixture(const std::vector<int>& lane_rows,
            const std::vector<int>& ends,
            int row0_origin = 0)
    {
        const int B = static_cast<int>(lane_rows.size());
        batch.num_lanes = B;
        batch.score_stride = 1000000;
        batch.kv_layer_stride_rows = 1000000;
        int row = row0_origin;
        for (int l = 0; l < B; ++l) {
            batch.rows[l] = lane_rows[l];
            batch.row0[l] = row;
            batch.start_pos[l] = ends[l] - lane_rows[l];
            batch.max_rows = std::max(batch.max_rows, lane_rows[l]);
            row += lane_rows[l];
            pages[l].resize(static_cast<size_t>((ends[l] + 255) / 256));
        }
        batch.total_rows = row - row0_origin;
        bind_pages();
        bind_default_idx();
    }

    void bind_pages() {
        for (int l = 0; l < batch.num_lanes; ++l) {
            batch.page_table[l] = pages[l].data();
        }
    }

    void bind_default_idx() {
        for (int l = 0; l < batch.num_lanes; ++l) {
            batch.kv_cache[l] = idx[l].data();
            batch.idx_cache[l] = idx[l].data();
        }
    }

    void use_common_idx() {
        for (int l = 0; l < batch.num_lanes; ++l) {
            batch.idx_cache[l] = idx[0].data();
        }
    }

    void set_physical_pages(int common_pages) {
        for (int l = 0; l < batch.num_lanes; ++l) {
            for (size_t p = 0; p < pages[l].size(); ++p) {
                pages[l][p] = static_cast<int>(p) < common_pages
                    ? static_cast<uint32_t>(0x100u + p)
                    : static_cast<uint32_t>(0x10000u + l * 0x1000u + p);
            }
        }
        bind_pages();
    }
};

struct Result {
    Combined plan{};
    bool ok = false;
};

Result build(const HostBatch& batch, int rank, int host_ok = 1,
             int topk = 2048, int min_l = 0, int page_tokens = 256,
             int span_limit = 24)
{
    Result result;
    std::memset(&result.plan, 0xa5, sizeof(result.plan));
    result.ok = nc::dsa_shared_split_build(
        &batch, &result.plan.split, &result.plan.shared, &result.plan.hints,
        rank, topk, min_l, host_ok, page_tokens, 0, 1, span_limit);
    return result;
}

int first_active(const HostBatch& batch, int lane, int topk) {
    return std::max(0, topk - batch.start_pos[lane]);
}

bool active(const HostBatch& batch, int lane, int topk) {
    return first_active(batch, lane, topk) < batch.rows[lane];
}

uint16_t selected_mask(const HostBatch& batch, const CompactSplit& split,
                       int rank, int topk) {
    uint16_t mask = 0;
    for (int l = 0; l < batch.num_lanes; ++l) {
        if (!active(batch, l, topk)) continue;
        const int owner = static_cast<int>((split.owner_mask >> l) & 1u);
        if (split.valid != 1 || owner == rank) {
            mask = static_cast<uint16_t>(mask | static_cast<uint16_t>(1u << l));
        }
    }
    return mask;
}

bool check_coverage(const HostBatch& batch, const Result& result, int rank,
                    int topk, const char* what) {
    const nc::DsaSharedPlan8& plan = result.plan.shared;
    const nc::DsaShared8Hints& hints = result.plan.hints;
    const CompactSplit& split = result.plan.split;
    const uint16_t selected = selected_mask(batch, split, rank, topk);
    bool ok = result.ok && plan.use_shared == 1 && plan.num_spans > 0 &&
              plan.num_spans <= 24 && hints.valid_mask == selected &&
              hints.page_tokens == 256 && hints.reserved[0] == 0 &&
              hints.reserved[1] == 0 &&
              hints.mode == (split.valid == 1
                  ? nc::DSA_SHARED8_HINT_MODE_OWNED
                  : nc::DSA_SHARED8_HINT_MODE_REPLICATED);

    for (int l = 0; l < batch.num_lanes; ++l) {
        const bool is_selected = (selected & static_cast<uint16_t>(1u << l)) != 0;
        const uint16_t complete = is_selected
            ? static_cast<uint16_t>((batch.start_pos[l] + batch.rows[l]) / 256)
            : 0;
        if (hints.page_count[l] != complete ||
            hints.pair_lcp[l][l] != complete) {
            ok = false;
        }
        for (int j = 0; j < batch.num_lanes; ++j) {
            if (l == j) continue;
            uint16_t expected = 0;
            const bool j_selected = (selected & static_cast<uint16_t>(1u << j)) != 0;
            if (is_selected && j_selected &&
                batch.idx_cache[l] == batch.idx_cache[j]) {
                const int lim = std::min<int>(
                    (batch.start_pos[l] + batch.rows[l]) / 256,
                    (batch.start_pos[j] + batch.rows[j]) / 256);
                int lcp = 0;
                while (lcp < lim &&
                       batch.page_table[l][lcp] == batch.page_table[j][lcp]) {
                    ++lcp;
                }
                expected = static_cast<uint16_t>(lcp);
            }
            if (hints.pair_lcp[l][j] != expected) ok = false;
        }
    }

    int cumulative = 0;
    for (int s = 0; s < plan.num_spans; ++s) {
        const nc::DsaSharedSpan8& span = plan.spans[s];
        if (span.n_q <= 0 || span.n_q > 16 || span.tile_begin < 0 ||
            span.tile_end <= span.tile_begin) {
            ok = false;
            continue;
        }
        cumulative += span.tile_end - span.tile_begin;
        if (span.tile_prefix_end != cumulative) ok = false;

        for (int q = 0; q < span.n_q; ++q) {
            for (int q0 = 0; q0 < q; ++q0) {
                if (span.q_row[q0] == span.q_row[q]) ok = false;
            }
            int owner = -1;
            for (int l = 0; l < batch.num_lanes; ++l) {
                const int first = first_active(batch, l, topk);
                const int t = span.q_row[q] - batch.row0[l];
                if (t >= first && t < batch.rows[l]) {
                    if (owner != -1) ok = false;
                    owner = l;
                    if (span.q_lim[q] != batch.start_pos[l] + t) ok = false;
                }
            }
            if (owner < 0 ||
                (selected & static_cast<uint16_t>(1u << owner)) == 0) {
                ok = false;
            }
        }
    }
    if (cumulative != plan.total_tiles) ok = false;

    for (int l = 0; l < batch.num_lanes; ++l) {
        if ((selected & static_cast<uint16_t>(1u << l)) == 0) continue;
        const int first = first_active(batch, l, topk);
        const int aq = batch.rows[l] - first;
        const int expected_end = (batch.start_pos[l] + batch.rows[l] + 31) / 32;
        std::vector<std::pair<int, int>> intervals;
        for (int s = 0; s < plan.num_spans; ++s) {
            const nc::DsaSharedSpan8& span = plan.spans[s];
            int count = 0;
            for (int q = 0; q < span.n_q; ++q) {
                for (int t = first; t < batch.rows[l]; ++t) {
                    if (span.q_row[q] == batch.row0[l] + t) {
                        ++count;
                        break;
                    }
                }
            }
            if (count == 0) continue;
            if (count != aq) {
                ok = false;
                continue;
            }
            intervals.push_back({span.tile_begin, span.tile_end});
            const int tiles_per_page = 8;
            const int p0 = span.tile_begin / tiles_per_page;
            const int p1 = (span.tile_end + tiles_per_page - 1) / tiles_per_page;
            for (int p = p0; p < p1; ++p) {
                if (batch.page_table[l][p] != span.page_table[p]) ok = false;
            }
        }
        std::sort(intervals.begin(), intervals.end());
        int current = 0;
        for (const auto& interval : intervals) {
            if (interval.first != current || interval.second <= interval.first ||
                interval.second > expected_end) {
                ok = false;
            }
            current = interval.second;
        }
        if (intervals.empty() || current != expected_end) ok = false;
    }

    expect(ok, what);
    return ok;
}

bool check_compact_rows(const HostBatch& batch, const CompactSplit& split) {
    if (split.valid != 1 || split.num_lanes != batch.num_lanes ||
        split.total_rows != batch.total_rows) {
        return false;
    }
    std::vector<int> expected[2];
    for (int l = 0; l < batch.num_lanes; ++l) {
        const int owner = static_cast<int>((split.owner_mask >> l) & 1u);
        for (int t = 0; t < batch.rows[l]; ++t) {
            expected[owner].push_back(batch.row0[l] + t);
        }
    }
    for (int rank = 0; rank < 2; ++rank) {
        if (split.count[rank] != static_cast<int>(expected[rank].size()) ||
            split.count[rank] > 32) {
            return false;
        }
        for (int i = 0; i < split.count[rank]; ++i) {
            const int decoded = static_cast<int>(split.rows[rank][i]);
            if (decoded != expected[rank][i]) return false;
        }
    }
    return split.xfer_rows == std::max(split.count[0], split.count[1]);
}

bool same_split_wire(CompactSplit a, CompactSplit b) {
    a.rank = 0;
    b.rank = 0;
    return std::memcmp(&a, &b, sizeof(CompactSplit)) == 0;
}

void expect_clean_shared_fallback(const Result& result, int split_valid,
                                  const char* what) {
    expect(!result.ok && is_zero(result.plan.shared) &&
           is_zero(result.plan.hints) &&
           result.plan.split.valid == split_valid, what);
}

} // namespace

int main() {
    expect(sizeof(CompactSplit) == sizeof(MirrorCompactSplit) &&
           sizeof(CompactSplit) == 96, "96-byte compact split and mirror");
    expect(sizeof(nc::DsaShared8Hints) == sizeof(MirrorHints) &&
           sizeof(nc::DsaShared8Hints) == 160, "160-byte hints and mirror");
    expect(sizeof(Combined) == sizeof(MirrorCombined) &&
           sizeof(Combined) == 4112 && offsetof(Combined, split) == 3856 &&
           offsetof(Combined, hints) == 3952, "exact 4112-byte combined layout");

    // Balanced five-lane split: each rank owns at least two lanes, so both
    // rank-local plans have a real shared group.  Equal lengths also make the
    // exhaustive owner-mask tie breaking deterministic.
    Fixture balanced({2, 3, 1, 2, 4},
                     {4096, 4096, 4096, 4096, 4096});
    balanced.set_physical_pages(9);
    balanced.use_common_idx();
    Result rank0 = build(balanced.batch, 0);
    Result rank1 = build(balanced.batch, 1);
    expect(rank0.ok && rank1.ok && rank0.plan.split.valid == 1 &&
           rank1.plan.split.valid == 1, "valid split on both ranks");
    expect(rank0.plan.split.owner_mask == rank1.plan.split.owner_mask &&
           rank0.plan.split.owner_mask != 0 &&
           rank0.plan.split.owner_mask != 0x1f,
           "identical deterministic non-trivial owner masks");
    expect(same_split_wire(rank0.plan.split, rank1.plan.split),
           "rank-invariant 96-byte split wire shape");
    expect(rank0.plan.split.rank == 0 && rank1.plan.split.rank == 1,
           "local rank fields");
    expect(check_compact_rows(balanced.batch, rank0.plan.split) &&
           check_compact_rows(balanced.batch, rank1.plan.split),
           "uint8 compact row round-trip and whole-lane ownership");
    check_coverage(balanced.batch, rank0, 0, 2048,
                   "rank 0 exact owned coverage and non-owned absence");
    check_coverage(balanced.batch, rank1, 1, 2048,
                   "rank 1 exact owned coverage and non-owned absence");

    Result rank0_again = build(balanced.batch, 0);
    expect(std::memcmp(&rank0.plan, &rank0_again.plan, sizeof(Combined)) == 0,
           "deterministic identical combined bytes on rebuild");

    int nonowned = -1;
    for (int l = 0; l < balanced.batch.num_lanes; ++l) {
        const int owner = static_cast<int>(
            (rank0.plan.split.owner_mask >> l) & 1u);
        if (owner != 0) nonowned = l;
    }
    expect(nonowned >= 0, "rank 0 has a non-owned lane");
    if (nonowned >= 0) {
        const uint32_t* saved_pages = balanced.batch.page_table[nonowned];
        uint8_t* saved_idx = balanced.batch.idx_cache[nonowned];
        balanced.batch.page_table[nonowned] = nullptr;
        balanced.batch.idx_cache[nonowned] = nullptr;
        Result ignored = build(balanced.batch, 0);
        expect(ignored.ok &&
               std::memcmp(&ignored.plan, &rank0.plan, sizeof(Combined)) == 0,
               "null non-owned table/cache is outside rank-local validation");
        balanced.batch.page_table[nonowned] = saved_pages;
        balanced.batch.idx_cache[nonowned] = saved_idx;
    }

    Result replicated = build(balanced.batch, 0, 0);
    expect(replicated.ok && replicated.plan.split.valid == 0 &&
           replicated.plan.hints.mode == nc::DSA_SHARED8_HINT_MODE_REPLICATED &&
           replicated.plan.hints.valid_mask == 0x1f,
           "host_ok=0 produces full replicated shared coverage");
    check_coverage(balanced.batch, replicated, 0, 2048,
                   "full replicated coverage when split is invalid");

    Fixture physical_stride({1, 1}, {4096, 4096});
    physical_stride.set_physical_pages(9);
    physical_stride.use_common_idx();
    physical_stride.batch.kv_layer_stride_rows = 256;
    Result physical_stride_result = build(physical_stride.batch, 0, 0);
    expect(physical_stride_result.ok &&
           physical_stride.batch.start_pos[0] + physical_stride.batch.rows[0] >
               physical_stride.batch.kv_layer_stride_rows,
           "physical cache-layer stride is not a logical context limit");
    check_coverage(physical_stride.batch, physical_stride_result, 0, 2048,
                   "sharing remains valid above physical cache-layer stride");

    Fixture nonidentity({2, 3}, {4096, 4096}, 7);
    nonidentity.set_physical_pages(9);
    nonidentity.use_common_idx();
    Result nonidentity_result = build(nonidentity.batch, 0);
    expect(nonidentity_result.ok && nonidentity_result.plan.split.valid == 0 &&
           nonidentity_result.plan.shared.spans[0].q_row[0] >= 7,
           "non-identity row0 uses replicated fallback without losing coverage");
    check_coverage(nonidentity.batch, nonidentity_result, 0, 2048,
                   "non-identity global q_row/q_lim coverage");

    // LCP 7 cannot share; LCP 8 can.  The end at 2504 leaves a partial physical
    // page tail, and pages after the prefix are distinct physical COW pages.
    Fixture tails({2, 2}, {2504, 2504});
    tails.use_common_idx();
    tails.set_physical_pages(7);
    Result lcp7 = build(tails.batch, 0, 0);
    expect_clean_shared_fallback(lcp7, 0, "physical-page LCP 7 falls back");

    tails.set_physical_pages(8);
    Result lcp8 = build(tails.batch, 0, 0);
    expect(lcp8.ok && lcp8.plan.shared.num_spans == 3 &&
           lcp8.plan.shared.spans[0].tile_begin == 0 &&
           lcp8.plan.shared.spans[0].tile_end == 64 &&
           lcp8.plan.shared.spans[0].n_q == 4 &&
           lcp8.plan.hints.pair_lcp[0][1] == 8 &&
           tails.pages[0][8] != tails.pages[1][8],
           "LCP 8 shared prefix plus distinct physical COW tails");
    check_coverage(tails.batch, lcp8, 0, 2048,
                   "partial-page tail exact coverage");
    for (int s = 1; s < lcp8.plan.shared.num_spans; ++s) {
        expect(lcp8.plan.shared.spans[s].tile_begin == 64 &&
               lcp8.plan.shared.spans[s].tile_end == 79,
               "private suffix includes the partial 32-key tile tail");
    }

    // Extend the physical prefix from 8 to 9 pages without reallocating any
    // page array, then restore it and require byte-identical reconstruction.
    tails.pages[1][8] = tails.pages[0][8];
    Result mutated = build(tails.batch, 0, 0);
    expect(mutated.ok && mutated.plan.shared.spans[0].tile_end == 72 &&
           mutated.plan.hints.pair_lcp[0][1] == 9,
           "dynamic physical-page mutation is observed on rebuild");
    check_coverage(tails.batch, mutated, 0, 2048,
                   "coverage after dynamic LCP extension");
    tails.pages[1][8] = 0x10000u + 0x1000u + 8u;
    Result restored = build(tails.batch, 0, 0);
    expect(std::memcmp(&restored.plan, &lcp8.plan, sizeof(Combined)) == 0,
           "dynamic rebuild restores identical wire bytes");

    // White-box validation checks: aligned interval edits create a real gap or
    // overlap and must be rejected independently of the emitter.
    nc::DsaSharedPlan8 gap = lcp8.plan.shared;
    gap.spans[1].tile_begin += 8;
    expect(!nc::dsa_shared_split_detail::validate_coverage(
               &tails.batch, &gap, &lcp8.plan.hints, 2048, 24),
           "coverage validator rejects a tile gap");
    nc::DsaSharedPlan8 overlap = lcp8.plan.shared;
    overlap.spans[1].tile_begin -= 8;
    expect(!nc::dsa_shared_split_detail::validate_coverage(
               &tails.batch, &overlap, &lcp8.plan.hints, 2048, 24),
           "coverage validator rejects a tile overlap");

    // With B=2 a valid whole-lane split gives one lane to each rank.  Even
    // identical pages cannot form a rank-local pair, so wide-owner fallback
    // must remain valid and active.
    Fixture wide({1, 1}, {4096, 4096});
    wide.set_physical_pages(9);
    wide.use_common_idx();
    Result wide0 = build(wide.batch, 0);
    Result wide1 = build(wide.batch, 1);
    expect_clean_shared_fallback(wide0, 1,
        "no rank-local sharing clears shared plan but preserves rank 0 split");
    expect_clean_shared_fallback(wide1, 1,
        "no rank-local sharing clears shared plan but preserves rank 1 split");
    expect(wide0.plan.split.owner_mask == wide1.plan.split.owner_mask &&
           check_compact_rows(wide.batch, wide0.plan.split),
           "wide-owner fallback retains deterministic compact rows");

    Fixture mixed({1, 1, 1, 1}, {2504, 2504, 2504, 2504});
    mixed.set_physical_pages(9);
    mixed.batch.idx_cache[0] = mixed.idx[0].data();
    mixed.batch.idx_cache[1] = mixed.idx[0].data();
    mixed.batch.idx_cache[2] = mixed.idx[2].data();
    mixed.batch.idx_cache[3] = mixed.idx[2].data();
    Result mixed_result = build(mixed.batch, 0, 0);
    expect(mixed_result.ok && mixed_result.plan.shared.num_spans == 6 &&
           mixed_result.plan.shared.spans[0].n_q == 2 &&
           mixed_result.plan.shared.spans[1].n_q == 2 &&
           mixed_result.plan.hints.pair_lcp[0][1] >= 8 &&
           mixed_result.plan.hints.pair_lcp[2][3] >= 8 &&
           mixed_result.plan.hints.pair_lcp[0][2] == 0 &&
           mixed_result.plan.hints.pair_lcp[1][3] == 0,
           "mixed idx_cache forms only matching-cache groups");
    check_coverage(mixed.batch, mixed_result, 0, 2048,
                   "mixed idx_cache exact replicated coverage");

    Fixture sixteen({16, 1, 1}, {4096, 4096, 4096});
    sixteen.set_physical_pages(9);
    sixteen.use_common_idx();
    Result sixteen_result = build(sixteen.batch, 0, 0);
    bool has_sixteen = false;
    for (int s = 0; s < sixteen_result.plan.shared.num_spans; ++s) {
        if (sixteen_result.plan.shared.spans[s].n_q == 16) has_sixteen = true;
    }
    expect(sixteen_result.ok && has_sixteen,
           "16 active queries fit exactly in one span");
    check_coverage(sixteen.batch, sixteen_result, 0, 2048,
                   "16-query boundary exact coverage");

    Fixture seventeen({17, 1}, {4096, 4096});
    seventeen.set_physical_pages(9);
    seventeen.use_common_idx();
    Result seventeen_result = build(seventeen.batch, 0, 0);
    expect_clean_shared_fallback(seventeen_result, 0,
                                 "17 active queries fail closed");

    Fixture short_mixed({1, 1, 1}, {1024, 4096, 4096});
    short_mixed.set_physical_pages(9);
    short_mixed.use_common_idx();
    short_mixed.batch.page_table[0] = nullptr;
    short_mixed.batch.idx_cache[0] = nullptr;
    Result short_result = build(short_mixed.batch, 0, 0);
    expect(short_result.ok && short_result.plan.hints.valid_mask == 0x06,
           "short/inactive lane is absent from hints, spans, and validation");
    check_coverage(short_mixed.batch, short_result, 0, 2048,
                   "only active lanes receive replicated coverage");

    Fixture all_short({1, 1}, {1024, 2048});
    all_short.set_physical_pages(9);
    all_short.use_common_idx();
    Result all_short_result = build(all_short.batch, 0, 0);
    expect_clean_shared_fallback(all_short_result, 0,
                                 "all-short context has no active shared work");

    Fixture one({1}, {4096});
    one.set_physical_pages(9);
    Result one_result = build(one.batch, 0);
    expect_clean_shared_fallback(one_result, 0,
                                 "B=1 has invalid split and no sharing fallback");

    // Null and malformed inputs clear shared/hints.  When the reference split
    // was already valid, all shared-side failures preserve it byte-for-byte.
    int owned = -1;
    for (int l = 0; l < balanced.batch.num_lanes; ++l) {
        if (((rank0.plan.split.owner_mask >> l) & 1u) == 0) owned = l;
    }
    expect(owned >= 0, "rank 0 has an owned lane for null tests");
    if (owned >= 0) {
        const uint32_t* saved_pages = balanced.batch.page_table[owned];
        balanced.batch.page_table[owned] = nullptr;
        Result null_page = build(balanced.batch, 0);
        expect_clean_shared_fallback(null_page, 1,
                                     "null owned page_table fails closed");
        expect(std::memcmp(&null_page.plan.split, &rank0.plan.split,
                           sizeof(CompactSplit)) == 0,
               "null page_table preserves valid split bytes");
        balanced.batch.page_table[owned] = saved_pages;

        uint8_t* saved_idx = balanced.batch.idx_cache[owned];
        balanced.batch.idx_cache[owned] = nullptr;
        Result null_idx = build(balanced.batch, 0);
        expect_clean_shared_fallback(null_idx, 1,
                                     "null owned idx_cache fails closed");
        expect(std::memcmp(&null_idx.plan.split, &rank0.plan.split,
                           sizeof(CompactSplit)) == 0,
               "null idx_cache preserves valid split bytes");
        balanced.batch.idx_cache[owned] = saved_idx;
    }

    Result bad_page_tokens = build(balanced.batch, 0, 1, 2048, 0, 255);
    expect_clean_shared_fallback(bad_page_tokens, 1,
                                 "unaligned page_tokens fails closed");
    expect(std::memcmp(&bad_page_tokens.plan.split, &rank0.plan.split,
                       sizeof(CompactSplit)) == 0,
           "bad page_tokens preserves valid split bytes");

    Result span_overflow = build(balanced.batch, 0, 1, 2048, 0, 256, 1);
    expect_clean_shared_fallback(span_overflow, 1,
                                 "injected span-limit overflow fails closed");
    expect(std::memcmp(&span_overflow.plan.split, &rank0.plan.split,
                       sizeof(CompactSplit)) == 0,
           "span overflow preserves valid split and AllGather state");

    HostBatch bad_shape = balanced.batch;
    bad_shape.score_stride = 1024;
    Result bad_score_stride = build(bad_shape, 0);
    expect_clean_shared_fallback(bad_score_stride, 0,
                                 "logical score_stride bound remains enforced");

    bad_shape = balanced.batch;
    bad_shape.kv_layer_stride_rows = 0;
    Result bad_physical_stride = build(bad_shape, 0);
    expect_clean_shared_fallback(bad_physical_stride, 1,
                                 "physical cache-layer stride must remain positive");
    expect(std::memcmp(&bad_physical_stride.plan.split, &rank0.plan.split,
                       sizeof(CompactSplit)) == 0,
           "invalid physical stride preserves otherwise valid split bytes");

    bad_shape = balanced.batch;
    bad_shape.total_rows += 1;
    Result bad_sum = build(bad_shape, 0);
    expect_clean_shared_fallback(bad_sum, 0, "row-sum mismatch fails closed");

    bad_shape = balanced.batch;
    bad_shape.start_pos[0] = -1;
    Result negative_start = build(bad_shape, 0);
    expect_clean_shared_fallback(negative_start, 0,
                                 "negative start_pos fails closed");

    bad_shape = balanced.batch;
    bad_shape.row0[1] = bad_shape.row0[0];
    Result overlapping_rows = build(bad_shape, 0);
    expect_clean_shared_fallback(overlapping_rows, 0,
                                 "overlapping global row ranges fail closed");

    bad_shape = balanced.batch;
    bad_shape.row0[0] = 32;
    Result out_of_range_row = build(bad_shape, 0, 0);
    expect_clean_shared_fallback(out_of_range_row, 0,
                                 "global row IDs above 31 fail closed");

    bad_shape = balanced.batch;
    bad_shape.num_lanes = 9;
    Result too_many_lanes = build(bad_shape, 0);
    expect_clean_shared_fallback(too_many_lanes, 0, "B>8 fails closed");

    CompactSplit null_batch_split{};
    nc::DsaSharedPlan8 null_batch_shared{};
    nc::DsaShared8Hints null_batch_hints{};
    std::memset(&null_batch_split, 0xa5, sizeof(null_batch_split));
    std::memset(&null_batch_shared, 0xa5, sizeof(null_batch_shared));
    std::memset(&null_batch_hints, 0xa5, sizeof(null_batch_hints));
    bool null_batch_ok = nc::dsa_shared_split_build(
        static_cast<const HostBatch*>(nullptr), &null_batch_split,
        &null_batch_shared, &null_batch_hints, 0, 2048, 0, 1);
    expect(!null_batch_ok && null_batch_split.valid == 0 &&
           is_zero(null_batch_shared) && is_zero(null_batch_hints),
           "null batch fails closed");

    Result null_split;
    std::memset(&null_split.plan, 0xa5, sizeof(null_split.plan));
    null_split.ok = nc::dsa_shared_split_build(
        &balanced.batch, static_cast<CompactSplit*>(nullptr),
        &null_split.plan.shared, &null_split.plan.hints, 0, 2048, 0, 1);
    expect(!null_split.ok && is_zero(null_split.plan.shared) &&
           is_zero(null_split.plan.hints), "null split output fails closed");

    CompactSplit null_shared_split{};
    nc::DsaShared8Hints null_shared_hints{};
    bool null_shared_ok = nc::dsa_shared_split_build(
        &balanced.batch, &null_shared_split, nullptr, &null_shared_hints,
        0, 2048, 0, 1);
    expect(!null_shared_ok && null_shared_split.valid == 1 &&
           is_zero(null_shared_hints),
           "null shared output preserves an otherwise valid split");

    CompactSplit null_hints_split{};
    nc::DsaSharedPlan8 null_hints_shared{};
    std::memset(&null_hints_shared, 0xa5, sizeof(null_hints_shared));
    bool null_hints_ok = nc::dsa_shared_split_build(
        &balanced.batch, &null_hints_split, &null_hints_shared, nullptr,
        0, 2048, 0, 1);
    expect(!null_hints_ok && null_hints_split.valid == 1 &&
           is_zero(null_hints_shared),
           "null hints output clears shared and preserves split");

    if (failures != 0) {
        std::printf("test_dsa_shared_split: %d/%d checks failed\n",
                    failures, checks);
        return 1;
    }
    std::printf("test_dsa_shared_split: all %d checks passed\n", checks);
    return 0;
}
