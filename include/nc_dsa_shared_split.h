#pragma once

#include "nc_dsa_shared.h"
#include "nc_dsa_split.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define NC_DSA_SHARED_SPLIT_HD __host__ __device__ __forceinline__
#else
#define NC_DSA_SHARED_SPLIT_HD inline
#endif

// Fixed work arrays must not consume CUDA local/stack memory.  Their C++ scope
// remains function/loop-local, and only thread 0 accesses them during the
// single-thread grouping/validation phases.  No synchronization is added here.
#if defined(__CUDA_ARCH__)
#define NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(type, name, size) \
    __shared__ type name[size]
#else
#define NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(type, name, size) type name[size]
#endif

namespace nc {

constexpr int DSA_SHARED8_MAX_LANES = 8;
constexpr int DSA_SHARED8_DEFAULT_PAGE_TOKENS = 256;
constexpr uint16_t DSA_SHARED8_HINT_MODE_REPLICATED = 0;
constexpr uint16_t DSA_SHARED8_HINT_MODE_OWNED = 1;

// This is a POD wire/workspace type.  pair_lcp is symmetric; its diagonal is
// the lane's complete-page count.  Off-diagonal entries are zero when either
// lane is outside valid_mask or the idx_cache pointers differ.
struct DsaShared8Hints {
    uint16_t pair_lcp[DSA_SHARED8_MAX_LANES][DSA_SHARED8_MAX_LANES];
    uint16_t page_count[DSA_SHARED8_MAX_LANES];
    uint16_t valid_mask;
    uint16_t mode;
    uint32_t page_tokens;
    uint32_t reserved[2];
};

static_assert(sizeof(DsaShared8Hints) == 160, "DsaShared8Hints must be 160 bytes");
static_assert(offsetof(DsaShared8Hints, pair_lcp) == 0, "pair_lcp offset");
static_assert(offsetof(DsaShared8Hints, page_count) == 128, "page_count offset");
static_assert(offsetof(DsaShared8Hints, valid_mask) == 144, "valid_mask offset");
static_assert(offsetof(DsaShared8Hints, mode) == 146, "mode offset");
static_assert(offsetof(DsaShared8Hints, page_tokens) == 148, "page_tokens offset");
static_assert(offsetof(DsaShared8Hints, reserved) == 152, "reserved offset");

// CompactSplitPlan is the production 96-byte whole-lane-split plan.  Keeping
// it as a template parameter lets this header follow, rather than redefine,
// the production plan declaration.
template <typename CompactSplitPlan>
struct DsaSharedSplitPlan8 {
    static_assert(sizeof(CompactSplitPlan) == 96,
                  "combined layout requires the compact 96-byte split plan");

    DsaSharedPlan8 shared;       // 0..3855
    CompactSplitPlan split;      // 3856..3951
    DsaShared8Hints hints;       // 3952..4111
};

namespace dsa_shared_split_detail {

NC_DSA_SHARED_SPLIT_HD void zero_bytes(void* ptr, size_t bytes) {
    if (ptr == nullptr) return;
    uint8_t* p = static_cast<uint8_t*>(ptr);
    for (size_t i = 0; i < bytes; ++i) p[i] = 0;
}

NC_DSA_SHARED_SPLIT_HD void clear_shared(DsaSharedPlan8* shared,
                                         DsaShared8Hints* hints) {
    zero_bytes(shared, sizeof(DsaSharedPlan8));
    zero_bytes(hints, sizeof(DsaShared8Hints));
}

NC_DSA_SHARED_SPLIT_HD bool fail(DsaSharedPlan8* shared,
                                 DsaShared8Hints* hints) {
    clear_shared(shared, hints);
    return false;
}

NC_DSA_SHARED_SPLIT_HD int64_t lane_end(const int64_t start, const int64_t rows) {
    return start + rows;
}

template <typename Batch, typename SplitPlan>
NC_DSA_SHARED_SPLIT_HD bool prepare(
    const Batch* batch, SplitPlan* split, DsaSharedPlan8* shared,
    DsaShared8Hints* hints, int rank, int topk, int min_l, int host_ok,
    int page_tokens, int thread_id, int num_threads, int span_limit)
{
    static_assert(sizeof(SplitPlan) == 96,
                  "dsa_shared_split_build requires compact 96-byte split output");

    // Clear every output byte before calling the reference split builder.  In
    // particular, invalid splits do not retain stale compact rows or padding.
    zero_bytes(shared, sizeof(DsaSharedPlan8));
    zero_bytes(hints, sizeof(DsaShared8Hints));
    zero_bytes(split, sizeof(SplitPlan));

    // Always give the reference algorithm the first opportunity to produce a
    // valid split.  Later shared-plan failures never touch this output.
    if (split != nullptr) {
        (void)dsa_lane_split_build(batch, split, rank, topk, min_l, host_ok);
    }

    if (batch == nullptr || split == nullptr || shared == nullptr ||
        hints == nullptr || (rank != 0 && rank != 1) || topk <= 0 ||
        min_l < 0 || page_tokens <= 0 || (page_tokens & 31) != 0 ||
        span_limit <= 0 || span_limit > DsaSharedPlan8::MAX_SPANS ||
        num_threads <= 0 || thread_id < 0 || thread_id >= num_threads ||
        (num_threads != 1 && num_threads != DSA_SHARED8_MAX_LANES * 4)) {
        return fail(shared, hints);
    }

    const int B = batch->num_lanes;
    if (B < 1 || B > DSA_SHARED8_MAX_LANES || batch->max_rows < 1 ||
        batch->max_rows > 32 || batch->total_rows < 1 ||
        batch->total_rows > 32 || batch->score_stride <= 0 ||
        batch->kv_layer_stride_rows <= 0) {
        return fail(shared, hints);
    }

    int row_sum = 0;
    for (int l = 0; l < B; ++l) {
        const int64_t rows = batch->rows[l];
        const int64_t row0 = batch->row0[l];
        const int64_t start = batch->start_pos[l];
        const int64_t end = lane_end(start, rows);
        if (rows < 1 || rows > batch->max_rows || row0 < 0 || start < 0 ||
            row0 + rows > 32 || end > 0x7fffffffLL ||
            end > static_cast<int64_t>(batch->score_stride)) {
            return fail(shared, hints);
        }
        row_sum += static_cast<int>(rows);

        // Global q_row values must identify one lane unambiguously.  Gaps and
        // a nonzero row0 origin are allowed; overlaps are not.
        for (int k = 0; k < l; ++k) {
            const int64_t a0 = row0;
            const int64_t a1 = row0 + rows;
            const int64_t b0 = batch->row0[k];
            const int64_t b1 = b0 + batch->rows[k];
            if (a0 < b1 && b0 < a1) return fail(shared, hints);
        }
    }
    if (row_sum != batch->total_rows) return fail(shared, hints);

    hints->page_tokens = static_cast<uint32_t>(page_tokens);
    hints->mode = split->valid == 1 ? DSA_SHARED8_HINT_MODE_OWNED
                                    : DSA_SHARED8_HINT_MODE_REPLICATED;

    const int tiles_per_page = page_tokens >> 5;
    for (int l = 0; l < B; ++l) {
        const int64_t rows = batch->rows[l];
        const int64_t start = batch->start_pos[l];
        const int64_t end = lane_end(start, rows);
        const int64_t first64 = static_cast<int64_t>(topk) - start;
        const int64_t first = first64 > 0 ? first64 : 0;
        const int64_t aq64 = first < rows ? rows - first : 0;
        if (aq64 == 0) continue;

        const bool owned = split->valid != 1 ||
            static_cast<int>((split->owner_mask >> l) & 1u) == rank;
        if (!owned) continue;
        if (aq64 > DSA_SHARED8_MAX_Q || batch->page_table[l] == nullptr ||
            batch->idx_cache[l] == nullptr) {
            return fail(shared, hints);
        }

        const int64_t complete_pages = end / static_cast<int64_t>(page_tokens);
        const int64_t shared_tiles = complete_pages * tiles_per_page;
        const int64_t expected_end = (end + 31) >> 5;
        if (complete_pages > 0xffffLL || shared_tiles > expected_end ||
            expected_end > 0x7fffffffLL) {
            return fail(shared, hints);
        }

        hints->valid_mask = static_cast<uint16_t>(
            hints->valid_mask | static_cast<uint16_t>(1u << l));
        hints->page_count[l] = static_cast<uint16_t>(complete_pages);
        hints->pair_lcp[l][l] = static_cast<uint16_t>(complete_pages);
    }
    return true;
}

template <typename Batch>
NC_DSA_SHARED_SPLIT_HD void compute_pair_lcp(
    const Batch* batch, DsaShared8Hints* hints, int i, int j)
{
    const uint16_t bit_i = static_cast<uint16_t>(1u << i);
    const uint16_t bit_j = static_cast<uint16_t>(1u << j);
    if ((hints->valid_mask & (bit_i | bit_j)) != (bit_i | bit_j) ||
        batch->idx_cache[i] != batch->idx_cache[j]) {
        return;
    }

    int lim = hints->page_count[i] < hints->page_count[j]
        ? hints->page_count[i] : hints->page_count[j];
    int lcp = 0;
    while (lcp < lim &&
           batch->page_table[i][lcp] == batch->page_table[j][lcp]) {
        ++lcp;
    }
    hints->pair_lcp[i][j] = static_cast<uint16_t>(lcp);
    hints->pair_lcp[j][i] = static_cast<uint16_t>(lcp);
}

template <typename Batch>
NC_DSA_SHARED_SPLIT_HD bool add_span(
    DsaSharedPlan8* out, int span_limit, const Batch* batch,
    const int* lanes, int num_lanes, const int* first_active,
    int tile_begin, int tile_end)
{
    if (out->num_spans < 0 || out->num_spans >= span_limit ||
        out->num_spans >= DsaSharedPlan8::MAX_SPANS || num_lanes <= 0 ||
        tile_begin < 0 || tile_end <= tile_begin) {
        return false;
    }

    int n_q = 0;
    for (int g = 0; g < num_lanes; ++g) {
        const int l = lanes[g];
        n_q += batch->rows[l] - first_active[l];
    }
    if (n_q <= 0 || n_q > DSA_SHARED8_MAX_Q) return false;

    DsaSharedSpan8& span = out->spans[out->num_spans];
    span.page_table = batch->page_table[lanes[0]];
    span.idx_cache = batch->idx_cache[lanes[0]];
    span.tile_begin = tile_begin;
    span.tile_end = tile_end;
    span.tile_prefix_end = 0;
    span.n_q = 0;
    for (int g = 0; g < num_lanes; ++g) {
        const int l = lanes[g];
        for (int t = first_active[l]; t < batch->rows[l]; ++t) {
            if (span.n_q >= DSA_SHARED8_MAX_Q) return false;
            span.q_row[span.n_q] = batch->row0[l] + t;
            span.q_lim[span.n_q] = batch->start_pos[l] + t;
            ++span.n_q;
        }
    }
    ++out->num_spans;
    return true;
}

template <typename Batch>
NC_DSA_SHARED_SPLIT_HD bool validate_coverage(
    const Batch* batch, const DsaSharedPlan8* out,
    const DsaShared8Hints* hints, int topk, int span_limit)
{
    const int B = batch->num_lanes;
    const int tiles_per_page = static_cast<int>(hints->page_tokens) >> 5;
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, first_active, DSA_SHARED8_MAX_LANES);
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, active_q, DSA_SHARED8_MAX_LANES);
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, expected_end, DSA_SHARED8_MAX_LANES);

    if (out->num_spans <= 0 || out->num_spans > span_limit ||
        out->num_spans > DsaSharedPlan8::MAX_SPANS || tiles_per_page <= 0) {
        return false;
    }

    for (int l = 0; l < B; ++l) {
        if ((hints->valid_mask & static_cast<uint16_t>(1u << l)) == 0) continue;
        const int64_t first = static_cast<int64_t>(topk) - batch->start_pos[l];
        first_active[l] = first > 0 ? static_cast<int>(first) : 0;
        active_q[l] = batch->rows[l] - first_active[l];
        expected_end[l] = static_cast<int>(
            (lane_end(batch->start_pos[l], batch->rows[l]) + 31) >> 5);
        if (active_q[l] <= 0 || active_q[l] > DSA_SHARED8_MAX_Q) return false;
    }

    // Every emitted query must belong to exactly one selected (owned and
    // active, or replicated and active) lane.  Non-owned rows therefore fail
    // closed instead of being silently validated as local work.
    for (int s = 0; s < out->num_spans; ++s) {
        const DsaSharedSpan8& span = out->spans[s];
        if (span.page_table == nullptr || span.idx_cache == nullptr ||
            span.n_q <= 0 || span.n_q > DSA_SHARED8_MAX_Q ||
            span.tile_begin < 0 || span.tile_end <= span.tile_begin ||
            (span.tile_begin % tiles_per_page) != 0) {
            return false;
        }
        for (int q = 0; q < span.n_q; ++q) {
            for (int q0 = 0; q0 < q; ++q0) {
                if (span.q_row[q0] == span.q_row[q]) return false;
            }
            int owner = -1;
            for (int l = 0; l < B; ++l) {
                if ((hints->valid_mask & static_cast<uint16_t>(1u << l)) == 0) {
                    continue;
                }
                const int64_t t = static_cast<int64_t>(span.q_row[q]) -
                                  batch->row0[l];
                if (t < first_active[l] || t >= batch->rows[l]) continue;
                if (owner != -1 ||
                    span.q_lim[q] != batch->start_pos[l] + static_cast<int>(t) ||
                    span.idx_cache != batch->idx_cache[l]) {
                    return false;
                }
                owner = l;
            }
            if (owner == -1) return false;
        }
    }

    // For each selected lane, every span that contains any of its queries must
    // contain all of them.  Their tile intervals must partition [0,end) with
    // neither a gap nor an overlap.  Physical pages are checked directly so a
    // virtual-page/COW mismatch cannot pass merely because intervals look right.
    for (int l = 0; l < B; ++l) {
        if ((hints->valid_mask & static_cast<uint16_t>(1u << l)) == 0) continue;
        NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, ib, DsaSharedPlan8::MAX_SPANS);
        NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, ie, DsaSharedPlan8::MAX_SPANS);
        int n_iv = 0;

        for (int s = 0; s < out->num_spans; ++s) {
            const DsaSharedSpan8& span = out->spans[s];
            int count = 0;
            for (int q = 0; q < span.n_q; ++q) {
                for (int t = first_active[l]; t < batch->rows[l]; ++t) {
                    if (span.q_row[q] == batch->row0[l] + t) {
                        ++count;
                        break;
                    }
                }
            }
            if (count == 0) continue;
            if (count != active_q[l] || n_iv >= span_limit ||
                n_iv >= DsaSharedPlan8::MAX_SPANS ||
                span.tile_end > expected_end[l]) {
                return false;
            }

            const int p0 = span.tile_begin / tiles_per_page;
            const int p1 = (span.tile_end + tiles_per_page - 1) / tiles_per_page;
            for (int p = p0; p < p1; ++p) {
                if (batch->page_table[l][p] != span.page_table[p]) return false;
            }
            ib[n_iv] = span.tile_begin;
            ie[n_iv] = span.tile_end;
            ++n_iv;
        }
        if (n_iv == 0) return false;

        for (int a = 1; a < n_iv; ++a) {
            const int b0 = ib[a];
            const int e0 = ie[a];
            int k = a - 1;
            while (k >= 0 && ib[k] > b0) {
                ib[k + 1] = ib[k];
                ie[k + 1] = ie[k];
                --k;
            }
            ib[k + 1] = b0;
            ie[k + 1] = e0;
        }

        int32_t current = 0;
        for (int a = 0; a < n_iv; ++a) {
            if (ib[a] != current || ie[a] <= ib[a] ||
                ie[a] > expected_end[l]) {
                return false;
            }
            current = ie[a];
        }
        if (current != expected_end[l]) return false;
    }
    return true;
}

template <typename Batch>
NC_DSA_SHARED_SPLIT_HD bool finalize(
    const Batch* batch, DsaSharedPlan8* out, DsaShared8Hints* hints,
    int topk, int span_limit)
{
    const int B = batch->num_lanes;
    const int tiles_per_page = static_cast<int>(hints->page_tokens) >> 5;
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, first_active, DSA_SHARED8_MAX_LANES);
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, active_q, DSA_SHARED8_MAX_LANES);
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, expected_end, DSA_SHARED8_MAX_LANES);
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, shared_pages, DSA_SHARED8_MAX_LANES);
    NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(bool, grouped, DSA_SHARED8_MAX_LANES);

    for (int l = 0; l < B; ++l) {
        shared_pages[l] = 0;
        grouped[l] = false;
    }
    for (int l = 0; l < B; ++l) {
        if ((hints->valid_mask & static_cast<uint16_t>(1u << l)) == 0) continue;
        const int64_t first = static_cast<int64_t>(topk) - batch->start_pos[l];
        first_active[l] = first > 0 ? static_cast<int>(first) : 0;
        active_q[l] = batch->rows[l] - first_active[l];
        expected_end[l] = static_cast<int>(
            (lane_end(batch->start_pos[l], batch->rows[l]) + 31) >> 5);
    }

    bool any_shared = false;
    for (int i = 0; i < B; ++i) {
        const uint16_t bit_i = static_cast<uint16_t>(1u << i);
        if ((hints->valid_mask & bit_i) == 0 || grouped[i] ||
            hints->page_count[i] < 8) {
            continue;
        }

        NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, group, DSA_SHARED8_MAX_LANES);
        int group_n = 1;
        group[0] = i;
        int group_q = active_q[i];
        int group_lcp = hints->page_count[i];

        for (int j = i + 1; j < B; ++j) {
            const uint16_t bit_j = static_cast<uint16_t>(1u << j);
            if ((hints->valid_mask & bit_j) == 0 || grouped[j] ||
                hints->page_count[j] < 8 ||
                group_q + active_q[j] > DSA_SHARED8_MAX_Q ||
                batch->idx_cache[j] != batch->idx_cache[i]) {
                continue;
            }
            int lcp = hints->pair_lcp[i][j];
            if (lcp > group_lcp) lcp = group_lcp;
            if (lcp < 8) continue;
            group[group_n++] = j;
            group_q += active_q[j];
            group_lcp = lcp;
        }
        if (group_n < 2) continue;

        const int tile_end = group_lcp * tiles_per_page;
        if (!add_span(out, span_limit, batch, group, group_n, first_active,
                      0, tile_end)) {
            return fail(out, hints);
        }
        for (int g = 0; g < group_n; ++g) {
            grouped[group[g]] = true;
            shared_pages[group[g]] = group_lcp;
        }
        any_shared = true;
    }

    // Private-only output is not a shared plan.  Keep the reference split and
    // its AllGather/owner path intact so the existing wide-owner fallback runs.
    if (!any_shared) return fail(out, hints);

    for (int l = 0; l < B; ++l) {
        if ((hints->valid_mask & static_cast<uint16_t>(1u << l)) == 0) continue;
        const int tile_begin = shared_pages[l] * tiles_per_page;
        if (tile_begin > expected_end[l]) return fail(out, hints);
        if (tile_begin == expected_end[l]) continue;
        NC_DSA_SHARED_SPLIT_LOCAL_ARRAY(int, one_lane, 1);
        one_lane[0] = l;
        if (!add_span(out, span_limit, batch, one_lane, 1, first_active,
                      tile_begin, expected_end[l])) {
            return fail(out, hints);
        }
    }

    if (!validate_coverage(batch, out, hints, topk, span_limit)) {
        return fail(out, hints);
    }

    int64_t cumulative = 0;
    for (int s = 0; s < out->num_spans; ++s) {
        DsaSharedSpan8& span = out->spans[s];
        cumulative += static_cast<int64_t>(span.tile_end) - span.tile_begin;
        if (cumulative <= 0 || cumulative > 0x7fffffffLL) {
            return fail(out, hints);
        }
        span.tile_prefix_end = static_cast<int32_t>(cumulative);
    }
    out->total_tiles = static_cast<int32_t>(cumulative);
    out->use_shared = 1;
    return true;
}

} // namespace dsa_shared_split_detail

// Host: call once with thread_id=0, num_threads=1.
// CUDA: call from every thread of one 32-thread block with thread_id=threadIdx.x
// and num_threads=32.  The function contains the required block syncs; callers
// must not put it inside divergent control flow.  No CUDA header is included.
//
// The return value reports whether shared output is usable (use_shared==1).
// A clean no-sharing fallback returns false with shared/hints zeroed while a
// valid split remains valid.  split->valid is always the authority for owner /
// AllGather fallback.  span_limit is normally 24; a smaller value is useful for
// deterministic fault-injection tests of the overflow path.
template <typename Batch, typename SplitPlan>
NC_DSA_SHARED_SPLIT_HD bool dsa_shared_split_build(
    const Batch* batch, SplitPlan* split, DsaSharedPlan8* shared,
    DsaShared8Hints* hints, int rank, int topk, int min_l, int host_ok,
    int page_tokens = DSA_SHARED8_DEFAULT_PAGE_TOKENS,
    int thread_id = 0, int num_threads = 1,
    int span_limit = DsaSharedPlan8::MAX_SPANS)
{
#if defined(__CUDA_ARCH__)
    __shared__ int nc_dsa_shared_split_status;
#endif
    bool ok = false;

    if (thread_id == 0) {
        ok = dsa_shared_split_detail::prepare(
            batch, split, shared, hints, rank, topk, min_l, host_ok,
            page_tokens, thread_id, num_threads, span_limit);
#if defined(__CUDA_ARCH__)
        nc_dsa_shared_split_status = ok ? 1 : 0;
#endif
    }

#if defined(__CUDA_ARCH__)
    __syncthreads();
    ok = nc_dsa_shared_split_status != 0;
#endif

    if (ok) {
        const int B = batch->num_lanes;
        int pair_index = 0;
        for (int i = 0; i < B; ++i) {
            for (int j = i + 1; j < B; ++j, ++pair_index) {
                if (pair_index >= thread_id &&
                    ((pair_index - thread_id) % num_threads) == 0) {
                    dsa_shared_split_detail::compute_pair_lcp(
                        batch, hints, i, j);
                }
            }
        }
    }

#if defined(__CUDA_ARCH__)
    __syncthreads();
#endif

    if (thread_id == 0) {
        if (ok) {
            ok = dsa_shared_split_detail::finalize(
                batch, shared, hints, topk, span_limit);
        }
#if defined(__CUDA_ARCH__)
        nc_dsa_shared_split_status = ok ? 1 : 0;
#endif
    }

#if defined(__CUDA_ARCH__)
    __syncthreads();
    ok = nc_dsa_shared_split_status != 0;
#endif
    return ok;
}

} // namespace nc

#undef NC_DSA_SHARED_SPLIT_LOCAL_ARRAY
#undef NC_DSA_SHARED_SPLIT_HD
