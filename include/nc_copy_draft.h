#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace nc {

// Host-side copy-draft helpers shared by production and host tests.
// Production copy/hybrid total K is capped at DRAFT_MAX_K=6 (GDP ring8/replay6 exact fit).
// LONG_COPY_MAX=7 is retained only for this helper/tests: K=7 needs GDP_SPEC_MAX>=7 plus
// descriptor/verify/window extension; ring8 is sufficient for K=7/T=8, ring9 only for K=8/T=9.
constexpr int LONG_COPY_MAX   = 7;
constexpr int LONG_COPY_MATCH = 12; // the longest suffix match the drafter reports
constexpr size_t COPY_DRAFT_WINDOW_TOKENS = 32768; // token-position lookback per source in the default matcher
constexpr int WIN_STRIDE      = LONG_COPY_MAX + 1; // tokens per lane in the verify window

// Depth of a copy the allocator admitted at chosen_k. Long copies are all of
// one length, so they add one captured graph shape, and need:
//   - one decoding lane: more rows would slow the other sessions
//   - a full suffix match, after a copy that was accepted whole
//   - limit tokens to copy (found) and to write (room)
inline int long_copy_depth(int limit, int lanes, int mtp_k, int chosen_k,
                           int found, int match_len, bool last_copy_whole, int room)
{
    if (limit > LONG_COPY_MAX) limit = LONG_COPY_MAX;
    const bool admitted = chosen_k > 0 && chosen_k == mtp_k;
    if (limit <= 3 || lanes != 1 || mtp_k != 3 || !admitted) return chosen_k;
    if (match_len < LONG_COPY_MATCH || !last_copy_whole)     return chosen_k;
    return (found >= limit && room >= limit) ? limit : chosen_k;
}

enum class CopyDraftForm : uint8_t {
    Hierarchical = 0,
    Anchored = 1,
};

namespace copy_draft_detail {

struct MatchChoice {
    int match_len = 0;
    size_t index = 0;
    size_t available = 0;
    int source = -1; // 0 = prediction IDs, 1 = committed history
};

inline int suffix_match_len(const std::vector<int>& source, size_t i,
                            const std::vector<int>& committed, CopyDraftForm form) {
    int mlen = 3;
    while (mlen < LONG_COPY_MATCH) {
        const size_t back = static_cast<size_t>(mlen - 2);
        const size_t history = static_cast<size_t>(form == CopyDraftForm::Anchored ? mlen - 2 : mlen);
        if (i < back || committed.size() < history ||
            source[i - back] != committed[committed.size() - history]) {
            break;
        }
        ++mlen;
    }
    return mlen;
}

inline void consider_match(MatchChoice& best, int mlen, size_t index, size_t available,
                           int source, int min_match_len,
                           bool allow_short_3gram, bool allow_long_copy) {
    const bool class_ok = (mlen >= min_match_len) &&
                          (mlen >= 4 ? allow_long_copy : allow_short_3gram);
    if (!class_ok || available == 0) return;
    const bool longer = mlen > best.match_len;
    const bool same_len_tie = mlen == best.match_len && best.source >= 0 &&
        (source < best.source || (source == best.source && index > best.index));
    if (best.source < 0 || longer || same_len_tie) {
        best.match_len = mlen;
        best.index = index;
        best.available = available;
        best.source = source;
    }
}

inline int try_copy_draft_longest(
    const std::vector<int>& prediction_ids,
    size_t& pred_cursor,
    const std::vector<int>& committed_tokens,
    int cur_tok,
    int tok0,
    int tok1,
    int max_k,
    bool allow_short_3gram,
    bool allow_long_copy,
    int32_t* out_drafts,
    int& out_match_len,
    int min_match_len,
    CopyDraftForm form)
{
    out_match_len = 0;
    const size_t n = committed_tokens.size();
    if (max_k <= 0 || out_drafts == nullptr ||
        (form == CopyDraftForm::Hierarchical ? n < 2 : n == 0) ||
        (!allow_short_3gram && !allow_long_copy)) {
        return 0;
    }

    const int t0 = form == CopyDraftForm::Hierarchical ? committed_tokens[n - 2] : cur_tok;
    const int t1 = form == CopyDraftForm::Hierarchical ? committed_tokens[n - 1] : tok0;
    const int t2 = form == CopyDraftForm::Hierarchical ? cur_tok : tok1;
    MatchChoice best;

    if (prediction_ids.size() >= 4) {
        const size_t pn = prediction_ids.size();
        const size_t lo = pn > COPY_DRAFT_WINDOW_TOKENS ? pn - COPY_DRAFT_WINDOW_TOKENS : 0;
        auto scan_prediction = [&](size_t start, size_t end) {
            if (start >= end) return;
            for (size_t i = start; i + 3 < end; ++i) {
                if (prediction_ids[i] == t0 && prediction_ids[i + 1] == t1 &&
                    prediction_ids[i + 2] == t2) {
                    const int mlen = suffix_match_len(prediction_ids, i, committed_tokens, form);
                    consider_match(best, mlen, i, pn - (i + 3), 0, min_match_len,
                                   allow_short_3gram, allow_long_copy);
                }
            }
        };
        if (pred_cursor < pn) scan_prediction(std::max(pred_cursor, lo), pn);
        const size_t wrap_end = pred_cursor >= pn ? pn : std::min(pred_cursor + 3, pn);
        scan_prediction(lo, wrap_end);
    }

    const size_t min_n = 4; // three matched tokens plus one available continuation
    if (n >= min_n) {
        const size_t min_i = n > COPY_DRAFT_WINDOW_TOKENS ? n - COPY_DRAFT_WINDOW_TOKENS : 0;
        for (size_t i = n - 3; i > min_i; ) {
            --i; // Excludes the current tail at n-3 and retains the existing 32K bound.
            if (committed_tokens[i] == t0 && committed_tokens[i + 1] == t1 &&
                committed_tokens[i + 2] == t2) {
                const int mlen = suffix_match_len(committed_tokens, i, committed_tokens, form);
                consider_match(best, mlen, i, n - (i + 3), 1, min_match_len,
                               allow_short_3gram, allow_long_copy);
            }
        }
    }

    if (best.source < 0) return 0;
    const int k = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_k), best.available));
    const std::vector<int>& source = best.source == 0 ? prediction_ids : committed_tokens;
    for (int d = 0; d < k; ++d) {
        out_drafts[d] = source[best.index + 3 + static_cast<size_t>(d)];
    }
    if (best.source == 0) pred_cursor = best.index + 1;
    out_match_len = best.match_len;
    return k;
}

} // namespace copy_draft_detail

inline int try_copy_draft_hierarchical_longest(
    const std::vector<int>& prediction_ids,
    size_t& pred_cursor,
    const std::vector<int>& committed_tokens,
    int cur_tok,
    int max_k,
    bool allow_short_3gram,
    bool allow_long_copy,
    int32_t* out_drafts,
    int& out_match_len,
    int min_match_len = 3)
{
    return copy_draft_detail::try_copy_draft_longest(
        prediction_ids, pred_cursor, committed_tokens, cur_tok, 0, 0, max_k,
        allow_short_3gram, allow_long_copy, out_drafts, out_match_len,
        min_match_len, CopyDraftForm::Hierarchical);
}

inline int try_copy_draft_anchored_longest(
    const std::vector<int>& prediction_ids,
    size_t& pred_cursor,
    const std::vector<int>& committed_tokens,
    int cur_tok,
    int tok0,
    int tok1,
    int max_suffix_k,
    bool allow_short_3gram,
    bool allow_long_copy,
    int32_t* out_suffix,
    int& out_match_len)
{
    return copy_draft_detail::try_copy_draft_longest(
        prediction_ids, pred_cursor, committed_tokens, cur_tok, tok0, tok1, max_suffix_k,
        allow_short_3gram, allow_long_copy, out_suffix, out_match_len,
        3, CopyDraftForm::Anchored);
}

inline bool copy_draft_legacy_enabled(const char* env) {
    return env != nullptr && std::atoi(env) != 0;
}

inline int copy_cooldown_tick(int cooldown) {
    return cooldown > 0 ? cooldown - 1 : 0;
}

inline void copy_cooldown_record(int& miss_streak, int& cooldown, bool accepted,
                                 bool long_match, bool legacy) {
    if (accepted) {
        miss_streak = 0;
        return;
    }
    ++miss_streak;
    if (miss_streak >= 2) {
        miss_streak = 0;
        cooldown = legacy ? (long_match ? 3 : 4) : 1;
    }
}

inline int copy_cooldown_for_anchored(int planned, int current, bool legacy) {
    return legacy ? current : planned;
}

inline int copy_cooldown_tick_non_hierarchical_long(int cooldown, bool legacy) {
    return legacy ? cooldown : copy_cooldown_tick(cooldown);
}

inline bool hybrid_copy_uses_long_cooldown(int match_len, bool legacy) {
    return legacy || match_len >= 4;
}

inline bool hybrid_copy_result_ready(int accepted, int gpu_drafted, int copy_k) {
    return accepted >= gpu_drafted && copy_k > 0;
}

} // namespace nc
