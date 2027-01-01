#include "nc_copy_draft.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using nc::CopyDraftForm;

namespace {

int failures = 0;

void expect(bool ok, const char* name) {
    if (!ok) {
        std::printf("FAIL %s\n", name);
        ++failures;
    }
}

struct Result {
    int k = 0;
    int match_len = 0;
    size_t cursor = 0;
    std::vector<int> drafts;
};

int reference_match_len(const std::vector<int>& source, size_t i,
                        const std::vector<int>& history, CopyDraftForm form) {
    int len = 3;
    while (len < 12) {
        const size_t back = static_cast<size_t>(len - 2);
        const size_t h = static_cast<size_t>(form == CopyDraftForm::Anchored ? len - 2 : len);
        if (i < back || history.size() < h) break;
        if (source[i - back] != history[history.size() - h]) break;
        ++len;
    }
    return len;
}

Result reference_match(const std::vector<int>& prediction, size_t cursor,
                       const std::vector<int>& history, int cur_tok, int tok0, int tok1,
                       int max_k, bool allow_short, bool allow_long, int min_len,
                       CopyDraftForm form) {
    Result out;
    out.cursor = cursor;
    const size_t n = history.size();
    if (max_k <= 0 || (form == CopyDraftForm::Hierarchical ? n < 2 : n == 0) ||
        (!allow_short && !allow_long)) {
        return out;
    }
    const int t0 = form == CopyDraftForm::Hierarchical ? history[n - 2] : cur_tok;
    const int t1 = form == CopyDraftForm::Hierarchical ? history[n - 1] : tok0;
    const int t2 = form == CopyDraftForm::Hierarchical ? cur_tok : tok1;
    int best_len = 0;
    size_t best_i = 0;
    size_t best_available = 0;
    int best_source = -1;
    auto consider = [&](int len, size_t i, size_t available, int source) {
        const bool eligible = len >= min_len && (len >= 4 ? allow_long : allow_short);
        if (!eligible || available == 0) return;
        const bool replace = best_source < 0 || len > best_len ||
            (len == best_len && (source < best_source ||
             (source == best_source && i > best_i)));
        if (replace) {
            best_len = len;
            best_i = i;
            best_available = available;
            best_source = source;
        }
    };
    if (prediction.size() >= 4) {
        const size_t pn = prediction.size();
        const size_t lo = pn > nc::COPY_DRAFT_WINDOW_TOKENS ? pn - nc::COPY_DRAFT_WINDOW_TOKENS : 0;
        auto scan = [&](size_t begin, size_t end) {
            if (begin >= end) return;
            for (size_t i = begin; i + 3 < end; ++i) {
                if (prediction[i] == t0 && prediction[i + 1] == t1 && prediction[i + 2] == t2) {
                    consider(reference_match_len(prediction, i, history, form), i,
                             pn - (i + 3), 0);
                }
            }
        };
        if (cursor < pn) scan(std::max(cursor, lo), pn);
        scan(lo, cursor >= pn ? pn : std::min(cursor + 3, pn));
    }
    if (n >= 4) {
        const size_t min_i = n > nc::COPY_DRAFT_WINDOW_TOKENS ? n - nc::COPY_DRAFT_WINDOW_TOKENS : 0;
        for (size_t i = n - 3; i > min_i; ) {
            --i;
            if (history[i] == t0 && history[i + 1] == t1 && history[i + 2] == t2) {
                consider(reference_match_len(history, i, history, form), i,
                         n - (i + 3), 1);
            }
        }
    }
    if (best_source < 0) return out;
    const auto& source = best_source == 0 ? prediction : history;
    out.k = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_k), best_available));
    out.match_len = best_len;
    out.drafts.reserve(out.k);
    for (int d = 0; d < out.k; ++d) out.drafts.push_back(source[best_i + 3 + d]);
    if (best_source == 0) out.cursor = best_i + 1;
    return out;
}

Result run_match(const std::vector<int>& prediction, size_t cursor,
                 const std::vector<int>& history, int cur_tok, int tok0, int tok1,
                 int max_k, bool allow_short, bool allow_long, int min_len,
                 CopyDraftForm form) {
    int32_t drafts[8];
    std::fill(std::begin(drafts), std::end(drafts), -777);
    int match_len = -1;
    size_t actual_cursor = cursor;
    int k = 0;
    if (form == CopyDraftForm::Hierarchical) {
        k = nc::try_copy_draft_hierarchical_longest(
            prediction, actual_cursor, history, cur_tok, max_k, allow_short, allow_long,
            drafts, match_len, min_len);
    } else {
        k = nc::try_copy_draft_anchored_longest(
            prediction, actual_cursor, history, cur_tok, tok0, tok1, max_k,
            allow_short, allow_long, drafts, match_len);
    }
    Result out;
    out.k = k;
    out.match_len = match_len;
    out.cursor = actual_cursor;
    if (k > 0) out.drafts.assign(drafts, drafts + k);
    return out;
}

void compare_with_reference(const std::vector<int>& prediction, size_t cursor,
                            const std::vector<int>& history, int cur_tok, int tok0, int tok1,
                            int max_k, bool allow_short, bool allow_long, int min_len,
                            CopyDraftForm form, const char* name) {
    const Result want = reference_match(prediction, cursor, history, cur_tok, tok0, tok1,
                                        max_k, allow_short, allow_long, min_len, form);
    const Result got = run_match(prediction, cursor, history, cur_tok, tok0, tok1,
                                 max_k, allow_short, allow_long, min_len, form);
    const bool ok = got.k == want.k && got.match_len == want.match_len &&
                    got.cursor == want.cursor && got.drafts == want.drafts;
    if (!ok) {
        std::printf("  got k=%d len=%d cursor=%zu drafts=%zu; want k=%d len=%d cursor=%zu drafts=%zu\n",
                    got.k, got.match_len, got.cursor, got.drafts.size(),
                    want.k, want.match_len, want.cursor, want.drafts.size());
    }
    expect(ok, name);
}

std::vector<int> segment_for_len(const std::vector<int>& history, int cur_tok,
                                 int tok0, int tok1, int len, CopyDraftForm form) {
    std::vector<int> segment;
    const size_t n = history.size();
    if (form == CopyDraftForm::Hierarchical) {
        for (size_t j = n - static_cast<size_t>(len - 1); j < n; ++j) {
            segment.push_back(history[j]);
        }
        segment.push_back(cur_tok);
    } else {
        for (size_t j = n - static_cast<size_t>(len - 3); j < n; ++j) {
            segment.push_back(history[j]);
        }
        segment.push_back(cur_tok);
        segment.push_back(tok0);
        segment.push_back(tok1);
    }
    return segment;
}

void place_segment(std::vector<int>& tokens, size_t end,
                   const std::vector<int>& segment) {
    const size_t begin = end + 1 - segment.size();
    std::copy(segment.begin(), segment.end(), tokens.begin() + begin);
}

void test_early_stop_regression() {
    for (CopyDraftForm form : {CopyDraftForm::Hierarchical, CopyDraftForm::Anchored}) {
        std::vector<int> history(48);
        for (size_t i = 0; i < history.size(); ++i) history[i] = 100 + static_cast<int>(i * 7);
        const int cur = 999;
        const int tok0 = history[history.size() - 2];
        const int tok1 = history.back();
        std::vector<int> prediction(55, -1);
        place_segment(prediction, 20, segment_for_len(history, cur, tok0, tok1, 8, form));
        place_segment(prediction, 50, segment_for_len(history, cur, tok0, tok1, 12, form));
        prediction[21] = 401; prediction[22] = 402;
        for (int d = 0; d < 4; ++d) prediction[51 + d] = 501 + d;
        compare_with_reference(prediction, 0, history, cur, tok0, tok1, 6,
                               true, true, 3, form, "differential early-stop prediction");
        const Result got = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                                     true, true, 3, form);
        expect(got.match_len == 12 && got.k == 4 && got.cursor == 49 &&
               got.drafts == std::vector<int>({501, 502, 503, 504}),
               form == CopyDraftForm::Hierarchical
                   ? "hierarchical selects later 12-match over first 8-match"
                   : "anchored selects later 12-match over first 8-match");
    }

    std::vector<int> history(100);
    for (size_t i = 0; i < history.size(); ++i) history[i] = 100 + static_cast<int>(i * 7);
    const int cur = 999;
    const int tok0 = history[history.size() - 2];
    const int tok1 = history.back();
    const auto tail = history;
    place_segment(history, 40, segment_for_len(tail, cur, tok0, tok1, 12,
                                                CopyDraftForm::Hierarchical));
    place_segment(history, 80, segment_for_len(tail, cur, tok0, tok1, 8,
                                                CopyDraftForm::Hierarchical));
    for (int d = 0; d < 6; ++d) history[41 + d] = 601 + d;
    for (int d = 0; d < 2; ++d) history[81 + d] = 401 + d;
    compare_with_reference({}, 77, history, cur, tok0, tok1, 6,
                           true, true, 3, CopyDraftForm::Hierarchical,
                           "differential early-stop committed history");
    const Result got = run_match({}, 77, history, cur, tok0, tok1, 6,
                                 true, true, 3, CopyDraftForm::Hierarchical);
    expect(got.match_len == 12 && got.k == 6 && got.cursor == 77 &&
           got.drafts == std::vector<int>({601, 602, 603, 604, 605, 606}),
           "committed scan selects older 12-match over recent first 8-match");
}

void test_length_and_class_boundaries() {
    for (CopyDraftForm form : {CopyDraftForm::Hierarchical, CopyDraftForm::Anchored}) {
        for (int len = 3; len <= 14; ++len) {
            std::vector<int> history(40);
            for (size_t i = 0; i < history.size(); ++i) history[i] = 100 + static_cast<int>(i * 7);
            const int cur = 999;
            const int tok0 = history[history.size() - 2];
            const int tok1 = history.back();
            std::vector<int> prediction(50, -1);
            place_segment(prediction, 20, segment_for_len(history, cur, tok0, tok1, len, form));
            for (int d = 0; d < 6; ++d) prediction[21 + d] = 1000 + d;
            const Result got = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                                         true, true, 3, form);
            expect(got.match_len == std::min(len, 12) && got.k == 6,
                   form == CopyDraftForm::Hierarchical
                       ? "hierarchical match-length boundary"
                       : "anchored match-length boundary");
            compare_with_reference(prediction, 0, history, cur, tok0, tok1, 6,
                                   true, true, 3, form, "boundary differential");
        }

        std::vector<int> history(40);
        for (size_t i = 0; i < history.size(); ++i) history[i] = 100 + static_cast<int>(i * 7);
        const int cur = 999;
        const int tok0 = history[history.size() - 2];
        const int tok1 = history.back();
        for (int len : {3, 4, 5, 6}) {
            std::vector<int> prediction(22, -1);
            place_segment(prediction, 20, segment_for_len(history, cur, tok0, tok1, len, form));
            prediction[21] = 1234;
            const Result short_only = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                                                true, false, 3, form);
            expect(short_only.k == (len == 3 ? 1 : 0), "short/long class gate");
            const Result long_only = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                                               false, true, 3, form);
            expect(long_only.k == (len >= 4 ? 1 : 0), "long/short class gate");
            if (form == CopyDraftForm::Hierarchical) {
                const Result below_min = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                                                   true, true, 6, form);
                expect(below_min.k == (len >= 6 ? 1 : 0), "minimum match-length gate");
            }
        }

        std::vector<int> prediction(22, -1);
        place_segment(prediction, 20, segment_for_len(history, cur, tok0, tok1, 8, form));
        prediction[21] = 4321;
        const Result one_left = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                                          true, true, 3, form);
        expect(one_left.k == 1 && one_left.match_len == 8 && one_left.cursor == 19 &&
               one_left.drafts == std::vector<int>({4321}),
               "final one-continuation candidate retains match length and absolute cursor");
        const Result zero_k = run_match(prediction, 0, history, cur, tok0, tok1, 0,
                                        true, true, 3, form);
        expect(zero_k.k == 0 && zero_k.match_len == 0 && zero_k.cursor == 0,
               "zero K fails closed without cursor movement");
    }
}

void test_minimum_committed_history() {
    for (CopyDraftForm form : {CopyDraftForm::Hierarchical, CopyDraftForm::Anchored}) {
        const std::vector<int> history = {10, 11, 10, 11};
        const int tok0 = form == CopyDraftForm::Anchored ? 11 : 0;
        const int tok1 = form == CopyDraftForm::Anchored ? 10 : 0;
        compare_with_reference({}, 0, history, 10, tok0, tok1, 6,
                               true, true, 3, form, "four-token committed history differential");
        const Result got = run_match({}, 0, history, 10, tok0, tok1, 6,
                                     true, true, 3, form);
        expect(got.k == 1 && got.match_len == 3 && got.cursor == 0 &&
               got.drafts == std::vector<int>({11}),
               "four committed tokens allow a three-match and one continuation");
    }
}

void test_ties_and_cursor_wrap() {
    for (CopyDraftForm form : {CopyDraftForm::Hierarchical, CopyDraftForm::Anchored}) {
        std::vector<int> base(96);
        for (size_t i = 0; i < base.size(); ++i) base[i] = 100 + static_cast<int>(i * 7);
        const int cur = 999;
        const int tok0 = base[base.size() - 2];
        const int tok1 = base.back();
        auto segment = [&](int len) {
            return segment_for_len(base, cur, tok0, tok1, len, form);
        };

        std::vector<int> prediction(80, -1);
        std::vector<int> history = base;
        place_segment(prediction, 20, segment(8));
        place_segment(history, 60, segment(12));
        for (int d = 0; d < 6; ++d) {
            prediction[21 + d] = 1000 + d;
            history[61 + d] = 2000 + d;
        }
        Result got = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                               true, true, 3, form);
        expect(got.match_len == 12 && got.k == 6 && got.cursor == 0 &&
               got.drafts == std::vector<int>({2000, 2001, 2002, 2003, 2004, 2005}),
               "longer committed match beats shorter prediction match");

        prediction.assign(80, -1);
        history = base;
        place_segment(prediction, 20, segment(8));
        place_segment(history, 60, segment(8));
        for (int d = 0; d < 6; ++d) {
            prediction[21 + d] = 1000 + d;
            history[61 + d] = 2000 + d;
        }
        got = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                        true, true, 3, form);
        expect(got.match_len == 8 && got.k == 6 && got.cursor == 19 &&
               got.drafts == std::vector<int>({1000, 1001, 1002, 1003, 1004, 1005}),
               "equal-length prediction match has cross-source priority");

        prediction.assign(80, -1);
        history = base;
        place_segment(prediction, 20, segment(8));
        place_segment(prediction, 50, segment(8));
        for (int d = 0; d < 6; ++d) {
            prediction[21 + d] = 1000 + d;
            prediction[51 + d] = 3000 + d;
        }
        got = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                        true, true, 3, form);
        expect(got.match_len == 8 && got.k == 6 && got.cursor == 49 &&
               got.drafts == std::vector<int>({3000, 3001, 3002, 3003, 3004, 3005}),
               "later equal-length prediction match wins recency tie");

        prediction.clear();
        history = base;
        place_segment(history, 30, segment(8));
        place_segment(history, 70, segment(8));
        for (int d = 0; d < 6; ++d) {
            history[31 + d] = 2000 + d;
            history[71 + d] = 4000 + d;
        }
        got = run_match(prediction, 77, history, cur, tok0, tok1, 6,
                        true, true, 3, form);
        expect(got.match_len == 8 && got.k == 6 && got.cursor == 77 &&
               got.drafts == std::vector<int>({4000, 4001, 4002, 4003, 4004, 4005}),
               "later equal-length committed match wins recency tie");

        prediction.assign(80, -1);
        history = base;
        place_segment(prediction, 10, segment(8));
        for (int d = 0; d < 6; ++d) prediction[11 + d] = 6000 + d;
        got = run_match(prediction, 40, history, cur, tok0, tok1, 6,
                        true, true, 3, form);
        expect(got.match_len == 8 && got.k == 6 && got.cursor == 9 &&
               got.drafts == std::vector<int>({6000, 6001, 6002, 6003, 6004, 6005}),
               "cursor wrap retains absolute index and continuation");

        prediction.assign(23, -1);
        place_segment(prediction, 22, segment(3));
        got = run_match(prediction, 7, history, cur, tok0, tok1, 6,
                        true, true, 3, form);
        expect(got.k == 0 && got.match_len == 0 && got.cursor == 7,
               "zero-continuation prediction match fails closed without cursor movement");

        prediction.assign(80, -1);
        place_segment(prediction, 20, segment(8));
        place_segment(prediction, 79, segment(12)); // terminal candidate start 77 has no continuation
        for (int d = 0; d < 6; ++d) prediction[21 + d] = 1000 + d;
        got = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                        true, true, 3, form);
        expect(got.k == 6 && got.match_len == 8 && got.cursor == 19 &&
               got.drafts == std::vector<int>({1000, 1001, 1002, 1003, 1004, 1005}),
               "terminal zero-continuation match cannot suppress a valid shorter fallback");
    }
}

void test_prediction_scan_bound() {
    for (CopyDraftForm form : {CopyDraftForm::Hierarchical, CopyDraftForm::Anchored}) {
        std::vector<int> history(40);
        for (size_t i = 0; i < history.size(); ++i) history[i] = 100 + static_cast<int>(i * 7);
        const int cur = 999;
        const int tok0 = history[history.size() - 2];
        const int tok1 = history.back();
        auto segment = [&](int len) {
            return segment_for_len(history, cur, tok0, tok1, len, form);
        };

        constexpr size_t pn = nc::COPY_DRAFT_WINDOW_TOKENS + 20;
        constexpr size_t lo = 20;
        // This is a 32K token-position window, matching the committed-history bound.
        // Three match tokens plus one continuation leave 32,765 eligible starts: lo..pn-4.
        std::vector<int> prediction(pn, -1);
        place_segment(prediction, lo + 1, segment(12)); // candidate start lo-1
        for (int d = 0; d < 6; ++d) prediction[lo + 2 + d] = 7000 + d;
        Result got;
        for (size_t cursor : {size_t{0}, lo + 5, pn + 5}) {
            got = run_match(prediction, cursor, history, cur, tok0, tok1, 6,
                            true, true, 3, form);
            expect(got.k == 0 && got.match_len == 0 && got.cursor == cursor,
                   "candidate at lo-1 stays excluded for below, inside, and above cursors");
        }

        prediction.assign(pn, -1);
        place_segment(prediction, lo + 2, segment(8)); // candidate start lo
        for (int d = 0; d < 6; ++d) prediction[lo + 3 + d] = 9000 + d;
        for (size_t cursor : {size_t{0}, lo + 5, pn + 5}) {
            got = run_match(prediction, cursor, history, cur, tok0, tok1, 6,
                            true, true, 3, form);
            expect(got.match_len == 8 && got.k == 6 && got.cursor == lo + 1 &&
                   got.drafts == std::vector<int>({9000, 9001, 9002, 9003, 9004, 9005}),
                   "candidate at lo is found below, inside, and above the cursor window");
        }

        constexpr size_t million = 1048576;
        prediction.assign(million, -1);
        place_segment(prediction, 100, segment(12));
        for (int d = 0; d < 6; ++d) prediction[101 + d] = 7000 + d;
        constexpr size_t recent_end = million - 10000;
        place_segment(prediction, recent_end, segment(8));
        for (int d = 0; d < 6; ++d) prediction[recent_end + 1 + d] = 8000 + d;
        got = run_match(prediction, 0, history, cur, tok0, tok1, 6,
                        true, true, 3, form);
        expect(got.match_len == 8 && got.k == 6 && got.cursor == recent_end - 1 &&
               got.drafts == std::vector<int>({8000, 8001, 8002, 8003, 8004, 8005}),
               "1M prediction IDs exclude older matches outside the 32K window");
    }
}

void test_random_and_long_history() {
    std::mt19937 rng(0x51a7c0de);
    for (CopyDraftForm form : {CopyDraftForm::Hierarchical, CopyDraftForm::Anchored}) {
        for (int trial = 0; trial < 300; ++trial) {
            const size_t n = 2 + rng() % 80;
            std::vector<int> history(n);
            for (auto& token : history) token = static_cast<int>(rng() % 8);
            const int cur = static_cast<int>(rng() % 8);
            const int tok0 = history[n - 2];
            const int tok1 = history[n - 1];
            const size_t pn = rng() % 50;
            std::vector<int> prediction(pn);
            for (auto& token : prediction) token = static_cast<int>(rng() % 8);
            size_t cursor = rng() % (pn + 1);
            if (trial % 17 == 0) cursor = pn + 5;
            if (trial % 31 == 0) cursor = std::numeric_limits<size_t>::max();
            const int max_k = static_cast<int>(rng() % 8) - 1;
            const bool allow_short = (rng() & 1) != 0;
            const bool allow_long = (rng() & 1) != 0;
            const int min_len = form == CopyDraftForm::Hierarchical ? 3 + static_cast<int>(rng() % 5) : 3;
            compare_with_reference(prediction, cursor, history, cur, tok0, tok1, max_k,
                                   allow_short, allow_long, min_len, form,
                                   "random brute-force differential");
        }

        std::vector<int> history(33000);
        for (size_t i = 0; i < history.size(); ++i) history[i] = static_cast<int>((i * 37) % 251 + 1);
        compare_with_reference({}, 19, history, 7, history[history.size() - 2], history.back(), 6,
                               true, true, 3, form, "history beyond 32K differential");
    }

    constexpr size_t million = 1048576;
    std::vector<int> history(million);
    for (size_t i = 0; i < million; ++i) history[i] = static_cast<int>((i * 37) % 251 + 1);
    const int cur = 999;
    const int tok0 = history[million - 2];
    const int tok1 = history[million - 1];
    const auto tail = history;
    constexpr size_t end = million - 10000;
    place_segment(history, end, segment_for_len(tail, cur, tok0, tok1, 12,
                                                 CopyDraftForm::Hierarchical));
    std::vector<int> expected;
    for (int d = 0; d < 6; ++d) expected.push_back(history[end + 1 + d]);
    const Result got = run_match({}, 123, history, cur, tok0, tok1, 6,
                                 true, true, 3, CopyDraftForm::Hierarchical);
    expect(got.k == 6 && got.match_len == 12 && got.cursor == 123 && got.drafts == expected,
           "1M-token history retains bounded longest-match behavior");
}

void test_hybrid_cooldown_accounting() {
    for (bool legacy : {false, true}) {
        for (int match_len : {3, 4}) {
            const bool use_long = nc::hybrid_copy_uses_long_cooldown(match_len, legacy);
            int short_misses = 1;
            int long_misses = 1;
            int short_cooldown = 0;
            int long_cooldown = 0;
            auto selected_misses = [&]() -> int& { return use_long ? long_misses : short_misses; };
            auto unselected_misses = [&]() -> int& { return use_long ? short_misses : long_misses; };
            auto selected_cooldown = [&]() -> int& { return use_long ? long_cooldown : short_cooldown; };
            auto unselected_cooldown = [&]() -> int& { return use_long ? short_cooldown : long_cooldown; };
            auto record = [&](bool copy_accepted) {
                nc::copy_cooldown_record(selected_misses(), selected_cooldown(),
                                         copy_accepted, use_long, legacy);
            };
            auto record_result = [&](int accepted, int gpu_drafted, int copy_k, bool copy_accepted) {
                if (nc::hybrid_copy_result_ready(accepted, gpu_drafted, copy_k)) {
                    record(copy_accepted);
                }
            };

            record_result(1, 2, 1, false); // MTP prefix rejected before copy
            record_result(2, 2, 0, false); // no copy tokens proposed
            expect(selected_misses() == 1 && unselected_misses() == 1 &&
                   selected_cooldown() == 0 && unselected_cooldown() == 0,
                   "hybrid guard leaves state unchanged without a copy result");

            record_result(3, 2, 1, true);
            expect(selected_misses() == 0 && unselected_misses() == 1 &&
                   selected_cooldown() == 0 && unselected_cooldown() == 0,
                   "hybrid acceptance resets only the selected streak and preserves the other");

            record_result(2, 2, 1, false);
            record_result(2, 2, 1, false);
            const int want_cooldown = legacy ? 3 : 1;
            expect(selected_misses() == 0 && unselected_misses() == 1 &&
                   selected_cooldown() == want_cooldown && unselected_cooldown() == 0,
                   "two hybrid misses update only the selected default/legacy cooldown state");
        }
    }
}

void test_cooldown_and_kill_switch() {
    expect(!nc::copy_draft_legacy_enabled(nullptr), "copy legacy unset defaults to new path");
    expect(!nc::copy_draft_legacy_enabled(""), "copy legacy empty defaults to new path");
    expect(!nc::copy_draft_legacy_enabled("0"), "copy legacy zero defaults to new path");
    expect(!nc::copy_draft_legacy_enabled("invalid"), "copy legacy invalid defaults to new path");
    expect(nc::copy_draft_legacy_enabled("1"), "copy legacy one selects fallback");
    expect(nc::copy_draft_legacy_enabled("-1"), "copy legacy nonzero selects fallback");

    int misses = 0;
    int cooldown = 0;
    nc::copy_cooldown_record(misses, cooldown, false, false, false);
    expect(misses == 1 && cooldown == 0, "first short miss does not cool down");
    nc::copy_cooldown_record(misses, cooldown, false, false, false);
    expect(misses == 0 && cooldown == 1, "second short miss uses one-step cooldown");
    const int planned = cooldown;
    const int current = nc::copy_cooldown_tick(planned);
    expect(nc::copy_cooldown_for_anchored(planned, current, false) == 1,
           "default anchored admission uses the pre-decrement one-step cooldown");
    expect(nc::copy_cooldown_for_anchored(planned, current, true) == 0,
           "legacy anchored admission retains post-decrement ordering");
    expect(nc::copy_cooldown_for_anchored(current, nc::copy_cooldown_tick(current), false) == 0,
           "default one-step cooldown expires before the following opportunity");
    cooldown = current;
    expect(cooldown == 0, "one-step cooldown expires after one tick");
    expect(nc::copy_cooldown_tick(0) == 0, "cooldown tick never underflows");
    int default_long_misses = 0;
    int default_long_cooldown = 0;
    nc::copy_cooldown_record(default_long_misses, default_long_cooldown, false, true, false);
    nc::copy_cooldown_record(default_long_misses, default_long_cooldown, false, true, false);
    expect(default_long_cooldown == 1 &&
           nc::copy_cooldown_tick_non_hierarchical_long(default_long_cooldown, false) == 0,
           "default non-hierarchical long cooldown expires after one tick");
    expect(nc::copy_cooldown_tick_non_hierarchical_long(3, true) == 3,
           "legacy non-hierarchical long cooldown preserves main's stuck state");
    expect(!nc::hybrid_copy_uses_long_cooldown(3, false) &&
           nc::hybrid_copy_uses_long_cooldown(4, false),
           "default hybrid misses select short/long state by match class");
    expect(nc::hybrid_copy_uses_long_cooldown(3, true) &&
           nc::hybrid_copy_uses_long_cooldown(4, true),
           "legacy hybrid accounting retains the original long-cooldown state");
    nc::copy_cooldown_record(misses, cooldown, false, true, false);
    nc::copy_cooldown_record(misses, cooldown, true, true, false);
    expect(misses == 0 && cooldown == 0, "accept resets miss streak without new cooldown");

    int long_misses = 0;
    int long_cooldown = 0;
    nc::copy_cooldown_record(long_misses, long_cooldown, false, true, true);
    nc::copy_cooldown_record(long_misses, long_cooldown, false, true, true);
    expect(long_cooldown == 3, "legacy long fallback restores three steps");
    for (int want : {2, 1, 0}) {
        long_cooldown = nc::copy_cooldown_tick(long_cooldown);
        expect(long_cooldown == want, "legacy long cooldown transition");
    }
    int short_misses = 0;
    int short_cooldown = 0;
    nc::copy_cooldown_record(short_misses, short_cooldown, false, false, true);
    nc::copy_cooldown_record(short_misses, short_cooldown, false, false, true);
    expect(short_cooldown == 4, "legacy short fallback restores four steps");
    for (int want : {3, 2, 1, 0}) {
        short_cooldown = nc::copy_cooldown_tick(short_cooldown);
        expect(short_cooldown == want, "legacy short cooldown transition");
    }
}

} // namespace

int main() {
    test_early_stop_regression();
    test_length_and_class_boundaries();
    test_minimum_committed_history();
    test_ties_and_cursor_wrap();
    test_prediction_scan_bound();
    test_random_and_long_history();
    test_hybrid_cooldown_accounting();
    test_cooldown_and_kill_switch();
    if (failures != 0) {
        std::printf("test_copy_draft_longest: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_copy_draft_longest: all checks passed\n");
    return 0;
}
