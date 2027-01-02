#include "nc_prefill_latency.h"

#include <cassert>
#include <cstdio>
#include <vector>

static void test_disabled_is_strict_fifo() {
    nc::PrefillLatencyPolicy pol;
    std::vector<nc::PendingCandidate> q = {
        {0, 40000, true},
        {1, 100, true},
        {2, 50, true},
    };
    assert(pol.select_index(q, false) == 0);
    pol.record_admitted(0, false);
    assert(pol.priority_left == 3);
}

static void test_shortest_uncached_and_3_to_1_antistarvation() {
    nc::PrefillLatencyPolicy pol;
    // Queue: [40K bg, 500 cold, 180K cached (only 52 uncached!), 8 short, 8 short]
    std::vector<int> uncached = {40000, 500, 52, 8, 8};

    auto pick_and_remove = [&]() -> int {
        std::vector<nc::PendingCandidate> cands;
        for (size_t i = 0; i < uncached.size(); ++i) {
            cands.push_back({i, uncached[i], true});
        }
        size_t idx = pol.select_index(cands, true);
        int chosen = uncached[idx];
        uncached.erase(uncached.begin() + static_cast<std::ptrdiff_t>(idx));
        pol.record_admitted(idx, true);
        return chosen;
    };

    // 1st jump: 8-tok short beats 40K bg (priority_left: 3 -> 2)
    assert(pick_and_remove() == 8);
    assert(pol.priority_left == 2);
    // 2nd jump: second 8-tok short beats 40K bg (priority_left: 2 -> 1)
    assert(pick_and_remove() == 8);
    assert(pol.priority_left == 1);
    // 3rd jump: 180K cached continuation (52 uncached!) beats 500 cold & 40K bg (1 -> 0)
    assert(pick_and_remove() == 52);
    assert(pol.priority_left == 0);
    // 4th admission: anti-starvation forces FIFO head (40K bg!), resets credit -> 3
    assert(pick_and_remove() == 40000);
    assert(pol.priority_left == 3);
    // 5th admission: remaining 500-tok cold admitted cleanly
    assert(pick_and_remove() == 500);
}

static void test_ties_preserve_fifo_and_ineligible_skipped() {
    nc::PrefillLatencyPolicy pol;
    std::vector<nc::PendingCandidate> q = {
        {0, 1000, true},
        {1, 10, false},  // cancelled / ineligible
        {2, 200, true},
        {3, 200, true},  // tie with idx 2 -> idx 2 wins
    };
    assert(pol.select_index(q, true) == 2);
}

int main() {
    test_disabled_is_strict_fifo();
    test_shortest_uncached_and_3_to_1_antistarvation();
    test_ties_preserve_fifo_and_ineligible_skipped();
    std::printf("[PASS] test_prefill_latency: all assertions passed.\n");
    return 0;
}
