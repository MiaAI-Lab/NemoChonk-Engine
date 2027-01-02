#pragma once

#include <cstddef>
#include <limits>
#include <vector>

namespace nc {

// Shortest-uncached-tokens priority admission with bounded FIFO anti-starvation
// (inspired by benoitc/mistral5flash Patch 0043).
// When enabled, scans up to `max_scan` queued requests and admits the one with the
// fewest uncached tokens (short interactive turns or warm cached continuations) for
// up to `credit_max` consecutive jumps before forcing FIFO head (index 0).
struct PendingCandidate {
    size_t queue_index = 0;
    int uncached_tokens = 0;
    bool eligible = true;
};

struct PrefillLatencyPolicy {
    int credit_max = 3;
    int priority_left = 3;
    size_t max_scan = 8;

    size_t select_index(const std::vector<PendingCandidate>& cands, bool enabled) const {
        if (!enabled || cands.size() <= 1 || priority_left <= 0) {
            return 0;
        }
        const size_t limit = (cands.size() < max_scan) ? cands.size() : max_scan;
        size_t best_idx = 0;
        int best_rem = std::numeric_limits<int>::max();
        bool found_any = false;
        for (size_t i = 0; i < limit; ++i) {
            if (!cands[i].eligible) continue;
            if (!found_any || cands[i].uncached_tokens < best_rem) {
                best_rem = cands[i].uncached_tokens;
                best_idx = cands[i].queue_index;
                found_any = true;
            }
        }
        return found_any ? best_idx : 0;
    }

    void record_admitted(size_t picked_index, bool enabled) {
        if (!enabled) return;
        if (priority_left <= 0) {
            priority_left = credit_max;
        } else if (picked_index > 0) {
            --priority_left;
        }
    }
};

} // namespace nc
