#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <vector>

namespace nc {

// Finds reasoning that goes round in circles. Fed every reasoning token; it remembers every 8-token piece written so far
// in this think block and fires once 97% of the last `window` tokens only end pieces that were already there. The order
// does not matter, so a few phrases shuffled again and again are found as well as one passage repeated word for word.
class LoopGuard {
    static constexpr int PIECE = 8;
    std::unordered_set<uint64_t> seen_;
    std::vector<char> old_;
    int last_[PIECE] = {};
    int window_ = 0;
    int repeated_ = 0;
    long n_ = 0;

public:
    void init(int window) {
        window_ = window > 0 ? std::max(64, window) : 0;
        reset();
    }
    void reset() {
        seen_.clear();
        old_.assign(static_cast<size_t>(window_), 0);
        repeated_ = 0;
        n_ = 0;
    }
    // How many of the last `window` tokens repeat earlier reasoning, once that is 97% of them; else 0.
    int feed(int tok) {
        if (window_ <= 0) return 0;
        last_[n_ % PIECE] = tok;
        ++n_;
        bool old = false;
        if (n_ >= PIECE) {
            uint64_t h = 1469598103934665603ull;
            for (int i = 0; i < PIECE; ++i) {
                h = (h ^ static_cast<uint32_t>(last_[(n_ + i) % PIECE])) * 1099511628211ull;
                h ^= h >> 29;
            }
            old = !seen_.insert(h).second;
        }
        char& slot = old_[static_cast<size_t>(n_ % window_)];
        repeated_ += static_cast<int>(old) - slot;
        slot = old;
        return n_ >= window_ && repeated_ * 100L >= window_ * 97L ? repeated_ : 0;
    }
};

// A reply's thinking budget. The session feeds it every token it emits; it counts the tokens inside [THINK] ...
// [/THINK] and says when [/THINK] has to be the next token: at the budget, or (NC_LOOP_GUARD_TOKENS > 0) when the
// reasoning repeats itself. Without either, or without the marker ids, it never does.
class ThinkBudget {
    int budget_ = 0;
    int open_ = -1;
    int close_ = -1;
    int spent_ = 0;
    bool inside_ = false;
    bool reached_ = false;
    LoopGuard loop_;

public:
    // `inside`: the prompt ends inside an open think block (a continued reply).
    void init(int budget, int open_id, int close_id, bool inside) {
        budget_ = std::max(0, budget);
        open_ = open_id;
        close_ = close_id;
        inside_ = inside;
        static const int window = []() { const char* e = std::getenv("NC_LOOP_GUARD_TOKENS"); return e ? std::atoi(e) : 0; }();
        loop_.init(window);
    }

    int open_id() const { return open_; }
    int close_id() const { return close_; }

    // True when `tok` is the reasoning token that reaches the budget and the reply has room for one more token
    // (`generated` counts `tok`). The caller then makes [/THINK] the next token. A reply with no room ends at
    // max_tokens anyway. The budget closes the reasoning once, as the server's resume did before.
    bool reached(int tok, int generated, int max_tokens) {
        if (open_ < 0 || close_ < 0) return false;
        if (tok == open_) {
            inside_ = true;
            loop_.reset();
            return false;
        }
        if (tok == close_) {
            inside_ = false;
            return false;
        }
        if (!inside_ || reached_) return false;
        ++spent_;
        const int repeated = loop_.feed(tok);
        if (repeated > 0) {
            std::printf("[loop guard] %d recent reasoning tokens repeat earlier ones, after %d reasoning tokens: closing it\n", repeated, spent_);
            std::fflush(stdout);
        }
        if (repeated <= 0 && (budget_ <= 0 || spent_ < budget_)) return false;
        reached_ = true;
        return generated + 1 < max_tokens;
    }
};

} // namespace nc
