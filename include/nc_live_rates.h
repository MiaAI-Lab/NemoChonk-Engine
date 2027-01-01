#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <iosfwd>
#include <mutex>

namespace nc {

// TensorFold-compatible health rates: decode is aggregate tokens over the last
// two seconds; prefill is the latest uncached prompt rate held for two seconds.
class LiveRates {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    struct Snapshot {
        double decode_tokens_per_second = 0.0;
        double prefill_tokens_per_second = 0.0;
    };

    void note_decode(uint64_t tokens, TimePoint now) {
        if (tokens == 0) return;
        std::lock_guard<std::mutex> lock(mu_);
        prune_decode(now);
        decode_marks_.push_back({now, tokens});
    }

    void note_prefill(uint64_t prompt_tokens, uint64_t cached_tokens,
                      double elapsed_ms, TimePoint now) {
        std::lock_guard<std::mutex> lock(mu_);
        const uint64_t computed = prompt_tokens > cached_tokens
            ? prompt_tokens - cached_tokens : 0;
        prefill_rate_ = computed > 0 && elapsed_ms > 0.0
            ? static_cast<double>(computed) * 1000.0 / elapsed_ms : 0.0;
        prefill_at_ = now;
        has_prefill_ = true;
    }

    static void write_json(std::ostream& out, double decode, double prefill);

    Snapshot snapshot(TimePoint now) const {
        std::lock_guard<std::mutex> lock(mu_);
        uint64_t tokens = 0;
        for (const auto& mark : decode_marks_) {
            if (now >= mark.at && now - mark.at <= window_) tokens += mark.tokens;
        }
        const double prefill = has_prefill_ && now >= prefill_at_ &&
            now - prefill_at_ <= window_ ? prefill_rate_ : 0.0;
        return {static_cast<double>(tokens) / window_seconds_, prefill};
    }

private:
    static constexpr auto window_ = std::chrono::seconds(2);
    static constexpr double window_seconds_ = 2.0;

    struct DecodeMark {
        TimePoint at;
        uint64_t tokens;
    };

    void prune_decode(TimePoint now) {
        while (!decode_marks_.empty() &&
               (now < decode_marks_.front().at || now - decode_marks_.front().at > window_)) {
            decode_marks_.pop_front();
        }
    }

    mutable std::mutex mu_;
    std::deque<DecodeMark> decode_marks_;
    double prefill_rate_ = 0.0;
    TimePoint prefill_at_{};
    bool has_prefill_ = false;
};

} // namespace nc
