// Standalone CPU coverage for TensorFold-compatible live health rate windows.
#undef NDEBUG
#include "nc_live_rates.h"
#include <cassert>
#include <cmath>
#include <sstream>
#include <string>

using nc::LiveRates;
using TimePoint = LiveRates::TimePoint;

static bool near(double actual, double expected) {
    return std::abs(actual - expected) < 1e-9;
}

static void test_decode_uses_a_rolling_two_second_window() {
    LiveRates rates;
    const TimePoint start{};
    assert(near(rates.snapshot(start).decode_tokens_per_second, 0.0));

    rates.note_decode(20, start);
    rates.note_decode(40, start + std::chrono::milliseconds(500));
    assert(near(rates.snapshot(start + std::chrono::milliseconds(500)).decode_tokens_per_second, 30.0));

    rates.note_decode(0, start + std::chrono::milliseconds(750));
    assert(near(rates.snapshot(start + std::chrono::milliseconds(750)).decode_tokens_per_second, 30.0));

    const auto later = start + std::chrono::milliseconds(2001);
    assert(near(rates.snapshot(later).decode_tokens_per_second, 20.0));
    assert(near(rates.snapshot(start + std::chrono::milliseconds(2501)).decode_tokens_per_second, 0.0));
}

static void test_prefill_uses_uncached_tokens_and_expires() {
    LiveRates rates;
    const TimePoint start{};
    rates.note_prefill(1000, 250, 100.0, start);
    assert(near(rates.snapshot(start).prefill_tokens_per_second, 7500.0));
    assert(near(rates.snapshot(start + std::chrono::seconds(2)).prefill_tokens_per_second, 7500.0));
    assert(near(rates.snapshot(start + std::chrono::milliseconds(2001)).prefill_tokens_per_second, 0.0));

    rates.note_prefill(1000, 1000, 100.0, start + std::chrono::seconds(3));
    assert(near(rates.snapshot(start + std::chrono::seconds(3)).prefill_tokens_per_second, 0.0));

    rates.note_prefill(1000, 0, 0.0, start + std::chrono::seconds(4));
    assert(near(rates.snapshot(start + std::chrono::seconds(4)).prefill_tokens_per_second, 0.0));
}

static void test_latest_prefill_replaces_the_previous_rate() {
    LiveRates rates;
    const TimePoint start{};
    rates.note_prefill(1000, 0, 100.0, start);
    rates.note_prefill(200, 0, 100.0, start + std::chrono::milliseconds(500));
    assert(near(rates.snapshot(start + std::chrono::milliseconds(500)).prefill_tokens_per_second, 2000.0));
    assert(near(rates.snapshot(start + std::chrono::milliseconds(2001)).prefill_tokens_per_second, 2000.0));
    assert(near(rates.snapshot(start + std::chrono::milliseconds(2501)).prefill_tokens_per_second, 0.0));
}

static void test_ipc_preserves_large_rate_precision() {
    std::ostringstream out;
    LiveRates::write_json(out, 72.25, 1234567.89);
    const std::string json = out.str();
    assert(json.find("72.25") != std::string::npos);
    assert(json.find("1234567.89") != std::string::npos);
    assert(json.find("1.23457e+06") == std::string::npos);
}

int main() {
    test_decode_uses_a_rolling_two_second_window();
    test_prefill_uses_uncached_tokens_and_expires();
    test_latest_prefill_replaces_the_previous_rate();
    test_ipc_preserves_large_rate_precision();
}
