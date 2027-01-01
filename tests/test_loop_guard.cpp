// Host test: the reasoning loop guard (LoopGuard in nc_think_budget.h).
#include "nc_think_budget.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
static int first_hit(int window, int n, const std::function<int(int)>& tok) {
    nc::LoopGuard g; g.init(window);
    for (int i = 0; i < n; ++i) if (g.feed(tok(i))) return i + 1;
    return 0;
}
int main() {
    setenv("NC_LOOP_GUARD_TOKENS", "1024", 1);
    std::mt19937 rng(1); std::vector<int> rnd; for (int i = 0; i < 100000; ++i) rnd.push_back(static_cast<int>(rng() % 500));
    auto in = [](int v, int lo, int hi) { return v >= lo && v <= hi; };
    assert(first_hit(1024, 100000, [&](int i) { return rnd[i]; }) == 0);                            // ordinary text
    assert(in(first_hit(1024, 100000, [&](int i) { return i % 37; }), 1024, 1100));                 // a short loop
    assert(in(first_hit(1024, 100000, [&](int i) { return rnd[i % 400]; }), 1024, 1450));           // a passage of 400 tokens
    assert(in(first_hit(1024, 100000, [&](int i) { return i < 5000 ? rnd[i] : rnd[i % 100]; }), 5900, 6200));  // after 5,000 good tokens
    // six phrases of 6 tokens, shuffled: no fixed period, still a loop
    assert(in(first_hit(1024, 100000, [&](int i) { return 1000 + 10 * (rnd[i / 6] % 6) + i % 6; }), 1024, 5000));
    // a long list: 30 fixed tokens and 2 that change in every row (80% repeated) is not a loop
    assert(first_hit(1024, 100000, [&](int i) { return i % 32 < 2 ? 2000 + rnd[i] : i % 32; }) == 0);
    // the same passage read three times with new text in between is not a loop
    assert(first_hit(1024, 6000, [&](int i) { return i % 2000 < 800 ? rnd[i % 2000] : 600 + rnd[i]; }) == 0);
    assert(first_hit(0, 100000, [&](int i) { return i % 3; }) == 0);                                // off
    // inside a reply: closes once, only in the reasoning
    nc::ThinkBudget b; b.init(0, 34, 35, false); int closes = 0;
    b.reached(34, 1, 1 << 20);
    for (int i = 0; i < 5000; ++i) closes += b.reached(100 + i % 9, i + 2, 1 << 20);
    assert(closes == 1);
    nc::ThinkBudget c; c.init(0, 34, 35, false); closes = 0;
    for (int i = 0; i < 5000; ++i) closes += c.reached(100 + i % 9, i + 1, 1 << 20);                // answer text is never cut
    assert(closes == 0);
    // a thinking budget still closes at its own count, before the guard would
    nc::ThinkBudget d; d.init(300, 34, 35, false); int at = 0;
    d.reached(34, 1, 1 << 20);
    for (int i = 0; i < 5000; ++i) if (d.reached(100 + i % 9, i + 2, 1 << 20) && !at) at = i + 1;
    assert(at == 300);
    std::puts("loop guard ok");
}
