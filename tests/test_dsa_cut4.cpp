// Host test of the long-context search cut in four (include/nc_dsa_cut4.h): the planner's cost and the settings.

#include "nc_dsa_cut4.h"
#include "nc_fused_multi.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failed = 0;

void expect(const char* what, bool ok) {
    if (ok) return;
    std::printf("FAIL %s\n", what);
    ++failed;
}

// The cost as allocate_multi_stream_depths_v3 calculated it before the cut (#74), operation by operation.
double cost_before(const std::vector<int>& cur_pos, bool is_spark) {
    double long_ctx_k = 0.0;
    for (int p : cur_pos) {
        if (p > 2048) long_ctx_k += static_cast<double>(p - 2048) * 1e-3;
    }
    return long_ctx_k * (is_spark ? 0.008 : 0.001);
}

double cost(const std::vector<int>& cur_pos, bool is_spark, const nc::DsaCut4Cfg& cfg) {
    return nc::dsa_ctx_cost_ms(static_cast<int>(cur_pos.size()), [&](int b) { return cur_pos[static_cast<size_t>(b)]; },
                               is_spark, cfg);
}

bool near(double a, double b) { return std::fabs(a - b) <= 1e-12 * std::fmax(1.0, std::fabs(b)); }

void test_plan() {
    const nc::DsaCut4Cfg off;
    nc::DsaCut4Cfg on;
    on.on = true;
    const std::vector<std::vector<int>> cases = {
        {}, {0}, {2048}, {2049}, {500000}, {1048575}, {100, 3000, 32766, 32767, 32768, 131072, 500000, 777777},
        {500000, 500000, 500000, 500000, 500000, 500000, 500000, 500000}};
    for (const auto& c : cases) {
        for (bool spark : {true, false}) {
            expect("off: today's cost to the last bit", cost(c, spark, off) == cost_before(c, spark));
        }
    }
    // 1,000 tokens beyond 2,048 cost 0.008 ms, a quarter of it when the conversation is cut.
    expect("off 502048", near(cost({502048}, true, off), 4.0));
    expect("on 502048", near(cost({502048}, true, on), 1.0));
    expect("on, other GPU", near(cost({502048}, false, on), 0.125));
    // The next token makes the length 32,767 (not cut) and 32,768 (cut).
    expect("on, below the limit", near(cost({32766}, true, on), (32766 - 2048) * 8e-6));
    expect("on, at the limit", near(cost({32767}, true, on), (32767 - 2048) * 2e-6));
    expect("on, short and long together",
           near(cost({1000, 10000, 100000}, true, on), (10000 - 2048) * 8e-6 + (100000 - 2048) * 2e-6));
    on.min_l = 131072;
    expect("on, limit 131072", near(cost({100000, 200000}, true, on), (100000 - 2048) * 8e-6 + (200000 - 2048) * 2e-6));
}

void test_settings() {
    using nc::parse_dsa_cut4_env;
    expect("unset is off", !parse_dsa_cut4_env(nullptr, nullptr).on);
    expect("0 is off", !parse_dsa_cut4_env("0", "8192").on);
    expect("1 is on", parse_dsa_cut4_env("1", nullptr).on);
    expect("limit default", parse_dsa_cut4_env("1", nullptr).min_l == 32768);
    expect("limit set", parse_dsa_cut4_env("1", "8192").min_l == 8192);
    expect("limit not a number", parse_dsa_cut4_env("1", "x").min_l == 32768);

    // Whether the exchange is recorded: arguments are world, wide search ready, long_ctx, conversations, rows of the
    // longest, rows in all, heads, topk.
    const nc::DsaCut4Cfg on = parse_dsa_cut4_env("1", nullptr);
    using nc::dsa_cut4_applies;
    expect("applies", dsa_cut4_applies(on, 4, true, true, 8, 4, 32, 8, 2048));
    expect("setting off", !dsa_cut4_applies(nc::DsaCut4Cfg{}, 4, true, true, 8, 4, 32, 8, 2048));
    expect("two boxes", !dsa_cut4_applies(on, 2, true, true, 8, 4, 32, 8, 2048));
    expect("NC_DECODE_DSA_WIDE=0", !dsa_cut4_applies(on, 4, false, true, 8, 4, 32, 8, 2048));
    expect("no search", !dsa_cut4_applies(on, 4, true, false, 8, 4, 32, 8, 2048));
    expect("more than 8 rows", !dsa_cut4_applies(on, 4, true, true, 1, 9, 9, 8, 2048));
    expect("more than 32 rows", !dsa_cut4_applies(on, 4, true, true, 5, 7, 33, 8, 2048));
    expect("more than 32 rows, not given", !dsa_cut4_applies(on, 4, true, true, 5, 7, 0, 8, 2048));
    expect("other model", !dsa_cut4_applies(on, 4, true, true, 8, 4, 32, 4, 2048));
}

// The comparison at start-up.
void test_start() {
    using nc::DsaCut4Start;
    using nc::dsa_cut4_start_error;
    auto has = [](const std::string& s, const char* part) { return s.find(part) != std::string::npos; };
    const DsaCut4Start off, on{1, 32768, 1};
    expect("start: off everywhere", dsa_cut4_start_error({off, off, off, off}).empty());
    expect("start: on everywhere", dsa_cut4_start_error({on, on, on, on}).empty());
    expect("start: other values are free while it is off everywhere",
           dsa_cut4_start_error({off, DsaCut4Start{0, 8192, 1}, DsaCut4Start{0, 32768, 0}, off}).empty());
    for (size_t r = 0; r < 4; ++r) { // also when rank 0 is the odd one
        const std::string who = r == 0 ? "on rank 1 and" : "on rank " + std::to_string(r) + " and";
        std::vector<DsaCut4Start> all(4, on);
        all[r].on = 0;
        std::string e = dsa_cut4_start_error(all);
        expect("start: setting differs", has(e, "NC_DECODE_DSA_CUT4 is") && has(e, who.c_str()) && !has(e, "MIN_L") && !has(e, "WIDE"));
        all.assign(4, off);
        all[r].on = 1;
        expect("start: on for one rank only", has(dsa_cut4_start_error(all), "NC_DECODE_DSA_CUT4 is"));
        all.assign(4, on);
        all[r].min_l = 8192;
        e = dsa_cut4_start_error(all);
        expect("start: limit differs", has(e, "NC_DECODE_DSA_CUT4_MIN_L is") && has(e, who.c_str()) && !has(e, "WIDE"));
        all.assign(4, on);
        all[r].wide = 0;
        e = dsa_cut4_start_error(all);
        expect("start: wide differs", has(e, "NC_DECODE_DSA_WIDE is") && has(e, who.c_str()) && !has(e, "CUT4"));
    }
    expect("start: the text", dsa_cut4_start_error({on, on, DsaCut4Start{1, 8192, 1}, on}) ==
                                  "NC_DECODE_DSA_CUT4_MIN_L is 8192 on rank 2 and 32768 on rank 0");
}

// The four parts of a row are disjoint, in order, and end at the row's own limit start_pos + t + 1.
void test_parts() {
    for (int len : {8185, 8192, 8193, 8224, 32768, 32769, 100001, 1048576}) {
        for (int rows = 1; rows <= 8; ++rows) {
            const int start = len - rows;
            for (int t = 0; t < rows; ++t) {
                int next = 0;
                for (int r = 0; r < 4; ++r) {
                    const nc::DsaCut4Part part{r, 8000};
                    const nc::DsaCut4Range q = nc::dsa_cut4_row_tokens(part, start, rows, t, 2048);
                    expect("part starts where the last one ended", q.beg == next);
                    next = q.end;
                }
                expect("last part ends at the row's limit", next == start + t + 1);
            }
        }
    }
    const nc::DsaCut4Range whole = nc::dsa_cut4_row_tokens(nc::DsaCut4Part{3, 32768}, 32760, 7, 2, 2048);
    expect("shorter than the limit: whole", whole.beg == 0 && whole.end == 32763);
}

} // namespace

int main() {
    test_plan();
    test_settings();
    test_start();
    test_parts();
    std::printf("%s cut4-plan\n", failed == 0 ? "[PASS]" : "[FAIL]");
    return failed == 0 ? 0 : 1;
}
