#include "nc_copy_draft.h"
#include "nc_fused_multi.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

// Original main's per-lane copy/GPU-list partition and k_max clamp. k_min only affected
// main's later forced-row accounting; it did not participate in this acceptance boolean.
// Main derived gpu_k_cap as 3/4, while this standalone host API also rejects caps outside
// its explicit 1..DRAFT_MAX_K domain before applying the original per-lane algorithm.
bool original_main_lane_contract_ok(int copy_k, int k_min, int k_max,
                                    bool in_gpu_list, int gpu_k_cap) {
    (void)k_min;
    if (gpu_k_cap < 1 || gpu_k_cap > nc::DRAFT_MAX_K) return false;
    if (copy_k < 0 || copy_k > nc::DRAFT_MAX_K) return false;
    if (copy_k > 0) {
        if (in_gpu_list) return false;
    } else {
        if (!in_gpu_list) return false;
        const int km = std::max(0, std::min(gpu_k_cap, k_max));
        if (km < 1) return false;
    }
    return true;
}

// Verbatim host reference for original main's full chosen-K function. In particular, this
// original contract has no k_max input, no static-K0 case, and no R/r_min/r_max <= 32 check.
bool original_main_chosen_contract_ok(int B, const int32_t* copy_total_k,
                                      const int32_t* chosen_total_k, int gpu_k_cap,
                                      int r_min, int r_max) {
    if (B < 2 || B > nc::FUSED_MULTI_MAX_B || !copy_total_k || !chosen_total_k ||
        gpu_k_cap < 1 || gpu_k_cap > nc::DRAFT_MAX_K || r_min < 1 || r_max < r_min) {
        return false;
    }
    int R = 0;
    for (int b = 0; b < B; ++b) {
        const int k = chosen_total_k[b];
        const int ck = copy_total_k[b];
        if (k < 1 || k > nc::DRAFT_MAX_K || ck < 0 || ck > nc::DRAFT_MAX_K) return false;
        if (ck > 0) {
            if (k != ck) return false;
        } else if (k > gpu_k_cap) {
            return false;
        }
        R += k + 1;
    }
    return R >= r_min && R <= r_max;
}

// Original main branch arithmetic, including its unconditional K4 term and its behavior for
// zero/negative m_gpu. This reference deliberately does not call the production helper.
int original_main_r_max_branch(int r_min, int m_gpu, int r_cap, bool allow_multi_k4) {
    return std::min({32, r_cap, r_min + 2 * m_gpu + (allow_multi_k4 ? 1 : 0)});
}

// Independent transcription of original main's cur_pos expression and floating-point operation
// order. The caller compares the resulting double bits, not a tolerance-based approximation.
template <typename PosAt>
double original_main_dsa_context_ms(int B, bool is_spark, PosAt pos_at) {
    double long_ctx_k = 0.0;
    for (int b = 0; b < B; ++b) {
        const auto cur_pos = pos_at(b);
        if (cur_pos > 2048) {
            long_ctx_k += static_cast<double>(cur_pos - 2048) * 1e-3;
        }
    }
    return long_ctx_k * (is_spark ? 0.008 : 0.001);
}

uint64_t double_bits(double value) {
    static_assert(sizeof(double) == sizeof(uint64_t), "test requires 64-bit double");
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

} // namespace

static_assert(nc::DRAFT_MAX_K + 1 == nc::TRUNK_MAX_ROWS, "trunk rows must fit max draft K + 1");
static_assert(nc::TRUNK_MAX_ROWS <= 32, "packed trunk row cap is 32");
static_assert(nc::FUSED_MULTI_MAX_B <= 8, "fused multi key packs B in 8 bits");

int main() {
    int failed = 0;
    auto expect = [&](const char* name, int got, int want) {
        if (got == want) return;
        std::printf("FAIL %s: got %d, want %d\n", name, got, want);
        ++failed;
    };
    auto expect_u64 = [&](const char* name, uint64_t got, uint64_t want) {
        if (got == want) return;
        std::printf("FAIL %s: got %llu, want %llu\n", name,
                    static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        ++failed;
    };
    using nc::long_copy_depth;
    //                                          limit lanes mtp k found match whole room
    expect("long",             long_copy_depth(7, 1, 3, 3, 7, 12, true, 100), 7);
    expect("shorter limit",    long_copy_depth(5, 1, 3, 3, 7, 12, true, 100), 5);
    expect("limit is clamped", long_copy_depth(99, 1, 3, 3, 99, 12, true, 100), 7);
    expect("off",              long_copy_depth(0, 1, 3, 3, 7, 12, true, 100), 3);
    expect("negative limit",   long_copy_depth(-1, 1, 3, 3, 7, 12, true, 100), 3);
    expect("two lanes",        long_copy_depth(7, 2, 3, 3, 7, 12, true, 100), 3);
    expect("lower --mtp",      long_copy_depth(7, 1, 2, 2, 7, 12, true, 100), 2);
    expect("not admitted",     long_copy_depth(7, 1, 3, 0, 7, 12, true, 100), 0);
    expect("cut by allocator", long_copy_depth(7, 1, 3, 2, 7, 12, true, 100), 2);
    expect("weak match",       long_copy_depth(7, 1, 3, 3, 7, 11, true, 100), 3);
    expect("last copy missed", long_copy_depth(7, 1, 3, 3, 7, 12, false, 100), 3);
    expect("few tokens left",  long_copy_depth(7, 1, 3, 3, 6, 12, true, 100), 3);
    expect("no room",          long_copy_depth(7, 1, 3, 3, 7, 12, true, 6), 3);
    expect("just enough room", long_copy_depth(7, 1, 3, 3, 7, 12, true, 7), 7);

    auto expect_bool = [&](const char* name, bool got, bool want) {
        expect(name, got ? 1 : 0, want ? 1 : 0);
    };

    // Copy cap policy: Flash+hierarchical copy allows K<=6 for every B (no old B<=2 gate).
    expect("copy cap flash hier B3", nc::copy_cap_max(true, true, 3, 6), 6);
    expect("copy cap flash hier B6", nc::copy_cap_max(true, true, 4, 6), 6);
    expect("copy cap env clamp low", nc::copy_cap_max(true, true, 3, 1), 3);
    expect("copy cap env clamp high", nc::copy_cap_max(true, true, 3, 99), 6);
    expect("copy cap no hier", nc::copy_cap_max(true, false, 3, 6), 3);
    expect("copy cap non-flash", nc::copy_cap_max(false, true, 3, 6), 3);

    // Deep copy promotion target: B=2..6, strong >=6-gram, K=4..6 within headroom.
    expect("deep promo B1", nc::deep_copy_promotion_target(1, 6, 6, 6), 0);
    expect("deep promo B7", nc::deep_copy_promotion_target(7, 6, 6, 6), 0);
    expect("deep promo weak", nc::deep_copy_promotion_target(3, 5, 6, 6), 0);
    expect("deep promo k3", nc::deep_copy_promotion_target(3, 8, 3, 6), 0);
    expect("deep promo kv3", nc::deep_copy_promotion_target(3, 8, 6, 3), 0);
    expect("deep promo B2 K6", nc::deep_copy_promotion_target(2, 8, 6, 6), 6);
    expect("deep promo B6 K4", nc::deep_copy_promotion_target(6, 6, 4, 6), 4);
    expect("deep promo headroom", nc::deep_copy_promotion_target(4, 8, 6, 5), 5);

    // r_cap default: 7B for B=2..3 (full copy headroom), min(32,5B) for B>=4; env override [2B,32].
    expect("rcap B2 default", nc::multi_r_cap(2, 0), 14);
    expect("rcap B3 default", nc::multi_r_cap(3, 0), 21);
    expect("rcap B4 default", nc::multi_r_cap(4, 0), 20);
    expect("rcap B6 default", nc::multi_r_cap(6, 0), 30);
    expect("rcap B8 default", nc::multi_r_cap(8, 0), 32);
    expect("rcap B2 env high", nc::multi_r_cap(2, 20), 20);
    expect("rcap B2 env cap32", nc::multi_r_cap(2, 99), 32);
    expect("rcap B3 env low", nc::multi_r_cap(3, 1), 6);
    expect("rcap B0", nc::multi_r_cap(0, 8), 0);

    // B2/B3 copy-heavy headroom: all-copy and 2-copy+GPU stay inside R<=32 and leave GPU K4 space.
    const int32_t copy2x6_all[8] = {6, 6, 0, 0, 0, 0, 0, 0};
    const int32_t copy1x6_mix[8] = {6, 0, 0, 0, 0, 0, 0, 0};
    expect("fused rmin B2 2copyK6", nc::fused_r_min(2, copy2x6_all, 0), 14);
    const int rmin_b2_mix = nc::fused_r_min(2, copy1x6_mix, 1);
    expect("rcap B2 mixed rmin", rmin_b2_mix, 9);
    expect("rcap B2 mixed rmax", nc::fused_r_max_branch(rmin_b2_mix, 1, nc::multi_r_cap(2, 0)), 12);
    const int32_t copy2x6_b3_mix[8] = {6, 6, 0, 0, 0, 0, 0, 0};
    const int rmin_b3_mix = nc::fused_r_min(3, copy2x6_b3_mix, 1);
    expect("rcap B3 mixed rmin", rmin_b3_mix, 16);
    expect("rcap B3 mixed rmax", nc::fused_r_max_branch(rmin_b3_mix, 1, nc::multi_r_cap(3, 0)), 19);
    const int32_t copy3x6_all[8] = {6, 6, 6, 0, 0, 0, 0, 0};
    expect("rcap B3 all-copy rmin", nc::fused_r_min(3, copy3x6_all, 0), 21);

    // Deep copy promotion planner: tool-header/close-think lanes still reserve 1 verify row.
    {
        nc::DeepCopyPromoLane tool{0, 0, 0, 0, true};
        expect("promo row tool", nc::deep_copy_row_count(tool), 1);
        nc::DeepCopyPromoLane active{5, 6, 8, 6, false};
        expect("promo row active", nc::deep_copy_row_count(active), 6);
        nc::DeepCopyPromoLane lanes[6] = {};
        for (int i = 0; i < 5; ++i) lanes[i] = nc::DeepCopyPromoLane{5, 6, 8, 6, false};
        lanes[5] = nc::DeepCopyPromoLane{0, 0, 0, 0, true};
        const int Rtot = nc::plan_deep_copy_promotions(6, lanes, 32, 32);
        expect("promo tool Rtot cap32", Rtot, 32);
        int promoted = 0, actual_rows = 0;
        for (int i = 0; i < 5; ++i) {
            if (lanes[i].used_k == 6) ++promoted;
            actual_rows += lanes[i].used_k + 1;
        }
        actual_rows += 1;
        expect("promo tool promotes one", promoted, 1);
        expect("promo tool actual rows", actual_rows, 32);
    }
    {
        nc::DeepCopyPromoLane lanes[2] = {
            {4, 6, 8, 6, false},
            {0, 0, 0, 0, true}, // close_think_next lane
        };
        const int Rtot = nc::plan_deep_copy_promotions(2, lanes, 32, 32);
        expect("promo close K6", lanes[0].used_k, 6);
        expect("promo close Rtot", Rtot, 8);
    }
    {
        // All-copy B4 may use the full packed-row cap (28 <= 32) although planned r_cap is 20.
        nc::DeepCopyPromoLane lanes[4] = {
            {4, 6, 8, 6, false}, {4, 6, 8, 6, false},
            {4, 6, 8, 6, false}, {4, 6, 8, 6, false},
        };
        const int Rtot = nc::plan_deep_copy_promotions(4, lanes, 20, 32);
        expect("promo all-copy B4 Rtot", Rtot, 28);
        for (int i = 0; i < 4; ++i) expect("promo all-copy B4 K6", lanes[i].used_k, 6);
    }
    {
        // Mixed B4 stays within planned r_cap 20 so GPU lanes keep headroom.
        nc::DeepCopyPromoLane lanes[4] = {
            {4, 6, 8, 6, false}, {4, 6, 8, 6, false},
            {4, 6, 8, 6, false}, {1, 0, 0, 6, false},
        };
        const int Rtot = nc::plan_deep_copy_promotions(4, lanes, 20, 32);
        expect("promo mixed B4 Rtot", Rtot, 19);
        expect("promo mixed B4 cap", nc::deep_copy_promotion_row_cap(4, false, 20, 32), 20);
        expect("promo all-copy cap32", nc::deep_copy_promotion_row_cap(4, true, 20, 32), 32);
        expect("promo all-copy cap16", nc::deep_copy_promotion_row_cap(4, true, 20, 16), 16);
    }

    // Graph cache keys ignore runtime copy_total_k/gpu_lanes/greedy_mask and split roots ignore B/R.
    {
        const int32_t copy_a[8] = {6, 0, 4, 0, 0, 0, 0, 0};
        const int32_t copy_b[8] = {3, 5, 0, 2, 0, 0, 0, 0};
        const int32_t gpu_a[8]  = {1, 3, 0, 0, 0, 0, 0, 0};
        const int32_t gpu_b[8]  = {2, 0, 3, 1, 0, 0, 0, 0};
        nc::FusedMultiGraphKeyInput s1{};
        s1.split_trunk = true; s1.B = 2; s1.m_gpu = 2; s1.max_local_k = 1024;
        s1.r_min = 14; s1.r_max_branch = 17; s1.allow_multi_k4 = true;
        s1.use_draft = false; s1.long_ctx = false;
        s1.copy_total_k = copy_a; s1.gpu_lanes = gpu_a; s1.greedy_mask = 0u;
        nc::FusedMultiGraphKeyInput s2 = s1;
        s2.B = 4; s2.r_min = 9; s2.r_max_branch = 12;
        s2.copy_total_k = copy_b; s2.gpu_lanes = gpu_b; s2.greedy_mask = 0x5u;
        expect_u64("split root key stable runtime/B/R",
                   nc::fused_multi_root_graph_key(s1), nc::fused_multi_root_graph_key(s2));
        nc::FusedMultiGraphKeyInput s3 = s2;
        s3.m_gpu = 3;
        expect_bool("split root key m_gpu changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.max_local_k = 2048;
        expect_bool("split root key kloc changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.allow_multi_k4 = false;
        expect_bool("split root key k4 changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.use_draft = true;
        expect_bool("split root key draft changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);
        s3 = s2; s3.long_ctx = true;
        expect_bool("split root key long changes",
                    nc::fused_multi_root_graph_key(s3) != nc::fused_multi_root_graph_key(s1), true);

        nc::FusedMultiGraphKeyInput n1 = s1;
        n1.split_trunk = false;
        nc::FusedMultiGraphKeyInput n2 = n1;
        n2.copy_total_k = copy_b; n2.gpu_lanes = gpu_b; n2.greedy_mask = 0x5u;
        expect_u64("nonsplit root key stable runtime",
                   nc::fused_multi_root_graph_key(n1), nc::fused_multi_root_graph_key(n2));
        nc::FusedMultiGraphKeyInput n3 = n2;
        n3.B = 3;
        expect_bool("nonsplit root key B changes",
                    nc::fused_multi_root_graph_key(n3) != nc::fused_multi_root_graph_key(n1), true);
        n3 = n2; n3.r_min = 15;
        expect_bool("nonsplit root key rmin changes",
                    nc::fused_multi_root_graph_key(n3) != nc::fused_multi_root_graph_key(n1), true);
        n3 = n2; n3.r_max_branch = 18;
        expect_bool("nonsplit root key rmax changes",
                    nc::fused_multi_root_graph_key(n3) != nc::fused_multi_root_graph_key(n1), true);

        expect_u64("trunk key stable",
                   nc::fused_trunk_graph_key(3, 19, false), nc::fused_trunk_graph_key(3, 19, false));
        expect_bool("trunk key B changes",
                    nc::fused_trunk_graph_key(2, 19, false) != nc::fused_trunk_graph_key(3, 19, false), true);
        expect_bool("trunk key R changes",
                    nc::fused_trunk_graph_key(3, 20, false) != nc::fused_trunk_graph_key(3, 19, false), true);
        expect_bool("trunk key long changes",
                    nc::fused_trunk_graph_key(3, 19, true) != nc::fused_trunk_graph_key(3, 19, false), true);
        expect_bool("root/trunk key domains differ",
                    nc::fused_trunk_graph_key(2, 14, false) != nc::fused_multi_root_graph_key(s1), true);
    }

    // Fused trunk row range/branch bounds for copy + GPU mixed lanes.
    const int32_t mix_copy[8] = {6, 0, 4, 0, 0, 0, 0, 0};
    const int mix_rmin = nc::fused_r_min(3, mix_copy, 1); // (6+1)+(1+1)+(4+1)=14
    expect("fused rmin mixed", mix_rmin, 14);
    expect("fused rmax mixed", nc::fused_r_max_branch(mix_rmin, 1, 20), 17);
    expect("fused rmax mixed k4off", nc::fused_r_max_branch(mix_rmin, 1, 20, false), 16);
    expect("fused rmax gpu B4 k4off", nc::fused_r_max_branch(8, 4, 20, false), 16);
    expect("fused rmax gpu B4 k4on", nc::fused_r_max_branch(8, 4, 20, true), 17);
    expect("fused branch count", nc::fused_branch_count(mix_rmin, 17), 4);
    expect("fused branch empty", nc::fused_branch_count(10, 9), 0);
    const int32_t gpu_only[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int rmin6 = nc::fused_r_min(6, gpu_only, 6);
    expect("fused rmin gpu B6", rmin6, 12);
    expect("fused rmax gpu B6", nc::fused_r_max_branch(rmin6, 6, 30), 25);
    expect("fused rmax cap32", nc::fused_r_max_branch(rmin6, 8, 32), 29);

    // ORIGINAL-MAIN EQUIVALENCE: default/fourth-arg/explicit-false calls must all reproduce
    // min({32,r_cap,r_min+2*m_gpu+(allow_multi_k4?1:0)}), even for m_gpu<=0. The strict
    // opt-in column separately locks the new fixed-m_gpu0/no-K4 and negative-m_gpu contracts.
    {
        struct RMaxCase {
            const char* name;
            int r_min;
            int m_gpu;
            int r_cap;
            bool allow_multi_k4;
            int legacy_want;
            int strict_want;
        };
        const RMaxCase cases[] = {
            {"rmax ref positive K4 on", 14, 4, 32, true, 23, 23},
            {"rmax ref positive K4 off", 14, 4, 32, false, 22, 22},
            {"rmax ref positive rcap clamp", 14, 4, 20, true, 20, 20},
            {"rmax ref positive packed clamp", 30, 4, 32, true, 32, 32},
            {"rmax ref m0 K4 on", 7, 0, 32, true, 8, 7},
            {"rmax ref m0 K4 off", 7, 0, 32, false, 7, 7},
            {"rmax ref m0 rcap clamp", 28, 0, 28, true, 28, 28},
            {"rmax ref m0 packed clamp", 40, 0, 32, true, 32, 32},
            {"rmax ref negative K4 on", 14, -1, 32, true, 13, 0},
            {"rmax ref negative K4 off", 14, -1, 32, false, 12, 0},
            {"rmax ref negative rcap clamp", 14, -2, 5, true, 5, 0},
        };
        for (const auto& c : cases) {
            const int reference = original_main_r_max_branch(
                c.r_min, c.m_gpu, c.r_cap, c.allow_multi_k4);
            char name[128];
            std::snprintf(name, sizeof(name), "%s reference", c.name);
            expect(name, reference, c.legacy_want);
            std::snprintf(name, sizeof(name), "%s fourth-arg legacy", c.name);
            expect(name, nc::fused_r_max_branch(
                c.r_min, c.m_gpu, c.r_cap, c.allow_multi_k4), reference);
            std::snprintf(name, sizeof(name), "%s explicit-false legacy", c.name);
            expect(name, nc::fused_r_max_branch(
                c.r_min, c.m_gpu, c.r_cap, c.allow_multi_k4, false), reference);
            if (c.allow_multi_k4) {
                std::snprintf(name, sizeof(name), "%s default legacy", c.name);
                expect(name, nc::fused_r_max_branch(c.r_min, c.m_gpu, c.r_cap), reference);
            }
            std::snprintf(name, sizeof(name), "%s strict opt-in", c.name);
            expect(name, nc::fused_r_max_branch(
                c.r_min, c.m_gpu, c.r_cap, c.allow_multi_k4, true), c.strict_want);
        }
    }

    // Host fail-closed validation of device chosen total K (copy exact, GPU within cap, R in branch range).
    const int32_t chosen_mix_ok[8]   = {6, 2, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_bad_k[8] = {5, 2, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_bad_g[8] = {6, 5, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_low_r[8] = {4, 1, 4, 0, 0, 0, 0, 0};
    const int32_t chosen_mix_hi_r[8]  = {6, 3, 4, 0, 0, 0, 0, 0};
    expect_bool("chosen contract ok", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_ok, 3, 14, 17), true);
    expect_bool("chosen contract copy mismatch", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_bad_k, 3, 14, 17), false);
    expect_bool("chosen contract gpu cap", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_bad_g, 3, 14, 18), false);
    expect_bool("chosen contract low R", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_low_r, 3, 14, 17), false);
    expect_bool("chosen contract high R", nc::fused_chosen_contract_ok(3, mix_copy, chosen_mix_hi_r, 3, 14, 15), false);
    const int32_t copy_bad[8] = {7, 0, 4, 0, 0, 0, 0, 0};
    expect_bool("chosen contract copy k range", nc::fused_chosen_contract_ok(3, copy_bad, chosen_mix_ok, 3, 14, 17), false);
    const int32_t copy_neg[8] = {-1, 0, 4, 0, 0, 0, 0, 0};
    expect_bool("chosen contract negative copy plan", nc::fused_chosen_contract_ok(3, copy_neg, chosen_mix_ok, 3, 14, 17), false);
    expect_bool("chosen contract bad B", nc::fused_chosen_contract_ok(1, mix_copy, chosen_mix_ok, 3, 14, 17), false);

    // Exact/worst-case pair gate: only sparse-prefix rows count; pure copy rows add zero.
    expect_bool("pair B5 K4 20480", nc::pair_gate_ok(20, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair worst 27648", nc::pair_gate_ok(27, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair exact cap", nc::pair_gate_ok(32, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair over cap", nc::pair_gate_ok(33, 1024, nc::DIST_MAX_PAIRS_CAP), false);
    expect_bool("pair B2 K6 K2048", nc::pair_gate_ok(12, 2048, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair pure copy zero", nc::pair_gate_ok(0, 1024, nc::DIST_MAX_PAIRS_CAP), true);
    expect_bool("pair bad input", nc::pair_gate_ok(1, 0, nc::DIST_MAX_PAIRS_CAP), false);
    expect_bool("pair negative", nc::pair_gate_ok(-1, 1024, nc::DIST_MAX_PAIRS_CAP), false);

    // RDMA gather slot byte bound: 16 B header + 32 B/summary per row + 8 B/pair <= 2 MiB.
    const size_t slot_cap = 2ULL * 1024ULL * 1024ULL;
    expect_bool("rdma bytes R32 cap32768", nc::rdma_verify_pair_bytes_ok(32, 32768, slot_cap), true);
    expect_bool("rdma bytes exact 40B header", nc::rdma_verify_pair_bytes_ok(1, (slot_cap - 48) / 8, slot_cap), true);
    expect_bool("rdma bytes over", nc::rdma_verify_pair_bytes_ok(1, (slot_cap - 48) / 8 + 1, slot_cap), false);
    expect_bool("rdma bytes R0", nc::rdma_verify_pair_bytes_ok(0, 1, slot_cap), false);
    expect_bool("rdma bytes negative", nc::rdma_verify_pair_bytes_ok(4, -1, slot_cap), false);

    // Trunk score stride aligns down to 16 and never overflows score_cap.
    const int64_t score_cap = 64LL * 1048576LL;
    const int stride = nc::trunk_score_stride_for(score_cap, 32);
    expect_bool("score stride aligned", stride > 0 && (stride % 16) == 0, true);
    expect_bool("score stride fits", static_cast<int64_t>(stride) * 32 <= score_cap, true);
    expect("score stride invalid R", nc::trunk_score_stride_for(score_cap, 33), 0);
    expect("score stride zero cap", nc::trunk_score_stride_for(0, 32), 0);

    // Descriptor/proposal bound: highest slot index (B-1)*6+5 must be < max_props.
    expect_bool("desc B6 props36", nc::desc_layout_ok(6, 36), true);
    expect_bool("desc B6 props35", nc::desc_layout_ok(6, 35), false);
    expect_bool("desc B8 props48", nc::desc_layout_ok(8, 48), true);
    expect_bool("desc B8 props47", nc::desc_layout_ok(8, 47), false);
    expect_bool("desc B0", nc::desc_layout_ok(0, 36), false);

    // GDP K<=6 layout invariant: ring8/replay6 exact fit; K7 needs spec>=7.
    expect_bool("gdp K6 prod", nc::gdp_k_layout_ok(nc::MVP_GDP_RING_SLOTS, nc::MVP_GDP_SPEC_MAX, 6), true);
    expect_bool("gdp K7 no spec", nc::gdp_k_layout_ok(nc::MVP_GDP_RING_SLOTS, nc::MVP_GDP_SPEC_MAX, 7), false);
    expect_bool("gdp K7 ring8 spec7", nc::gdp_k_layout_ok(8, 7, 7), true);
    expect_bool("gdp K0", nc::gdp_k_layout_ok(8, 6, 0), false);

    // Strengthened KvPagePool invariant checks: refcount/free-list/bounds/duplicate refs.
    {
        std::vector<uint32_t> ref = {1u, 2u, 0u};
        std::vector<uint32_t> free_list = {2u};
        std::vector<std::vector<uint32_t>> slots = {{0u}, {1u}};
        expect_bool("kv valid", nc::kv_pool_invariants_ok(3, ref, free_list, slots), true);

        auto ref_dup_free = ref;
        auto free_dup = std::vector<uint32_t>{2u, 2u};
        expect_bool("kv dup free", nc::kv_pool_invariants_ok(3, ref_dup_free, free_dup, slots), false);

        auto ref_free_nonzero = ref;
        auto free_bad_ref = std::vector<uint32_t>{1u};
        expect_bool("kv free nonzero ref", nc::kv_pool_invariants_ok(3, ref_free_nonzero, free_bad_ref, slots), false);

        auto free_oob = std::vector<uint32_t>{3u};
        expect_bool("kv free oob", nc::kv_pool_invariants_ok(3, ref, free_oob, slots), false);

        auto slots_oob = std::vector<std::vector<uint32_t>>{{3u}, {1u}};
        expect_bool("kv slot oob", nc::kv_pool_invariants_ok(3, ref, free_list, slots_oob), false);

        auto slots_zero = std::vector<std::vector<uint32_t>>{{2u}, {1u}};
        expect_bool("kv slot refcount0", nc::kv_pool_invariants_ok(3, ref, free_list, slots_zero), false);

        auto slots_dup = std::vector<std::vector<uint32_t>>{{1u, 1u}, {0u}};
        expect_bool("kv slot dup", nc::kv_pool_invariants_ok(3, ref, free_list, slots_dup), false);

        auto ref_over = std::vector<uint32_t>{1u, 1u, 0u};
        auto slots_over = std::vector<std::vector<uint32_t>>{{0u, 1u}, {1u}};
        expect_bool("kv slot refs>refcount", nc::kv_pool_invariants_ok(3, ref_over, free_list, slots_over), false);

        auto ref_bad_size = std::vector<uint32_t>{1u, 0u};
        expect_bool("kv ref size mismatch", nc::kv_pool_invariants_ok(3, ref_bad_size, free_list, slots), false);

        auto free_missing = std::vector<uint32_t>{};
        expect_bool("kv active+free mismatch", nc::kv_pool_invariants_ok(3, ref, free_missing, slots), false);

        expect_bool("kv empty cap", nc::kv_pool_invariants_ok(0, std::vector<uint32_t>{}, std::vector<uint32_t>{}, std::vector<std::vector<uint32_t>>{}), true);
    }

    // TP2 B7/B8 admission: explicit MAX_B wins in either mode; otherwise the opt-in controls the default.
    {
        struct MaxBCase { const char* name; int env; bool enable; int want; };
        const MaxBCase cases[] = {
            {"maxB default off", 0, false, 6},
            {"maxB default on", 0, true, 8},
            {"maxB negative default off", -1, false, 6},
            {"maxB negative default on", -1, true, 8},
            {"maxB explicit 7 off", 7, false, 7},
            {"maxB explicit 8 off", 8, false, 8},
            {"maxB explicit 7 on", 7, true, 7},
            {"maxB explicit 8 on", 8, true, 8},
            {"maxB clamp high off", 99, false, 8},
            {"maxB clamp high on", 99, true, 8},
            {"maxB explicit low", 1, true, 1},
        };
        for (const auto& c : cases) {
            expect(c.name, nc::fused_tp2_multi_max_b(c.env, c.enable), c.want);
        }
        expect("fused max B constant", nc::FUSED_MULTI_MAX_B, 8);
        expect_bool("B7 admission boundary", nc::fused_m_gpu_ok(7, 7, false), true);
        expect_bool("B8 admission boundary", nc::fused_m_gpu_ok(8, 8, false), true);
        expect_bool("B1 admission rejection", nc::fused_m_gpu_ok(1, 1, false), false);
        expect_bool("B9 admission rejection", nc::fused_m_gpu_ok(9, 1, false), false);
    }

    // Exact copy/active-GPU/static-K0 partition and compact GPU-count contracts.
    {
        struct MGpuCase { const char* name; int B; int m_gpu; bool allow; bool want; };
        const MGpuCase m_cases[] = {
            {"m_gpu0 legacy B7", 7, 0, false, false},
            {"m_gpu0 legacy B8", 8, 0, false, false},
            {"m_gpu0 opt-in B7", 7, 0, true, true},
            {"m_gpu0 opt-in B8", 8, 0, true, true},
            {"m_gpu positive legacy", 7, 1, false, true},
            {"m_gpu above B", 7, 8, false, false},
            {"m_gpu negative", 7, -1, true, false},
        };
        for (const auto& c : m_cases) {
            expect_bool(c.name, nc::fused_m_gpu_ok(c.B, c.m_gpu, c.allow), c.want);
        }

        // ORIGINAL-MAIN EQUIVALENCE (allow_k0=false): copy lanes are partitioned solely by
        // copy_k/GPU-list membership; GPU k_max is clamped to [0,cap], and k_min is irrelevant
        // to this per-lane boolean. Thus zero k_min, k_max<k_min, and k_max>cap remain valid
        // whenever the clamped k_max is at least one, exactly as in original main.
        struct LegacyLaneCase {
            const char* name; int copy_k; int k_min; int k_max;
            bool in_gpu; int cap; bool want;
        };
        const LegacyLaneCase legacy_lane_cases[] = {
            {"lane legacy copy", 3, 1, 3, false, 4, true},
            {"lane legacy copy ignores K0 metadata", 3, 0, 0, false, 4, true},
            {"lane legacy copy K6", 6, 0, 99, false, 4, true},
            {"lane legacy copy in GPU list", 3, 1, 3, true, 4, false},
            {"lane legacy negative copy", -1, 0, 0, false, 4, false},
            {"lane legacy copy above K6", 7, 1, 7, false, 4, false},
            {"lane legacy active GPU", 0, 1, 4, true, 4, true},
            {"lane legacy active GPU K0", 0, 0, 0, true, 4, false},
            {"lane legacy active GPU zero min", 0, 0, 4, true, 4, true},
            {"lane legacy negative min ignored", 0, -4, 2, true, 4, true},
            {"lane legacy kmax below kmin", 0, 3, 2, true, 4, true},
            {"lane legacy kmax above cap", 0, 1, 5, true, 4, true},
            {"lane legacy kmax far above cap", 0, -99, 99, true, 3, true},
            {"lane legacy cap1 clamps kmax2", 0, 0, 2, true, 1, true},
            {"lane legacy negative kmax", 0, 1, -1, true, 4, false},
            {"lane legacy zero cap", 0, 1, 1, true, 0, false},
            {"lane legacy negative cap", 0, 1, 1, true, -2, false},
            {"lane legacy cap above K6", 0, 1, 1, true, 7, false},
            {"lane legacy unmarked absent", 0, 1, 4, false, 4, false},
            {"lane legacy marked K0 absent", 0, 0, 0, false, 4, false},
        };
        for (const auto& c : legacy_lane_cases) {
            const bool got = nc::fused_lane_contract_ok(
                c.copy_k, c.k_min, c.k_max, c.in_gpu, false, c.cap);
            const bool reference = original_main_lane_contract_ok(
                c.copy_k, c.k_min, c.k_max, c.in_gpu, c.cap);
            expect_bool(c.name, got, c.want);
            char name[128];
            std::snprintf(name, sizeof(name), "%s original-main reference", c.name);
            expect_bool(name, got, reference);
        }

        // STRICT OPT-IN CONTRACT (allow_k0=true): active GPU lanes require 1<=k_min<=k_max<=cap;
        // unmarked non-copy lanes are static K0 only when both bounds are exactly zero.
        struct LaneCase {
            const char* name; int copy_k; int k_min; int k_max;
            bool in_gpu; int cap; bool want;
        };
        const LaneCase lane_cases[] = {
            {"lane strict copy", 3, 1, 3, false, 4, true},
            {"lane strict copy in GPU list", 3, 1, 3, true, 4, false},
            {"lane strict negative copy", -1, 0, 0, false, 4, false},
            {"lane strict copy above K6", 7, 1, 7, false, 4, false},
            {"lane strict active GPU", 0, 1, 4, true, 4, true},
            {"lane strict active GPU K0", 0, 0, 0, true, 4, false},
            {"lane strict active GPU zero min", 0, 0, 4, true, 4, false},
            {"lane strict kmax below kmin", 0, 3, 2, true, 4, false},
            {"lane strict kmax above cap", 0, 1, 5, true, 4, false},
            {"lane strict zero cap", 0, 1, 1, true, 0, false},
            {"lane strict cap above K6", 0, 1, 1, true, 7, false},
            {"lane strict unmarked absent", 0, 1, 4, false, 4, false},
            {"lane strict marked K0", 0, 0, 0, false, 4, true},
            {"lane strict K0 bad kmin", 0, 1, 0, false, 4, false},
            {"lane strict K0 bad kmax", 0, 0, 1, false, 4, false},
        };
        for (const auto& c : lane_cases) {
            expect_bool(c.name,
                        nc::fused_lane_contract_ok(c.copy_k, c.k_min, c.k_max,
                                                   c.in_gpu, true, c.cap),
                        c.want);
        }

        bool all_copy_wave = true, all_k0_wave = true;
        for (int B = 7; B <= 8; ++B) {
            all_copy_wave = all_copy_wave && nc::fused_m_gpu_ok(B, 0, true);
            all_k0_wave = all_k0_wave && nc::fused_m_gpu_ok(B, 0, true);
            for (int b = 0; b < B; ++b) {
                all_copy_wave = all_copy_wave &&
                    nc::fused_lane_contract_ok(3, 1, 3, false, true, 4);
                all_k0_wave = all_k0_wave &&
                    nc::fused_lane_contract_ok(0, 0, 0, false, true, 4);
            }
        }
        expect_bool("opt-in all-copy m_gpu0 B7/B8", all_copy_wave, true);
        expect_bool("opt-in all-static-K0 m_gpu0 B7/B8", all_k0_wave, true);
    }

    const int32_t b78_zero[8] = {};
    const int32_t b78_copy3[8] = {3, 3, 3, 3, 3, 3, 3, 3};
    const int32_t b78_kmax3[8] = {3, 3, 3, 3, 3, 3, 3, 3};
    // Lane 0 is copy K3, lanes 1/2 static K0, lanes 3..6 active GPU (m_gpu=4).
    const int32_t b78_mix_copy[8] = {3, 0, 0, 0, 0, 0, 0, 0};
    const int32_t b78_mix_kmax[8] = {3, 0, 0, 4, 4, 4, 4, 0};
    const int32_t b78_mix_chosen[8] = {3, 0, 0, 1, 1, 1, 1, 0};

    // Row and exact pair caps, including fixed copy/K0-only waves and mixed row arithmetic.
    {
        expect("all-GPU B7 rmin", nc::fused_r_min(7, b78_zero, 7), 14);
        expect("all-GPU B7 rmax K4", nc::fused_r_max_branch(14, 7, 32, true, true), 29);
        expect("all-GPU B8 rmin", nc::fused_r_min(8, b78_zero, 8), 16);
        expect("all-GPU B8 rmax K4", nc::fused_r_max_branch(16, 8, 32, true, true), 32);
        expect("negative m_gpu rmax", nc::fused_r_max_branch(14, -1, 32, true, true), 0);
        expect_bool("pair exact 32*1024", nc::pair_gate_ok(32, 1024, nc::DIST_MAX_PAIRS_CAP), true);
        expect_bool("pair reject 32*1025", nc::pair_gate_ok(32, 1025, nc::DIST_MAX_PAIRS_CAP), false);

        const int copy7_r = nc::fused_r_min(7, b78_copy3, 0, b78_kmax3, true);
        const int copy8_r = nc::fused_r_min(8, b78_copy3, 0, b78_kmax3, true);
        expect("all-copy B7 fixed R", copy7_r, 28);
        expect("all-copy B8 fixed R", copy8_r, 32);
        expect("all-copy B7 no K4 headroom", nc::fused_r_max_branch(copy7_r, 0, 32, true, true), copy7_r);
        expect("all-copy B8 no K4 headroom", nc::fused_r_max_branch(copy8_r, 0, 32, true, true), copy8_r);
        expect("all-copy B7 legacy 3-arg", nc::fused_r_min(7, b78_copy3, 0), 28);
        expect("all-copy B8 legacy 3-arg", nc::fused_r_min(8, b78_copy3, 0), 32);

        expect("all-K0 B7 R", nc::fused_r_min(7, b78_zero, 0, b78_zero, true), 7);
        expect("all-K0 B8 R", nc::fused_r_min(8, b78_zero, 0, b78_zero, true), 8);
        expect("all-K0 B7 fixed rmax", nc::fused_r_max_branch(7, 0, 32, true, true), 7);
        expect("all-K0 B8 fixed rmax", nc::fused_r_max_branch(8, 0, 32, true, true), 8);
        expect("all-K0 off keeps legacy B7 rows", nc::fused_r_min(7, b78_zero, 0, b78_zero, false), 14);
        expect("all-K0 off keeps legacy B8 rows", nc::fused_r_min(8, b78_zero, 0, b78_zero, false), 16);
        expect("allow K0 requires marks", nc::fused_r_min(7, b78_mix_copy, 4, nullptr, true), -1);

        const int mix_r_min = nc::fused_r_min(7, b78_mix_copy, 4, b78_mix_kmax, true);
        expect("mixed copy/K0/GPU rmin", mix_r_min, 14);
        expect("mixed copy/K0/GPU rmax", nc::fused_r_max_branch(mix_r_min, 4, 32, true, true), 23);

        const int32_t copy4[8] = {4, 4, 4, 4, 4, 4, 4, 4};
        expect("copy-heavy B8 R40", nc::fused_r_min(8, copy4, 0, copy4, true), 40);
        expect("copy-heavy branch clamps to 32", nc::fused_r_max_branch(40, 0, 32, true, true), 32);
        expect_bool("chosen copy-heavy final R32+ rejection",
                    nc::fused_chosen_contract_ok(8, copy4, copy4, 4, 1, 32, copy4, true), false);
        expect_bool("chosen copy-heavy captured R32+ rejection",
                    nc::fused_chosen_contract_ok(8, copy4, copy4, 4, 40, 40, copy4, true), false);
        expect_bool("chosen inflated caller rmax rejection",
                    nc::fused_chosen_contract_ok(2, b78_copy3, b78_copy3, 4, 8, 33,
                                                 b78_kmax3, true), false);
    }

    // Chosen-K validation for valid opt-in waves and each fail-closed mismatch.
    {
        expect_bool("chosen all-copy B7", nc::fused_chosen_contract_ok(
            7, b78_copy3, b78_copy3, 4, 28, 28, b78_kmax3, true), true);
        expect_bool("chosen all-copy B8", nc::fused_chosen_contract_ok(
            8, b78_copy3, b78_copy3, 4, 32, 32, b78_kmax3, true), true);
        expect_bool("chosen all-K0 B7", nc::fused_chosen_contract_ok(
            7, b78_zero, b78_zero, 4, 7, 7, b78_zero, true), true);
        expect_bool("chosen all-K0 B8", nc::fused_chosen_contract_ok(
            8, b78_zero, b78_zero, 4, 8, 8, b78_zero, true), true);
        expect_bool("chosen mixed copy/K0/GPU", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, b78_mix_chosen, 4, 14, 23, b78_mix_kmax, true), true);
        expect_bool("chosen K0 missing marks", nc::fused_chosen_contract_ok(
            7, b78_zero, b78_zero, 4, 7, 7, nullptr, true), false);
        expect_bool("chosen unmarked K0 off", nc::fused_chosen_contract_ok(
            7, b78_zero, b78_zero, 4, 7, 7, b78_zero, false), false);
        expect_bool("chosen B9 contract rejection", nc::fused_chosen_contract_ok(
            9, b78_zero, b78_zero, 4, 1, 32, b78_zero, true), false);

        // ORIGINAL-MAIN EQUIVALENCE: with allow_k0=false, supplied k_max metadata is ignored,
        // including negative/above-K6 values; only chosen K and gpu_k_cap are validated.
        const int32_t small_copy[2] = {0, 0};
        const int32_t small_chosen[2] = {1, 1};
        int32_t small_kmax[2] = {nc::DRAFT_MAX_K, nc::DRAFT_MAX_K};
        expect_bool("chosen kmax DRAFT_MAX_K boundary", nc::fused_chosen_contract_ok(
            2, small_copy, small_chosen, nc::DRAFT_MAX_K, 4, 4, small_kmax, false), true);
        small_kmax[0] = -1;
        expect_bool("chosen negative non-copy kmax metadata ignored legacy", nc::fused_chosen_contract_ok(
            2, small_copy, small_chosen, nc::DRAFT_MAX_K, 4, 4, small_kmax, false), true);
        small_kmax[0] = nc::DRAFT_MAX_K + 1;
        expect_bool("chosen excessive non-copy kmax metadata ignored legacy", nc::fused_chosen_contract_ok(
            2, small_copy, small_chosen, nc::DRAFT_MAX_K, 4, 4, small_kmax, false), true);

        int32_t bad[8] = {3, 0, 0, 1, 1, 1, 1, 0};
        int32_t bad_kmax[8] = {3, 0, 0, 4, 4, 4, 4, 0};
        bad[3] = 0;
        expect_bool("chosen active GPU K0", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 4, 14, 23, bad_kmax, true), false);
        bad[3] = 1; bad[1] = 1;
        expect_bool("chosen static K0 becomes K1", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 4, 14, 23, bad_kmax, true), false);
        bad[1] = 0; bad[0] = 2;
        expect_bool("chosen opt-in copy mismatch", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 4, 14, 23, bad_kmax, true), false);
        bad[0] = 3; bad[3] = 3; bad_kmax[3] = 2;
        expect_bool("chosen GPU above per-lane kmax", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 4, 14, 23, bad_kmax, true), false);
        bad[3] = 4; bad_kmax[3] = 4;
        expect_bool("chosen GPU above global cap", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 3, 14, 23, bad_kmax, true), false);
        bad[3] = -1;
        expect_bool("chosen negative K", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 4, 14, 23, bad_kmax, true), false);
        bad[3] = 1;
        expect_bool("chosen R below captured range", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 4, 15, 23, bad_kmax, true), false);
        bad[3] = 2;
        expect_bool("chosen R above captured range", nc::fused_chosen_contract_ok(
            7, b78_mix_copy, bad, 4, 14, 14, bad_kmax, true), false);

        const int32_t legacy_gpu1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        expect_bool("chosen legacy 6-arg B7", nc::fused_chosen_contract_ok(
            7, b78_zero, legacy_gpu1, 4, 14, 29), true);
        expect_bool("chosen legacy explicit defaults", nc::fused_chosen_contract_ok(
            7, b78_zero, legacy_gpu1, 4, 14, 29, nullptr, false), true);
    }

    // ORIGINAL-MAIN EQUIVALENCE for the full chosen-K function (allow_k0=false). Supplied
    // k_max is ignored, K0 is rejected, copy K must match, GPU K is checked directly against
    // gpu_k_cap, and original main imposed no 32-row ceiling on R or the captured range.
    {
        const int32_t zero2[2] = {0, 0};
        const int32_t one2[2] = {1, 1};
        const int32_t three2[2] = {3, 3};
        const int32_t four2[2] = {4, 4};
        const int32_t seven2[2] = {7, 7};
        const int32_t negative_chosen2[2] = {-1, 1};
        const int32_t copy_mix2[2] = {2, 0};
        const int32_t chosen_mix2[2] = {2, 1};
        const int32_t copy_mismatch2[2] = {1, 1};
        const int32_t chosen_k0_mix2[2] = {2, 0};
        const int32_t bad_copy2[2] = {7, 0};
        const int32_t negative_copy2[2] = {-1, 0};
        const int32_t metadata_bad2[2] = {-1, 7};
        const int32_t metadata_high2[2] = {6, 6};
        const int32_t metadata_low2[2] = {1, 1};
        const int32_t zero8[8] = {};
        const int32_t six8[8] = {6, 6, 6, 6, 6, 6, 6, 6};
        struct ChosenCase {
            const char* name;
            int B;
            const int32_t* copy;
            const int32_t* chosen;
            int cap;
            int r_min;
            int r_max;
            const int32_t* k_max;
            bool want;
        };
        const ChosenCase cases[] = {
            {"chosen ref valid GPU", 2, zero2, one2, 3, 4, 4, nullptr, true},
            {"chosen ref valid copy and bad metadata", 2, copy_mix2, chosen_mix2, 3, 5, 5, metadata_bad2, true},
            {"chosen ref copy mismatch", 2, copy_mix2, copy_mismatch2, 3, 4, 4, nullptr, false},
            {"chosen ref K0 rejection", 2, zero2, zero2, 3, 2, 2, zero2, false},
            {"chosen ref mixed K0 rejection", 2, copy_mix2, chosen_k0_mix2, 3, 4, 4, nullptr, false},
            {"chosen ref chosen above K6", 2, zero2, seven2, 6, 16, 16, nullptr, false},
            {"chosen ref negative chosen", 2, zero2, negative_chosen2, 3, 4, 4, nullptr, false},
            {"chosen ref copy above K6", 2, bad_copy2, one2, 3, 4, 4, nullptr, false},
            {"chosen ref negative copy", 2, negative_copy2, one2, 3, 4, 4, nullptr, false},
            {"chosen ref GPU above cap", 2, zero2, four2, 3, 10, 10, nullptr, false},
            {"chosen ref GPU at cap", 2, zero2, three2, 3, 8, 8, nullptr, true},
            {"chosen ref kmax above cap ignored", 2, zero2, three2, 3, 8, 8, metadata_high2, true},
            {"chosen ref kmax below chosen ignored", 2, zero2, three2, 3, 8, 8, metadata_low2, true},
            {"chosen ref invalid metadata ignored", 2, zero2, one2, 3, 4, 4, metadata_bad2, true},
            {"chosen ref cap4 with low kmax ignored", 2, zero2, four2, 4, 10, 10, metadata_low2, true},
            {"chosen ref zero cap", 2, zero2, one2, 0, 4, 4, nullptr, false},
            {"chosen ref cap above K6", 2, zero2, one2, 7, 4, 4, nullptr, false},
            {"chosen ref B1", 1, zero2, one2, 3, 4, 4, nullptr, false},
            {"chosen ref B9", 9, zero8, six8, 6, 56, 56, nullptr, false},
            {"chosen ref null copy", 2, nullptr, one2, 3, 4, 4, nullptr, false},
            {"chosen ref null chosen", 2, zero2, nullptr, 3, 4, 4, nullptr, false},
            {"chosen ref rmin0", 2, zero2, one2, 3, 0, 4, nullptr, false},
            {"chosen ref rmax below rmin", 2, zero2, one2, 3, 4, 3, nullptr, false},
            {"chosen ref rmax above 32 accepted", 2, zero2, one2, 3, 1, 33, nullptr, true},
            {"chosen ref R56 range accepted", 8, zero8, six8, 6, 56, 56, nullptr, true},
            {"chosen ref R56 above rmax32 rejected", 8, zero8, six8, 6, 1, 32, nullptr, false},
            {"chosen ref R56 below range above 32", 8, zero8, six8, 6, 57, 60, nullptr, false},
        };
        for (const auto& c : cases) {
            const bool reference = original_main_chosen_contract_ok(
                c.B, c.copy, c.chosen, c.cap, c.r_min, c.r_max);
            const bool got = nc::fused_chosen_contract_ok(
                c.B, c.copy, c.chosen, c.cap, c.r_min, c.r_max, c.k_max, false);
            char name[160];
            std::snprintf(name, sizeof(name), "%s explicit false", c.name);
            expect_bool(name, got, c.want);
            std::snprintf(name, sizeof(name), "%s original-main reference", c.name);
            expect_bool(name, got, reference);
            std::snprintf(name, sizeof(name), "%s default legacy", c.name);
            expect_bool(name, nc::fused_chosen_contract_ok(
                c.B, c.copy, c.chosen, c.cap, c.r_min, c.r_max), reference);
        }
    }

    // Graph keys distinguish the new capture mode but still exclude runtime lane contents.
    {
        nc::FusedMultiGraphKeyInput base{};
        base.split_trunk = true; base.B = 8; base.m_gpu = 1; base.max_local_k = 1024;
        base.r_min = 16; base.r_max_branch = 32; base.allow_multi_k4 = true;
        base.copy_total_k = b78_zero; base.gpu_lanes = b78_zero;
        expect_u64("legacy root key bytes", nc::fused_multi_root_graph_key(base),
                   0x5001000000040001ULL);
        auto zero_gpu = base; zero_gpu.m_gpu = 0; zero_gpu.allow_k0 = true;
        auto positive_gpu = base; positive_gpu.allow_k0 = true;
        expect_bool("root key m_gpu0 distinct",
                    nc::fused_multi_root_graph_key(zero_gpu) !=
                    nc::fused_multi_root_graph_key(positive_gpu), true);
        expect_bool("root key m_gpu0 vs legacy positive",
                    nc::fused_multi_root_graph_key(zero_gpu) !=
                    nc::fused_multi_root_graph_key(base), true);
        auto allow = base; allow.allow_k0 = true;
        expect_bool("root key allow_k0 changes",
                    nc::fused_multi_root_graph_key(allow) !=
                    nc::fused_multi_root_graph_key(base), true);
        auto runtime_a = zero_gpu;
        runtime_a.copy_total_k = b78_copy3; runtime_a.greedy_mask = 0u;
        auto runtime_b = runtime_a;
        runtime_b.copy_total_k = b78_zero; runtime_b.gpu_lanes = b78_mix_kmax;
        runtime_b.greedy_mask = 0xffffffffu;
        expect_u64("opt-in root key excludes runtime fields",
                   nc::fused_multi_root_graph_key(runtime_a),
                   nc::fused_multi_root_graph_key(runtime_b));
        expect_u64("trunk 3-arg equals explicit false",
                   nc::fused_trunk_graph_key(3, 19, false),
                   nc::fused_trunk_graph_key(3, 19, false, false));
        expect_u64("legacy trunk key bytes", nc::fused_trunk_graph_key(3, 19, false),
                   0x7000000000001303ULL);
        expect_bool("trunk key allow_k0 changes",
                    nc::fused_trunk_graph_key(3, 19, false, true) !=
                    nc::fused_trunk_graph_key(3, 19, false), true);
    }

    // Shared row/lane descriptor layout and cumulative mixed-lane row0 positions.
    {
        const auto gpu = nc::fused_multi_row_layout(7, 6, false, 5);
        expect("B8 lane7 GPU row5 mode", gpu.prop_mode, 2);
        expect("B8 lane7 GPU row5 prop slot", gpu.prop_slot, 47);
        expect("B8 lane7 GPU row5 win idx", gpu.draft_win_idx, 62);
        const auto copy = nc::fused_multi_row_layout(2, 4, true, 3);
        expect("copy row mode", copy.prop_mode, 1);
        expect("copy row prop slot", copy.prop_slot, -1);
        expect("copy row win idx", copy.draft_win_idx, 20);
        const auto gpu_terminal = nc::fused_multi_row_layout(7, 6, false, 6);
        const auto copy_terminal = nc::fused_multi_row_layout(2, 4, true, 4);
        const auto k0_row = nc::fused_multi_row_layout(3, 0, false, 0);
        for (const auto* row : {&gpu_terminal, &copy_terminal, &k0_row}) {
            expect("terminal/K0 row mode", row->prop_mode, 0);
            expect("terminal/K0 row prop slot", row->prop_slot, -1);
            expect("terminal/K0 row win idx", row->draft_win_idx, -1);
        }
        expect("lane prop mode K0", nc::fused_multi_lane_prop_mode(0, false), 0);
        expect("lane prop mode copy K0", nc::fused_multi_lane_prop_mode(0, true), 0);
        expect("lane prop mode copy", nc::fused_multi_lane_prop_mode(3, true), 1);
        expect("lane prop mode GPU", nc::fused_multi_lane_prop_mode(3, false), 2);

        const int want_row0[7] = {0, 4, 5, 6, 8, 10, 12};
        for (int lane = 0; lane < 7; ++lane) {
            const int got = lane == 0 ? 0 :
                nc::fused_r_min(lane, b78_mix_copy, 4, b78_mix_kmax, true);
            char name[48];
            std::snprintf(name, sizeof(name), "mixed cumulative row0 lane%d", lane);
            expect(name, got, want_row0[lane]);
        }
        expect("mixed cumulative final R", nc::fused_r_min(
            7, b78_mix_copy, 4, b78_mix_kmax, true), 14);
        expect_bool("final proposal slot fits B8",
                    gpu.prop_slot >= 0 && nc::desc_layout_ok(8, gpu.prop_slot + 1), true);
        expect_bool("final proposal slot exclusive bound",
                    nc::desc_layout_ok(8, gpu.prop_slot), false);
    }

    // DSA context cost: threshold, one-token boundary, one sum per lane, and Spark scaling.
    {
        // EXACT ORIGINAL-MAIN BIT EQUIVALENCE: independently accumulate double long_ctx_k in
        // lane order and perform the final Spark/non-Spark multiply, then compare all 64 bits.
        const int32_t negative1[1] = {-1};
        const int32_t short2[2] = {0, 2047};
        const int32_t boundary3[3] = {-5, 2048, 2049};
        const int32_t mixed7[7] = {2049, 2048, 2050, -1, 4096, 0, 1000000};
        const int32_t mixed8[8] = {2049, 2048, 2050, -1, 4096, 0, 1000000, 2047};
        const int32_t mixed12[12] = {
            2049, 2050, 2048, 2047, 0, -1, 4096, 1000000, 2049, 4096, 2050, 1000000,
        };
        struct DsaCase { const char* name; int B; const int32_t* positions; };
        const DsaCase cases[] = {
            {"B0", 0, nullptr},
            {"B1 negative", 1, negative1},
            {"B2 short", 2, short2},
            {"B3 boundaries", 3, boundary3},
            {"B7 mixed", 7, mixed7},
            {"B8 mixed short-long", 8, mixed8},
            {"B12 mixed short-long", 12, mixed12},
        };
        for (const auto& c : cases) {
            for (int spark_index = 0; spark_index < 2; ++spark_index) {
                const bool is_spark = spark_index != 0;
                auto pos_at = [&](int b) { return c.positions[b]; };
                const double got = nc::multi_dsa_context_ms(c.B, is_spark, pos_at);
                const double want = original_main_dsa_context_ms(c.B, is_spark, pos_at);
                char name[128];
                std::snprintf(name, sizeof(name), "DSA bitwise %s Spark%d",
                              c.name, spark_index);
                expect_u64(name, double_bits(got), double_bits(want));
            }
        }

        auto near = [&](const char* name, double got, double want) {
            expect_bool(name, std::fabs(got - want) <= 1e-12, true);
        };
        expect_bool("DSA pos2048 zero", nc::multi_dsa_context_ms(
            3, false, [](int) { return 2048; }) == 0.0, true);
        const double one = nc::multi_dsa_context_ms(1, false, [](int) { return 2049; });
        const double two = nc::multi_dsa_context_ms(1, false, [](int) { return 2050; });
        const double one_spark = nc::multi_dsa_context_ms(1, true, [](int) { return 2049; });
        near("DSA 2049 one token non-Spark", one, 1e-6);
        near("DSA 2049 one token Spark", one_spark, 8e-6);
        const int32_t positions[3] = {2049, 2048, 2050};
        auto pos_at = [&](int b) { return positions[b]; };
        const double mixed = nc::multi_dsa_context_ms(3, false, pos_at);
        const double mixed_spark = nc::multi_dsa_context_ms(3, true, pos_at);
        near("DSA mixed lanes sum once", mixed, one + two);
        near("DSA Spark vs non-Spark scale", mixed_spark, 8.0 * mixed);
        nc::FusedTp2B78Calibration cal{};
        expect_bool("DSA calibration B7 available", nc::fused_tp2_b78_calibration(7, cal), true);
        expect_bool("DSA calibration dense remains separate", cal.alloc_dense_ms == 20.0, true);
        near("DSA dense additive non-Spark", cal.alloc_dense_ms + one, 20.0 + 1e-6);
        near("DSA dense additive Spark", cal.alloc_dense_ms + one_spark, 20.0 + 8e-6);
    }

    // ArcFlash-derived opt-in starting values pending NemoChonk GPU measurement; these are not
    // measured throughput or bit-identity evidence.
    {
        struct CalCase { int B; bool valid; float rho; };
        const CalCase cases[] = {{6, false, 0.0f}, {7, true, 0.136f},
                                 {8, true, 0.147f}, {9, false, 0.0f}};
        for (const auto& c : cases) {
            nc::FusedTp2B78Calibration cal{};
            const bool ok = nc::fused_tp2_b78_calibration(c.B, cal);
            auto cal_expect = [&](const char* field, bool got) {
                char name[64];
                std::snprintf(name, sizeof(name), "calibration B%d %s", c.B, field);
                expect_bool(name, got, true);
            };
            cal_expect("admission", ok == c.valid);
            if (!c.valid) continue;
            cal_expect("rho", cal.rho == c.rho);
            cal_expect("c2", cal.cost_k2_ms == 2.60f);
            cal_expect("c3", cal.cost_k3_ms == 2.65f);
            cal_expect("cliff16", cal.cliff_16_ms == 6.5f);
            cal_expect("dense", cal.alloc_dense_ms == 20.0);
            cal_expect("exp", cal.alloc_exp_ms == 0.690);
        }
    }

    // Legacy rollback: default calls keep their old results and opt-in-off rejects every new wave.
    {
        expect("rollback legacy 3-arg rmin", nc::fused_r_min(3, mix_copy, 1), 14);
        expect_bool("rollback legacy 6-arg chosen", nc::fused_chosen_contract_ok(
            3, mix_copy, chosen_mix_ok, 3, 14, 17), true);
        expect_bool("rollback all-copy B7 m_gpu0", nc::fused_m_gpu_ok(7, 0, false), false);
        expect_bool("rollback all-copy B8 m_gpu0", nc::fused_m_gpu_ok(8, 0, false), false);
        expect_bool("rollback marked K0 B7", nc::fused_lane_contract_ok(
            0, 0, 0, false, false, 4), false);
        expect_bool("rollback marked K0 B8", nc::fused_lane_contract_ok(
            0, 0, 0, false, false, 4), false);
        expect_bool("rollback all-K0 chosen B7", nc::fused_chosen_contract_ok(
            7, b78_zero, b78_zero, 4, 7, 7, b78_zero, false), false);
        expect_bool("rollback all-K0 chosen B8", nc::fused_chosen_contract_ok(
            8, b78_zero, b78_zero, 4, 8, 8, b78_zero, false), false);
        expect_bool("rollback active GPU K0", nc::fused_lane_contract_ok(
            0, 0, 0, true, false, 4), false);
    }

    if (!failed) std::puts("copy draft: ok");
    return failed != 0;
}
