#pragma once

// Long-context decode search cut in four (NC_DECODE_DSA_CUT4, off by default, Flash TP=4 only).
//
// The four boxes hold the same index of a conversation. With the setting on, box r scores and picks only the
// tiles [r*tiles/4, (r+1)*tiles/4) of a long conversation (a tile is 32 tokens), the boxes exchange their best
// 2,048 entries per row, and every box picks the best 2,048 of these 4 x 2,048.
//
// Two decisions, kept apart on purpose:
//   - WHETHER the exchange is recorded (dsa_cut4_applies) depends only on the settings and on the shape of the
//     step. All boxes record the same step, so either all of them exchange or none does.
//   - WHICH conversations are cut (dsa_cut4_lane_cut) is decided on the GPU at every replay from the lengths in
//     the SmqaLaneBatch. It changes neither the size nor the number of transfers.
// No CUDA dependency: also used by the planner's cost (nc_fused_multi.h) and by the host tests.

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define NC_DSA_CUT4_HD __host__ __device__ __forceinline__
#else
#define NC_DSA_CUT4_HD inline
#endif

namespace nc {

inline constexpr int DSA_CUT4_WORLD         = 4;
inline constexpr int DSA_CUT4_TOPK          = 2048;
inline constexpr int DSA_CUT4_MAX_ROWS      = 32;    // per step (same limit as the wide decode search)
inline constexpr int DSA_CUT4_MAX_LANE_ROWS = 8;     // per conversation (same limit as the wide decode search)
inline constexpr int DSA_CUT4_MIN_L_DEFAULT = 32768;
// Per row and box: 2,048 int32 indices, then their 2,048 float scores.
inline constexpr uint32_t DSA_CUT4_ROW_BYTES = static_cast<uint32_t>(DSA_CUT4_TOPK) * 8u; // 16,384 B

// The two settings. The launchers take them as an argument, only the engine reads the environment.
struct DsaCut4Cfg {
    bool on    = false;                  // NC_DECODE_DSA_CUT4
    int  min_l = DSA_CUT4_MIN_L_DEFAULT; // NC_DECODE_DSA_CUT4_MIN_L: a shorter conversation is not cut
};

inline DsaCut4Cfg parse_dsa_cut4_env(const char* on, const char* min_l) {
    DsaCut4Cfg cfg;
    cfg.on = (on != nullptr) && (std::atoi(on) != 0);
    const int v = (min_l != nullptr) ? std::atoi(min_l) : 0;
    if (v > 0) cfg.min_l = v;
    return cfg;
}

// What every rank must have in common, compared once at start-up (NemoChonkEngine::init).
struct DsaCut4Start {
    int32_t on    = 0; // NC_DECODE_DSA_CUT4
    int32_t min_l = DSA_CUT4_MIN_L_DEFAULT; // NC_DECODE_DSA_CUT4_MIN_L
    int32_t wide  = 1; // NC_DECODE_DSA_WIDE
};

// Compares the settings of all ranks (index = rank) with those of rank 0. Empty if the start may go on, else one line
// that names every difference. With the setting off on every rank nothing is exchanged and every other value is fine.
inline std::string dsa_cut4_start_error(const std::vector<DsaCut4Start>& all) {
    bool any_on = false;
    for (const DsaCut4Start& s : all) any_on = any_on || (s.on != 0);
    std::string diff;
    if (!any_on) return diff;
    for (size_t r = 1; r < all.size(); ++r) {
        auto check = [&](const char* name, int32_t v, int32_t v0) {
            if (v == v0) return;
            if (!diff.empty()) diff += "; ";
            diff += std::string(name) + " is " + std::to_string(v) + " on rank " + std::to_string(r) + " and " +
                    std::to_string(v0) + " on rank 0";
        };
        check("NC_DECODE_DSA_CUT4", all[r].on, all[0].on);
        check("NC_DECODE_DSA_CUT4_MIN_L", all[r].min_l, all[0].min_l);
        check("NC_DECODE_DSA_WIDE", all[r].wide, all[0].wide);
    }
    return diff;
}

// Kernel argument of the score and picking kernels. rank < 0: nothing is cut, the kernels do the whole search.
struct DsaCut4Part {
    int rank  = -1;
    int min_l = DSA_CUT4_MIN_L_DEFAULT;
};

struct DsaCut4Range {
    int beg;
    int end;
};

// Settings and shape only, never a length: see above.
inline bool dsa_cut4_applies(const DsaCut4Cfg& cfg, int world, bool wide_ready, bool long_ctx,
                             int num_lanes, int max_rows, int total_rows, int dsa_n_heads, int topk) {
    const int rows = (total_rows > 0) ? total_rows : num_lanes * max_rows;
    return cfg.on && world == DSA_CUT4_WORLD && wide_ready && long_ctx &&
           dsa_n_heads == 8 && topk == DSA_CUT4_TOPK && num_lanes > 0 &&
           max_rows > 0 && max_rows <= DSA_CUT4_MAX_LANE_ROWS && rows <= DSA_CUT4_MAX_ROWS;
}

// Every row of a cut conversation sees more than topk tokens, so the four parts together always hold topk entries.
NC_DSA_CUT4_HD bool dsa_cut4_lane_cut(int start_pos, int rows, int topk, int min_l) {
    return start_pos + 1 > topk && start_pos + rows >= min_l;
}

// Tiles that this box scores for a conversation.
NC_DSA_CUT4_HD DsaCut4Range dsa_cut4_tiles(const DsaCut4Part& part, int start_pos, int rows, int topk) {
    const int tiles = (start_pos + rows + 31) >> 5;
    DsaCut4Range r;
    if (part.rank < 0 || !dsa_cut4_lane_cut(start_pos, rows, topk, part.min_l)) {
        r.beg = 0;
        r.end = tiles;
    } else {
        r.beg = (part.rank * tiles) / DSA_CUT4_WORLD;
        r.end = ((part.rank + 1) * tiles) / DSA_CUT4_WORLD;
    }
    return r;
}

// Tokens [beg, end) among which this box picks for row t. The last box ends at the row's own limit start_pos + t + 1.
NC_DSA_CUT4_HD DsaCut4Range dsa_cut4_row_tokens(const DsaCut4Part& part, int start_pos, int rows, int t, int topk) {
    const DsaCut4Range tiles = dsa_cut4_tiles(part, start_pos, rows, topk);
    const int valid_len = start_pos + t + 1;
    DsaCut4Range r;
    r.beg = tiles.beg << 5;
    r.end = tiles.end << 5;
    if (r.end > valid_len) r.end = valid_len;
    if (r.beg > r.end) r.beg = r.end;
    return r;
}

} // namespace nc
