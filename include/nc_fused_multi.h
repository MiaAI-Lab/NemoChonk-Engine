#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nc {

// Shared draft/verify layout contract.
// Production copy/hybrid total K is capped at 6 (GDP ring8/replay6 are an exact fit for K<=6).
// K=7 needs GDP_SPEC_MAX>=7 plus descriptor/verify/window extension; ring8 is sufficient for T=8.
inline constexpr int DRAFT_MAX_K        = 6;
inline constexpr int DRAFT_PROP_STRIDE  = 6;
inline constexpr int TRUNK_MAX_ROWS     = 7;
inline constexpr int DRAFT_WIN_STRIDE   = 8;
inline constexpr int FUSED_MULTI_MAX_B  = 8;
inline constexpr int DIST_MAX_PAIRS_CAP = 32768;
// Mirrors SequenceState::GDP_RING_SLOTS / GDP_SPEC_MAX; locked by static_assert in nc_types.h/engine.cu.
inline constexpr int MVP_GDP_RING_SLOTS = 8;
inline constexpr int MVP_GDP_SPEC_MAX   = 6;

inline int fused_tp2_multi_max_b(int env_max_b, bool enable_b78) {
    if (env_max_b > 0) return std::max(1, std::min(FUSED_MULTI_MAX_B, env_max_b));
    return enable_b78 ? 8 : 6;
}

inline bool fused_m_gpu_ok(int B, int m_gpu, bool allow_k0) {
    return B >= 2 && B <= FUSED_MULTI_MAX_B && m_gpu >= 0 && m_gpu <= B &&
           (allow_k0 || m_gpu >= 1);
}

inline bool fused_lane_contract_ok(int copy_k, int k_min, int k_max,
                                   bool in_gpu_list, bool allow_k0, int gpu_k_cap) {
    if (gpu_k_cap < 1 || gpu_k_cap > DRAFT_MAX_K ||
        copy_k < 0 || copy_k > DRAFT_MAX_K) {
        return false;
    }
    if (!allow_k0) {
        if (copy_k > 0) return !in_gpu_list;
        if (!in_gpu_list) return false;
        const int km = std::max(0, std::min(gpu_k_cap, k_max));
        return km >= 1;
    }
    if (copy_k > 0) return !in_gpu_list;
    if (in_gpu_list) {
        return k_min >= 1 && k_max >= k_min && k_max <= gpu_k_cap;
    }
    return k_min == 0 && k_max == 0;
}

// The copy-only/K0 graph policy and TP=2 calibration follow ArcFlash (Apache-2.0,
// https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark); this is a separate, reduced implementation,
// not copied bit-identity evidence.
// ArcFlash-derived starting coefficients only; pending NemoChonk GPU measurement.
// These are opt-in cost-model starting points, not a throughput or bit-identity claim.
// DSA context cost is deliberately excluded here and remains additive in the engine.
struct FusedTp2B78Calibration {
    float rho;
    float cost_k2_ms;
    float cost_k3_ms;
    float cliff_16_ms;
    double alloc_dense_ms;
    double alloc_exp_ms;
};

inline bool fused_tp2_b78_calibration(int B, FusedTp2B78Calibration& cal) {
    if (B != 7 && B != 8) return false;
    cal.rho = (B == 7) ? 0.136f : 0.147f;
    cal.cost_k2_ms = 2.60f;
    cal.cost_k3_ms = 2.65f;
    cal.cliff_16_ms = 6.5f;
    cal.alloc_dense_ms = 20.0;
    cal.alloc_exp_ms = 0.690;
    return true;
}

template <typename PosAt>
inline double multi_dsa_context_ms(int B, bool is_spark, PosAt pos_at) {
    double long_ctx_k = 0.0;
    for (int b = 0; b < B; ++b) {
        const auto cur_pos = pos_at(b);
        if (cur_pos > 2048) {
            long_ctx_k += static_cast<double>(cur_pos - 2048) * 1e-3;
        }
    }
    return long_ctx_k * (is_spark ? 0.008 : 0.001);
}

enum class CopyDraftKind : uint8_t {
    None = 0,
    Pure = 1,   // g=0, rows 1..k are Dirac copy
    Hybrid = 2, // g>0 GPU prefix, g+1..k anchored copy suffix
};

// Copy cap policy: Flash + hierarchical copy allows the configured copy ceiling on every batch size.
// The old B<=2 gate hid K=4..6 copies for B=3..6.
inline int copy_cap_max(bool is_flash_tp, bool hier_copy, int max_mtp_k, int env_copy_max_k) {
    if (!is_flash_tp || !hier_copy) return max_mtp_k;
    int env_k = std::max(3, std::min(DRAFT_MAX_K, env_copy_max_k));
    return std::max(max_mtp_k, env_k);
}

// r_cap default: B=2..3 need full 7-row-per-lane copy headroom (14/21 rows) so two copy lanes can
// promote K=6 and mixed 1-2 copy + GPU lanes keep their K3/K4 headroom; B>=4 stays at 5*B capped 32.
// Env override stays clamped to [2B,32] after removing the old 4B upper clamp.
inline int multi_r_cap(int B, int env_rcap) {
    if (B <= 0) return 0;
    int def = (B <= 3) ? std::min(32, 7 * B) : std::min(32, 5 * B);
    if (env_rcap > 0) return std::max(2 * B, std::min(32, env_rcap));
    return def;
}

// Deep copy promotion policy: strong >=6-gram suffix matches on B=2..6 may extend pure copy K to 4..6,
// bounded by the planned copy depth, the 6-token draft ceiling, and KV/row headroom.
inline int deep_copy_promotion_target(int B, int match_len, int copy_k, int kv_headroom) {
    if (B < 2 || B > 6 || match_len < 6 || copy_k < 4 || kv_headroom < 4) return 0;
    return std::min({copy_k, DRAFT_MAX_K, kv_headroom});
}

// Row-budget input for deep copy promotion. Tool-header/close-think lanes are zeroed to used_k=0
// later but still emit one K=0 verify row, so they must reserve 1 row instead of being skipped.
struct DeepCopyPromoLane {
    int  used_k;
    int  copy_k;
    int  match_len;
    int  kv_headroom;
    bool tool_or_close;
};

inline int deep_copy_row_count(const DeepCopyPromoLane& lane) {
    return lane.tool_or_close ? 1 : (lane.used_k + 1);
}

// Promotion row cap: all-copy batches bypass fused multi and have no GPU lanes to starve, so they
// may use the full packed-row cap (clamped <=32). Mixed batches stay within planned r_cap and cap.
inline int deep_copy_promotion_row_cap(int B, bool all_copy, int planned_rcap, int max_packed_rows) {
    (void)B;
    const int packed = std::max(0, std::min(32, max_packed_rows));
    if (all_copy) return packed;
    return std::max(0, std::min(packed, planned_rcap));
}

// Deterministic host planner for B=2..6 deep copy promotion. Updates lane.used_k in place and
// returns the final accounted total rows (including 1-row tool-header/close-think lanes).
inline int plan_deep_copy_promotions(int B, DeepCopyPromoLane* lanes,
                                     int planned_rcap, int max_packed_rows) {
    if (!lanes || B <= 0) return 0;
    int Rtot = 0;
    bool all_copy = true;
    std::vector<int> order;
    order.reserve(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        auto& lane = lanes[b];
        if (lane.tool_or_close) {
            Rtot += 1; // used_k is zeroed later, but the lane still emits one verify row
            continue;
        }
        if (!(lane.used_k > 0 && lane.copy_k > 0)) all_copy = false;
        Rtot += lane.used_k + 1;
        if (lane.used_k > 0 && lane.copy_k > 0) order.push_back(b);
    }
    const int cap = deep_copy_promotion_row_cap(B, all_copy, planned_rcap, max_packed_rows);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (lanes[a].match_len != lanes[b].match_len)
            return lanes[a].match_len > lanes[b].match_len;
        return a < b;
    });
    for (int b : order) {
        auto& lane = lanes[b];
        const int target = deep_copy_promotion_target(
            B, lane.match_len, lane.copy_k, lane.kv_headroom);
        if (target <= lane.used_k) continue;
        const int delta = target - lane.used_k;
        if (Rtot + delta <= cap) {
            lane.used_k = target;
            Rtot += delta;
        }
    }
    return Rtot;
}

// Total fused trunk rows range: copy lanes have fixed total K; GPU lanes start at K=1 and may add
// up to 2*K via d1/d2 plus one d3 K=4 promotion. Explicitly marked static K0 lanes use one row.
inline int fused_r_min(int B, const int32_t* copy_total_k, int m_gpu,
                       const int32_t* k_max = nullptr, bool allow_k0 = false) {
    if (allow_k0 && !k_max) return -1;
    int r = 0;
    for (int b = 0; b < B; ++b) {
        if (copy_total_k && copy_total_k[b] > 0) r += copy_total_k[b] + 1;
        else if (allow_k0 && k_max[b] == 0) r += 1; // marked static K0 => terminal row only
        else r += 2; // GPU lane baseline K=1 => 2 rows
    }
    (void)m_gpu;
    return r;
}

inline int fused_r_max_branch(int r_min, int m_gpu, int r_cap, bool allow_multi_k4 = true,
                              bool allow_k0 = false) {
    if (!allow_k0) {
        return std::min({32, r_cap, r_min + 2 * m_gpu + (allow_multi_k4 ? 1 : 0)});
    }
    if (m_gpu < 0) return 0;
    const int k4_headroom = (allow_multi_k4 && m_gpu > 0) ? 1 : 0;
    return std::min({32, r_cap, r_min + 2 * m_gpu + k4_headroom});
}

inline int fused_branch_count(int r_min, int r_max) {
    return (r_max >= r_min) ? (r_max - r_min + 1) : 0;
}

// Stable CUDA graph cache keys. Runtime fields (copy_total_k, gpu_lanes, greedy_mask) are uploaded
// in d_multi_cfg and read from device memory on every replay, so they must not multiply graph
// cache entries. Split-trunk root graphs depend only on capture-shape flags; trunk graphs are
// shared by (B, R, long_ctx) across every root/batch composition.
struct FusedMultiGraphKeyInput {
    bool     split_trunk;
    int      B;
    int      m_gpu;
    int      max_local_k;
    int      r_min;
    int      r_max_branch;
    bool     allow_multi_k4;
    bool     use_draft;
    bool     long_ctx;
    const int32_t* copy_total_k; // runtime-only, not folded into the key
    const int32_t* gpu_lanes;    // runtime-only, not folded into the key
    uint32_t greedy_mask;        // runtime-only, not folded into the key
    bool     allow_k0;
};

inline uint64_t fused_multi_root_graph_key(const FusedMultiGraphKeyInput& in) {
    // Domain tags stay disjoint from the B=1 fused key tag (4ULL<<60) and trunk key tag (7ULL<<60).
    uint64_t k = in.split_trunk ? (5ULL << 60) : (6ULL << 60);
    k |= static_cast<uint64_t>(in.m_gpu & 0xFF);
    k |= static_cast<uint64_t>(in.max_local_k & 0xFFFF) << 8;
    if (!in.split_trunk) {
        k |= static_cast<uint64_t>(in.B & 0xFF) << 24;
        k |= static_cast<uint64_t>(in.r_min & 0xFF) << 32;
        k |= static_cast<uint64_t>(in.r_max_branch & 0xFF) << 40;
    }
    k |= static_cast<uint64_t>(in.allow_multi_k4 ? 1u : 0u) << 48;
    k |= static_cast<uint64_t>(in.use_draft ? 1u : 0u) << 49;
    k |= static_cast<uint64_t>(in.long_ctx ? 1u : 0u) << 50;
    k |= static_cast<uint64_t>(in.allow_k0 ? 1u : 0u) << 51;
    return k;
}

inline uint64_t fused_trunk_graph_key(int B, int R, bool long_ctx, bool allow_k0 = false) {
    return (7ULL << 60) |
           static_cast<uint64_t>(B & 0xFF) |
           (static_cast<uint64_t>(R & 0xFF) << 8) |
           (static_cast<uint64_t>(long_ctx ? 1u : 0u) << 16) |
           (static_cast<uint64_t>(allow_k0 ? 1u : 0u) << 17);
}

static_assert((4ULL << 60) != (5ULL << 60) && (5ULL << 60) != (6ULL << 60) &&
              (6ULL << 60) != (7ULL << 60), "graph cache key domain tags must be disjoint");
static_assert(TRUNK_MAX_ROWS <= 32 && DRAFT_MAX_K + 1 == TRUNK_MAX_ROWS,
              "packed trunk row bound must cover max draft depth + 1");

// Host fail-closed check of the device-written chosen total K array: copy lanes must keep their
// fixed planned total K, GPU lanes must stay within the runtime GPU cap, and total R must hit a
// captured trunk branch in [r_min, r_max]. Marked static K0 lanes emit only their terminal row.
inline bool fused_chosen_contract_ok(int B, const int32_t* copy_total_k,
                                     const int32_t* chosen_total_k, int gpu_k_cap,
                                     int r_min, int r_max,
                                     const int32_t* k_max = nullptr, bool allow_k0 = false) {
    if (!allow_k0) {
        if (B < 2 || B > FUSED_MULTI_MAX_B || !copy_total_k || !chosen_total_k ||
            gpu_k_cap < 1 || gpu_k_cap > DRAFT_MAX_K || r_min < 1 || r_max < r_min) {
            return false;
        }
        int R = 0;
        for (int b = 0; b < B; ++b) {
            const int k = chosen_total_k[b];
            const int ck = copy_total_k[b];
            if (k < 1 || k > DRAFT_MAX_K || ck < 0 || ck > DRAFT_MAX_K) return false;
            if (ck > 0) {
                if (k != ck) return false;
            } else if (k > gpu_k_cap) {
                return false;
            }
            R += k + 1;
        }
        return R >= r_min && R <= r_max;
    }
    if (B < 2 || B > FUSED_MULTI_MAX_B || !copy_total_k || !chosen_total_k ||
        gpu_k_cap < 1 || gpu_k_cap > DRAFT_MAX_K ||
        r_min < 1 || r_min > 32 || r_max < 1 || r_max > 32 || r_max < r_min ||
        (allow_k0 && !k_max)) {
        return false;
    }
    int R = 0;
    for (int b = 0; b < B; ++b) {
        const int k = chosen_total_k[b];
        const int ck = copy_total_k[b];
        if (k < 0 || k > DRAFT_MAX_K || ck < 0 || ck > DRAFT_MAX_K) return false;
        if (ck == 0 && k_max && (k_max[b] < 0 || k_max[b] > DRAFT_MAX_K)) return false;
        if (ck > 0) {
            if (k != ck) return false;
        } else if (allow_k0 && k_max[b] == 0) {
            if (k != 0) return false;
        } else {
            // Active GPU lanes never use K0, even when K0 is enabled for other lanes.
            if (k < 1 || k > gpu_k_cap) return false;
            if (k_max && k > k_max[b]) return false;
        }
        R += k + 1;
    }
    if (R < 1 || R > 32 || R < r_min || R > r_max) return false;
    return true;
}

#ifdef __CUDACC__
#define NC_FUSED_MULTI_HD __host__ __device__
#else
#define NC_FUSED_MULTI_HD
#endif

// Pure descriptor layout shared by the host contract tests and the device finalizer.
struct FusedMultiRowLayout {
    int32_t prop_mode;
    int32_t prop_slot;
    int32_t draft_win_idx;
};

NC_FUSED_MULTI_HD inline FusedMultiRowLayout fused_multi_row_layout(
    int b, int k, bool is_copy, int row_pos) {
    FusedMultiRowLayout out{0, -1, -1};
    if (k > 0 && row_pos >= 0 && row_pos < k) {
        out.prop_mode = is_copy ? 1 : 2;
        out.prop_slot = is_copy ? -1 : b * DRAFT_PROP_STRIDE + row_pos;
        out.draft_win_idx = b * DRAFT_WIN_STRIDE + row_pos + 1;
    }
    return out;
}

NC_FUSED_MULTI_HD inline int fused_multi_lane_prop_mode(int k, bool is_copy) {
    if (k <= 0) return 0;
    return is_copy ? 1 : 2;
}

#undef NC_FUSED_MULTI_HD

// Exact/worst-case sparse pair gate: only sparse-prefix GPU rows produce pairs; pure copy rows (k_sparse=0) do not.
inline bool pair_gate_ok(int worst_sparse_lane_rows, int max_local_k, int cap) {
    if (worst_sparse_lane_rows < 0 || max_local_k <= 0 || cap <= 0) return false;
    return static_cast<int64_t>(worst_sparse_lane_rows) * static_cast<int64_t>(max_local_k) <=
           static_cast<int64_t>(cap);
}

inline bool rdma_verify_pair_bytes_ok(int R, int max_p, size_t slot_cap) {
    if (R <= 0 || max_p < 0) return false;
    const size_t header = 16u + static_cast<size_t>(R) * 32u; // RdmaVerifySummary is 32 B
    if (header >= slot_cap) return false;
    return static_cast<size_t>(max_p) * 8u <= slot_cap - header;
}

inline bool gdp_k_layout_ok(int ring_slots, int spec_max, int k_max) {
    if (ring_slots <= 0 || spec_max <= 0 || k_max <= 0) return false;
    // K drafts => T=K+1 conv rows written into the ring and K SSM replay records (t=1..K).
    // Ring8/spec6 fit K=6; K=7 needs spec>=7 (ring8 already suffices for T=8); K=8 needs ring>=9.
    return ring_slots >= k_max + 1 && spec_max >= k_max;
}

inline int trunk_score_stride_for(int64_t score_cap, int r_max) {
    if (r_max <= 0 || r_max > 32 || score_cap <= 0) return 0;
    return static_cast<int>((score_cap / r_max) & ~int64_t(15));
}

inline bool desc_layout_ok(int B, int max_props) {
    if (B <= 0 || B > FUSED_MULTI_MAX_B || max_props <= 0) return false;
    // Highest proposal slot is (B-1)*DRAFT_PROP_STRIDE + (DRAFT_MAX_K-1).
    return (B - 1) * DRAFT_PROP_STRIDE + (DRAFT_MAX_K - 1) < max_props;
}

// Strong invariant check shared by KvPagePool::verify_invariants() and host tests.
template <typename RefVec, typename FreeVec, typename SlotVec>
inline bool kv_pool_invariants_ok(int page_capacity,
                                  const RefVec& refcount,
                                  const FreeVec& free_list,
                                  const SlotVec& slot_pages) {
    if (page_capacity <= 0) return true;
    if (static_cast<int>(refcount.size()) != page_capacity) return false;

    std::vector<uint8_t> seen_free(static_cast<size_t>(page_capacity), 0u);
    for (uint32_t phys : free_list) {
        if (phys >= static_cast<uint32_t>(page_capacity)) return false;
        if (seen_free[phys]) return false;
        if (refcount[phys] != 0u) return false;
        seen_free[phys] = 1u;
    }

    int active_cnt = 0;
    for (int i = 0; i < page_capacity; ++i) {
        if (refcount[static_cast<size_t>(i)] > 0u) active_cnt++;
    }
    if (active_cnt + static_cast<int>(free_list.size()) != page_capacity) return false;

    std::vector<int> slot_refs(static_cast<size_t>(page_capacity), 0);
    std::vector<uint8_t> seen_in_slot(static_cast<size_t>(page_capacity), 0u);
    for (const auto& sp : slot_pages) {
        std::fill(seen_in_slot.begin(), seen_in_slot.end(), 0u);
        for (uint32_t phys : sp) {
            if (phys >= static_cast<uint32_t>(page_capacity)) return false;
            if (refcount[phys] == 0u) return false;
            if (seen_in_slot[phys]) return false; // duplicate physical page inside one slot
            seen_in_slot[phys] = 1u;
            slot_refs[phys]++;
        }
    }
    for (int i = 0; i < page_capacity; ++i) {
        if (slot_refs[static_cast<size_t>(i)] > static_cast<int>(refcount[static_cast<size_t>(i)])) return false;
    }
    return true;
}

} // namespace nc
