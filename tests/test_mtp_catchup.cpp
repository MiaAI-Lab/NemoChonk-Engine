#include "nc_tp.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace nc;

namespace {

int failures = 0;

void expect(bool ok, const char* name) {
    if (!ok) {
        std::printf("FAIL %s\n", name);
        ++failures;
    }
}

void test_env_and_fallback() {
    expect(!tp_mtp_catchup_nobcast_enabled(nullptr), "unset defaults off");
    expect(!tp_mtp_catchup_nobcast_enabled(""), "empty defaults off");
    expect(!tp_mtp_catchup_nobcast_enabled("0"), "zero kills local path");
    expect(!tp_mtp_catchup_nobcast_enabled("invalid"), "invalid defaults off");
    expect(tp_mtp_catchup_nobcast_enabled("1"), "one opts in");
    expect(tp_mtp_catchup_nobcast_enabled("-1"), "nonzero opts in");

    for (int tp = 0; tp <= 1; ++tp) {
        for (int master = 0; master <= 1; ++master) {
            for (int cache = 0; cache <= 1; ++cache) {
                for (int enabled = 0; enabled <= 1; ++enabled) {
                    const bool want = tp && master && cache && enabled;
                    expect(tp_mtp_catchup_local_requested(tp, master, cache, enabled) == want,
                           "local request truth table");
                }
            }
        }
    }
    expect(tp_mtp_catchup_slot_source_usable(7, false, false), "trunk row needs no slot sync");
    expect(!tp_mtp_catchup_slot_source_usable(-1, false, true), "unsynced slot falls back");
    expect(!tp_mtp_catchup_slot_source_usable(-1, true, false), "missing slot falls back");
    expect(tp_mtp_catchup_slot_source_usable(-1, true, true), "synced slot is local");
}

void test_conditional_skip_flags() {
    int a = 0, b = 0;
    expect(tp_mtp_hidden_broadcast_skipped(&a, &a), "identical hidden buffer skips");
    expect(!tp_mtp_hidden_broadcast_skipped(&a, &b), "distinct hidden buffer broadcasts");
    expect(tp_mtp_hidden_broadcast_skipped(nullptr, nullptr), "null pointer comparison is unchanged");

    for (int mm = 0; mm <= 1; ++mm) {
        for (int skip = 0; skip <= 1; ++skip) {
            for (int row_par = 0; row_par <= 1; ++row_par) {
                const int32_t flags = tp_mtp_cache_only_flags(mm, skip, row_par);
                expect(flags == (mm | (skip << 1) | (row_par << 2)), "legacy flag bits unchanged");
                expect(tp_mtp_cache_only_flag(flags, TP_MTP_CACHE_ONLY_HAS_MM) == static_cast<bool>(mm),
                       "has_mm decode");
                expect(tp_mtp_cache_only_flag(flags, TP_MTP_CACHE_ONLY_SKIP_H) == static_cast<bool>(skip),
                       "conditional hidden skip decode");
                expect(tp_mtp_cache_only_flag(flags, TP_MTP_CACHE_ONLY_ROW_PAR) == static_cast<bool>(row_par),
                       "row-parallel decode");
            }
        }
    }
    expect(!tp_mtp_cache_lanes_local_h(0), "legacy lanes command has no local flag");
    expect(tp_mtp_cache_lanes_local_h(TP_MTP_CACHE_LANES_LOCAL_H), "local lanes flag decode");
}

void test_sources_and_payload() {
    expect(tp_mtp_slot_hidden_source(0) == -1, "slot zero encoding");
    expect(tp_mtp_slot_hidden_source(7) == -8, "slot seven encoding");
    expect(tp_mtp_catchup_hidden_source(0, 3, 19) == -4, "first row uses slot hidden");
    expect(tp_mtp_catchup_hidden_source(1, 3, 19) == 19, "second row uses trunk row zero");
    expect(tp_mtp_catchup_hidden_source(4, 3, 19) == 22, "later row uses preceding trunk row");

    expect(tp_mtp_catchup_source_valid(0, 32, 8), "first trunk row valid");
    expect(tp_mtp_catchup_source_valid(31, 32, 8), "last trunk row valid");
    expect(!tp_mtp_catchup_source_valid(32, 32, 8), "trunk overflow rejected");
    expect(tp_mtp_catchup_source_valid(-1, 32, 8), "first slot valid");
    expect(tp_mtp_catchup_source_valid(-8, 32, 8), "last slot valid");
    expect(!tp_mtp_catchup_source_valid(-9, 32, 8), "slot overflow rejected");
    expect(!tp_mtp_catchup_source_valid(std::numeric_limits<int32_t>::min(), 32, 8),
           "minimum int source rejected without overflow");

    constexpr int lanes = 3, rows = 5;
    const size_t legacy = static_cast<size_t>(lanes) * sizeof(TpLaneWire);
    const size_t local = legacy + static_cast<size_t>(rows) * sizeof(TpMtpCatchupRowWire);
    expect(tp_mtp_catchup_payload_bytes(lanes, rows, false) == legacy, "legacy payload size unchanged");
    expect(tp_mtp_catchup_payload_bytes(lanes, rows, true) == local, "local payload appends row wires");
    expect(tp_mtp_catchup_payload_size_valid(legacy, lanes, rows, false), "legacy payload accepted");
    expect(tp_mtp_catchup_payload_size_valid(local, lanes, rows, true), "local payload accepted");
    expect(!tp_mtp_catchup_payload_size_valid(local, lanes, rows, false), "legacy rejects appended rows");
    expect(!tp_mtp_catchup_payload_size_valid(legacy, lanes, rows, true), "local rejects missing rows");
    expect(!tp_mtp_catchup_payload_size_valid(local + 1, lanes, rows, true), "trailing bytes rejected");
    expect(!tp_mtp_catchup_payload_size_valid(0, -1, rows, true), "negative lanes rejected");
    expect(!tp_mtp_catchup_payload_size_valid(0, lanes, -1, true), "negative rows rejected");

    expect(tp_mtp_catchup_graph_allowed(true, false), "legacy graph eligibility retained");
    expect(!tp_mtp_catchup_graph_allowed(false, false), "legacy allow_graph retained");
    expect(!tp_mtp_catchup_graph_allowed(true, true), "local metadata stays eager");
    expect(!tp_mtp_catchup_graph_allowed(false, true), "local graph remains disabled");
}

void test_batched_bit_identical() {
    struct Lane {
        int slot;
        int trunk_row0;
        int catchup_row0;
        int rows;
        int j0;
        int start_pos;
    };
    const Lane lanes[] = {
        {2, 0, 0, 3, 0, 1048570},
        {0, 3, 3, 3, 1, 8191},
        {1, 6, 5, 2, 0, 123456},
    };
    std::vector<int> tokens;
    std::vector<int32_t> sources;
    std::vector<TpLaneWire> wire_lanes;
    for (const auto& lane : lanes) {
        wire_lanes.push_back(TpLaneWire{lane.slot, lane.catchup_row0,
                                       lane.rows - lane.j0, lane.start_pos});
        for (int j = lane.j0; j < lane.rows; ++j) {
            tokens.push_back(1000 + lane.slot * 100 + j);
            sources.push_back(tp_mtp_catchup_hidden_source(j, lane.slot, lane.trunk_row0));
        }
    }
    expect(tokens.size() == 7 && sources.size() == tokens.size(), "batched row count");
    expect(wire_lanes[0].start_pos == 1048570, "1M-context position remains exact");
    expect(wire_lanes[1].row0 == 3 && wire_lanes[1].rows == 2, "conditional repair lane shape");

    constexpr int D = 4;
    std::vector<uint16_t> final_hidden(8 * D), slot_hidden(3 * D);
    for (size_t i = 0; i < final_hidden.size(); ++i) {
        final_hidden[i] = static_cast<uint16_t>(0x3f80 + i * 37);
    }
    for (size_t i = 0; i < slot_hidden.size(); ++i) {
        slot_hidden[i] = static_cast<uint16_t>(0xbf80 + i * 53);
    }
    final_hidden[0] = 0x7fc0; // NaN payload must survive unchanged.
    final_hidden[1] = 0x7f80; // Infinity.
    final_hidden[2] = 0x8000; // Negative zero.
    slot_hidden[0] = 0x0001;  // Subnormal.

    std::vector<uint16_t> legacy(tokens.size() * D), local(tokens.size() * D);
    size_t row = 0;
    for (const auto& lane : lanes) {
        for (int j = lane.j0; j < lane.rows; ++j, ++row) {
            const uint16_t* src = (j == 0)
                ? slot_hidden.data() + lane.slot * D
                : final_hidden.data() + (lane.trunk_row0 + j - 1) * D;
            std::memcpy(legacy.data() + row * D, src, D * sizeof(uint16_t));
        }
    }
    for (size_t i = 0; i < sources.size(); ++i) {
        const int32_t source = sources[i];
        const uint16_t* src = (source >= 0)
            ? final_hidden.data() + static_cast<size_t>(source) * D
            : slot_hidden.data() + static_cast<size_t>(-1 - source) * D;
        std::memcpy(local.data() + i * D, src, D * sizeof(uint16_t));
    }
    expect(std::memcmp(legacy.data(), local.data(), legacy.size() * sizeof(uint16_t)) == 0,
           "rank-local reconstruction is bit-identical");

    std::vector<uint8_t> payload(tp_mtp_catchup_payload_bytes(3, 7, true));
    std::memcpy(payload.data(), wire_lanes.data(), wire_lanes.size() * sizeof(TpLaneWire));
    for (size_t i = 0; i < sources.size(); ++i) {
        const TpMtpCatchupRowWire wire{tokens[i], sources[i]};
        std::memcpy(payload.data() + wire_lanes.size() * sizeof(TpLaneWire) + i * sizeof(wire),
                    &wire, sizeof(wire));
    }
    const auto* decoded_lanes = reinterpret_cast<const TpLaneWire*>(payload.data());
    const auto* decoded_rows = reinterpret_cast<const TpMtpCatchupRowWire*>(
        payload.data() + wire_lanes.size() * sizeof(TpLaneWire));
    expect(std::memcmp(decoded_lanes, wire_lanes.data(), wire_lanes.size() * sizeof(TpLaneWire)) == 0,
           "batched lane wire round trip");
    for (size_t i = 0; i < sources.size(); ++i) {
        expect(decoded_rows[i].token_id == tokens[i] && decoded_rows[i].hidden_source == sources[i],
               "token/source wire round trip");
    }
}

} // namespace

int main() {
    test_env_and_fallback();
    test_conditional_skip_flags();
    test_sources_and_payload();
    test_batched_bit_identical();
    if (failures != 0) {
        std::printf("test_mtp_catchup: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_mtp_catchup: all checks passed\n");
    return 0;
}
