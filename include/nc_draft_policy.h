#pragma once

#include <algorithm>
#include <cstdlib>

namespace nc {

enum class DraftDescriptorPath : unsigned char {
    FusedConditional = 0,
    FusedMulti = 1,
    AdaptiveChain = 2,
    Chain = 3,
    LegacyDepth = 4,
};

struct DraftPolicyInput {
    float target_temperature = 1.0f;
    float target_min_p = 0.0f;
    float env_temperature_scale = 0.92f;
    float env_min_p = -1.0f;
    float nano_temperature_scale = 0.92f;
    float nano_min_p = -1.0f;
    bool has_temperature_override = false;
    bool fitq2_tp2 = false;
    bool fitq2_tp4 = false;
    bool flash_tp = false;
    bool legacy = false;
    DraftDescriptorPath path = DraftDescriptorPath::LegacyDepth;
};

struct DraftPolicyValues {
    float temperature = 0.0f;
    float min_p = 0.0f;
};

inline bool draft_policy_legacy_enabled(const char* env) {
    return env != nullptr && std::atoi(env) != 0;
}

inline bool draft_path_is_fused(DraftDescriptorPath path) {
    return path == DraftDescriptorPath::FusedConditional ||
           path == DraftDescriptorPath::FusedMulti;
}

// Only proposal descriptors use this policy. Target verification keeps the request's
// original temperature/min_p and the existing top_p and RDMA behavior.
inline DraftPolicyValues make_draft_policy(const DraftPolicyInput& in) {
    DraftPolicyValues out;
    float scale = in.env_temperature_scale;
    // Temperature scaling is shared by every path; legacy only restores the
    // path-specific min_p caps below.
    if ((in.fitq2_tp2 || in.fitq2_tp4) && !in.has_temperature_override) {
        scale = in.target_temperature >= 0.85f ? 0.97f : 0.90f;
    } else if (!in.flash_tp && !in.has_temperature_override) {
        scale = in.nano_temperature_scale;
    }
    out.temperature = std::max(0.05f, in.target_temperature * scale);

    if (in.env_min_p >= 0.0f) {
        out.min_p = in.env_min_p;
        return out;
    }
    if (in.nano_min_p >= 0.0f) {
        out.min_p = in.nano_min_p;
        return out;
    }
    const bool fitq2_fused_cap = in.fitq2_tp2 &&
                                 (!in.legacy || draft_path_is_fused(in.path));
    const float cap = fitq2_fused_cap ? 0.01f : 0.002f;
    out.min_p = in.target_min_p > 0.0f
        ? std::min(in.target_min_p, cap)
        : 0.002f;
    return out;
}

} // namespace nc
