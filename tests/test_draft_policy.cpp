#include "nc_draft_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using nc::DraftDescriptorPath;
using nc::DraftPolicyInput;
using nc::DraftPolicyValues;

namespace {

constexpr DraftDescriptorPath kPaths[] = {
    DraftDescriptorPath::FusedConditional,
    DraftDescriptorPath::FusedMulti,
    DraftDescriptorPath::AdaptiveChain,
    DraftDescriptorPath::Chain,
    DraftDescriptorPath::LegacyDepth,
};

int failures = 0;

void expect(bool ok, const char* name) {
    if (!ok) {
        std::printf("FAIL %s\n", name);
        ++failures;
    }
}

bool near(float got, float want, float eps = 1e-6f) {
    return std::abs(got - want) <= eps;
}

DraftPolicyInput fitq2_input(float temperature, float min_p) {
    DraftPolicyInput in;
    in.target_temperature = temperature;
    in.target_min_p = min_p;
    in.env_temperature_scale = 0.92f;
    in.nano_temperature_scale = 0.83f;
    in.fitq2_tp2 = true;
    in.flash_tp = true;
    return in;
}

float reference_main_temperature(const DraftPolicyInput& in) {
    float scale = in.env_temperature_scale;
    if ((in.fitq2_tp2 || in.fitq2_tp4) && !in.has_temperature_override) {
        scale = in.target_temperature >= 0.85f ? 0.97f : 0.90f;
    } else if (!in.flash_tp && !in.has_temperature_override) {
        scale = in.nano_temperature_scale;
    }
    return std::max(0.05f, in.target_temperature * scale);
}

void test_main_temperature_parity() {
    for (bool legacy : {false, true}) {
        for (auto path : kPaths) {
            for (int fitq_mode = 0; fitq_mode < 3; ++fitq_mode) {
                for (bool flash : {false, true}) {
                    for (bool override : {false, true}) {
                        for (float temperature : {0.7f, 1.0f}) {
                            DraftPolicyInput in;
                            in.target_temperature = temperature;
                            in.env_temperature_scale = 0.80f;
                            in.nano_temperature_scale = 0.83f;
                            in.fitq2_tp2 = fitq_mode == 1;
                            in.fitq2_tp4 = fitq_mode == 2;
                            in.flash_tp = flash;
                            in.has_temperature_override = override;
                            in.legacy = legacy;
                            in.path = path;
                            const DraftPolicyValues out = nc::make_draft_policy(in);
                            expect(near(out.temperature, reference_main_temperature(in)),
                                   "temperature matches main in default and legacy modes");
                        }
                    }
                }
            }
        }
    }
}

void test_fused_fallback_unification() {
    for (auto path : kPaths) {
        DraftPolicyInput in = fitq2_input(1.0f, 0.005f);
        in.path = path;
        DraftPolicyValues out = nc::make_draft_policy(in);
        expect(near(out.temperature, 0.97f) && near(out.min_p, 0.005f),
               "FITQ2 TP2 T=1 defaults match across paths");

        in.target_temperature = 0.7f;
        in.target_min_p = 0.02f;
        out = nc::make_draft_policy(in);
        expect(near(out.temperature, 0.63f) && near(out.min_p, 0.01f),
               "FITQ2 TP2 T=0.7 and min_p cap match across paths");

        in.target_min_p = 0.0f;
        out = nc::make_draft_policy(in);
        expect(near(out.min_p, 0.002f), "zero target min_p retains existing draft floor");

        in.target_temperature = 1.0f;
        in.target_min_p = 0.02f;
        in.fitq2_tp2 = false;
        in.fitq2_tp4 = true;
        out = nc::make_draft_policy(in);
        expect(near(out.temperature, 0.97f) && near(out.min_p, 0.002f),
               "FITQ2 TP4 retains its existing min_p cap on every path");
    }

    for (int depth = 0; depth < 6; ++depth) {
        for (auto path : kPaths) {
            DraftPolicyInput in = fitq2_input(1.0f, 0.02f);
            in.path = path;
            in.has_temperature_override = true;
            in.env_temperature_scale = 0.80f + 0.01f * depth;
            in.env_min_p = 0.003f + 0.0005f * depth;
            const DraftPolicyValues out = nc::make_draft_policy(in);
            expect(near(out.temperature, in.env_temperature_scale) &&
                   near(out.min_p, in.env_min_p),
                   "per-depth explicit temperature/min_p overrides match across paths");
        }
    }
}

void test_legacy_and_nano_fallbacks() {
    expect(!nc::draft_policy_legacy_enabled(nullptr), "policy legacy unset defaults to unified path");
    expect(!nc::draft_policy_legacy_enabled(""), "policy legacy empty defaults to unified path");
    expect(!nc::draft_policy_legacy_enabled("0"), "policy legacy zero defaults to unified path");
    expect(!nc::draft_policy_legacy_enabled("invalid"), "policy legacy invalid defaults to unified path");
    expect(nc::draft_policy_legacy_enabled("1"), "policy legacy one selects fallback");
    expect(nc::draft_policy_legacy_enabled("-1"), "policy legacy nonzero selects fallback");

    for (auto path : kPaths) {
        DraftPolicyInput in = fitq2_input(1.0f, 0.02f);
        in.path = path;
        in.legacy = true;
        const DraftPolicyValues out = nc::make_draft_policy(in);
        const bool fused = nc::draft_path_is_fused(path);
        expect(near(out.temperature, 0.97f) &&
               near(out.min_p, fused ? 0.01f : 0.002f),
               "legacy switch restores main min_p caps without changing temperature");

        in.target_temperature = 0.7f;
        const DraftPolicyValues low_t = nc::make_draft_policy(in);
        expect(near(low_t.temperature, 0.63f),
               "legacy switch preserves main low-temperature scaling");

        in.has_temperature_override = true;
        in.env_temperature_scale = 0.80f;
        in.env_min_p = 0.004f;
        const DraftPolicyValues overridden = nc::make_draft_policy(in);
        expect(near(overridden.temperature, 0.56f) && near(overridden.min_p, 0.004f),
               "explicit overrides win in legacy mode");
    }

    for (auto path : kPaths) {
        DraftPolicyInput in = fitq2_input(1.0f, 0.02f);
        in.fitq2_tp2 = false;
        in.fitq2_tp4 = true;
        in.legacy = true;
        in.path = path;
        const DraftPolicyValues out = nc::make_draft_policy(in);
        expect(near(out.temperature, 0.97f) && near(out.min_p, 0.002f),
               "legacy FITQ2 TP4 preserves main temperature and min_p on every path");
    }

    for (bool legacy : {false, true}) {
        for (auto path : kPaths) {
            DraftPolicyInput in;
            in.target_temperature = 1.0f;
            in.target_min_p = 0.02f;
            in.env_temperature_scale = 0.92f;
            in.nano_temperature_scale = 0.83f;
            in.flash_tp = false;
            in.legacy = legacy;
            in.path = path;
            const bool nano_min_p_path = path == DraftDescriptorPath::Chain ||
                                         path == DraftDescriptorPath::LegacyDepth;
            in.nano_min_p = nano_min_p_path ? 0.007f : -1.0f;
            const DraftPolicyValues out = nc::make_draft_policy(in);
            expect(near(out.temperature, 0.83f), "non-Flash temperature tune remains intact");
            expect(near(out.min_p, nano_min_p_path ? 0.007f : 0.002f),
                   "Nano min_p override remains limited to its original paths");
        }
    }
}

std::array<double, 8> normalized_distribution(const std::array<float, 8>& logits,
                                               double temperature, double min_p) {
    std::array<double, 8> out{};
    const double max_logit = *std::max_element(logits.begin(), logits.end());
    const double cutoff = max_logit + temperature * std::log(min_p);
    double z = 0.0;
    for (size_t v = 0; v < logits.size(); ++v) {
        if (static_cast<double>(logits[v]) >= cutoff) {
            out[v] = std::exp((static_cast<double>(logits[v]) - max_logit) / temperature);
            z += out[v];
        }
    }
    for (double& p : out) p /= z;
    return out;
}

double check_exact_marginal(const std::array<double, 8>& p,
                            std::array<double, 8> q, bool restrict_support,
                            int depth) {
    if (restrict_support) {
        double z = 0.0;
        for (size_t v = 0; v < q.size(); ++v) {
            if ((v + static_cast<size_t>(depth)) % 5 == 0) q[v] = 0.0;
            z += q[v];
        }
        for (double& value : q) value /= z;
    }
    double q_sum = 0.0;
    double overlap = 0.0;
    double residual_mass = 0.0;
    for (size_t v = 0; v < p.size(); ++v) {
        q_sum += q[v];
        overlap += std::min(p[v], q[v]);
        residual_mass += std::max(0.0, p[v] - q[v]);
    }
    double max_error = std::abs(q_sum - 1.0);
    for (size_t v = 0; v < p.size(); ++v) {
        const double sampled_q = q[v];
        const double acceptance = sampled_q > 0.0
            ? sampled_q * std::min(1.0, p[v] / sampled_q)
            : 0.0;
        const double residual = residual_mass > 0.0
            ? residual_mass * (std::max(0.0, p[v] - sampled_q) / residual_mass)
            : 0.0;
        max_error = std::max(max_error, std::abs(acceptance + residual - p[v]));
    }
    return max_error;
}

void test_exact_target_distribution_invariant() {
    const std::array<float, 8> logits = {
        3.0f, 1.9f, 1.1f, 0.4f, -0.3f, -1.2f, -2.0f, -5.8f
    };
    const auto frozen_logits = logits;
    for (float target_temperature : {0.7f, 1.0f}) {
        const auto target = normalized_distribution(logits, target_temperature, 0.005);
        const auto frozen_target = target;
        for (bool legacy : {false, true}) {
            for (auto path : kPaths) {
                for (int depth = 0; depth < 6; ++depth) {
                    DraftPolicyInput in = fitq2_input(target_temperature, 0.005f);
                    in.path = path;
                    in.legacy = legacy;
                    in.env_temperature_scale = 0.90f + 0.01f * depth;
                    const DraftPolicyValues draft = nc::make_draft_policy(in);
                    const auto q = normalized_distribution(logits, draft.temperature, draft.min_p);
                    for (bool restricted : {false, true}) {
                        const double error = check_exact_marginal(target, q, restricted, depth);
                        expect(error < 1e-12, "exact target marginal with changed draft q");
                    }
                }
            }
        }
        const auto target_after = normalized_distribution(logits, target_temperature, 0.005);
        expect(std::memcmp(target_after.data(), frozen_target.data(), sizeof(target)) == 0 &&
               std::memcmp(logits.data(), frozen_logits.data(), sizeof(logits)) == 0,
               "target logits and top_p=1 target distribution remain bitwise fixed");
    }
}

} // namespace

int main() {
    test_main_temperature_parity();
    test_fused_fallback_unification();
    test_legacy_and_nano_fallbacks();
    test_exact_target_distribution_invariant();
    if (failures != 0) {
        std::printf("test_draft_policy: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_draft_policy: all checks passed\n");
    return 0;
}
