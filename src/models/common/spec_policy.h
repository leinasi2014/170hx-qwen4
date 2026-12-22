#pragma once

#include "kernels/common/tree_spec.h"
#include "seppia/draft.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace seppia::draft {

static_assert(kernels::k_max_tree_nodes == k_max_tree_nodes);
static_assert(kernels::k_max_batch_tree_slots == k_max_batch_tree_slots);

inline constexpr int k_spec_min_draft_tokens = 2;
inline constexpr int k_max_active_slots = 64;
inline constexpr int k_max_spec_verify_rows = 128;
inline constexpr int k_batch_max_verify_rows = 48;
inline constexpr int k_offloaded_max_verify_rows = 32;

inline constexpr std::array<int, 8> k_slot_buckets = {1, 2, 3, 4, 8, 16, 32, 64};
inline constexpr std::array<int, 16> k_verify_bucket_rows = {
    1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96, 112, 128};

constexpr int pick_slot_bucket(int active_slots, int max_slots = k_max_active_slots) noexcept {
    if (max_slots <= 1) return 1;
    const int clamped_active = active_slots < max_slots ? active_slots : max_slots;
    if (clamped_active <= 1) return 1;
    for (int bucket : k_slot_buckets) {
        if (clamped_active <= bucket) return bucket < max_slots ? bucket : max_slots;
    }
    return k_slot_buckets.back() < max_slots ? k_slot_buckets.back() : max_slots;
}

constexpr int pick_verify_bucket_rows(int total_rows) noexcept {
    if (total_rows <= 0) return 0;
    for (int rows : k_verify_bucket_rows) {
        if (total_rows <= rows) return rows;
    }
    return k_verify_bucket_rows.back();
}

constexpr int floor_verify_bucket_rows(int cap_rows) noexcept {
    int best_rows = 0;
    for (int rows : k_verify_bucket_rows) {
        if (rows <= cap_rows) best_rows = rows;
    }
    return best_rows;
}

constexpr int offloaded_slot_block_size(int active_slots) noexcept {
    return active_slots >= 9 ? 3
         : active_slots >= 5 ? 4
         : active_slots == 4 ? 5
         : active_slots == 3 ? 6
                             : 7;
}

constexpr int batch_tree_nodes(int active_slots, int verify_row_cap, int max_draft_tokens,
                               bool has_offloaded_experts = false) noexcept {
    if (active_slots < 2 || active_slots > kernels::k_max_batch_tree_slots ||
        max_draft_tokens < 3) {
        return 0;
    }
    const int eff_cap = (verify_row_cap > 0) ? std::min(verify_row_cap, 32) : 32;
    int nodes = eff_cap / active_slots;
    if (active_slots >= 5) {
        if (nodes > 4) nodes = 4;
    } else if (active_slots == 4) {
        const int c4_cap = has_offloaded_experts ? 5 : 6;
        if (nodes > c4_cap) nodes = c4_cap;
    } else if (has_offloaded_experts) {
        if (nodes > 6) nodes = 6;
    }
    const int max_nodes = std::min(kernels::k_max_tree_nodes, max_draft_tokens + 1);
    if (nodes > max_nodes) nodes = max_nodes;
    return nodes >= 4 ? nodes : 0;
}

constexpr int effective_verify_row_cap(int active_slots, int max_verify_rows,
                                       bool has_offloaded_experts) noexcept {
    if (active_slots <= 0 || max_verify_rows <= active_slots) {
        return std::max(0, active_slots);
    }
    int capped_rows = std::min(max_verify_rows, k_max_spec_verify_rows);
    if (active_slots > 1) {
        capped_rows = std::min(capped_rows, k_batch_max_verify_rows);
    }
    if (has_offloaded_experts && active_slots > 1) {
        const int offloaded_cap =
            std::min(k_offloaded_max_verify_rows,
                     active_slots * offloaded_slot_block_size(active_slots));
        capped_rows = std::min(capped_rows, offloaded_cap);
    }
    return floor_verify_bucket_rows(capped_rows);
}

struct HorizonBudget {
    int remaining_gen_tokens = 0;
    int remaining_ctx_tokens = 0;
    int remaining_before_forced_close = -1;
    int max_draft_tokens = 7;
    int max_verify_nodes = 8;
};

static_assert(std::is_trivially_copyable_v<HorizonBudget>);
static_assert(!std::is_polymorphic_v<HorizonBudget>);

constexpr int horizon_remaining_nodes(const HorizonBudget& b) noexcept {
    int rem = b.remaining_gen_tokens;
    if (b.remaining_before_forced_close >= 0) {
        rem = std::min(rem, b.remaining_before_forced_close);
    }
    rem = std::min(rem, b.remaining_ctx_tokens);
    const int limit = (b.max_verify_nodes > 0)
                          ? std::min(b.max_verify_nodes, kernels::k_max_tree_nodes)
                          : kernels::k_max_tree_nodes;
    return std::clamp(rem, 0, limit);
}

constexpr int clamp_draft_horizon(const HorizonBudget& b) noexcept {
    const int rem_nodes = horizon_remaining_nodes(b);
    int cap = rem_nodes - 1;
    if (b.max_draft_tokens >= 0) cap = std::min(cap, b.max_draft_tokens);
    return cap > 0 ? cap : 0;
}

constexpr int clamp_verify_nodes(const HorizonBudget& b) noexcept {
    const int max_drafts = clamp_draft_horizon(b);
    const int nodes = max_drafts + 1;
    const int limit = (b.max_verify_nodes > 0)
                          ? std::min(b.max_verify_nodes, kernels::k_max_tree_nodes)
                          : kernels::k_max_tree_nodes;
    return std::clamp(nodes, 1, limit);
}

enum class SoloPlanKind : uint8_t {
    plain = 0,
    linear = 1,
    evict_5 = 2,
    evict_8 = 3,
    cascade = 4,
};

struct SoloTreeRequest {
    HorizonBudget horizon{};
    TreeMode tree_mode = TreeMode::auto_pick;
    int fixed_tree_nodes = 0;
    int pos_tokens = 0;
    float exp_tokens_5 = 0.0f;
    float exp_tokens_8 = 0.0f;
    float depth7_prob = 0.0f;
    bool deterministic = false;
    bool allow_cascade = true;
    bool spec_paused = false;
};

static_assert(std::is_trivially_copyable_v<SoloTreeRequest>);
static_assert(!std::is_polymorphic_v<SoloTreeRequest>);

struct SoloTreeDecision {
    SoloPlanKind kind = SoloPlanKind::plain;
    int verify_nodes = 1;
    int max_draft_tokens = 0;
    bool use_tree = false;
    bool try_cascade = false;
    int cascade_cap_nodes = 0;
};

static_assert(std::is_trivially_copyable_v<SoloTreeDecision>);
static_assert(!std::is_polymorphic_v<SoloTreeDecision>);

struct SlotDraftCandidate {
    int32_t slot_id = -1;
    int32_t max_allowed_drafts = 0;
    int32_t proposed_count = 0;
    const float* step_probs = nullptr;
};

static_assert(std::is_trivially_copyable_v<SlotDraftCandidate>);
static_assert(!std::is_polymorphic_v<SlotDraftCandidate>);

struct BatchWindowPlan {
    std::array<int32_t, k_max_active_slots> chosen_drafts{};
    int total_rows = 0;
    int verify_bucket_rows = 0;
    bool use_spec = false;
};

static_assert(std::is_trivially_copyable_v<BatchWindowPlan>);
static_assert(!std::is_polymorphic_v<BatchWindowPlan>);

inline constexpr int k_spec_min_warm_rounds = 8;
inline constexpr int k_spec_default_plain_probe_rounds = 4;
inline constexpr int k_spec_default_confirm_rounds = 4;
inline constexpr int k_spec_default_paused_retry_rounds = 64;
inline constexpr int k_spec_default_low_accept_streak = 4;

enum class SpecGateMode : uint8_t {
    active = 0,
    plain_probe = 1,
    confirming = 2,
    paused = 3,
};

struct SpecPolicyConfig {
    int min_warm_rounds = k_spec_min_warm_rounds;
    int plain_probe_rounds = k_spec_default_plain_probe_rounds;
    int confirm_spec_rounds = k_spec_default_confirm_rounds;
    int paused_retry_rounds = k_spec_default_paused_retry_rounds;
    int min_low_accept_streak = k_spec_default_low_accept_streak;
    double min_accept_tokens = 0.15;
    double plain_lead_margin = 1.05;
    double plain_far_margin = 1.20;
    float min_confidence = 0.0f;
    float min_cum_confidence = 0.0f;
    float spill_min_miss_rate = 0.05f;
    float spill_max_miss_rate = 0.45f;
    bool adaptive_depth_enabled = false;
};

static_assert(std::is_trivially_copyable_v<SpecPolicyConfig>);
static_assert(!std::is_polymorphic_v<SpecPolicyConfig>);

namespace detail {

inline constexpr int k_max_window_candidates = 512;
inline constexpr double k_scale_alpha = 0.25;
inline constexpr double k_cost_alpha = 0.25;
inline constexpr double k_base_prior_samples = 1.0;
inline constexpr int k_probe_rounds = 1;
inline constexpr int64_t k_stale_rounds = 64;
inline constexpr double k_chance_decay = 0.98;
inline constexpr double k_chance_prior_trials = 8.0;
inline constexpr float k_cascade_min_depth7_prob = 0.35f;
inline constexpr double k_cascade_pass2_cost_frac = 0.05;
inline constexpr double k_cascade_optimistic_gain = 4.2;
inline constexpr double k_evict_probe_delta_tokens = 0.15;
inline constexpr double k_evict_hysteresis = 1.05;
inline constexpr double k_batch_probe_avg_prob = 0.20;
inline constexpr double k_tree_accept_prior_weight = 4.0;
inline constexpr double k_tree_accept_alpha = 0.15;
inline constexpr double k_tree_probe_samples = 2.0;
inline constexpr double k_spill_row_slope = 0.20;
inline constexpr double k_spec_accept_ema_alpha = 0.25;
inline constexpr double k_spec_rate_ema_alpha = 0.25;
inline constexpr double k_spec_depth_floor_accept = 0.35;
inline constexpr double k_solo_accept_ema_alpha = 0.25;

struct StepCandidate {
    int16_t slot_index = 0;
    int16_t step_index = 0;
    float joint_prob = 0.0f;
};

inline constexpr std::array<double, 5> k_tree_accept_prior = {1.50, 1.78, 1.98, 2.08, 2.15};

inline constexpr std::array<float, 8> k_chance_edges = {
    0.30f, 0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.98f, 0.995f};

inline constexpr std::array<double, 9> k_chance_bin_priors = {
    0.15, 0.40, 0.60, 0.75, 0.85, 0.925, 0.965, 0.9875, 0.9975};

inline SpecPolicyConfig sanitize_spec_policy_config(SpecPolicyConfig cfg) noexcept {
    cfg.min_warm_rounds = std::max(1, cfg.min_warm_rounds);
    cfg.plain_probe_rounds = std::max(0, cfg.plain_probe_rounds);
    cfg.confirm_spec_rounds = std::max(1, cfg.confirm_spec_rounds);
    cfg.paused_retry_rounds = std::max(0, cfg.paused_retry_rounds);
    cfg.min_low_accept_streak = std::max(1, cfg.min_low_accept_streak);
    cfg.min_accept_tokens =
        std::isfinite(cfg.min_accept_tokens) ? std::max(0.0, cfg.min_accept_tokens) : 0.15;
    cfg.plain_lead_margin = (std::isfinite(cfg.plain_lead_margin) && cfg.plain_lead_margin >= 1.0)
                                ? cfg.plain_lead_margin
                                : 1.05;
    cfg.plain_far_margin =
        (std::isfinite(cfg.plain_far_margin) && cfg.plain_far_margin >= cfg.plain_lead_margin)
            ? cfg.plain_far_margin
            : std::max(cfg.plain_lead_margin, 1.20);
    cfg.min_confidence = (std::isfinite(cfg.min_confidence) && cfg.min_confidence > 0.0f)
                             ? std::min(cfg.min_confidence, 1.0f)
                             : 0.0f;
    cfg.min_cum_confidence =
        (std::isfinite(cfg.min_cum_confidence) && cfg.min_cum_confidence > 0.0f)
            ? std::min(cfg.min_cum_confidence, 1.0f)
            : 0.0f;
    cfg.spill_min_miss_rate = std::isfinite(cfg.spill_min_miss_rate)
                                  ? std::clamp(cfg.spill_min_miss_rate, 0.0f, 1.0f)
                                  : 0.05f;
    cfg.spill_max_miss_rate =
        std::isfinite(cfg.spill_max_miss_rate)
            ? std::clamp(cfg.spill_max_miss_rate, cfg.spill_min_miss_rate, 1.0f)
            : std::max(cfg.spill_min_miss_rate, 0.45f);
    return cfg;
}

template <std::size_t N>
inline void build_prior_shape(bool has_offloaded_experts, std::array<double, N>& shape) noexcept {
    constexpr double k_unhit_prob = 248.0 / 256.0;
    constexpr double k_one_hit = 1.0 - k_unhit_prob;
    const double expert_slope = has_offloaded_experts ? 0.12 : 0.035;
    const double row_slope = has_offloaded_experts ? 0.020 : 0.008;
    shape[0] = 0.0;
    shape[1] = 1.0;
    double unhit_pow = k_unhit_prob;
    for (std::size_t rows = 2; rows < N; ++rows) {
        unhit_pow *= k_unhit_prob;
        const double unique_mult = (1.0 - unhit_pow) / k_one_hit;
        const double wide_head_cliff =
            (rows > 32) ? (0.30 * static_cast<double>(rows - 32) / 16.0) : 0.0;
        shape[rows] = 1.0 + expert_slope * (unique_mult - 1.0) +
                      row_slope * static_cast<double>(rows - 1) + wide_head_cliff;
    }
}

}  // namespace detail

class DraftPolicy {
  public:
    static constexpr int k_max_rows = 64;
    static constexpr int k_chance_bins = 9;
    static constexpr int k_evict_tree_rows = 5;
    static constexpr int k_full_tree_rows = 8;
    static constexpr int k_cascade_bucket_rows = 16;
    static constexpr int k_min_batch_tree_nodes = 4;
    static constexpr int k_max_batch_tree_nodes = 8;
    static constexpr int k_batch_tree_slots = k_max_batch_tree_nodes - k_min_batch_tree_nodes + 1;
    static constexpr double k_batch_breakeven_margin = 1.02;
    static constexpr int k_batch_breakeven_streak = 4;
    static constexpr int k_batch_breakeven_cooldown = 32;
    static constexpr double k_prior_chain_step_frac = 0.15;

    explicit DraftPolicy(bool has_offloaded_experts = false) noexcept {
        configure(has_offloaded_experts);
    }

    void configure(bool has_offloaded_experts) noexcept {
        has_offloaded_experts_ = has_offloaded_experts;
        is_configured_ = true;
        detail::build_prior_shape(has_offloaded_experts_, prior_shape_);
        reset();
    }

    void reset() noexcept {
        scale_ms_ = 0.0;
        spill_miss_rate_ = 0.0f;
        round_count_ = 0;
        base_cost_.fill(0.0);
        base_samples_.fill(0.0);
        seen_round_.fill(0);
        cold_skips_.fill(0);
        reset_request();
    }

    void reset_request() noexcept {
        for (auto& row : chance_ok_) row.fill(0.0);
        for (auto& row : chance_trials_) row.fill(0.0);
        chain_step_ms_ = 0.0;
        tree_accept_ema_ = detail::k_tree_accept_prior;
        tree_accept_samples_.fill(0.0);
        batch_low_breakeven_streak_ = 0;
        batch_plain_cooldown_rounds_ = 0;
        solo_accept_ema_ = 1.0;
        solo_accept_rate_ema_ = 0.5;
        solo_rounds_ = 0;
    }

    void on_loop_recovery() noexcept { reset_request(); }

    bool is_configured() const noexcept { return is_configured_; }
    bool is_batch_spec_paused() const noexcept { return batch_plain_cooldown_rounds_ > 0; }
    int batch_plain_cooldown_rounds() const noexcept { return batch_plain_cooldown_rounds_; }
    int batch_low_breakeven_streak() const noexcept { return batch_low_breakeven_streak_; }
    float spill_miss_rate() const noexcept { return spill_miss_rate_; }
    double solo_accept_ema() const noexcept { return solo_accept_ema_; }
    double solo_accept_rate_ema() const noexcept { return solo_accept_rate_ema_; }
    int solo_rounds() const noexcept { return solo_rounds_; }

    double chain_chance_rate(int depth, float prob) const noexcept {
        const float clamped_f = std::isfinite(prob) ? std::clamp(prob, 0.0f, 1.0f) : 0.0f;
        const std::size_t bucket = (depth > 0) ? 1u : 0u;
        const auto bi = static_cast<std::size_t>(chance_bin(clamped_f));
        return (chance_ok_[bucket][bi] +
                detail::k_chance_prior_trials * static_cast<double>(clamped_f)) /
               (chance_trials_[bucket][bi] + detail::k_chance_prior_trials);
    }

    double best_chained_rate() const noexcept {
        double total_trials = 0.0;
        double best_obs = 0.0;
        for (int b = 0; b < k_chance_bins; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            if (chance_trials_[1][bi] > 0.0) {
                total_trials += chance_trials_[1][bi];
                const double rate =
                    (chance_ok_[1][bi] +
                     detail::k_chance_prior_trials * detail::k_chance_bin_priors[bi]) /
                    (chance_trials_[1][bi] + detail::k_chance_prior_trials);
                best_obs = std::max(best_obs, rate);
            }
        }
        const double prior_rate = detail::k_chance_bin_priors[k_chance_bins - 1];
        if (total_trials <= 0.0) return prior_rate;
        const double prior_weight = std::max(0.0, detail::k_chance_prior_trials - total_trials);
        return (total_trials * best_obs + prior_weight * prior_rate) /
               (total_trials + prior_weight);
    }

    bool is_unmeasured(int rows) const noexcept {
        const auto idx = static_cast<std::size_t>(std::clamp(rows, 1, k_max_rows));
        return base_samples_[idx] <
                   (detail::k_base_prior_samples + static_cast<double>(detail::k_probe_rounds)) ||
               !is_recent(rows);
    }

    double cost_ms(int rows) const noexcept {
        const int clamped = std::clamp(rows, 1, k_max_rows);
        const double scale = scale_ms_ > 0.0 ? scale_ms_ : 1.0;
        return std::max(1e-6, scale * base_cost(clamped));
    }

    int choose_solo_tree_rows(float exp_tokens_5, float exp_tokens_8,
                              bool deterministic = false) const noexcept {
        if (!std::isfinite(exp_tokens_5) || !std::isfinite(exp_tokens_8) ||
            exp_tokens_5 <= 0.0f || exp_tokens_8 <= 0.0f) {
            return k_full_tree_rows;
        }
        const double e5 = static_cast<double>(exp_tokens_5);
        const double e8 = std::max(e5, static_cast<double>(exp_tokens_8));
        if (deterministic) {
            const double c5 = scaled_prior_shape(k_evict_tree_rows);
            const double c8 = scaled_prior_shape(k_full_tree_rows);
            return (e5 * c8 > e8 * c5 * detail::k_evict_hysteresis) ? k_evict_tree_rows
                                                                    : k_full_tree_rows;
        }
        if (is_unmeasured(k_evict_tree_rows) && (e8 - e5) < detail::k_evict_probe_delta_tokens) {
            return k_evict_tree_rows;
        }
        if (is_unmeasured(k_full_tree_rows) && (e8 - e5) >= detail::k_evict_probe_delta_tokens) {
            return k_full_tree_rows;
        }
        const double c5 = cost_ms(k_evict_tree_rows);
        const double c8 = cost_ms(k_full_tree_rows);
        return (e5 * c8 > e8 * c5 * detail::k_evict_hysteresis) ? k_evict_tree_rows
                                                                : k_full_tree_rows;
    }

    int choose_solo_verify_width(int pos_tokens, int max_verify_nodes,
                                 std::span<const float> step_probs = {}, float exp_tokens_5 = 0.0f,
                                 float exp_tokens_8 = 0.0f) const noexcept {
        const int cap = std::clamp(max_verify_nodes, 1, k_max_rows);
        if (cap <= 2 || pos_tokens < 8192) return cap;

        constexpr std::array<int, 4> k_candidates{2, 4, 8, 16};
        const double ctx_blocks = static_cast<double>(pos_tokens) / 8192.0;

        auto expected_tokens_for = [&](int width) noexcept -> double {
            if (!step_probs.empty()) {
                double exp_tok = 1.0;
                double joint = 1.0;
                const int lim = std::min(width - 1, static_cast<int>(step_probs.size()));
                for (int i = 0; i < lim; ++i) {
                    const float p = step_probs[static_cast<std::size_t>(i)];
                    joint *= std::isfinite(p) ? static_cast<double>(std::clamp(p, 0.0f, 1.0f))
                                              : 0.0;
                    exp_tok += joint;
                }
                return exp_tok;
            }
            if (std::isfinite(exp_tokens_5) && std::isfinite(exp_tokens_8) &&
                exp_tokens_5 > 0.0f && exp_tokens_8 > 0.0f) {
                const double e5 = std::max(1.0, static_cast<double>(exp_tokens_5));
                const double e8 = std::max(e5, static_cast<double>(exp_tokens_8));
                if (width <= 2) return 1.0 + std::min(1.0, (e5 - 1.0) * 0.45);
                if (width <= 4) return 1.0 + (e5 - 1.0) * 0.85;
                if (width <= 8) return e8;
                const double tail = std::max(0.0, e8 - e5);
                return e8 + tail * 0.75;
            }
            return 1.0 + 0.5 * static_cast<double>(width - 1);
        };

        int best_width = std::min(2, cap);
        double best_rate = -1.0;
        for (int cand : k_candidates) {
            if (cand > cap) continue;
            const double exp_tok = expected_tokens_for(cand);
            const double ctx_penalty =
                1.0 + 0.06 * ctx_blocks * static_cast<double>(cand - 1) / static_cast<double>(cand);
            const double eff_cost = cost_ms(cand) * ctx_penalty;
            const double rate = exp_tok / std::max(1e-6, eff_cost);
            if (rate > best_rate) {
                best_rate = rate;
                best_width = cand;
            }
        }
        return best_width;
    }

    SoloTreeDecision choose_solo_tree(const SoloTreeRequest& req) const noexcept {
        SoloTreeDecision out{};
        if (req.spec_paused) return out;

        const int max_drafts = clamp_draft_horizon(req.horizon);
        const int horizon_nodes = clamp_verify_nodes(req.horizon);
        if (max_drafts <= 0 || horizon_nodes <= 1) return out;

        if (req.tree_mode == TreeMode::off) {
            const int width =
                std::min(horizon_nodes,
                         choose_solo_verify_width(req.pos_tokens, horizon_nodes, {},
                                                  req.exp_tokens_5, req.exp_tokens_8));
            out.kind = (width <= 1) ? SoloPlanKind::plain : SoloPlanKind::linear;
            out.verify_nodes = std::max(1, width);
            out.max_draft_tokens = out.verify_nodes - 1;
            return out;
        }

        if (req.tree_mode == TreeMode::fixed) {
            const int target = (req.fixed_tree_nodes > 0)
                                   ? std::min(req.fixed_tree_nodes, horizon_nodes)
                                   : std::min(k_full_tree_rows, horizon_nodes);
            if (target < k_evict_tree_rows) {
                out.kind = (target <= 1) ? SoloPlanKind::plain : SoloPlanKind::linear;
                out.verify_nodes = target;
                out.max_draft_tokens = target - 1;
                return out;
            }
            out.kind =
                (target <= k_evict_tree_rows) ? SoloPlanKind::evict_5 : SoloPlanKind::evict_8;
            out.verify_nodes = target;
            out.max_draft_tokens = target - 1;
            out.use_tree = true;
            return out;
        }

        if (horizon_nodes < k_evict_tree_rows) {
            out.kind = SoloPlanKind::linear;
            out.verify_nodes = horizon_nodes;
            out.max_draft_tokens = horizon_nodes - 1;
            return out;
        }

        if (horizon_nodes < k_full_tree_rows) {
            out.kind = SoloPlanKind::evict_5;
            out.verify_nodes = k_evict_tree_rows;
            out.max_draft_tokens = k_evict_tree_rows - 1;
            out.use_tree = true;
            return out;
        }

        const int chosen_rows =
            choose_solo_tree_rows(req.exp_tokens_5, req.exp_tokens_8, req.deterministic);
        if (chosen_rows == k_evict_tree_rows) {
            out.kind = SoloPlanKind::evict_5;
            out.verify_nodes = k_evict_tree_rows;
            out.max_draft_tokens = k_evict_tree_rows - 1;
            out.use_tree = true;
            return out;
        }

        const int cascade_horizon = horizon_remaining_nodes(req.horizon);
        const bool cascade_fits =
            req.allow_cascade && cascade_horizon > k_full_tree_rows &&
            should_try_solo_cascade(req.depth7_prob, req.exp_tokens_8, req.deterministic);
        if (cascade_fits) {
            out.kind = SoloPlanKind::cascade;
            out.verify_nodes = k_full_tree_rows;
            out.max_draft_tokens = k_full_tree_rows - 1;
            out.use_tree = true;
            out.try_cascade = true;
            out.cascade_cap_nodes = std::min(cascade_horizon, k_cascade_bucket_rows);
            return out;
        }

        out.kind = SoloPlanKind::evict_8;
        out.verify_nodes = k_full_tree_rows;
        out.max_draft_tokens = k_full_tree_rows - 1;
        out.use_tree = true;
        return out;
    }

    int choose_batch_tree_nodes(int active_slots, int max_nodes,
                                bool deterministic = false) const noexcept {
        if (!deterministic && is_batch_spec_paused()) return 0;
        const int slot_node_cap =
            (active_slots >= 5) ? 4 : (active_slots == 4 ? 6 : k_max_batch_tree_nodes);
        const int cap = std::min({max_nodes, k_max_batch_tree_nodes, slot_node_cap});
        if (active_slots < 2 || cap < k_min_batch_tree_nodes) return 0;
        if (cap <= k_min_batch_tree_nodes) return cap;

        std::array<int, 4> cands{};
        std::array<int, 4> buckets{};
        int cand_count = 0;
        for (const int k : {4, 5, 6, 8}) {
            if (k < k_min_batch_tree_nodes || k > cap || active_slots * k > 32) continue;
            const int b = pick_verify_bucket_rows(active_slots * k);
            if (cand_count > 0 && buckets[static_cast<std::size_t>(cand_count - 1)] == b) {
                cands[static_cast<std::size_t>(cand_count - 1)] = k;
            } else if (cand_count == 0 || cands[static_cast<std::size_t>(cand_count - 1)] != k) {
                cands[static_cast<std::size_t>(cand_count)] = k;
                buckets[static_cast<std::size_t>(cand_count)] = b;
                ++cand_count;
            }
        }
        if (cand_count <= 1) return cand_count == 1 ? cands[0] : cap;

        constexpr double k_c4_promote_hysteresis = 1.03;
        if (deterministic) {
            if (active_slots >= 4) return k_min_batch_tree_nodes;
            int best_k = cands[static_cast<std::size_t>(cand_count - 1)];
            double best_rate = -1.0;
            for (int i = 0; i < cand_count; ++i) {
                const int k = cands[static_cast<std::size_t>(i)];
                const int b = buckets[static_cast<std::size_t>(i)];
                const double acc =
                    detail::k_tree_accept_prior[static_cast<std::size_t>(k - k_min_batch_tree_nodes)];
                const double rate = (1.0 + acc) / std::max(1e-6, scaled_prior_shape(b));
                if (rate > best_rate) {
                    best_rate = rate;
                    best_k = k;
                }
            }
            return best_k;
        }

        int probe_k = 0;
        double min_probe_samples = detail::k_tree_probe_samples;
        for (int i = 0; i < cand_count; ++i) {
            const int k = cands[static_cast<std::size_t>(i)];
            if (active_slots < 4 && k < 5) continue;
            const auto ti = static_cast<std::size_t>(k - k_min_batch_tree_nodes);
            const int b = buckets[static_cast<std::size_t>(i)];
            if (tree_accept_samples_[ti] < min_probe_samples) {
                min_probe_samples = tree_accept_samples_[ti];
                probe_k = k;
            } else if (probe_k == 0 && is_unmeasured(b)) {
                probe_k = k;
            }
        }
        if (probe_k > 0) return probe_k;

        int best_k = cands[0];
        double best_rate = -1.0;
        double k4_rate = -1.0;
        double prev_acc = 0.0;
        for (int i = 0; i < cand_count; ++i) {
            const int k = cands[static_cast<std::size_t>(i)];
            const int b = buckets[static_cast<std::size_t>(i)];
            const auto ti = static_cast<std::size_t>(k - k_min_batch_tree_nodes);
            const double acc = std::max(prev_acc, tree_accept_ema_[ti]);
            prev_acc = acc;
            const double rate = (1.0 + acc) / cost_ms(b);
            if (k == k_min_batch_tree_nodes) k4_rate = rate;
            const bool beats =
                (active_slots >= 4 && k > k_min_batch_tree_nodes && k4_rate > 0.0)
                    ? (rate > std::max(best_rate, k4_rate * k_c4_promote_hysteresis))
                    : (rate > best_rate);
            if (beats) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    bool should_try_solo_cascade(float depth7_prob, float exp_tokens_8,
                                 bool deterministic = false) const noexcept {
        if (!std::isfinite(depth7_prob) || !std::isfinite(exp_tokens_8) ||
            depth7_prob < detail::k_cascade_min_depth7_prob || exp_tokens_8 <= 1.0f) {
            return false;
        }
        if (!deterministic && is_unmeasured(k_cascade_bucket_rows)) return true;
        const double e8 = static_cast<double>(exp_tokens_8);
        const double optimistic_e16 =
            e8 + static_cast<double>(depth7_prob) * detail::k_cascade_optimistic_gain;
        const double c8 =
            deterministic ? scaled_prior_shape(k_full_tree_rows) : cost_ms(k_full_tree_rows);
        const double c16_base = deterministic ? scaled_prior_shape(k_cascade_bucket_rows)
                                              : cost_ms(k_cascade_bucket_rows);
        const double c16_total = c16_base + detail::k_cascade_pass2_cost_frac * c8;
        return optimistic_e16 * c8 > e8 * c16_total;
    }

    bool should_commit_solo_cascade(float exp_tokens_8, float exp_tokens_cascade,
                                    int cascade_bucket_rows,
                                    bool deterministic = false) const noexcept {
        if (!std::isfinite(exp_tokens_8) || !std::isfinite(exp_tokens_cascade) ||
            exp_tokens_cascade <= exp_tokens_8 + 0.5f) {
            return false;
        }
        const int bucket = std::clamp(cascade_bucket_rows, k_full_tree_rows + 1, k_max_rows);
        if (!deterministic && is_unmeasured(bucket)) return true;
        const double c8 =
            deterministic ? scaled_prior_shape(k_full_tree_rows) : cost_ms(k_full_tree_rows);
        const double cb = deterministic ? scaled_prior_shape(bucket) : cost_ms(bucket);
        return static_cast<double>(exp_tokens_cascade) * c8 >
               static_cast<double>(exp_tokens_8) * cb;
    }

    bool should_continue_chain(int cur_depth, int max_depth, int cur_verify_rows,
                               int next_verify_rows, double exp_tokens, double run_prob,
                               double spent_draft_ms, bool deterministic = false) const noexcept {
        if (cur_depth <= 0 || cur_depth >= max_depth || !std::isfinite(exp_tokens) ||
            exp_tokens <= 0.0 || !std::isfinite(run_prob) || run_prob < 0.05) {
            return false;
        }
        double c_cur = 0.0;
        double c_next = 0.0;
        if (deterministic) {
            const double unit_step = k_prior_chain_step_frac * scaled_prior_shape(1);
            const double det_spent = static_cast<double>(cur_depth) * unit_step;
            c_cur = scaled_prior_shape(cur_verify_rows) + det_spent;
            c_next = scaled_prior_shape(next_verify_rows) + det_spent + unit_step;
        } else {
            if (is_unmeasured(next_verify_rows) && run_prob >= 0.45) return true;
            const double spent =
                (std::isfinite(spent_draft_ms) && spent_draft_ms > 0.0) ? spent_draft_ms : 0.0;
            const double step_ms =
                (chain_step_ms_ > 0.0) ? chain_step_ms_ : (k_prior_chain_step_frac * cost_ms(1));
            c_cur = cost_ms(cur_verify_rows) + spent;
            c_next = cost_ms(next_verify_rows) + spent + step_ms;
        }
        const double r_cur = exp_tokens / std::max(c_cur, 1e-3);
        const double r_next =
            (exp_tokens + run_prob * best_chained_rate()) / std::max(c_next, 1e-3);
        return r_next > r_cur * 1.01;
    }

    void observe_solo_accept(int proposed_drafts, int accepted_drafts) noexcept {
        if (proposed_drafts <= 0) return;
        const int acc = std::clamp(accepted_drafts, 0, proposed_drafts);
        const double rate = static_cast<double>(acc) / static_cast<double>(proposed_drafts);
        if (solo_rounds_ == 0) {
            solo_accept_ema_ = static_cast<double>(acc);
            solo_accept_rate_ema_ = rate;
        } else {
            solo_accept_ema_ = (1.0 - detail::k_solo_accept_ema_alpha) * solo_accept_ema_ +
                               detail::k_solo_accept_ema_alpha * static_cast<double>(acc);
            solo_accept_rate_ema_ =
                (1.0 - detail::k_solo_accept_ema_alpha) * solo_accept_rate_ema_ +
                detail::k_solo_accept_ema_alpha * rate;
        }
        ++solo_rounds_;
    }

    void observe_cost(int rows, double round_ms) noexcept {
        if (!std::isfinite(round_ms) || round_ms <= 0.0) return;
        const int clamped = std::clamp(rows, 1, k_max_rows);
        const auto idx = static_cast<std::size_t>(clamped);
        constexpr uint8_t k_cold_capture_skips = 2;
        if (cold_skips_[idx] < k_cold_capture_skips) {
            ++cold_skips_[idx];
            return;
        }
        ++round_count_;
        if (scale_ms_ <= 0.0) {
            scale_ms_ = round_ms / std::max(1e-6, scaled_prior_shape(clamped));
        }
        if (!is_recent(clamped)) {
            base_cost_[idx] = base_cost(clamped);
            base_samples_[idx] = detail::k_base_prior_samples;
        }
        const double cur_base = std::max(1e-6, base_cost_[idx]);
        scale_ms_ += detail::k_scale_alpha * (round_ms / cur_base - scale_ms_);
        scale_ms_ = std::max(1e-6, scale_ms_);
        const double weight = std::max(detail::k_cost_alpha, 1.0 / (base_samples_[idx] + 1.0));
        base_cost_[idx] = (1.0 - weight) * cur_base + weight * (round_ms / scale_ms_);
        base_samples_[idx] += 1.0;
        seen_round_[idx] = round_count_;
    }

    void observe_chain(std::span<const float> step_probs, int accepted_drafts,
                       double draft_step_ms) noexcept {
        const int n = static_cast<int>(step_probs.size());
        if (n <= 0) return;
        const int clamped_acc = std::clamp(accepted_drafts, 0, n);
        const int tested = std::min(n, clamped_acc + 1);
        for (int i = 0; i < tested; ++i) {
            const float p = step_probs[static_cast<std::size_t>(i)];
            if (!std::isfinite(p)) continue;
            const float clamped_p = std::clamp(p, 0.0f, 1.0f);
            const std::size_t bucket = (i > 0) ? 1u : 0u;
            const auto bi = static_cast<std::size_t>(chance_bin(clamped_p));
            chance_ok_[bucket][bi] =
                detail::k_chance_decay * chance_ok_[bucket][bi] + (i < clamped_acc ? 1.0 : 0.0);
            chance_trials_[bucket][bi] = detail::k_chance_decay * chance_trials_[bucket][bi] + 1.0;
        }
        if (std::isfinite(draft_step_ms) && draft_step_ms > 0.0) {
            chain_step_ms_ = (chain_step_ms_ > 0.0)
                                 ? ((1.0 - detail::k_cost_alpha) * chain_step_ms_ +
                                    detail::k_cost_alpha * draft_step_ms)
                                 : draft_step_ms;
        }
    }

    void observe_batch_tree_accept(int tree_nodes,
                                   double mean_accepted_drafts_per_slot) noexcept {
        if (tree_nodes < k_min_batch_tree_nodes || tree_nodes > k_max_batch_tree_nodes ||
            !std::isfinite(mean_accepted_drafts_per_slot)) {
            return;
        }
        const auto ti = static_cast<std::size_t>(tree_nodes - k_min_batch_tree_nodes);
        const double clamped =
            std::clamp(mean_accepted_drafts_per_slot, 0.0, static_cast<double>(tree_nodes - 1));
        const double samples = tree_accept_samples_[ti];
        const double weight = std::max(
            detail::k_tree_accept_alpha, 1.0 / (detail::k_tree_accept_prior_weight + samples + 1.0));
        tree_accept_ema_[ti] = (1.0 - weight) * tree_accept_ema_[ti] + weight * clamped;
        tree_accept_samples_[ti] = samples + 1.0;
    }

    void observe_batch_spec_round(int active_slots, int committed_tokens,
                                  double round_ms) noexcept {
        if (active_slots < 2 || committed_tokens < active_slots || !std::isfinite(round_ms) ||
            round_ms <= 0.0) {
            return;
        }
        if (scale_ms_ <= 0.0) return;
        const double spec_rate = static_cast<double>(committed_tokens) / round_ms;
        const double plain_rate = static_cast<double>(active_slots) / cost_ms(active_slots);
        if (spec_rate < plain_rate * k_batch_breakeven_margin) {
            ++batch_low_breakeven_streak_;
            if (batch_low_breakeven_streak_ >= k_batch_breakeven_streak) {
                batch_plain_cooldown_rounds_ = k_batch_breakeven_cooldown;
                batch_low_breakeven_streak_ = 0;
            }
        } else {
            batch_low_breakeven_streak_ = 0;
        }
    }

    void observe_batch_plain_round(int active_slots, double round_ms) noexcept {
        if (active_slots >= 1 && std::isfinite(round_ms) && round_ms > 0.0) {
            observe_cost(active_slots, round_ms);
        }
        if (batch_plain_cooldown_rounds_ > 0) --batch_plain_cooldown_rounds_;
    }

    void observe_spill_miss_rate(float miss_frac_ema) noexcept {
        if (!std::isfinite(miss_frac_ema) || miss_frac_ema <= 0.0f) {
            spill_miss_rate_ = 0.0f;
            return;
        }
        spill_miss_rate_ = std::min(miss_frac_ema, 1.0f);
    }

  private:
    static int chance_bin(float prob) noexcept {
        int bin = 0;
        while (bin < k_chance_bins - 1 &&
               prob >= detail::k_chance_edges[static_cast<std::size_t>(bin)]) {
            ++bin;
        }
        return bin;
    }

    bool is_recent(int rows) const noexcept {
        const auto idx = static_cast<std::size_t>(std::clamp(rows, 1, k_max_rows));
        return base_samples_[idx] > 0.0 && (round_count_ - seen_round_[idx]) <= detail::k_stale_rounds;
    }

    double scaled_prior_shape(int rows) const noexcept {
        const int clamped = std::clamp(rows, 1, k_max_rows);
        const double base = prior_shape_[static_cast<std::size_t>(clamped)];
        if (clamped <= 1 || spill_miss_rate_ <= 0.0f) return base;
        return base * (1.0 + detail::k_spill_row_slope * static_cast<double>(spill_miss_rate_) *
                                 static_cast<double>(clamped - 1));
    }

    double base_cost_from(int rows, bool recent_only) const noexcept {
        int lo = 0;
        int hi = 0;
        int below = 0;
        for (int u = 1; u <= k_max_rows; ++u) {
            const auto ui = static_cast<std::size_t>(u);
            if (u == rows || base_samples_[ui] <= 0.0 || (recent_only && !is_recent(u))) continue;
            if (u < rows) {
                below = lo;
                lo = u;
            } else if (hi == 0) {
                hi = u;
            }
        }
        if (lo > 0 && hi > 0) {
            const auto li = static_cast<std::size_t>(lo);
            const auto hii = static_cast<std::size_t>(hi);
            return base_cost_[li] + (base_cost_[hii] - base_cost_[li]) *
                                        static_cast<double>(rows - lo) /
                                        static_cast<double>(hi - lo);
        }
        if (lo > 0 && below > 0) {
            const auto li = static_cast<std::size_t>(lo);
            const auto bi = static_cast<std::size_t>(below);
            const double slope =
                std::max(0.0, (base_cost_[li] - base_cost_[bi]) / static_cast<double>(lo - below));
            return base_cost_[li] + slope * static_cast<double>(rows - lo);
        }
        if (lo > 0) {
            const auto li = static_cast<std::size_t>(lo);
            return base_cost_[li] * scaled_prior_shape(rows) / scaled_prior_shape(lo);
        }
        if (hi > 0) {
            const auto hii = static_cast<std::size_t>(hi);
            return base_cost_[hii] * scaled_prior_shape(rows) / scaled_prior_shape(hi);
        }
        return -1.0;
    }

    double base_cost(int rows) const noexcept {
        const int clamped = std::clamp(rows, 1, k_max_rows);
        const auto idx = static_cast<std::size_t>(clamped);
        if (is_recent(clamped)) return base_cost_[idx];
        for (const bool recent_only : {true, false}) {
            const double est = base_cost_from(clamped, recent_only);
            if (est > 0.0) return est;
        }
        return scaled_prior_shape(clamped);
    }

    bool has_offloaded_experts_ = false;
    bool is_configured_ = false;
    double scale_ms_ = 0.0;
    float spill_miss_rate_ = 0.0f;
    int64_t round_count_ = 0;
    std::array<double, k_max_rows + 1> prior_shape_{};
    std::array<double, k_max_rows + 1> base_cost_{};
    std::array<double, k_max_rows + 1> base_samples_{};
    std::array<int64_t, k_max_rows + 1> seen_round_{};
    std::array<uint8_t, k_max_rows + 1> cold_skips_{};
    std::array<std::array<double, k_chance_bins>, 2> chance_ok_{};
    std::array<std::array<double, k_chance_bins>, 2> chance_trials_{};
    double chain_step_ms_ = 0.0;
    std::array<double, k_batch_tree_slots> tree_accept_ema_{};
    std::array<double, k_batch_tree_slots> tree_accept_samples_{};
    int batch_low_breakeven_streak_ = 0;
    int batch_plain_cooldown_rounds_ = 0;
    double solo_accept_ema_ = 1.0;
    double solo_accept_rate_ema_ = 0.5;
    int solo_rounds_ = 0;
};

static_assert(std::is_trivially_copyable_v<DraftPolicy>);
static_assert(!std::is_polymorphic_v<DraftPolicy>);
static_assert(detail::k_tree_accept_prior.size() == DraftPolicy::k_batch_tree_slots);
static_assert(detail::k_chance_edges.size() == DraftPolicy::k_chance_bins - 1);
static_assert(detail::k_chance_bin_priors.size() == DraftPolicy::k_chance_bins);

namespace detail {

inline BatchWindowPlan plan_batch_window_online(std::span<const SlotDraftCandidate> slots,
                                                int active_slots, int row_cap, int min_bucket_rows,
                                                const DraftPolicy& policy) noexcept {
    BatchWindowPlan out{};
    out.total_rows = active_slots;

    std::array<StepCandidate, k_max_window_candidates> candidates{};
    int candidate_count = 0;
    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        const SlotDraftCandidate& slot = slots[static_cast<std::size_t>(slot_index)];
        if (slot.slot_id < 0 || slot.max_allowed_drafts <= 0 || slot.proposed_count <= 0 ||
            slot.step_probs == nullptr) {
            continue;
        }
        const int limit_tokens = std::min(slot.max_allowed_drafts, slot.proposed_count);
        float joint_prob = 1.0f;
        for (int step_index = 0; step_index < limit_tokens; ++step_index) {
            const float sp = slot.step_probs[step_index];
            if (!std::isfinite(sp)) break;
            joint_prob *= std::clamp(sp, 0.0f, 1.0f);
            if (joint_prob <= 0.0f) break;
            if (candidate_count < k_max_window_candidates) {
                candidates[static_cast<std::size_t>(candidate_count++)] = StepCandidate{
                    static_cast<int16_t>(slot_index), static_cast<int16_t>(step_index), joint_prob};
            }
        }
    }
    if (candidate_count == 0) return out;

    const int floor_steps =
        std::min(active_slots == 4 ? 2 : 3,
                 std::max(1, (row_cap - active_slots) / std::max(1, active_slots)));
    std::sort(candidates.begin(), candidates.begin() + candidate_count,
              [floor_steps](const StepCandidate& lhs, const StepCandidate& rhs) noexcept {
                  const bool lhs_floor = (lhs.step_index < floor_steps);
                  const bool rhs_floor = (rhs.step_index < floor_steps);
                  if (lhs_floor != rhs_floor) return lhs_floor;
                  if (lhs_floor && lhs.step_index != rhs.step_index) {
                      return lhs.step_index < rhs.step_index;
                  }
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  return lhs.slot_index < rhs.slot_index;
              });

    const int max_draft_rows = std::min(candidate_count, row_cap - active_slots);
    if (max_draft_rows <= 0) return out;

    std::array<double, k_max_window_candidates + 1> prefix_exp{};
    prefix_exp[0] = 0.0;
    for (int i = 0; i < max_draft_rows; ++i) {
        prefix_exp[static_cast<std::size_t>(i + 1)] =
            prefix_exp[static_cast<std::size_t>(i)] +
            static_cast<double>(candidates[static_cast<std::size_t>(i)].joint_prob);
    }

    const int max_needed_bucket =
        std::min(row_cap, pick_verify_bucket_rows(active_slots + max_draft_rows));
    const double avg_exp_drafts =
        prefix_exp[static_cast<std::size_t>(max_draft_rows)] / static_cast<double>(active_slots);
    const int floor_bucket =
        (active_slots >= 5)
            ? std::min(max_needed_bucket,
                       pick_verify_bucket_rows(
                           std::min(row_cap, active_slots * (1 + floor_steps))))
            : ((active_slots == 4 && row_cap >= 20 && avg_exp_drafts >= 0.8)
                   ? std::min(max_needed_bucket, 20)
                   : min_bucket_rows);
    const int min_eval_bucket = std::max(min_bucket_rows, floor_bucket);
    std::array<int, k_verify_bucket_rows.size()> eval_buckets{};
    int eval_count = 0;
    for (int bucket_rows : k_verify_bucket_rows) {
        if (bucket_rows < min_eval_bucket || bucket_rows > max_needed_bucket) continue;
        eval_buckets[static_cast<std::size_t>(eval_count++)] = bucket_rows;
    }
    if (eval_count == 0) return out;

    int best_idx = -1;
    int best_take = 0;
    double best_rate = static_cast<double>(active_slots) / policy.cost_ms(min_bucket_rows);
    for (int i = 0; i < eval_count; ++i) {
        const int bucket_rows = eval_buckets[static_cast<std::size_t>(i)];
        const int take = std::min(max_draft_rows, bucket_rows - active_slots);
        if (take <= 0) continue;
        const double exp_tokens =
            static_cast<double>(active_slots) + prefix_exp[static_cast<std::size_t>(take)];
        const double rate = exp_tokens / policy.cost_ms(bucket_rows);
        if (rate > best_rate) {
            best_rate = rate;
            best_idx = i;
            best_take = take;
        }
    }

    const int next_idx = best_idx + 1;
    if (next_idx < eval_count) {
        const int next_bucket = eval_buckets[static_cast<std::size_t>(next_idx)];
        const int next_take = std::min(max_draft_rows, next_bucket - active_slots);
        if (next_take > best_take && policy.is_unmeasured(next_bucket)) {
            const double delta_exp = prefix_exp[static_cast<std::size_t>(next_take)] -
                                     prefix_exp[static_cast<std::size_t>(best_take)];
            const double avg_marginal = delta_exp / static_cast<double>(next_take - best_take);
            if (avg_marginal >= k_batch_probe_avg_prob) {
                best_idx = next_idx;
                best_take = next_take;
            }
        }
    }

    if (best_idx < 0 || best_take <= 0) return out;

    for (int i = 0; i < best_take; ++i) {
        const StepCandidate& c = candidates[static_cast<std::size_t>(i)];
        int32_t& chosen = out.chosen_drafts[static_cast<std::size_t>(c.slot_index)];
        if (c.step_index == chosen) {
            chosen = static_cast<int32_t>(c.step_index) + 1;
        }
    }
    int selected_rows = 0;
    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        selected_rows += out.chosen_drafts[static_cast<std::size_t>(slot_index)];
    }
    if (selected_rows <= 0) return out;

    out.total_rows = active_slots + selected_rows;
    out.verify_bucket_rows = pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

}  // namespace detail

inline BatchWindowPlan plan_batch_window(std::span<const SlotDraftCandidate> slots,
                                         int max_verify_rows, bool has_offloaded_experts = false,
                                         float min_cum_prob = 0.15f,
                                         int max_slots = k_max_active_slots,
                                         const DraftPolicy* policy = nullptr) noexcept {
    BatchWindowPlan out{};
    const int active_slots = std::min(static_cast<int>(slots.size()), k_max_active_slots);
    out.total_rows = active_slots;
    if (active_slots <= 0) return out;

    const int row_cap =
        effective_verify_row_cap(active_slots, max_verify_rows, has_offloaded_experts);
    const int min_bucket_rows = pick_slot_bucket(active_slots, max_slots);
    if (row_cap <= active_slots || min_bucket_rows > row_cap) return out;

    if (policy != nullptr) {
        return detail::plan_batch_window_online(slots, active_slots, row_cap, min_bucket_rows,
                                                *policy);
    }

    std::array<detail::StepCandidate, detail::k_max_window_candidates> floor_candidates{};
    std::array<detail::StepCandidate, detail::k_max_window_candidates> bonus_candidates{};
    int floor_count = 0;
    int bonus_count = 0;

    for (int slot_index = 0; slot_index < active_slots; ++slot_index) {
        const SlotDraftCandidate& slot = slots[static_cast<std::size_t>(slot_index)];
        if (slot.slot_id < 0 || slot.max_allowed_drafts <= 0 || slot.proposed_count <= 0 ||
            slot.step_probs == nullptr) {
            continue;
        }
        const int limit_tokens = std::min(slot.max_allowed_drafts, slot.proposed_count);
        float joint_prob = 1.0f;
        for (int step_index = 0; step_index < limit_tokens; ++step_index) {
            const float sp = slot.step_probs[step_index];
            if (!std::isfinite(sp)) break;
            joint_prob *= std::clamp(sp, 0.0f, 1.0f);
            if (joint_prob <= 0.0f) break;
            const detail::StepCandidate candidate{static_cast<int16_t>(slot_index),
                                                  static_cast<int16_t>(step_index), joint_prob};
            if (step_index < k_spec_min_draft_tokens) {
                if (floor_count < detail::k_max_window_candidates) {
                    floor_candidates[static_cast<std::size_t>(floor_count++)] = candidate;
                }
            } else if (joint_prob >= min_cum_prob) {
                if (bonus_count < detail::k_max_window_candidates) {
                    bonus_candidates[static_cast<std::size_t>(bonus_count++)] = candidate;
                }
            } else {
                break;
            }
        }
    }
    if (floor_count == 0 && bonus_count == 0) return out;

    std::sort(floor_candidates.begin(), floor_candidates.begin() + floor_count,
              [](const detail::StepCandidate& lhs, const detail::StepCandidate& rhs) noexcept {
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  return lhs.slot_index < rhs.slot_index;
              });
    std::sort(bonus_candidates.begin(), bonus_candidates.begin() + bonus_count,
              [](const detail::StepCandidate& lhs, const detail::StepCandidate& rhs) noexcept {
                  if (lhs.joint_prob != rhs.joint_prob) return lhs.joint_prob > rhs.joint_prob;
                  if (lhs.step_index != rhs.step_index) return lhs.step_index < rhs.step_index;
                  return lhs.slot_index < rhs.slot_index;
              });

    const int max_draft_rows = row_cap - active_slots;
    int selected_draft_rows = 0;
    auto accept_candidate = [&](const detail::StepCandidate& candidate) noexcept {
        if (selected_draft_rows >= max_draft_rows) return;
        int32_t& chosen = out.chosen_drafts[static_cast<std::size_t>(candidate.slot_index)];
        if (candidate.step_index != chosen) return;
        chosen = static_cast<int32_t>(candidate.step_index) + 1;
        ++selected_draft_rows;
    };

    for (int idx = 0; idx < floor_count && selected_draft_rows < max_draft_rows; ++idx) {
        accept_candidate(floor_candidates[static_cast<std::size_t>(idx)]);
    }
    for (int idx = 0; idx < bonus_count && selected_draft_rows < max_draft_rows; ++idx) {
        accept_candidate(bonus_candidates[static_cast<std::size_t>(idx)]);
    }

    if (selected_draft_rows <= 0) return out;

    out.total_rows = active_slots + selected_draft_rows;
    out.verify_bucket_rows = pick_verify_bucket_rows(std::max(out.total_rows, min_bucket_rows));
    out.use_spec = true;
    return out;
}

class SpecPolicy {
  public:
    SpecPolicy() noexcept = default;
    explicit SpecPolicy(SpecPolicyConfig cfg) noexcept { configure(cfg); }

    void configure(SpecPolicyConfig cfg) noexcept {
        cfg_ = detail::sanitize_spec_policy_config(cfg);
        reset_request();
    }

    const SpecPolicyConfig& config() const noexcept { return cfg_; }

    void reset_request() noexcept {
        clear_request_state();
        plain_tok_s_ = 0.0;
    }

    void renew_lone_request(double anchor_plain_tok_s = 0.0) noexcept {
        const double preserved_plain =
            (std::isfinite(anchor_plain_tok_s) && anchor_plain_tok_s > 0.0) ? anchor_plain_tok_s
                                                                            : plain_tok_s_;
        clear_request_state();
        plain_tok_s_ =
            (std::isfinite(preserved_plain) && preserved_plain > 0.0) ? preserved_plain : 0.0;
    }

    void on_loop_recovery() noexcept { renew_lone_request(plain_tok_s_); }

    void observe_spill_miss_rate(float miss_frac_ema) noexcept {
        if (!std::isfinite(miss_frac_ema) || miss_frac_ema <= 0.0f) {
            spill_miss_rate_ = 0.0f;
            return;
        }
        spill_miss_rate_ = std::min(miss_frac_ema, 1.0f);
    }

    float spill_miss_rate() const noexcept { return spill_miss_rate_; }

    void observe_spec_round(int proposed_draft_tokens, int accepted_draft_tokens,
                            double round_ms = 0.0) noexcept {
        if (proposed_draft_tokens <= 0) return;
        const int accepted = std::clamp(accepted_draft_tokens, 0, proposed_draft_tokens);
        ++spec_rounds_;
        ++rounds_since_probe_;
        accept_ema_tokens_ = (1.0 - detail::k_spec_accept_ema_alpha) * accept_ema_tokens_ +
                             detail::k_spec_accept_ema_alpha * static_cast<double>(accepted);
        if (accepted == 0 || accept_ema_tokens_ < cfg_.min_accept_tokens) {
            ++low_accept_streak_;
        } else {
            low_accept_streak_ = 0;
        }

        const bool has_timing = std::isfinite(round_ms) && round_ms > 0.0;
        const double emitted = static_cast<double>(1 + accepted);
        if (has_timing) {
            const double sample_tok_s = emitted * 1000.0 / round_ms;
            spec_tok_s_ = (spec_tok_s_ > 0.0)
                              ? ((1.0 - detail::k_spec_rate_ema_alpha) * spec_tok_s_ +
                                 detail::k_spec_rate_ema_alpha * sample_tok_s)
                              : sample_tok_s;
        }

        if (mode_ == SpecGateMode::confirming) {
            ++confirm_rounds_;
            if (has_timing) {
                confirm_tokens_ += emitted;
                confirm_ms_ += round_ms;
            }
            if (confirm_rounds_ >= cfg_.confirm_spec_rounds) {
                finish_confirm_window();
            }
            return;
        }
        if (mode_ == SpecGateMode::active) {
            evaluate_active_gate();
        }
    }

    void observe_plain_round(int emitted_tokens = 1, double round_ms = 0.0) noexcept {
        const int tokens = std::max(1, emitted_tokens);
        const bool has_timing = std::isfinite(round_ms) && round_ms > 0.0;

        if (mode_ == SpecGateMode::plain_probe) {
            ++probe_rounds_;
            if (has_timing) {
                probe_tokens_ += static_cast<double>(tokens);
                probe_ms_ += round_ms;
            }
            if (probe_rounds_ >= cfg_.plain_probe_rounds) {
                finish_plain_probe();
            }
            return;
        }

        if (has_timing) {
            const double sample_tok_s = static_cast<double>(tokens) * 1000.0 / round_ms;
            plain_tok_s_ = (plain_tok_s_ > 0.0)
                               ? ((1.0 - detail::k_spec_rate_ema_alpha) * plain_tok_s_ +
                                  detail::k_spec_rate_ema_alpha * sample_tok_s)
                               : sample_tok_s;
        }

        if (mode_ == SpecGateMode::paused) {
            ++paused_rounds_;
            if (cfg_.paused_retry_rounds > 0 && paused_rounds_ >= cfg_.paused_retry_rounds) {
                renew_lone_request(plain_tok_s_);
            }
        }
    }

    SpecGateMode mode() const noexcept { return mode_; }
    bool is_paused() const noexcept { return mode_ == SpecGateMode::paused; }
    bool is_probing_plain() const noexcept { return mode_ == SpecGateMode::plain_probe; }
    bool is_confirming() const noexcept { return mode_ == SpecGateMode::confirming; }
    bool is_warming() const noexcept {
        return mode_ == SpecGateMode::active && spec_rounds_ < cfg_.min_warm_rounds;
    }
    bool should_speculate() const noexcept {
        return mode_ == SpecGateMode::active || mode_ == SpecGateMode::confirming;
    }

    int spec_rounds() const noexcept { return spec_rounds_; }
    int paused_rounds() const noexcept { return paused_rounds_; }
    int low_accept_streak() const noexcept { return low_accept_streak_; }
    double accept_ema_tokens() const noexcept { return accept_ema_tokens_; }
    double spec_tok_s() const noexcept { return spec_tok_s_; }
    double plain_tok_s() const noexcept { return plain_tok_s_; }

    bool has_confidence_early_stop() const noexcept {
        return cfg_.min_confidence > 0.0f || cfg_.min_cum_confidence > 0.0f;
    }

    bool should_early_stop(float step_prob, float cumulative_prob) const noexcept {
        if (!has_confidence_early_stop()) return false;
        if (cfg_.min_confidence > 0.0f &&
            (!std::isfinite(step_prob) || step_prob < cfg_.min_confidence)) {
            return true;
        }
        if (cfg_.min_cum_confidence > 0.0f &&
            (!std::isfinite(cumulative_prob) || cumulative_prob < cfg_.min_cum_confidence)) {
            return true;
        }
        return false;
    }

    int trim_draft_by_confidence(std::span<const float> step_probs,
                                 int max_draft_tokens) const noexcept {
        const int limit =
            std::min(static_cast<int>(step_probs.size()), std::max(0, max_draft_tokens));
        if (limit <= 0 || !has_confidence_early_stop()) return limit;

        float cumulative_prob = 1.0f;
        int kept = 0;
        for (int i = 0; i < limit; ++i) {
            const float prob = step_probs[static_cast<std::size_t>(i)];
            if (!std::isfinite(prob)) break;
            cumulative_prob *= std::clamp(prob, 0.0f, 1.0f);
            if (should_early_stop(prob, cumulative_prob)) break;
            ++kept;
        }
        return kept;
    }

    int choose_draft_depth(int max_draft_tokens, bool max_tokens_explicit = false) const noexcept {
        if (max_draft_tokens <= 0 || !should_speculate()) return 0;
        if (max_tokens_explicit) return max_draft_tokens;

        int depth = max_draft_tokens;
        if (spill_miss_rate_ > cfg_.spill_min_miss_rate) {
            const float span =
                std::max(1e-3f, cfg_.spill_max_miss_rate - cfg_.spill_min_miss_rate);
            const float excess =
                std::clamp((spill_miss_rate_ - cfg_.spill_min_miss_rate) / span, 0.0f, 1.0f);
            const int spill_cap =
                1 + static_cast<int>(std::floor(static_cast<double>(max_draft_tokens - 1) *
                                                static_cast<double>(1.0f - excess)));
            depth = std::min(depth, std::clamp(spill_cap, 1, max_draft_tokens));
        }

        if (cfg_.adaptive_depth_enabled && spec_rounds_ >= cfg_.min_warm_rounds) {
            const int accept_cap = (accept_ema_tokens_ < detail::k_spec_depth_floor_accept)
                                       ? 1
                                       : (static_cast<int>(std::floor(accept_ema_tokens_)) + 2);
            depth = std::min(depth, std::clamp(accept_cap, 1, max_draft_tokens));
        }
        return std::max(1, depth);
    }

  private:
    void clear_request_state() noexcept {
        mode_ = SpecGateMode::active;
        spec_rounds_ = 0;
        low_accept_streak_ = 0;
        probe_rounds_ = 0;
        confirm_rounds_ = 0;
        paused_rounds_ = 0;
        rounds_since_probe_ = 0;
        accept_ema_tokens_ = 1.0;
        spec_tok_s_ = 0.0;
        probe_tokens_ = 0.0;
        probe_ms_ = 0.0;
        confirm_tokens_ = 0.0;
        confirm_ms_ = 0.0;
    }

    void evaluate_active_gate() noexcept {
        if (spec_rounds_ < cfg_.min_warm_rounds) return;

        if (accept_ema_tokens_ < cfg_.min_accept_tokens &&
            low_accept_streak_ >= cfg_.min_low_accept_streak) {
            mode_ = SpecGateMode::paused;
            paused_rounds_ = 0;
            return;
        }
        if (spec_tok_s_ <= 0.0) return;

        if (plain_tok_s_ > 0.0) {
            const double lead = plain_tok_s_ / spec_tok_s_;
            if (lead >= cfg_.plain_far_margin) {
                mode_ = SpecGateMode::paused;
                paused_rounds_ = 0;
                return;
            }
            if (lead >= cfg_.plain_lead_margin && rounds_since_probe_ >= cfg_.min_warm_rounds) {
                mode_ = SpecGateMode::confirming;
                confirm_rounds_ = 0;
                confirm_tokens_ = 0.0;
                confirm_ms_ = 0.0;
            }
            return;
        }

        if (cfg_.plain_probe_rounds > 0 && rounds_since_probe_ >= cfg_.min_warm_rounds) {
            mode_ = SpecGateMode::plain_probe;
            probe_rounds_ = 0;
            probe_tokens_ = 0.0;
            probe_ms_ = 0.0;
        }
    }

    void finish_confirm_window() noexcept {
        if (confirm_ms_ > 0.0 && confirm_tokens_ > 0.0) {
            const double fresh_spec_tok_s = confirm_tokens_ * 1000.0 / confirm_ms_;
            spec_tok_s_ = fresh_spec_tok_s;
            if (plain_tok_s_ > 0.0 && (plain_tok_s_ / fresh_spec_tok_s) >= cfg_.plain_lead_margin) {
                mode_ = SpecGateMode::paused;
                paused_rounds_ = 0;
                return;
            }
        }
        mode_ = SpecGateMode::active;
        rounds_since_probe_ = 0;
    }

    void finish_plain_probe() noexcept {
        if (probe_ms_ <= 0.0 || probe_tokens_ <= 0.0) {
            mode_ = SpecGateMode::active;
            rounds_since_probe_ = 0;
            return;
        }
        const double probe_tok_s = probe_tokens_ * 1000.0 / probe_ms_;
        plain_tok_s_ = (plain_tok_s_ > 0.0)
                           ? ((1.0 - detail::k_spec_rate_ema_alpha) * plain_tok_s_ +
                              detail::k_spec_rate_ema_alpha * probe_tok_s)
                           : probe_tok_s;
        if (spec_tok_s_ <= 0.0) {
            mode_ = SpecGateMode::active;
            rounds_since_probe_ = 0;
            return;
        }
        const double lead = probe_tok_s / spec_tok_s_;
        if (lead >= cfg_.plain_far_margin) {
            mode_ = SpecGateMode::paused;
            paused_rounds_ = 0;
        } else if (lead >= cfg_.plain_lead_margin) {
            mode_ = SpecGateMode::confirming;
            confirm_rounds_ = 0;
            confirm_tokens_ = 0.0;
            confirm_ms_ = 0.0;
        } else {
            mode_ = SpecGateMode::active;
            rounds_since_probe_ = 0;
        }
    }

    SpecPolicyConfig cfg_{};
    SpecGateMode mode_ = SpecGateMode::active;
    int spec_rounds_ = 0;
    int low_accept_streak_ = 0;
    int probe_rounds_ = 0;
    int confirm_rounds_ = 0;
    int paused_rounds_ = 0;
    int rounds_since_probe_ = 0;
    double accept_ema_tokens_ = 1.0;
    double spec_tok_s_ = 0.0;
    double plain_tok_s_ = 0.0;
    double probe_tokens_ = 0.0;
    double probe_ms_ = 0.0;
    double confirm_tokens_ = 0.0;
    double confirm_ms_ = 0.0;
    float spill_miss_rate_ = 0.0f;
};

static_assert(std::is_trivially_copyable_v<SpecPolicy>);
static_assert(!std::is_polymorphic_v<SpecPolicy>);

class BatchSpecGate {
  public:
    BatchSpecGate() noexcept = default;
    explicit BatchSpecGate(SpecPolicyConfig cfg) noexcept { configure(cfg); }

    void configure(SpecPolicyConfig cfg) noexcept {
        cfg_ = detail::sanitize_spec_policy_config(cfg);
        reset_all();
    }

    const SpecPolicyConfig& config() const noexcept { return cfg_; }

    void reset_all() noexcept {
        lone_req_id_ = 0;
        lone_slot_id_ = -1;
        lone_plain_anchor_tok_s_ = 0.0;
        spill_miss_rate_ = 0.0f;
        slot_req_ids_.fill(0);
        for (SpecPolicy& policy : slots_) {
            policy.configure(cfg_);
        }
    }

    void bind_slot(int32_t slot_id, uint64_t request_id) noexcept {
        if (slot_id < 0 || slot_id >= k_max_active_slots) return;
        const auto idx = static_cast<std::size_t>(slot_id);
        if (slot_req_ids_[idx] == request_id && request_id != 0) return;
        capture_lone_anchor(slot_id);
        slot_req_ids_[idx] = request_id;
        slots_[idx].reset_request();
        slots_[idx].observe_spill_miss_rate(spill_miss_rate_);
    }

    void release_slot(int32_t slot_id) noexcept {
        if (slot_id < 0 || slot_id >= k_max_active_slots) return;
        const auto idx = static_cast<std::size_t>(slot_id);
        capture_lone_anchor(slot_id);
        if (slot_id == lone_slot_id_) lone_slot_id_ = -1;
        slot_req_ids_[idx] = 0;
        slots_[idx].reset_request();
        slots_[idx].observe_spill_miss_rate(spill_miss_rate_);
    }

    void on_loop_recovery(int32_t slot_id) noexcept {
        if (slot_id < 0 || slot_id >= k_max_active_slots) return;
        slots_[static_cast<std::size_t>(slot_id)].on_loop_recovery();
    }

    SpecPolicy& lone(int32_t slot_id, uint64_t request_id) noexcept {
        const std::size_t idx = slot_index(slot_id);
        const auto clamped_slot = static_cast<int32_t>(idx);
        if (request_id != 0 && request_id != lone_req_id_) {
            capture_lone_anchor(lone_slot_id_);
            slots_[idx].renew_lone_request(lone_plain_anchor_tok_s_);
            slots_[idx].observe_spill_miss_rate(spill_miss_rate_);
            slot_req_ids_[idx] = request_id;
            lone_req_id_ = request_id;
            lone_slot_id_ = clamped_slot;
        } else {
            if (slot_req_ids_[idx] != request_id) {
                bind_slot(clamped_slot, request_id);
            }
            lone_slot_id_ = clamped_slot;
        }
        return slots_[idx];
    }

    SpecPolicy& slot(int32_t slot_id, uint64_t request_id) noexcept {
        const std::size_t idx = slot_index(slot_id);
        bind_slot(static_cast<int32_t>(idx), request_id);
        return slots_[idx];
    }

    const SpecPolicy& slot_policy(int32_t slot_id) const noexcept {
        return slots_[slot_index(slot_id)];
    }

    void observe_spill_miss_rate(float miss_frac_ema) noexcept {
        if (!std::isfinite(miss_frac_ema) || miss_frac_ema <= 0.0f) {
            spill_miss_rate_ = 0.0f;
        } else {
            spill_miss_rate_ = std::min(miss_frac_ema, 1.0f);
        }
        for (SpecPolicy& policy : slots_) {
            policy.observe_spill_miss_rate(spill_miss_rate_);
        }
    }

    float spill_miss_rate() const noexcept { return spill_miss_rate_; }
    double lone_plain_anchor_tok_s() const noexcept { return lone_plain_anchor_tok_s_; }
    uint64_t lone_request_id() const noexcept { return lone_req_id_; }

  private:
    static std::size_t slot_index(int32_t slot_id) noexcept {
        return static_cast<std::size_t>(std::clamp(slot_id, 0, k_max_active_slots - 1));
    }

    void capture_lone_anchor(int32_t slot_id) noexcept {
        if (slot_id < 0 || slot_id >= k_max_active_slots) return;
        const auto idx = static_cast<std::size_t>(slot_id);
        if (slot_id == lone_slot_id_ && slot_req_ids_[idx] == lone_req_id_) {
            const double measured = slots_[idx].plain_tok_s();
            if (std::isfinite(measured) && measured > 0.0) {
                lone_plain_anchor_tok_s_ = measured;
            }
        }
    }

    SpecPolicyConfig cfg_{};
    std::array<SpecPolicy, k_max_active_slots> slots_{};
    std::array<uint64_t, k_max_active_slots> slot_req_ids_{};
    uint64_t lone_req_id_ = 0;
    int32_t lone_slot_id_ = -1;
    double lone_plain_anchor_tok_s_ = 0.0;
    float spill_miss_rate_ = 0.0f;
};

static_assert(std::is_trivially_copyable_v<BatchSpecGate>);
static_assert(!std::is_polymorphic_v<BatchSpecGate>);

}  // namespace seppia::draft
