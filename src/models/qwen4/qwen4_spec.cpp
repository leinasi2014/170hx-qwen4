#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "core/host/perf.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    p.min_p = s.min_p;
    return p;
}

kernels::head::PenaltyParams to_penalty_params(const Sampling& s) noexcept {
    return kernels::head::PenaltyParams{s.presence_penalty, s.frequency_penalty,
                                        s.repetition_penalty};
}

const float* apply_single_row_penalty(State& st, int vocab, const float* logits_dev,
                                      const kernels::head::PenaltyParams& pen, Stream s) {
    if (!pen.active()) return logits_dev;
    if (logits_dev != st.dev_logits) {
        CUDA_CHECK(cudaMemcpyAsync(st.dev_logits, logits_dev,
                                   static_cast<std::size_t>(vocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
    }
    kernels::head::apply_penalties(st.dev_logits, 1, vocab, vocab, st.dev_penalty_state, nullptr,
                                   pen, s);
    return st.dev_logits;
}

bool supports_sharded_temp_sampling(const kernels::head::SamplingParams& p) noexcept {
    return p.temperature > 0.0f && p.top_k == 0 && p.top_p >= 1.0f && p.min_p <= 0.0f &&
           p.softcap <= 0.0f;
}

bool supports_sharded_topk_sampling(const kernels::head::SamplingParams& p) noexcept {
    static_assert(kernels::dense::k_gemv_topk_max_k <= kernels_q4::k_sharded_topk_max);
    return p.temperature > 0.0f && p.top_k >= 2 &&
           p.top_k <= kernels::dense::k_gemv_topk_max_k && p.top_p > 0.0f && p.min_p < 1.0f &&
           p.softcap <= 0.0f;
}

float host_log_min_p(float min_p) noexcept {
    if (min_p <= 0.0f) return -INFINITY;
    if (min_p >= 1.0f) return 0.0f;
    return std::log(min_p);
}

constexpr uint64_t splitmix64_u64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

constexpr uint32_t random_bits_u32(uint64_t seed, uint64_t counter, uint32_t row,
                                   uint32_t index) noexcept {
    const uint64_t k = splitmix64_u64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    return static_cast<uint32_t>(
        splitmix64_u64(k ^ ((static_cast<uint64_t>(row) << 32) | index)) >> 40);
}

void compute_sorted_topk_probs(const float* vals, int k, float temp, float top_p, float min_p,
                               float softcap, float* probs) noexcept {
    if (k <= 0) return;
    if (temp <= 0.0f || k == 1) {
        probs[0] = 1.0f;
        for (int i = 1; i < k; ++i) probs[i] = 0.0f;
        return;
    }
    const float inv_t = 1.0f / std::max(temp, 1e-6f);
    const float inv_sc = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    auto xform = [&](float x) noexcept {
        if (softcap > 0.0f) x = std::tanh(x * inv_sc) * softcap;
        return x * inv_t;
    };
    const float zmax = xform(vals[0]);
    const float min_z =
        (min_p > 0.0f) ? (min_p >= 1.0f ? zmax : std::min(zmax + std::log(min_p), zmax))
                       : -INFINITY;
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const float z = xform(vals[i]);
        const float w = (i == 0 || z >= min_z) ? std::exp(z - zmax) : 0.0f;
        probs[i] = w;
        sum += static_cast<double>(w);
    }
    if (sum <= 0.0) {
        probs[0] = 1.0f;
        for (int i = 1; i < k; ++i) probs[i] = 0.0f;
        return;
    }
    const double inv_sum = 1.0 / sum;
    for (int i = 0; i < k; ++i) {
        probs[i] = static_cast<float>(static_cast<double>(probs[i]) * inv_sum);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cdf = 0.0;
        double kept = 0.0;
        for (int i = 0; i < k; ++i) {
            if (i == 0 || (probs[i] > 0.0f && cdf < static_cast<double>(top_p))) {
                cdf += static_cast<double>(probs[i]);
                kept += static_cast<double>(probs[i]);
            } else {
                probs[i] = 0.0f;
            }
        }
        if (kept > 0.0) {
            const double inv_k = 1.0 / kept;
            for (int i = 0; i < k; ++i) {
                probs[i] = static_cast<float>(static_cast<double>(probs[i]) * inv_k);
            }
        } else {
            probs[0] = 1.0f;
            for (int i = 1; i < k; ++i) probs[i] = 0.0f;
        }
    }
}

int32_t sample_from_probs(const int32_t* ids, const float* probs, int k, float u) noexcept {
    float cdf = 0.0f;
    int32_t last_nz = ids[0];
    for (int i = 0; i < k; ++i) {
        if (probs[i] > 0.0f) last_nz = ids[i];
        cdf += probs[i];
        if (cdf > u) return ids[i];
    }
    return last_nz;
}

uint32_t float_bits_u32(float v) noexcept {
    uint32_t out = 0;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

int compute_qsa_block_bucket_spec(int cur_pos, int m, int compress_ratio, int max_blocks) noexcept {
    if (max_blocks <= 0 || compress_ratio <= 0) return 0;
    const int needed = math::ceil_div(cur_pos + m, compress_ratio);
    int b = 4096;
    while (b < needed && b < max_blocks) {
        if (b > max_blocks / 2) return max_blocks;
        b <<= 1;
    }
    return std::min(b, max_blocks);
}

}

int32_t Qwen4Runtime::sample_topk_host(const int32_t* ids, const float* vals, int top_k,
                                       const kernels::head::SamplingParams& params,
                                       kernels::head::SamplerRng& rng) noexcept {
    const int k = std::clamp(top_k, 1, kernels::head::pruned::k_max_top_k);
    if (params.temperature <= 0.0f || k == 1) return ids[0];
    std::array<float, kernels::head::pruned::k_max_top_k> probs{};
    compute_sorted_topk_probs(vals, k, params.temperature, params.top_p, params.min_p,
                              params.softcap, probs.data());
    const uint64_t g_ctr = rng.counter++;
    const float u = static_cast<float>(random_bits_u32(rng.seed, g_ctr, 0x544F504Bu, 0u)) *
                    (1.0f / 16777216.0f);
    return sample_from_probs(ids, probs.data(), k, u);
}

kernels::head::AcceptResult Qwen4Runtime::verify_accept_topk_host(
    const int32_t* topk_ids, const float* topk_vals, int m, int top_k, int row_stride_k,
    std::span<const int32_t> drafts, const kernels::head::SamplingParams& params,
    kernels::head::SamplerRng& rng) noexcept {
    const int k = std::clamp(top_k, 1, kernels::head::pruned::k_max_top_k);
    const int stride = std::max(k, row_stride_k);
    const int n = std::min(static_cast<int>(drafts.size()), std::max(0, m - 1));
    if (params.temperature <= 0.0f || k == 1) {
        int acc = 0;
        while (acc < n && topk_ids[acc * stride] == drafts[static_cast<std::size_t>(acc)]) {
            ++acc;
        }
        return kernels::head::AcceptResult{acc, topk_ids[acc * stride]};
    }
    const uint64_t u_ctr = (n > 0) ? rng.counter++ : 0ULL;
    std::array<float, kernels::head::pruned::k_max_top_k> probs{};
    int acc = 0;
    bool have_probs = false;
    for (int r = 0; r < n; ++r) {
        const int32_t* const r_ids = topk_ids + r * stride;
        const float* const r_vals = topk_vals + r * stride;
        compute_sorted_topk_probs(r_vals, k, params.temperature, params.top_p, params.min_p,
                                  params.softcap, probs.data());
        const int32_t dtok = drafts[static_cast<std::size_t>(r)];
        float pd = 0.0f;
        for (int j = 0; j < k; ++j) {
            if (r_ids[j] == dtok) {
                pd = probs[static_cast<std::size_t>(j)];
                break;
            }
        }
        const float u = static_cast<float>(random_bits_u32(rng.seed, u_ctr, 0xFFFFFFFFu,
                                                           static_cast<uint32_t>(r))) *
                        (1.0f / 16777216.0f);
        if (!(u < pd)) {
            have_probs = true;
            break;
        }
        ++acc;
    }
    const int32_t* const r_ids = topk_ids + acc * stride;
    const float* const r_vals = topk_vals + acc * stride;
    if (!have_probs) {
        compute_sorted_topk_probs(r_vals, k, params.temperature, params.top_p, params.min_p,
                                  params.softcap, probs.data());
    }
    if (acc < n) {
        const int32_t rej_tok = drafts[static_cast<std::size_t>(acc)];
        double resid_sum = 0.0;
        for (int j = 0; j < k; ++j) {
            if (r_ids[j] != rej_tok) resid_sum += static_cast<double>(probs[static_cast<std::size_t>(j)]);
        }
        if (resid_sum > 0.0) {
            const double inv_r = 1.0 / resid_sum;
            for (int j = 0; j < k; ++j) {
                probs[static_cast<std::size_t>(j)] =
                    (r_ids[j] == rej_tok)
                        ? 0.0f
                        : static_cast<float>(static_cast<double>(probs[static_cast<std::size_t>(j)]) *
                                             inv_r);
            }
        }
    }
    const uint64_t g_ctr = rng.counter++;
    const float u = static_cast<float>(random_bits_u32(rng.seed, g_ctr, 0x544F504Bu, 0u)) *
                    (1.0f / 16777216.0f);
    return kernels::head::AcceptResult{acc, sample_from_probs(r_ids, probs.data(), k, u)};
}

kernels::head::TreeVerifyResult Qwen4Runtime::verify_tree_topk_host(
    const int32_t* topk_ids, const float* topk_vals, int num_nodes, int top_k, int row_stride_k,
    const int32_t* tree_tokens, const int32_t* tree_parents,
    const kernels::head::SamplingParams& params, kernels::head::SamplerRng& rng) noexcept {
    kernels::head::TreeVerifyResult res{};
    res.accepted_path_nodes[0] = 0;
    res.path_len = 1;
    const int k = std::clamp(top_k, 1, kernels::head::pruned::k_max_top_k);
    const int stride = std::max(k, row_stride_k);
    const int n = std::clamp(num_nodes, 1, kernels::head::k_max_tree_verify_nodes);
    if (params.temperature <= 0.0f || k == 1) {
        int cur = 0;
        int acc = 0;
        while (acc + 1 < n) {
            const int32_t target_tok = topk_ids[cur * stride];
            int matched = -1;
            for (int c = cur + 1; c < n; ++c) {
                if (tree_parents[c] == cur && tree_tokens[c] == target_tok) {
                    matched = c;
                    break;
                }
            }
            if (matched < 0) {
                res.accepted_count = acc;
                res.path_len = acc + 1;
                res.bonus_token = target_tok;
                res.accepted_tokens[acc] = target_tok;
                return res;
            }
            res.accepted_tokens[acc] = target_tok;
            ++acc;
            res.accepted_path_nodes[acc] = matched;
            cur = matched;
        }
        const int32_t bonus = topk_ids[cur * stride];
        res.accepted_count = acc;
        res.path_len = acc + 1;
        res.bonus_token = bonus;
        res.accepted_tokens[acc] = bonus;
        return res;
    }

    const uint64_t u_ctr = rng.counter++;
    const uint64_t g_ctr = rng.counter++;
    std::array<float, kernels::head::pruned::k_max_top_k> orig_probs{};
    std::array<float, kernels::head::pruned::k_max_top_k> probs{};
    int cur = 0;
    int acc = 0;
    for (;;) {
        const int32_t* const r_ids = topk_ids + cur * stride;
        const float* const r_vals = topk_vals + cur * stride;
        compute_sorted_topk_probs(r_vals, k, params.temperature, params.top_p, params.min_p,
                                  params.softcap, orig_probs.data());
        probs = orig_probs;
        double rem_mass = 1.0;
        int matched = -1;
        uint32_t child_ord = 0;
        std::array<int32_t, kernels::head::k_max_tree_verify_nodes> seen_child_toks{};
        int seen_count = 0;
        for (int c = cur + 1; c < n; ++c) {
            if (tree_parents[c] != cur) continue;
            const int32_t dtok = tree_tokens[c];
            bool dup = false;
            for (int s = 0; s < seen_count; ++s) {
                if (seen_child_toks[static_cast<std::size_t>(s)] == dtok) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            seen_child_toks[static_cast<std::size_t>(seen_count++)] = dtok;
            int hit_j = -1;
            for (int j = 0; j < k; ++j) {
                if (r_ids[j] == dtok) {
                    hit_j = j;
                    break;
                }
            }
            const double pd =
                (hit_j >= 0) ? static_cast<double>(probs[static_cast<std::size_t>(hit_j)]) : 0.0;
            const double p_eff = (rem_mass > 1e-12) ? std::clamp(pd / rem_mass, 0.0, 1.0) : 0.0;
            const double u =
                static_cast<double>(random_bits_u32(rng.seed, u_ctr, static_cast<uint32_t>(cur),
                                                    child_ord++)) *
                (1.0 / 16777216.0);
            if (u < p_eff) {
                matched = c;
                break;
            }
            if (hit_j >= 0) {
                probs[static_cast<std::size_t>(hit_j)] = 0.0f;
                rem_mass = std::max(0.0, rem_mass - pd);
            }
        }
        if (matched >= 0 && acc + 1 < n) {
            res.accepted_tokens[acc] = tree_tokens[matched];
            ++acc;
            res.accepted_path_nodes[acc] = matched;
            cur = matched;
            continue;
        }
        if (rem_mass > 1e-12) {
            const double inv_r = 1.0 / rem_mass;
            for (int j = 0; j < k; ++j) {
                probs[static_cast<std::size_t>(j)] =
                    static_cast<float>(static_cast<double>(probs[static_cast<std::size_t>(j)]) *
                                       inv_r);
            }
        } else {
            probs = orig_probs;
        }
        const float ug =
            static_cast<float>(random_bits_u32(rng.seed, g_ctr, static_cast<uint32_t>(cur), 0u)) *
            (1.0f / 16777216.0f);
        const int32_t bonus = sample_from_probs(r_ids, probs.data(), k, ug);
        res.accepted_count = acc;
        res.path_len = acc + 1;
        res.bonus_token = bonus;
        res.accepted_tokens[acc] = bonus;
        return res;
    }
}

bool Qwen4Runtime::can_solo_tree_dflash2(draft::Drafter* drafter, bool with_penalty,
                                         bool is_forced) const noexcept {
    if (drafter == nullptr || with_penalty || is_forced || is_tp() || state_ == nullptr ||
        state_->stages.size() != 1 || segments_.size() != 1 || !supports_device_drafts()) {
        return false;
    }
    if (local_model_.head_dim > 256) return false;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    if (idx_hd > 128) return false;
    if (state_->has_ple) {
        const PleParams& pp = weights_->ple_table.params();
        if (pp.conv_k != 4 || pp.ngram_size != 3) return false;
    }
    const StageState& st = state_->stages[0];
    if (st.dev_solo_tree == nullptr || st.dev_tree_verify == nullptr ||
        st.solo_mega_graphs == nullptr || state_->host_solo_tree_ring_pinned == nullptr ||
        state_->host_tree_verify_pinned == nullptr || state_->host_tree_spec_pinned == nullptr ||
        state_->host_tree_evict_pinned == nullptr || state_->host_tree_meta_pinned == nullptr ||
        state_->max_decode_rows < k_max_solo_tree_nodes) {
        return false;
    }
    if (state_->num_gdn > 0 &&
        (st.gdn_ver_conv_in_bank[0].size() != static_cast<std::size_t>(state_->num_gdn) ||
         st.gdn_ver_conv_in_bank[1].size() != static_cast<std::size_t>(state_->num_gdn) ||
         st.solo_gdn_conv_alt.size() != static_cast<std::size_t>(state_->num_gdn))) {
        return false;
    }
    const auto* df = dynamic_cast<const dflash2::DFlash2*>(drafter);
    return df != nullptr && df->supports_tree_mode();
}

bool Qwen4Runtime::run_solo_tree_step(
    int slot, dflash2::DFlash2& df, const kernels::head::SamplingParams& samp,
    kernels::head::SamplerRng& rng, std::span<const int32_t> stop_ids, int max_new_tokens,
    int& generated, int32_t& anchor, draft::DraftPolicy& policy, bool& has_pending_tree,
    bool& has_pending_evict, bool& has_pending_meta, dflash2::TreeSpec& pending_spec,
    dflash2::TreeSpec& pending_evict, dflash2::TreeDraftMeta& pending_meta, uint64_t& draft_seed,
    uint64_t mega_draft_seed, SlotStepResult& out_res, bool& out_hit_stop, bool& out_hit_len,
    bool& out_hit_ctx, bool force_flush_on_exit) {
    out_res = SlotStepResult{};
    out_hit_stop = false;
    out_hit_len = false;
    out_hit_ctx = false;
    require_valid_slot(slot, "qwen4::run_solo_tree_step");

    SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
    StageState& st = state_->stages[0];
    const int round_pos = sl.cur_pos;
    const int rem_ctx = state_->max_ctx - round_pos;
    const int rem_gen = max_new_tokens - generated;
    if (rem_ctx <= 0 || rem_gen <= 0) return false;

    const cuda::ScopedDevice guard(st.spec.device);
    const Stream s = st.stream.get();
    const bool greedy = (samp.temperature <= 0.0f || samp.top_k == 1);
    const float draft_temp = greedy ? 0.0f : (samp.temperature * dflash2::k_draft_temp_scale);
    const uint16_t* const taps_dev =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                      : ((df.has_taps() && num_taps_ > 0) ? state_->dev_taps : nullptr);

    const dflash2::TreeConfig tree_cfg = resolve_solo_tree_config(df);

    auto download_tree_from_dev = [&](const dflash2::TreeProposal& tp) {
        CUDA_CHECK(cudaMemcpyAsync(&state_->host_tree_spec_pinned[0], tp.tree_spec_dev,
                                   sizeof(dflash2::TreeSpec), cudaMemcpyDeviceToHost, s));
        if (tp.tree_spec_evict_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_tree_evict_pinned, tp.tree_spec_evict_dev,
                                       sizeof(dflash2::TreeSpec), cudaMemcpyDeviceToHost, s));
        }
        if (tp.tree_meta_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_tree_meta_pinned, tp.tree_meta_dev,
                                       sizeof(dflash2::TreeDraftMeta), cudaMemcpyDeviceToHost, s));
        }
        cuda::sync_download(s);
        pending_spec = state_->host_tree_spec_pinned[0];
        has_pending_tree = dflash2::validate_tree_spec(pending_spec);
        has_pending_evict = (tp.tree_spec_evict_dev != nullptr) &&
                            dflash2::validate_tree_spec(*state_->host_tree_evict_pinned);
        if (has_pending_evict) pending_evict = *state_->host_tree_evict_pinned;
        has_pending_meta = (tp.tree_meta_dev != nullptr);
        if (has_pending_meta) pending_meta = *state_->host_tree_meta_pinned;
    };

    if (!has_pending_tree && sl.decode.pending_tree_on_device) {
        sl.decode.pending_tree_on_device = false;
        download_tree_from_dev(df.tree_proposal_buffers_slot(slot));
    }
    if (!has_pending_tree || pending_spec.tokens[0] != anchor) {
        const dflash2::TreeProposal tp = df.propose_tree_dev(
            anchor, nullptr, static_cast<int64_t>(round_pos), nullptr, draft_temp,
            greedy ? 0ULL : draft_seed++, s, slot, &tree_cfg);
        download_tree_from_dev(tp);
    }

    float exp5 = 0.0f;
    float exp8 = 0.0f;
    if (has_pending_meta) {
        const int pcnt = std::clamp(pending_meta.probe_count, 0, dflash2::k_max_tree_probes);
        for (int i = 0; i < pcnt; ++i) {
            const int pn = static_cast<int>(pending_meta.probe_nodes[i]);
            if (pn == 5) exp5 = pending_meta.probe_exp_tokens[i];
            if (pn == 8 || pn == pending_spec.count) exp8 = pending_meta.probe_exp_tokens[i];
        }
        if (exp5 <= 0.0f && pcnt > 0) exp5 = pending_meta.probe_exp_tokens[0];
        if (exp8 <= 0.0f && pcnt > 0) exp8 = pending_meta.probe_exp_tokens[pcnt - 1];
    }

    constexpr int k_solo_verify_cap = std::min(k_max_decode_m, k_max_solo_tree_nodes);
    draft::SoloTreeRequest treq{};
    treq.horizon.remaining_gen_tokens = rem_gen;
    treq.horizon.remaining_ctx_tokens = rem_ctx;
    treq.horizon.remaining_before_forced_close = -1;
    treq.horizon.max_draft_tokens = std::min(df.max_tokens(), k_solo_verify_cap - 1);
    treq.horizon.max_verify_nodes = k_solo_verify_cap;
    treq.tree_mode = draft::TreeMode::auto_pick;
    treq.pos_tokens = round_pos;
    treq.exp_tokens_5 = exp5;
    treq.exp_tokens_8 = exp8;
    treq.depth7_prob = has_pending_meta ? pending_meta.deep_prob : 0.0f;
    treq.deterministic = false;
    treq.allow_cascade = false;
    const draft::SoloTreeDecision tdec = policy.choose_solo_tree(treq);

    dflash2::TreeSpec chosen_spec{};
    const int hard_cap = std::min({rem_gen, rem_ctx, k_solo_verify_cap});
    if (!has_pending_tree || tdec.kind == draft::SoloPlanKind::plain || tdec.verify_nodes <= 1) {
        const std::array<int32_t, 1> root_tok{anchor};
        chosen_spec = dflash2::make_linear_tree_spec(1, root_tok);
    } else if (tdec.kind == draft::SoloPlanKind::linear) {
        chosen_spec = trim_tree_prefix(pending_spec, std::min(tdec.verify_nodes, hard_cap));
    } else if (tdec.kind == draft::SoloPlanKind::evict_5 && has_pending_evict &&
               pending_evict.count >= 2 && pending_evict.count <= hard_cap &&
               pending_evict.tokens[0] == anchor) {
        chosen_spec = pending_evict;
    } else {
        chosen_spec = trim_tree_prefix(pending_spec, std::min(pending_spec.count, hard_cap));
    }

    if (!dflash2::validate_tree_spec(chosen_spec) || chosen_spec.tokens[0] != anchor ||
        chosen_spec.count < 1 || chosen_spec.count > hard_cap) {
        const std::array<int32_t, 1> root_tok{anchor};
        chosen_spec = dflash2::make_linear_tree_spec(1, root_tok);
    }

    const int N = chosen_spec.count;

    if (state_->pending_gdn_fold.active && state_->pending_gdn_fold.slot != slot) {
        flush_pending_solo_gdn_fold();
    }
    uint8_t gdn_fold_mode = 0u;
    uint8_t stash_bank = 0u;
    uint8_t conv_in_bank = 0u;
    uint8_t conv_out_bank = 0u;
    if (state_->pending_gdn_fold.active) {
        if (state_->pending_gdn_fold.stash_bank == 0u) {
            gdn_fold_mode = 1u;
            stash_bank = 1u;
            conv_in_bank = 0u;
            conv_out_bank = 1u;
        } else {
            gdn_fold_mode = 2u;
            stash_bank = 0u;
            conv_in_bank = 1u;
            conv_out_bank = 0u;
        }
    }

    const auto ring_slot = static_cast<std::size_t>(state_->solo_tree_ring_slot);
    state_->solo_tree_ring_slot = (state_->solo_tree_ring_slot + 1) % k_input_stage_slots;
    if (st.solo_tree_h2d_in_flight[ring_slot]) {
        if (!st.solo_tree_h2d_done[ring_slot].query()) st.solo_tree_h2d_done[ring_slot].sync();
        st.solo_tree_h2d_in_flight[ring_slot] = false;
    }

    SoloTreeStageSlot& host_st = state_->host_solo_tree_ring_pinned[ring_slot];
    host_st = SoloTreeStageSlot{};
    host_st.args.verify_pos[0] = static_cast<int64_t>(round_pos);
    host_st.args.verify_pos[1] = static_cast<int64_t>(round_pos) + sl.rope_pos_delta;
    host_st.args.commit_pos0 = static_cast<int64_t>(round_pos);
    host_st.args.rng_seed = greedy ? 0ULL : rng.seed;
    host_st.args.rng_counter = rng.counter;
    host_st.args.temperature = samp.temperature;
    host_st.args.top_p = samp.top_p;
    host_st.args.min_p = samp.min_p;
    host_st.args.softcap = samp.softcap;

    const int ple_n_prev =
        state_->has_ple ? std::max(0, weights_->ple_table.params().ngram_size - 1) : 0;
    host_st.args.ple_prev_count = ple_n_prev;
    if (ple_n_prev > 0) {
        std::span<const int32_t> prev_span{};
        if (sl.prev_tokens_len > 0) {
            const int take = std::min(ple_n_prev, sl.prev_tokens_len);
            prev_span = std::span<const int32_t>(sl.prev_tokens.data() + (sl.prev_tokens_len - take),
                                                 static_cast<std::size_t>(take));
        } else if (!sl.token_history.empty()) {
            const int hist_len = static_cast<int>(sl.token_history.size());
            const int take = std::min(ple_n_prev, hist_len);
            prev_span = std::span<const int32_t>(sl.token_history.data() + (hist_len - take),
                                                 static_cast<std::size_t>(take));
        }
        pack_ple_prev(host_st.args.ple_prev, ple_n_prev, prev_span);
    }

    for (int i = 0; i < N; ++i) {
        host_st.tokens[i] = chosen_spec.tokens[i];
        host_st.parents_i8[i] = chosen_spec.parent[i];
        host_st.parents_i32[i] = static_cast<int32_t>(chosen_spec.parent[i]);
        host_st.depths_i32[i] = static_cast<int32_t>(chosen_spec.depth[i]);
        host_st.attn_masks[i] = chosen_spec.attn_mask[i];
    }
    host_st.num_nodes = N;
    host_st.rng_counter = rng.counter;
    host_st.draft_seed = greedy ? 0ULL : (mega_draft_seed + rng.counter);
    if (!greedy) rng.counter += 2ULL;

    if (gdn_fold_mode != 0u) {
        const int plen = std::clamp(state_->pending_gdn_fold.path_len, 1, k_solo_verify_cap);
        host_st.prev_path_len = plen;
        for (int i = 0; i < plen; ++i) {
            host_st.prev_path_nodes[i] = state_->pending_gdn_fold.path_nodes[static_cast<std::size_t>(i)];
        }
    }

    const auto round_t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpyAsync(st.dev_solo_tree, &host_st, sizeof(SoloTreeStageSlot),
                               cudaMemcpyHostToDevice, s));
    st.solo_tree_h2d_done[ring_slot].record(s);
    st.solo_tree_h2d_in_flight[ring_slot] = true;

    const int req_k = greedy ? 1 : samp.top_k;
    const HeadMode hm = select_unsharded_head_mode(N, greedy, req_k, false);
    const int seg_top_k = (hm == HeadMode::pruned_topk) ? samp.top_k : 0;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const bool sparse_qsa = (round_pos + N) > idx_budget && (idx_budget / idx_ratio) > 0;
    const int qsa_block_bucket =
        sparse_qsa ? compute_qsa_block_bucket_spec(round_pos, N, idx_ratio, state_->max_qsa_blocks)
                   : 0;
    const bool has_taps = (taps_dev != nullptr);
    const bool fuse_draft = (rem_gen > 1) && (round_pos + N < state_->max_ctx);
    const int prev_max_nodes_key = (gdn_fold_mode != 0u) ? k_solo_verify_cap : 0;
    const bool gdn_linear_fast = (gdn_fold_mode == 0u) && is_linear_tree_spec(chosen_spec);

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    TreeRunCtx tree_ctx{};
    tree_ctx.active = true;
    tree_ctx.batched = false;
    tree_ctx.slot = slot;
    tree_ctx.tree_stride = N;
    tree_ctx.gdn_stash_bank = stash_bank;
    tree_ctx.gdn_conv_in_bank = conv_in_bank;
    tree_ctx.gdn_conv_out_bank = conv_out_bank;
    tree_ctx.use_deferred_fold = (gdn_fold_mode != 0u);
    tree_ctx.gdn_linear_fast = gdn_linear_fast;
    tree_ctx.prev_max_nodes = prev_max_nodes_key;
    tree_ctx.prev_path_nodes_dev = st.dev_solo_tree->prev_path_nodes;
    tree_ctx.prev_path_len_dev = &st.dev_solo_tree->prev_path_len;
    tree_ctx.tokens_dev = st.dev_solo_tree->tokens;
    tree_ctx.parents_i8_dev = st.dev_solo_tree->parents_i8;
    tree_ctx.parents_i32_dev = st.dev_solo_tree->parents_i32;
    tree_ctx.depths_i32_dev = st.dev_solo_tree->depths_i32;
    tree_ctx.attn_masks_dev = st.dev_solo_tree->attn_masks;

    const bool use_mega_graph =
        graphs_enabled_ && (greedy || (samp.top_k >= 0 && samp.top_k <= 255));
    if (use_mega_graph) {
        kernels::dense::ensure_q8_scratch(s);
        if (st.aux_stream) kernels::dense::ensure_q8_scratch(st.aux_stream.get());
    }

    auto emit_mega = [&] {
        kernels_q4::apply_solo_step_args(&st.dev_solo_tree->args, st.dev_pos,
                                         state_->has_ple ? st.dev_ple_prev : nullptr,
                                         k_max_ple_ngram, s);
        nn::Ctx c =
            nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), s);
        emit_decode_segment(c, st, segments_[0], N, true, sparse_qsa, qsa_block_bucket, 0, hm,
                            false, seg_top_k, &tree_ctx);
        if (greedy) {
            kernels::head::VerifyTreeGreedyArgs vg{};
            if (hm == HeadMode::pruned_argmax || hm == HeadMode::fused_argmax) {
                vg.target_argmax_dev = state_->dev_argmax;
            } else {
                vg.target_logits_dev = state_->dev_logits;
                vg.vocab = model_.vocab_size;
                vg.logits_stride_elems = model_.vocab_size;
            }
            vg.tree_tokens_dev = st.dev_solo_tree->tokens;
            vg.tree_parents_dev = st.dev_solo_tree->parents_i32;
            vg.num_nodes = N;
            vg.num_nodes_dev = &st.dev_solo_tree->num_nodes;
            vg.out = &st.dev_tree_verify[0];
            kernels::head::verify_tree_greedy(vg, s);
        } else if (hm == HeadMode::pruned_topk) {
            kernels::head::VerifyTreeStochasticTopkArgs vtk{};
            vtk.target_topk_ids_dev = state_->dev_topk_ids;
            vtk.target_topk_probs_dev = state_->dev_topk_vals;
            vtk.top_k = samp.top_k;
            vtk.topk_stride = samp.top_k;
            vtk.tree_tokens_dev = st.dev_solo_tree->tokens;
            vtk.tree_parents_dev = st.dev_solo_tree->parents_i32;
            vtk.num_nodes = N;
            vtk.num_nodes_dev = &st.dev_solo_tree->num_nodes;
            vtk.rng_seed = 0ULL;
            vtk.rng_counter = 0ULL;
            vtk.rng_counter_dev = &st.dev_solo_tree->rng_counter;
            vtk.out = &st.dev_tree_verify[0];
            vtk.rng_seed_dev = &st.dev_solo_tree->args.rng_seed;
            vtk.input_is_logits = true;
            vtk.params = samp;
            kernels::head::verify_tree_stochastic_topk(vtk, s);
        } else {
            kernels::head::VerifyTreeStochasticArgs vs{};
            vs.target_logits_dev = state_->dev_logits;
            vs.vocab = model_.vocab_size;
            vs.target_stride_elems = model_.vocab_size;
            vs.params = samp;
            vs.tree_tokens_dev = st.dev_solo_tree->tokens;
            vs.tree_parents_dev = st.dev_solo_tree->parents_i32;
            vs.draft_probs_dev = nullptr;
            vs.num_nodes = N;
            vs.num_nodes_dev = &st.dev_solo_tree->num_nodes;
            vs.rng_seed = 0ULL;
            vs.rng_counter = 0ULL;
            vs.rng_counter_dev = &st.dev_solo_tree->rng_counter;
            vs.scratch_probs_f32 = state_->verify_probs;
            vs.scratch_resid_f32 = state_->verify_resid;
            vs.out = &st.dev_tree_verify[0];
            vs.ws = hws;
            vs.rng_seed_dev = &st.dev_solo_tree->args.rng_seed;
            kernels::head::verify_tree_stochastic(vs, s);
        }
        emit_solo_tree_compact_kv(st, slot, N, st.dev_tree_verify[0].accepted_path_nodes,
                                  &st.dev_tree_verify[0].path_len, s);
        if (has_taps) {
            df.commit_tree_taps_dev(taps_dev, st.dev_tree_verify[0].accepted_path_nodes,
                                    &st.dev_tree_verify[0].path_len, N, 0, st.dev_pos, s, slot);
        }
        kernels_q4::prepare_next_solo_step_desc(
            st.dev_pos, state_->has_ple ? st.dev_ple_prev : nullptr, ple_n_prev, st.dev_tokens,
            st.dev_solo_tree->tokens, st.dev_tree_verify[0].accepted_path_nodes,
            &st.dev_tree_verify[0].path_len, &st.dev_tree_verify[0].bonus_token, N, s);
        if (fuse_draft) {
            (void)df.propose_tree_dev(0, &st.dev_tree_verify[0].bonus_token, 0, st.dev_pos,
                                      draft_temp, 0ULL, s, slot, &tree_cfg, 0,
                                      greedy ? nullptr : &st.dev_solo_tree->draft_seed);
        }
    };

    const dflash2::TreeProposal next_tp = df.tree_proposal_buffers_slot(slot);
    if (use_mega_graph) {
        if (fuse_draft) df.sync_shortlist(s);
        const SoloMegaGraphKey mkey{
            .drafter_ptr = &df,
            .drafter_spec_dev = next_tp.tree_spec_dev,
            .m = N,
            .qsa_block_bucket = qsa_block_bucket,
            .slot = slot,
            .drafter_tier = df.active_shortlist_tier(),
            .tree_target_nodes = fuse_draft ? tree_cfg.target_nodes : 0,
            .tree_evict_nodes = fuse_draft ? tree_cfg.evict_nodes : 0,
            .prev_max_nodes = prev_max_nodes_key,
            .head_mode = hm,
            .top_k = static_cast<uint8_t>(greedy ? 0 : samp.top_k),
            .gdn_fold_mode = gdn_fold_mode,
            .gdn_linear_fast = gdn_linear_fast,
            .sparse_qsa = sparse_qsa,
            .stochastic = !greedy,
            .has_taps = has_taps,
            .fuse_draft = fuse_draft,
            .temp_bits = greedy ? 0u : float_bits_u32(samp.temperature),
            .top_p_bits = greedy ? 0u : float_bits_u32(samp.top_p),
            .min_p_bits = greedy ? 0u : float_bits_u32(samp.min_p),
            .softcap_bits = greedy ? 0u : float_bits_u32(samp.softcap),
            .draft_temp_bits = fuse_draft ? float_bits_u32(draft_temp) : 0u,
            .tree_temp_bits = fuse_draft ? float_bits_u32(tree_cfg.temp) : 0u,
            .tree_depth_decay_bits = fuse_draft ? float_bits_u32(tree_cfg.depth_decay) : 0u,
            .tree_max_width = fuse_draft ? tree_cfg.max_width : 0,
        };
        const auto r = model::capture_or_replay(*st.solo_mega_graphs, mkey, s, emit_mega);
        if (r.status == model::GraphReplay::fallback) {
            emit_mega();
            perf::state().spec_graph.hit(false, r.error ? r.error : "capture_fallback");
        } else {
            perf::state().spec_graph.hit(true, nullptr);
        }
    } else {
        emit_mega();
        if (!graphs_enabled_) {
            perf::state().spec_graph.hit(false, "disabled by config", false);
        } else {
            perf::state().spec_graph.hit(false, "unsupported_top_k", false);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(&state_->host_tree_verify_pinned[0], &st.dev_tree_verify[0],
                               sizeof(kernels::head::TreeVerifyResult), cudaMemcpyDeviceToHost, s));
    if (fuse_draft && next_tp.tree_spec_dev != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(&state_->host_tree_spec_pinned[0], next_tp.tree_spec_dev,
                                   sizeof(dflash2::TreeSpec), cudaMemcpyDeviceToHost, s));
        if (next_tp.tree_spec_evict_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_tree_evict_pinned, next_tp.tree_spec_evict_dev,
                                       sizeof(dflash2::TreeSpec), cudaMemcpyDeviceToHost, s));
        }
        if (next_tp.tree_meta_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_tree_meta_pinned, next_tp.tree_meta_dev,
                                       sizeof(dflash2::TreeDraftMeta), cudaMemcpyDeviceToHost, s));
        }
    }
    cuda::sync_download(s);

    const double round_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - round_t0)
            .count();
    policy.observe_cost(N, round_ms);

    const kernels::head::TreeVerifyResult& tv = state_->host_tree_verify_pinned[0];
    const int acc = std::clamp(tv.accepted_count, 0, N - 1);
    const int round_len = acc + 1;
    int emit_n = 0;
    for (int i = 0; i < round_len; ++i) {
        if (generated + emit_n >= max_new_tokens) break;
        const int32_t tok = tv.accepted_tokens[i];
        out_res.tokens[static_cast<std::size_t>(emit_n++)] = tok;
        if (is_stop_token(tok, stop_ids)) {
            out_hit_stop = true;
            break;
        }
    }
    out_res.token_count = emit_n;
    out_res.draft_proposed = std::max(0, N - 1);
    out_res.draft_accepted = acc;
    generated += emit_n;
    out_hit_len = (generated >= max_new_tokens);
    out_hit_ctx = (round_pos + emit_n) >= state_->max_ctx;

    const int keep_len = std::max(1, emit_n);
    commit_solo_tree_qsa_ple(slot, round_pos, keep_len, N, st.dev_tree_verify[0].accepted_path_nodes);

    for (int i = 0; i < keep_len; ++i) {
        const int node_idx = std::clamp(tv.accepted_path_nodes[i], 0, N - 1);
        const int32_t committed_tok = chosen_spec.tokens[node_idx];
        sl.token_history.push_back(committed_tok);
        if (slot == 0 && state_->token_history.size() == static_cast<std::size_t>(round_pos + i)) {
            state_->token_history.push_back(committed_tok);
        }
        if (sl.prev_tokens_len == 0) {
            sl.prev_tokens[0] = committed_tok;
            sl.prev_tokens_len = 1;
        } else if (sl.prev_tokens_len == 1) {
            sl.prev_tokens[1] = committed_tok;
            sl.prev_tokens_len = 2;
        } else {
            sl.prev_tokens[0] = sl.prev_tokens[1];
            sl.prev_tokens[1] = committed_tok;
        }
    }

    const int new_pos = round_pos + keep_len;
    sl.cur_pos = new_pos;
    seal_slot_committed_blocks(slot, new_pos);

    const std::span<const int32_t> emit_span(out_res.tokens.data(), static_cast<std::size_t>(emit_n));
    sl.suffix.append(round_pos + 1, emit_span);
    df.observe_tokens(emit_span);
    df.set_slot_length(slot, new_pos);

    PendingSoloGdnFold next_pf{};
    next_pf.active = (state_->num_gdn > 0);
    next_pf.slot = slot;
    next_pf.stash_bank = stash_bank;
    next_pf.conv_bank = conv_out_bank;
    next_pf.max_nodes = N;
    next_pf.path_len = keep_len;
    for (int i = 0; i < keep_len; ++i) {
        next_pf.path_nodes[static_cast<std::size_t>(i)] =
            std::clamp(tv.accepted_path_nodes[i], 0, N - 1);
    }
    state_->pending_gdn_fold = next_pf;

    if (N > 1) policy.observe_solo_accept(N - 1, acc);

    const bool terminal = out_hit_stop || out_hit_len || out_hit_ctx;
    if (terminal || force_flush_on_exit) {
        flush_pending_solo_gdn_fold();
    }
    if (!terminal && emit_n == round_len) {
        anchor = tv.bonus_token;
        if (fuse_draft && next_tp.tree_spec_dev != nullptr &&
            dflash2::validate_tree_spec(state_->host_tree_spec_pinned[0]) &&
            state_->host_tree_spec_pinned[0].tokens[0] == anchor) {
            pending_spec = state_->host_tree_spec_pinned[0];
            has_pending_tree = true;
            has_pending_evict = (next_tp.tree_spec_evict_dev != nullptr) &&
                                dflash2::validate_tree_spec(*state_->host_tree_evict_pinned);
            if (has_pending_evict) pending_evict = *state_->host_tree_evict_pinned;
            has_pending_meta = (next_tp.tree_meta_dev != nullptr);
            if (has_pending_meta) pending_meta = *state_->host_tree_meta_pinned;
        } else {
            has_pending_tree = false;
            has_pending_evict = false;
            has_pending_meta = false;
        }
    } else {
        has_pending_tree = false;
        has_pending_evict = false;
        has_pending_meta = false;
    }

    if (slot == 0) {
        state_->cur_pos = new_pos;
        state_->sealed_blocks = sl.sealed_blocks;
    }
    return true;
}

void Qwen4Runtime::wait_penalty_h2d_all() {
    for (StageState& st : state_->stages) {
        if (!st.penalty_h2d_in_flight) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        if (!st.penalty_h2d_done.query()) st.penalty_h2d_done.sync();
        st.penalty_h2d_in_flight = false;
    }
}

void Qwen4Runtime::drain_non_head_streams() {
    for (const StageState& st : state_->stages) {
        if (st.stage_idx == state_->head_stage_idx) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        cuda::sync_download(st.stream.get());
    }
}

void Qwen4Runtime::init_penalties_all(const kernels::head::PenaltyParams& pen,
                                      std::span<const int32_t> prompt_ids) {
    if (!pen.active()) return;
    const int vocab = model_.vocab_size;
    const bool shard = is_sharded_head();
    const int vocab_loc = head_vocab_loc();
    StageState& head_st = state_->head();
    const Stream hs = head_st.stream.get();
    {
        const cuda::ScopedDevice g0(head_st.spec.device);
        CUDA_CHECK(cudaMemsetAsync(state_->dev_penalty_state, 0,
                                   static_cast<std::size_t>(vocab) * sizeof(uint32_t), hs));
    }
    wait_penalty_h2d_all();
    const float rep = pen.repetition;
    const float inv_rep = (rep != 1.0f) ? (1.0f / rep) : 1.0f;
    state_->host_pen_cfg_pinned[0] = rep;
    state_->host_pen_cfg_pinned[1] = inv_rep;
    state_->host_pen_cfg_pinned[2] = pen.frequency;
    state_->host_pen_cfg_pinned[3] = pen.presence;
    for (StageState& st : state_->stages) {
        if (!shard && !st.head) continue;
        const cuda::ScopedDevice g(st.spec.device);
        const Stream s = st.stream.get();
        CUDA_CHECK(cudaMemcpyAsync(st.dev_pen_cfg, state_->host_pen_cfg_pinned,
                                   4u * sizeof(float), cudaMemcpyHostToDevice, s));
        st.penalty_h2d_done.record(s);
        st.penalty_h2d_in_flight = true;
    }
    if (shard) {
        for (std::size_t r = 1; r < state_->stages.size(); ++r) {
            const StageState& st = state_->stages[r];
            const cuda::ScopedDevice gr(st.spec.device);
            CUDA_CHECK(cudaMemsetAsync(st.dev_penalty_state, 0,
                                       static_cast<std::size_t>(vocab_loc) * sizeof(uint32_t),
                                       st.stream.get()));
        }
    }
    if (pen.repetition != 1.0f && !prompt_ids.empty()) {
        std::size_t off = 0;
        while (off < prompt_ids.size()) {
            const int n = static_cast<int>(
                std::min<std::size_t>(prompt_ids.size() - off, State::k_penalty_chunk));
            wait_penalty_h2d_all();
            std::memcpy(state_->host_penalty_tokens_pinned, prompt_ids.data() + off,
                        static_cast<std::size_t>(n) * sizeof(int32_t));
            {
                const cuda::ScopedDevice g0(head_st.spec.device);
                CUDA_CHECK(cudaMemcpyAsync(state_->dev_penalty_tokens,
                                           state_->host_penalty_tokens_pinned,
                                           static_cast<std::size_t>(n) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, hs));
                head_st.penalty_h2d_done.record(hs);
                head_st.penalty_h2d_in_flight = true;
                kernels::head::mark_prompt_tokens(state_->dev_penalty_state, vocab,
                                                  state_->dev_penalty_tokens, n, hs);
            }
            if (shard) {
                for (std::size_t r = 1; r < state_->stages.size(); ++r) {
                    StageState& st = state_->stages[r];
                    const cuda::ScopedDevice gr(st.spec.device);
                    const Stream s = st.stream.get();
                    CUDA_CHECK(cudaMemcpyAsync(st.dev_penalty_tokens,
                                               state_->host_penalty_tokens_pinned,
                                               static_cast<std::size_t>(n) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, s));
                    st.penalty_h2d_done.record(s);
                    st.penalty_h2d_in_flight = true;
                    kernels_q4::sharded_mark_prompt_tokens(
                        st.dev_penalty_state, vocab_loc, static_cast<int32_t>(r) * vocab_loc,
                        st.dev_penalty_tokens, n, s);
                }
            }
            off += static_cast<std::size_t>(n);
        }
    }
    if (shard) drain_non_head_streams();
}

void Qwen4Runtime::record_generated_all(std::span<const int32_t> toks) {
    if (toks.empty()) return;
    const int vocab = model_.vocab_size;
    const int n = static_cast<int>(std::min<std::size_t>(toks.size(), State::k_penalty_chunk));
    wait_penalty_h2d_all();
    std::memcpy(state_->host_penalty_tokens_pinned, toks.data(),
                static_cast<std::size_t>(n) * sizeof(int32_t));
    {
        StageState& head_st = state_->head();
        const cuda::ScopedDevice g0(head_st.spec.device);
        const Stream hs = head_st.stream.get();
        CUDA_CHECK(cudaMemcpyAsync(state_->dev_penalty_tokens, state_->host_penalty_tokens_pinned,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, hs));
        head_st.penalty_h2d_done.record(hs);
        head_st.penalty_h2d_in_flight = true;
        kernels::head::add_generated_tokens(state_->dev_penalty_state, vocab,
                                            state_->dev_penalty_tokens, n, hs);
    }
    if (is_sharded_head()) {
        const int vocab_loc = head_vocab_loc();
        for (std::size_t r = 1; r < state_->stages.size(); ++r) {
            StageState& st = state_->stages[r];
            const cuda::ScopedDevice gr(st.spec.device);
            const Stream s = st.stream.get();
            CUDA_CHECK(cudaMemcpyAsync(st.dev_penalty_tokens, state_->host_penalty_tokens_pinned,
                                       static_cast<std::size_t>(n) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            st.penalty_h2d_done.record(s);
            st.penalty_h2d_in_flight = true;
            kernels_q4::sharded_add_generated_tokens(
                st.dev_penalty_state, vocab_loc, static_cast<int32_t>(r) * vocab_loc,
                st.dev_penalty_tokens, n, s);
        }
    }
}

void Qwen4Runtime::run_sharded_step1(int32_t tok, int pos, bool greedy, bool temp_only,
                                     const kernels::head::PenaltyParams& pen,
                                     const kernels::head::SamplingParams& params,
                                     kernels::head::SamplerRng& rng) {
    if (pos < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(pos));
    }
    const std::array<int32_t, 1> tok_arr{tok};
    set_inputs(tok_arr, pos);
    if (greedy) {
        (void)run_decode_impl(1, true, false, HeadMode::sharded_argmax, pen.active());
    } else if (temp_only) {
        (void)run_decode_impl(1, true, false, HeadMode::sharded_logits, false);
        run_sharded_sample_step1(pen, params.temperature, rng);
    } else {
        (void)run_decode_impl(1, true, false, HeadMode::sharded_logits, false);
        run_sharded_topk_sample_step1(pen, params, rng);
    }
    state_->token_history.push_back(tok);
    state_->cur_pos = pos + 1;
}

void Qwen4Runtime::run_sharded_sample_step1(const kernels::head::PenaltyParams& pen,
                                            float temperature, kernels::head::SamplerRng& rng) {
    const int tp = tp_size();
    const int vocab_loc = head_vocab_loc();
    const float inv_t = 1.0f / temperature;
    const uint64_t g_ctr = rng.counter++;
    const bool pen_on = pen.active();
    tp_pool_.run_all(tp, [&](int r) {
        const StageState& st = state_->stages[static_cast<std::size_t>(r)];
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const int32_t row_off = r * vocab_loc;
        if (pen_on) {
            kernels_q4::sharded_apply_penalties(st.dev_logits_shard, 1, vocab_loc, row_off,
                                                st.dev_penalty_state, nullptr, st.dev_pen_cfg, s);
        }
        kernels_q4::sharded_gumbel_max(st.dev_logits_shard, vocab_loc, row_off, nullptr, 0, inv_t,
                                       rng.seed, g_ctr, st.dev_head_best, s);
        if (r == 0) {
            ar_.gather_to_rank0(0, nullptr, st.dev_peer_best, sizeof(kernels_q4::ValId), s);
            kernels_q4::sharded_verify_finalize_next(st.dev_head_best, st.dev_peer_best, tp,
                                                     nullptr, state_->dev_argmax, s);
        } else {
            ar_.gather_to_rank0(r, st.dev_head_best, nullptr, sizeof(kernels_q4::ValId), s);
        }
    });
}

void Qwen4Runtime::run_sharded_verify_temp(int m, const draft::Proposal& clipped,
                                           const kernels::head::PenaltyParams& pen,
                                           float temperature, kernels::head::SamplerRng& rng) {
    const int tp = tp_size();
    const int vocab_loc = head_vocab_loc();
    const int k_draft = m - 1;
    const float inv_t = 1.0f / temperature;
    const uint64_t u_ctr = (k_draft > 0) ? rng.counter++ : 0ull;
    const uint64_t g_ctr = rng.counter++;
    const bool pen_on = pen.active();
    tp_pool_.run_all(tp, [&](int r) {
        const StageState& st = state_->stages[static_cast<std::size_t>(r)];
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const int32_t row_off = r * vocab_loc;
        if (pen_on) {
            kernels_q4::sharded_apply_penalties(st.dev_logits_shard, m, vocab_loc, row_off,
                                                st.dev_penalty_state, st.dev_tokens + 1,
                                                st.dev_pen_cfg, s);
        }
        kernels_q4::sharded_verify_stats(st.dev_logits_shard, m, vocab_loc, row_off,
                                         st.dev_tokens + 1, k_draft, inv_t, st.dev_verify_stats, s);
        if (r == 0) {
            ar_.gather_to_rank0(0, nullptr, st.dev_peer_verify_stats,
                                sizeof(kernels_q4::ShardedVerifyStats), s);
            kernels_q4::sharded_verify_decide(
                st.dev_verify_stats, st.dev_peer_verify_stats, tp, st.dev_tokens + 1,
                clipped.count_dev, k_draft, model_.vocab_size, rng.seed, u_ctr, st.dev_reject_info,
                &state_->dev_accept->accepted, s);
            ar_.broadcast_from_rank0(0, st.dev_reject_info, nullptr,
                                     sizeof(kernels_q4::ShardedRejectInfo), s);
            kernels_q4::sharded_gumbel_max(st.dev_logits_shard, vocab_loc, 0, st.dev_reject_info, 0,
                                           inv_t, rng.seed, g_ctr, st.dev_head_best, s);
            ar_.gather_to_rank0(0, nullptr, st.dev_peer_best, sizeof(kernels_q4::ValId), s);
            kernels_q4::sharded_verify_finalize_next(st.dev_head_best, st.dev_peer_best, tp,
                                                     st.dev_reject_info, &state_->dev_accept->next,
                                                     s);
        } else {
            ar_.gather_to_rank0(r, st.dev_verify_stats, nullptr,
                                sizeof(kernels_q4::ShardedVerifyStats), s);
            ar_.broadcast_from_rank0(r, nullptr, st.dev_reject_info,
                                     sizeof(kernels_q4::ShardedRejectInfo), s);
            kernels_q4::sharded_gumbel_max(st.dev_logits_shard, vocab_loc, row_off,
                                           st.dev_reject_info, 0, inv_t, rng.seed, g_ctr,
                                           st.dev_head_best, s);
            ar_.gather_to_rank0(r, st.dev_head_best, nullptr, sizeof(kernels_q4::ValId), s);
        }
    });
}

void Qwen4Runtime::run_sharded_topk_sample_step1(const kernels::head::PenaltyParams& pen,
                                                 const kernels::head::SamplingParams& params,
                                                 kernels::head::SamplerRng& rng) {
    const int tp = tp_size();
    const int vocab_loc = head_vocab_loc();
    const int top_k = params.top_k;
    const float inv_t = 1.0f / params.temperature;
    const float log_min_p = host_log_min_p(params.min_p);
    const uint64_t g_ctr = rng.counter++;
    const bool pen_on = pen.active();
    const std::size_t bytes = static_cast<std::size_t>(top_k) * sizeof(kernels_q4::ValId);
    tp_pool_.run_all(tp, [&](int r) {
        const StageState& st = state_->stages[static_cast<std::size_t>(r)];
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const int32_t row_off = r * vocab_loc;
        if (pen_on) {
            kernels_q4::sharded_apply_penalties(st.dev_logits_shard, 1, vocab_loc, row_off,
                                                st.dev_penalty_state, nullptr, st.dev_pen_cfg, s);
        }
        kernels_q4::sharded_topk_from_logits(st.dev_logits_shard, 1, vocab_loc, row_off, top_k,
                                             st.dev_topk_local, s);
        if (r == 0) {
            ar_.gather_to_rank0(0, nullptr, st.dev_topk_peers, bytes, s);
            kernels_q4::sharded_topk_sample_step1(st.dev_topk_local, st.dev_topk_peers, tp, top_k,
                                                  inv_t, params.top_p, log_min_p, rng.seed, g_ctr,
                                                  state_->dev_argmax, s);
        } else {
            ar_.gather_to_rank0(r, st.dev_topk_local, nullptr, bytes, s);
        }
    });
}

void Qwen4Runtime::run_sharded_topk_verify(int m, const draft::Proposal& clipped,
                                           const kernels::head::PenaltyParams& pen,
                                           const kernels::head::SamplingParams& params,
                                           kernels::head::SamplerRng& rng) {
    const int tp = tp_size();
    const int vocab_loc = head_vocab_loc();
    const int k_draft = m - 1;
    const int top_k = params.top_k;
    const float inv_t = 1.0f / params.temperature;
    const float log_min_p = host_log_min_p(params.min_p);
    const uint64_t u_ctr = (k_draft > 0) ? rng.counter++ : 0ull;
    const uint64_t g_ctr = rng.counter++;
    const bool pen_on = pen.active();
    const std::size_t bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(top_k) *
                              sizeof(kernels_q4::ValId);
    tp_pool_.run_all(tp, [&](int r) {
        const StageState& st = state_->stages[static_cast<std::size_t>(r)];
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const int32_t row_off = r * vocab_loc;
        if (pen_on) {
            kernels_q4::sharded_apply_penalties(st.dev_logits_shard, m, vocab_loc, row_off,
                                                st.dev_penalty_state, st.dev_tokens + 1,
                                                st.dev_pen_cfg, s);
        }
        kernels_q4::sharded_topk_from_logits(st.dev_logits_shard, m, vocab_loc, row_off, top_k,
                                             st.dev_topk_local, s);
        if (r == 0) {
            ar_.gather_to_rank0(0, nullptr, st.dev_topk_peers, bytes, s);
            kernels_q4::sharded_topk_verify_decide(
                st.dev_topk_local, st.dev_topk_peers, tp, m, top_k, st.dev_tokens + 1,
                clipped.count_dev, k_draft, model_.vocab_size, inv_t, params.top_p, log_min_p,
                rng.seed, u_ctr, g_ctr, state_->dev_accept, s);
        } else {
            ar_.gather_to_rank0(r, st.dev_topk_local, nullptr, bytes, s);
        }
    });
}

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    flush_pending_solo_gdn_fold();
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    const auto slot_idx = static_cast<std::size_t>(state_->input_ring_slot);
    state_->input_ring_slot = (state_->input_ring_slot + 1) % k_input_stage_slots;

    for (StageState& st : state_->stages) {
        if (!st.input_h2d_in_flight[slot_idx]) continue;
        const cuda::ScopedDevice guard(st.spec.device);
        if (!st.input_h2d_done[slot_idx].query()) st.input_h2d_done[slot_idx].sync();
        st.input_h2d_in_flight[slot_idx] = false;
    }

    InputStageSlot& slot = state_->host_input_ring_pinned[slot_idx];
    for (int i = 0; i < m; ++i) {
        const int32_t tok = tokens[static_cast<std::size_t>(i)];
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tok;
        slot.tokens[i] = tok;
    }
    slot.pos[0] = static_cast<int64_t>(position);
    slot.pos[1] = static_cast<int64_t>(position) + state_->rope_pos_delta;
    if (position < state_->cur_pos) {
        state_->sealed_blocks = std::min(state_->sealed_blocks, sealed_blocks_at(position));
        if (!state_->slots.empty()) {
            state_->slots[0].suffix.truncate(position);
            state_->slots[0].suffix_aimd.reset();
            state_->slots[0].draft_policy.on_loop_recovery();
            state_->slots[0].decode.has_pending_tree = false;
            state_->slots[0].decode.has_pending_tree_evict = false;
            state_->slots[0].decode.has_pending_tree_meta = false;
            state_->slots[0].decode.pending_tree_on_device = false;
        }
    }
    if (state_->has_ple) {
        const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
        const int hist_len = static_cast<int>(state_->token_history.size());
        const int take = std::min(n_prev, hist_len);
        const std::span<const int32_t> prev_span(
            take > 0 ? (state_->token_history.data() + (hist_len - take)) : nullptr,
            static_cast<std::size_t>(take));
        pack_ple_prev(slot.ple_prev, n_prev, prev_span);
    }
    state_->last_set_m = m;
    state_->cur_pos = position;

    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        if (st.front || st.head) {
            CUDA_CHECK(cudaMemcpyAsync(st.dev_tokens, slot.tokens,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
        }
        if (st.front && has_ple_uva() && st.dev_ple_prev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(st.dev_ple_prev, slot.ple_prev,
                                       static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
        }
        CUDA_CHECK(cudaMemcpyAsync(st.dev_pos, slot.pos, 2 * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, s));
        st.input_h2d_done[slot_idx].record(s);
        st.input_h2d_in_flight[slot_idx] = true;
    }
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    if (is_sharded_head()) {
        (void)run_decode_impl(1, true, false, HeadMode::sharded_argmax, false);
        return;
    }
    const HeadMode hm = select_unsharded_head_mode(1, true, 1, false);
    if (hm == HeadMode::pruned_argmax || hm == HeadMode::fused_argmax) {
        (void)run_decode_impl(1, true, false, hm, false);
        return;
    }
    const float* logits = run_decode_impl(1, true, false);
    const cuda::ScopedDevice guard(state_->head().spec.device);
    nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                              state_->head().decode_scratch.capacity_bytes(),
                              state_->head().stream.get());
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
    return logits;
}

void Qwen4Runtime::commit_verify_to(int accepted_idx) {
    SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m,
                 "qwen4: invalid verify commit index");
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        if (!st.gdn_layers.empty()) {
            kernels::gdn::commit_replay_ssm(st.gdn_replay_params, accepted_idx + 1, nullptr, s);
        }
        if (st.snap_copy_count > 0) {
            kernels_q4::commit_snap_states_batched(st.d_snap_copy_descs, st.snap_copy_count,
                                                   accepted_idx, nullptr, s);
        }
    }
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    flush_pending_solo_gdn_fold();
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }

    const cuda::ScopedDevice head_guard(state_->head().spec.device);
    const Stream hs = state_->head().stream.get();
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    const kernels::head::PenaltyParams pen = to_penalty_params(sampling);
    kernels::head::SamplerRng rng{os::resolve_seed(sampling.seed), 0ULL};
    init_penalties_all(pen, prompt_ids);
    const bool greedy_plain = (sampler.params.temperature <= 0.0f || sampler.params.top_k == 1);
    const bool sharded_greedy = is_sharded_head() && sampling.forced.empty() && greedy_plain;
    const bool sharded_temp = is_sharded_head() && sampling.forced.empty() &&
                              supports_sharded_temp_sampling(sampler.params);
    const bool sharded_topk = is_sharded_head() && sampling.forced.empty() &&
                              supports_sharded_topk_sampling(sampler.params);
    const HeadMode unsharded_hm =
        (!is_sharded_head() && sampling.forced.empty())
            ? select_unsharded_head_mode(1, greedy_plain, sampler.params.top_k, pen.active())
            : HeadMode::full_logits;

    auto download_argmax0 = [&]() -> int32_t {
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
        return *state_->host_out_token_pinned;
    };

    auto download_pruned_topk0 = [&]() -> int32_t {
        const int tk = sampler.params.top_k;
        CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_ids_pinned, state_->dev_topk_ids,
                                   static_cast<std::size_t>(tk) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, hs));
        CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_vals_pinned, state_->dev_topk_vals,
                                   static_cast<std::size_t>(tk) * sizeof(float),
                                   cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
        return sample_topk_host(state_->host_topk_ids_pinned, state_->host_topk_vals_pinned, tk,
                                sampler.params, rng);
    };

    auto select_token = [&](const float* logits_dev, int gen_idx) -> int32_t {
        if (static_cast<std::size_t>(gen_idx) < sampling.forced.size()) {
            if (pen.active()) cuda::sync_download(hs);
            return sampling.forced[static_cast<std::size_t>(gen_idx)];
        }
        const float* eff_logits =
            apply_single_row_penalty(*state_, model_.vocab_size, logits_dev, pen, hs);
        nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                                  state_->head().decode_scratch.capacity_bytes(), hs);
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {eff_logits, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {eff_logits, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        return download_argmax0();
    };

    enum class PendingPlain : uint8_t { logits, argmax, pruned_topk };
    const float* logits = first_logits_dev;
    PendingPlain pending = PendingPlain::logits;
    int pos = start_pos;
    stats.finish = FinishReason::length;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        int32_t tok = 0;
        if (pending == PendingPlain::argmax) {
            tok = download_argmax0();
        } else if (pending == PendingPlain::pruned_topk) {
            tok = download_pruned_topk0();
        } else {
            tok = select_token(logits, step);
        }
        pending = PendingPlain::logits;
        ++stats.generated_tokens;
        ++stats.rounds;
        if (!state_->slots.empty()) {
            const std::array<int32_t, 1> suf_tok{tok};
            state_->slots[0].suffix.append(pos, suf_tok);
        }

        bool stopped_by_cb = false;
        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            stopped_by_cb = !on_tokens(emitted);
        }
        const bool cancelled = cancel.is_requested();
        const bool hit_stop = is_stop_token(tok, stop_ids);
        const bool hit_len = (step + 1 >= max_new_tokens);
        const bool hit_ctx = (pos >= state_->max_ctx);
        if (cancelled || hit_stop || hit_len || stopped_by_cb || hit_ctx) {
            stats.finish = finish_reason_of(cancelled, hit_stop, hit_len, stopped_by_cb);
            break;
        }
        if (pen.active()) {
            const std::array<int32_t, 1> rec{tok};
            record_generated_all(rec);
        }
        if (sharded_greedy || sharded_temp || sharded_topk) {
            run_sharded_step1(tok, pos, sharded_greedy, sharded_temp, pen, sampler.params, rng);
            pending = PendingPlain::argmax;
        } else if (unsharded_hm == HeadMode::pruned_argmax ||
                   unsharded_hm == HeadMode::fused_argmax) {
            if (pos < static_cast<int>(state_->token_history.size())) {
                state_->token_history.resize(static_cast<std::size_t>(pos));
            }
            const std::array<int32_t, 1> tok_arr{tok};
            set_inputs(tok_arr, pos);
            (void)run_decode_impl(1, true, false, unsharded_hm, pen.active());
            state_->token_history.push_back(tok);
            state_->cur_pos = pos + 1;
            pending = PendingPlain::argmax;
        } else if (unsharded_hm == HeadMode::pruned_topk) {
            if (pos < static_cast<int>(state_->token_history.size())) {
                state_->token_history.resize(static_cast<std::size_t>(pos));
            }
            const std::array<int32_t, 1> tok_arr{tok};
            set_inputs(tok_arr, pos);
            (void)run_decode_impl(1, true, false, HeadMode::pruned_topk, false,
                                  sampler.params.top_k);
            state_->token_history.push_back(tok);
            state_->cur_pos = pos + 1;
            pending = PendingPlain::pruned_topk;
        } else {
            logits = decode_logits(tok, pos);
        }
        ++pos;
    }

    drain_non_head_streams();
    stats.materialized_tokens = pos - start_pos;
    stats.drafter_synced = (stats.materialized_tokens == 0);
    return stats;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    flush_pending_solo_gdn_fold();
    const bool has_snaps = std::any_of(
        state_->stages.begin(), state_->stages.end(),
        [](const StageState& st) { return static_cast<bool>(st.snap_arena); });
    if (!sampling.forced.empty() || !has_snaps) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel, prompt_ids);
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }

    const cuda::ScopedDevice head_guard(state_->head().spec.device);
    const Stream hs = state_->head().stream.get();
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    const kernels::head::PenaltyParams pen = to_penalty_params(sampling);
    kernels::head::SamplerRng rng{os::resolve_seed(sampling.seed), 0ULL};
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};
    init_penalties_all(pen, prompt_ids);
    const bool greedy_spec = (sampler.params.temperature <= 0.0f || sampler.params.top_k == 1);
    const bool sharded_greedy = is_sharded_head() && sampler.params.temperature <= 0.0f;
    const bool sharded_temp_base =
        is_sharded_head() && supports_sharded_temp_sampling(sampler.params);
    const bool sharded_topk_base =
        is_sharded_head() && supports_sharded_topk_sampling(sampler.params);

    auto sample_first = [&](const float* logits_dev) -> int32_t {
        const float* eff_logits =
            apply_single_row_penalty(*state_, model_.vocab_size, logits_dev, pen, hs);
        nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                                  state_->head().decode_scratch.capacity_bytes(), hs);
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {eff_logits, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {eff_logits, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
        return *state_->host_out_token_pinned;
    };

    int32_t anchor = sample_first(first_logits_dev);
    ++stats.generated_tokens;
    if (!state_->slots.empty()) {
        const std::array<int32_t, 1> anchor_arr{anchor};
        state_->slots[0].suffix.append(start_pos, anchor_arr);
    }
    bool anchor_stopped = false;
    if (on_tokens) {
        const std::array<int32_t, 1> emitted{anchor};
        anchor_stopped = !on_tokens(emitted);
    }
    const bool anchor_cancelled = cancel.is_requested();
    const bool anchor_stop = is_stop_token(anchor, stop_ids);
    const bool anchor_len = (stats.generated_tokens >= max_new_tokens);
    const bool anchor_ctx = (start_pos >= state_->max_ctx);
    if (anchor_cancelled || anchor_stop || anchor_len || anchor_stopped || anchor_ctx) {
        stats.finish =
            finish_reason_of(anchor_cancelled, anchor_stop, anchor_len, anchor_stopped);
        return stats;
    }

    int pos = start_pos;
    if (pen.active()) {
        const std::array<int32_t, 1> rec{anchor};
        record_generated_all(rec);
    }

    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    const uint16_t* const taps_dev =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                      : (drafter.has_taps() ? state_->dev_taps : nullptr);

    if (can_solo_tree_dflash2(&drafter, pen.active(), false) && !state_->slots.empty()) {
        auto* const df = dynamic_cast<dflash2::DFlash2*>(&drafter);
        sync_legacy_to_slot0();
        SlotState& sl0 = state_->slots[0];
        sl0.cur_pos = pos;
        sl0.draft_policy.reset_request();
        bool has_pending_tree = false;
        bool has_pending_evict = false;
        bool has_pending_meta = false;
        dflash2::TreeSpec pending_spec{};
        dflash2::TreeSpec pending_evict{};
        dflash2::TreeDraftMeta pending_meta{};
        const uint64_t mega_draft_seed = rng.seed ^ 0x9E3779B97F4A7C15ULL;
        std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_buf{};
        std::array<int32_t, k_wide_verify_max_m> wide_batch{};
        std::array<int32_t, k_wide_verify_max_m> wide_committed{};

        while (stats.generated_tokens < max_new_tokens) {
            if (cancel.is_requested()) {
                stats.finish = FinishReason::cancelled;
                if (pos > start_pos) stats.drafter_synced = false;
                break;
            }
            if (pos >= state_->max_ctx) {
                stats.finish = FinishReason::ctx_limit;
                if (pos > start_pos) stats.drafter_synced = false;
                break;
            }

            const int round_pos = pos;
            const int rem_ctx = state_->max_ctx - pos;
            const int rem_gen = max_new_tokens - stats.generated_tokens;

            const int wide_min = wide_verify_min_draft();
            const int wide_cap = std::min({wide_verify_max_draft(), rem_ctx - 1, rem_gen - 1});
            if (sampler.params.temperature <= 0.0f && wide_cap >= wide_min &&
                can_wide_suffix_verify(pen.active(), state_->rope_pos_delta != 0)) {
                const int wide_k = draft::lookup_wide_suffix(
                    sl0.suffix, sl0.suffix_aimd, wide_cap,
                    std::span<int32_t>(wide_buf.data(), static_cast<std::size_t>(wide_cap)),
                    sampler.params.temperature);
                if (wide_k >= wide_min) {
                    flush_pending_solo_gdn_fold();
                    sync_slot0_to_legacy();
                    has_pending_tree = false;
                    has_pending_evict = false;
                    has_pending_meta = false;
                    const int wm = wide_k + 1;
                    wide_batch[0] = anchor;
                    for (int i = 0; i < wide_k; ++i) {
                        wide_batch[static_cast<std::size_t>(i + 1)] =
                            wide_buf[static_cast<std::size_t>(i)];
                    }
                    WideVerifyState ws{};
                    const WideVerifyResult wres = run_wide_suffix_verify(
                        0, std::span<const int32_t>(wide_batch.data(), static_cast<std::size_t>(wm)),
                        round_pos, drafter.has_taps() && num_taps_ > 0, ws);
                    const int w_acc = std::clamp(wres.accepted, 0, wide_k);
                    for (int i = 0; i < w_acc; ++i) {
                        wide_committed[static_cast<std::size_t>(i)] =
                            wide_buf[static_cast<std::size_t>(i)];
                    }
                    wide_committed[static_cast<std::size_t>(w_acc)] = wres.next_tok;
                    const int w_round_len = w_acc + 1;
                    bool w_stop = false;
                    int w_emit = 0;
                    for (int i = 0; i < w_round_len; ++i) {
                        if (stats.generated_tokens + w_emit >= max_new_tokens) break;
                        ++w_emit;
                        if (is_stop_token(wide_committed[static_cast<std::size_t>(i)], stop_ids)) {
                            w_stop = true;
                            break;
                        }
                    }
                    stats.rounds += 1;
                    stats.accepted_tokens += w_acc;
                    stats.generated_tokens += w_emit;

                    const int w_keep = std::max(0, w_emit - 1);
                    commit_wide_suffix_verify(ws, w_keep + 1);
                    sl0.suffix_aimd.on_round(wide_k, w_acc);
                    for (int i = 0; i <= w_keep; ++i) {
                        const int32_t ct = wide_batch[static_cast<std::size_t>(i)];
                        sl0.token_history.push_back(ct);
                        if (sl0.prev_tokens_len == 0) {
                            sl0.prev_tokens[0] = ct;
                            sl0.prev_tokens_len = 1;
                        } else if (sl0.prev_tokens_len == 1) {
                            sl0.prev_tokens[1] = ct;
                            sl0.prev_tokens_len = 2;
                        } else {
                            sl0.prev_tokens[0] = sl0.prev_tokens[1];
                            sl0.prev_tokens[1] = ct;
                        }
                    }
                    const std::span<const int32_t> w_emit_span(wide_committed.data(),
                                                               static_cast<std::size_t>(w_emit));
                    sl0.suffix.append(round_pos + 1, w_emit_span);
                    pos = round_pos + w_keep + 1;
                    sl0.cur_pos = pos;
                    state_->cur_pos = pos;

                    const bool pre_cancelled = cancel.is_requested();
                    const bool stopped_by_cb =
                        (on_tokens && !w_emit_span.empty() && !on_tokens(w_emit_span));
                    const bool cancelled = pre_cancelled || cancel.is_requested();
                    const bool hit_len = stats.generated_tokens >= max_new_tokens;
                    const bool hit_ctx = (round_pos + w_emit) >= state_->max_ctx;
                    const bool terminal = cancelled || w_stop || hit_len || stopped_by_cb || hit_ctx;
                    drafter.finish_round(
                        std::span<const int32_t>(wide_committed.data(),
                                                 static_cast<std::size_t>(w_keep)),
                        nullptr, wres.taps_dev, round_pos + 1, hs);
                    if (terminal) {
                        stats.finish = finish_reason_of(cancelled, w_stop, hit_len, stopped_by_cb);
                        break;
                    }
                    anchor = wres.next_tok;
                    continue;
                }
            }

            SlotStepResult step_res{};
            bool hit_stop = false;
            bool hit_len = false;
            bool hit_ctx = false;
            if (!run_solo_tree_step(0, *df, sampler.params, rng, stop_ids, max_new_tokens,
                                    stats.generated_tokens, anchor, sl0.draft_policy,
                                    has_pending_tree, has_pending_evict, has_pending_meta,
                                    pending_spec, pending_evict, pending_meta, draft_seed,
                                    mega_draft_seed, step_res, hit_stop, hit_len, hit_ctx, false)) {
                break;
            }
            stats.rounds += 1;
            stats.accepted_tokens += step_res.draft_accepted;
            pos = sl0.cur_pos;
            state_->cur_pos = pos;

            const std::span<const int32_t> emit_span(
                step_res.tokens.data(), static_cast<std::size_t>(step_res.token_count));
            const bool pre_cancelled = cancel.is_requested();
            const bool stopped_by_cb =
                (on_tokens && !emit_span.empty() && !on_tokens(emit_span));
            const bool cancelled = pre_cancelled || cancel.is_requested();
            if (cancelled || hit_stop || hit_len || stopped_by_cb || hit_ctx) {
                stats.finish = finish_reason_of(cancelled, hit_stop, hit_len, stopped_by_cb);
                break;
            }
        }

        flush_pending_solo_gdn_fold();
        sync_slot0_to_legacy();
        drain_non_head_streams();
        stats.materialized_tokens = pos - start_pos;
        return stats;
    }

    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), state_->head().stream.get());
    std::array<int32_t, k_max_decode_m> batch_tokens{};
    std::array<int32_t, k_max_decode_m> committed{};
    std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_buf{};
    std::array<int32_t, k_wide_verify_max_m> wide_batch{};
    std::array<int32_t, k_wide_verify_max_m> wide_committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            if (pos > start_pos) stats.drafter_synced = false;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            if (pos > start_pos) stats.drafter_synced = false;
            break;
        }

        const int round_pos = pos;
        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;

        const int wide_min = wide_verify_min_draft();
        const int wide_cap = std::min({wide_verify_max_draft(), rem_ctx - 1, rem_gen - 1});
        if (sampler.params.temperature <= 0.0f && !state_->slots.empty() && wide_cap >= wide_min &&
            can_wide_suffix_verify(pen.active(), state_->rope_pos_delta != 0)) {
            const int wide_k = draft::lookup_wide_suffix(
                state_->slots[0].suffix, state_->slots[0].suffix_aimd, wide_cap,
                std::span<int32_t>(wide_buf.data(), static_cast<std::size_t>(wide_cap)),
                sampler.params.temperature);
            if (wide_k >= wide_min) {
                const int wm = wide_k + 1;
                wide_batch[0] = anchor;
                for (int i = 0; i < wide_k; ++i) {
                    wide_batch[static_cast<std::size_t>(i + 1)] =
                        wide_buf[static_cast<std::size_t>(i)];
                }
                WideVerifyState ws{};
                const WideVerifyResult wres = run_wide_suffix_verify(
                    0, std::span<const int32_t>(wide_batch.data(), static_cast<std::size_t>(wm)),
                    round_pos, drafter.has_taps() && num_taps_ > 0, ws);
                const int w_acc = std::clamp(wres.accepted, 0, wide_k);
                for (int i = 0; i < w_acc; ++i) {
                    wide_committed[static_cast<std::size_t>(i)] =
                        wide_buf[static_cast<std::size_t>(i)];
                }
                wide_committed[static_cast<std::size_t>(w_acc)] = wres.next_tok;

                const int w_round_len = w_acc + 1;
                bool w_stop = false;
                int w_emit = 0;
                for (int i = 0; i < w_round_len; ++i) {
                    if (stats.generated_tokens + w_emit >= max_new_tokens) break;
                    ++w_emit;
                    if (is_stop_token(wide_committed[static_cast<std::size_t>(i)], stop_ids)) {
                        w_stop = true;
                        break;
                    }
                }
                stats.rounds += 1;
                stats.accepted_tokens += w_acc;
                stats.generated_tokens += w_emit;

                const int w_keep = std::max(0, w_emit - 1);
                commit_wide_suffix_verify(ws, w_keep + 1);
                state_->slots[0].suffix_aimd.on_round(wide_k, w_acc);
                for (int i = 0; i <= w_keep; ++i) {
                    state_->token_history.push_back(wide_batch[static_cast<std::size_t>(i)]);
                }
                const std::span<const int32_t> w_emit_span(wide_committed.data(),
                                                           static_cast<std::size_t>(w_emit));
                state_->slots[0].suffix.append(round_pos + 1, w_emit_span);
                pos = round_pos + w_keep + 1;
                state_->cur_pos = pos;

                const bool pre_cancelled = cancel.is_requested();
                const bool stopped_by_cb =
                    (on_tokens && !w_emit_span.empty() && !on_tokens(w_emit_span));
                const bool cancelled = pre_cancelled || cancel.is_requested();
                const bool hit_len = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx = (round_pos + w_emit) >= state_->max_ctx;
                const bool terminal = cancelled || w_stop || hit_len || stopped_by_cb || hit_ctx;
                if (terminal) {
                    drafter.finish_round(
                        std::span<const int32_t>(wide_committed.data(),
                                                 static_cast<std::size_t>(w_keep)),
                        nullptr, wres.taps_dev, round_pos + 1, hs);
                    stats.finish = finish_reason_of(cancelled, w_stop, hit_len, stopped_by_cb);
                    break;
                }
                anchor = wres.next_tok;
                if (w_acc > k_max_decode_m) {
                    drafter.finish_round(
                        std::span<const int32_t>(wide_committed.data(),
                                                 static_cast<std::size_t>(w_acc)),
                        nullptr, wres.taps_dev, round_pos + 1, hs);
                    prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), hs);
                } else {
                    prop = drafter.advance(
                        std::span<const int32_t>(wide_committed.data(),
                                                 static_cast<std::size_t>(w_round_len)),
                        nullptr, wres.taps_dev, round_pos + 1, sampler.params.temperature,
                        next_draft_seed(), hs);
                }
                continue;
            }
        }

        const int max_k = std::min({prop.max_tokens, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
        int k_draft = 0;
        if (max_k > 0 && prop.tokens_dev != nullptr) {
            if (prop.host_count >= 0) {
                k_draft = std::min(prop.host_count, max_k);
                if (k_draft > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        state_->host_draft_tokens_pinned, prop.tokens_dev,
                        static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, state_->head().stream.get()));
                    cuda::sync_download(state_->head().stream.get());
                }
            } else {
                if (prop.count_dev != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_count_pinned, prop.count_dev,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost,
                                               state_->head().stream.get()));
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->host_draft_tokens_pinned, prop.tokens_dev,
                    static_cast<std::size_t>(max_k) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                    state_->head().stream.get()));
                cuda::sync_download(state_->head().stream.get());
                const int dev_k =
                    prop.count_dev != nullptr ? *state_->host_draft_count_pinned : max_k;
                k_draft = std::clamp(dev_k, 0, max_k);
            }
        }

        if (k_draft == 0) {
            int32_t next_tok = 0;
            if (sharded_greedy || sharded_temp_base || sharded_topk_base) {
                run_sharded_step1(anchor, round_pos, sharded_greedy, sharded_temp_base, pen,
                                  sampler.params, rng);
                pos = round_pos + 1;
                CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
                cuda::sync_download(hs);
                check_allreduce();
                next_tok = *state_->host_out_token_pinned;
            } else {
                const HeadMode hm0 =
                    select_unsharded_head_mode(1, greedy_spec, sampler.params.top_k, pen.active());
                if (hm0 == HeadMode::pruned_argmax || hm0 == HeadMode::fused_argmax) {
                    if (round_pos < static_cast<int>(state_->token_history.size())) {
                        state_->token_history.resize(static_cast<std::size_t>(round_pos));
                    }
                    const std::array<int32_t, 1> tok_arr{anchor};
                    set_inputs(tok_arr, round_pos);
                    (void)run_decode_impl(1, true, false, hm0, pen.active());
                    state_->token_history.push_back(anchor);
                    state_->cur_pos = round_pos + 1;
                    pos = round_pos + 1;
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
                    cuda::sync_download(hs);
                    check_allreduce();
                    next_tok = *state_->host_out_token_pinned;
                } else if (hm0 == HeadMode::pruned_topk) {
                    if (round_pos < static_cast<int>(state_->token_history.size())) {
                        state_->token_history.resize(static_cast<std::size_t>(round_pos));
                    }
                    const std::array<int32_t, 1> tok_arr{anchor};
                    set_inputs(tok_arr, round_pos);
                    const int tk = sampler.params.top_k;
                    (void)run_decode_impl(1, true, false, HeadMode::pruned_topk, false, tk);
                    state_->token_history.push_back(anchor);
                    state_->cur_pos = round_pos + 1;
                    pos = round_pos + 1;
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_ids_pinned, state_->dev_topk_ids,
                                               static_cast<std::size_t>(tk) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, hs));
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_vals_pinned, state_->dev_topk_vals,
                                               static_cast<std::size_t>(tk) * sizeof(float),
                                               cudaMemcpyDeviceToHost, hs));
                    cuda::sync_download(hs);
                    check_allreduce();
                    next_tok = sample_topk_host(state_->host_topk_ids_pinned,
                                                state_->host_topk_vals_pinned, tk, sampler.params,
                                                rng);
                } else {
                    const float* logits = decode_logits(anchor, round_pos);
                    pos = round_pos + 1;
                    next_tok = sample_first(logits);
                }
            }
            ++stats.generated_tokens;
            ++stats.rounds;
            if (!state_->slots.empty()) {
                const std::array<int32_t, 1> nxt_arr{next_tok};
                state_->slots[0].suffix.append(round_pos + 1, nxt_arr);
            }
            const bool pre_cancelled = cancel.is_requested();
            bool stopped_by_cb = false;
            if (on_tokens) {
                const std::array<int32_t, 1> emitted{next_tok};
                stopped_by_cb = !on_tokens(emitted);
            }
            const bool cancelled = pre_cancelled || cancel.is_requested();
            const bool hit_stop = is_stop_token(next_tok, stop_ids);
            const bool hit_len = stats.generated_tokens >= max_new_tokens;
            const bool hit_ctx = pos >= state_->max_ctx;
            if (cancelled || hit_stop || hit_len || stopped_by_cb || hit_ctx) {
                drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, hs);
                stats.finish = finish_reason_of(cancelled, hit_stop, hit_len, stopped_by_cb);
                break;
            }
            const std::array<int32_t, 1> verified{next_tok};
            if (pen.active()) record_generated_all(verified);
            anchor = next_tok;
            prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                   sampler.params.temperature, next_draft_seed(), hs);
            continue;
        }

        const int m = k_draft + 1;
        batch_tokens[0] = anchor;
        for (int i = 0; i < k_draft; ++i) {
            batch_tokens[static_cast<std::size_t>(i + 1)] = state_->host_draft_tokens_pinned[i];
        }

        set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                   round_pos);
        draft::Proposal clipped = prop;
        clipped.max_tokens = k_draft;
        clipped.host_count = k_draft;
        int accepted = 0;
        int32_t next_tok = 0;
        bool host_accept_done = false;
        if (sharded_greedy) {
            (void)run_decode_impl(m, true, true, HeadMode::sharded_argmax, pen.active());
            kernels::head::verify_accept_greedy(state_->dev_argmax, m, clipped, state_->dev_accept,
                                                hs);
        } else if (sharded_temp_base && clipped.mode == draft::Mode::greedy_only) {
            (void)run_decode_impl(m, true, true, HeadMode::sharded_logits, false);
            run_sharded_verify_temp(m, clipped, pen, sampler.params.temperature, rng);
        } else if (sharded_topk_base && clipped.mode == draft::Mode::greedy_only) {
            (void)run_decode_impl(m, true, true, HeadMode::sharded_logits, false);
            run_sharded_topk_verify(m, clipped, pen, sampler.params, rng);
        } else {
            const int req_k =
                (clipped.mode == draft::Mode::greedy_only) ? sampler.params.top_k : 0;
            const HeadMode hm = select_unsharded_head_mode(m, greedy_spec, req_k, pen.active());
            if (hm == HeadMode::pruned_argmax || hm == HeadMode::fused_argmax) {
                (void)run_decode_impl(m, true, true, hm, pen.active());
                kernels::head::verify_accept_greedy(state_->dev_argmax, m, clipped,
                                                    state_->dev_accept, hs);
            } else if (hm == HeadMode::pruned_topk) {
                const int tk = sampler.params.top_k;
                (void)run_decode_impl(m, true, true, HeadMode::pruned_topk, false, tk);
                const std::size_t elems = static_cast<std::size_t>(m) * static_cast<std::size_t>(tk);
                CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_ids_pinned, state_->dev_topk_ids,
                                           elems * sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
                CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_vals_pinned, state_->dev_topk_vals,
                                           elems * sizeof(float), cudaMemcpyDeviceToHost, hs));
                cuda::sync_download(hs);
                check_allreduce();
                const kernels::head::AcceptResult ar = verify_accept_topk_host(
                    state_->host_topk_ids_pinned, state_->host_topk_vals_pinned, m, tk, tk,
                    std::span<const int32_t>(batch_tokens.data() + 1,
                                             static_cast<std::size_t>(k_draft)),
                    sampler.params, rng);
                accepted = std::clamp(ar.accepted, 0, k_draft);
                next_tok = ar.next;
                host_accept_done = true;
            } else {
                const float* logits = run_decode_impl(m, true, true);
                if (pen.active()) {
                    kernels::head::apply_penalties(state_->dev_logits, m, model_.vocab_size,
                                                   model_.vocab_size, state_->dev_penalty_state,
                                                   clipped.tokens_dev, pen, hs);
                }
                nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                                          state_->head().decode_scratch.capacity_bytes(), hs);
                sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng, state_->dev_accept,
                               model_.vocab_size, vsc, hws);
            }
        }
        if (!host_accept_done) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       hs));
            cuda::sync_download(hs);
            check_allreduce();
            accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
            next_tok = state_->host_accept_pinned->next;
        }

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = state_->host_draft_tokens_pinned[i];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;

        const int round_len = accepted + 1;
        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.rounds += 1;
        stats.accepted_tokens += accepted;
        stats.generated_tokens += emit_n;

        const int keep_acc = std::max(0, emit_n - 1);
        commit_verify_to(keep_acc);
        for (int i = 0; i <= keep_acc; ++i) {
            state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;
        seal_committed_blocks(pos);

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        if (!state_->slots.empty()) {
            state_->slots[0].suffix.append(round_pos + 1, emit_span);
        }
        const bool pre_cancelled = cancel.is_requested();
        const bool stopped_by_cb = (on_tokens && !emit_span.empty() && !on_tokens(emit_span));
        const bool cancelled = pre_cancelled || cancel.is_requested();
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool terminal = cancelled || hit_stop || hit_len || stopped_by_cb || hit_ctx;

        if (terminal) {
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, state_->head().stream.get());
            stats.finish = finish_reason_of(cancelled, hit_stop, hit_len, stopped_by_cb);
            break;
        }

        if (pen.active()) {
            record_generated_all(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)));
        }
        anchor = next_tok;
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(), hs);
    }

    drain_non_head_streams();
    stats.materialized_tokens = pos - start_pos;
    return stats;
}

}
