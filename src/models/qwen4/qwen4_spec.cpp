#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/os.h"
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
