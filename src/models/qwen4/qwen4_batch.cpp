#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "core/host/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "models/common/suffix.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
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
    kernels::head::PenaltyParams p{};
    p.presence = s.presence_penalty;
    p.frequency = s.frequency_penalty;
    p.repetition = s.repetition_penalty;
    return p;
}

kernels_q4::PenaltyParams to_batch_penalty_params(const kernels::head::PenaltyParams& p) noexcept {
    kernels_q4::PenaltyParams out{};
    out.repeat_penalty = p.repetition;
    out.frequency_penalty = p.frequency;
    out.presence_penalty = p.presence;
    return out;
}

void push_prev_tokens(std::array<int32_t, 2>& prev, int& prev_len,
                      std::span<const int32_t> toks) noexcept {
    if (toks.empty()) return;
    if (toks.size() >= 2) {
        prev[0] = toks[toks.size() - 2];
        prev[1] = toks[toks.size() - 1];
        prev_len = 2;
        return;
    }
    const int32_t tok = toks[0];
    if (prev_len <= 0) {
        prev[0] = tok;
        prev[1] = -1;
        prev_len = 1;
    } else if (prev_len == 1) {
        prev[1] = tok;
        prev_len = 2;
    } else {
        prev[0] = prev[1];
        prev[1] = tok;
        prev_len = 2;
    }
}

void rebuild_prev_from_history(const std::vector<int32_t>& hist, std::array<int32_t, 2>& prev,
                               int& prev_len) noexcept {
    const int n = static_cast<int>(hist.size());
    prev_len = std::min(n, 2);
    prev = {-1, -1};
    for (int i = 0; i < prev_len; ++i) {
        prev[static_cast<std::size_t>(i)] = hist[static_cast<std::size_t>(n - prev_len + i)];
    }
}

std::span<const int32_t> slot_ple_prev_span(const SlotState& sl, int max_prev) noexcept {
    if (max_prev <= 0) return {};
    const int prev_len = std::clamp(sl.prev_tokens_len, 0, static_cast<int>(sl.prev_tokens.size()));
    if (prev_len > 0) {
        const int take = std::min(max_prev, prev_len);
        return std::span<const int32_t>(sl.prev_tokens.data() + (prev_len - take),
                                        static_cast<std::size_t>(take));
    }
    if (!sl.token_history.empty()) {
        const int hist_len = static_cast<int>(sl.token_history.size());
        const int take = std::min(max_prev, hist_len);
        return std::span<const int32_t>(sl.token_history.data() + (hist_len - take),
                                        static_cast<std::size_t>(take));
    }
    return {};
}

void init_slot_penalty_state(State& st, SlotState& sl, int vocab,
                             const kernels::head::PenaltyParams& pen,
                             std::span<const int32_t> prompt_ids, Stream s) {
    if (!pen.active()) return;
    SEPPIA_CHECK(sl.dev_penalty_state != nullptr && st.dev_penalty_tokens != nullptr &&
                     st.host_penalty_tokens_pinned != nullptr,
                 "qwen4: slot penalty buffers not allocated");
    CUDA_CHECK(cudaMemsetAsync(sl.dev_penalty_state, 0,
                               static_cast<std::size_t>(vocab) * sizeof(uint32_t), s));
    if (pen.repetition == 1.0f || prompt_ids.empty()) return;
    for (std::size_t off = 0; off < prompt_ids.size();
         off += static_cast<std::size_t>(State::k_penalty_chunk)) {
        const int n = static_cast<int>(std::min<std::size_t>(
            static_cast<std::size_t>(State::k_penalty_chunk), prompt_ids.size() - off));
        std::memcpy(st.host_penalty_tokens_pinned, prompt_ids.data() + off,
                    static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_penalty_tokens, st.host_penalty_tokens_pinned,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        kernels::head::mark_prompt_tokens(sl.dev_penalty_state, vocab, st.dev_penalty_tokens, n, s);
        cuda::sync_setup(s);
    }
}

void record_slot_penalty_tokens(State& st, SlotState& sl, int vocab,
                                std::span<const int32_t> tokens, Stream s) {
    if (tokens.empty()) return;
    const int n = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n <= State::k_penalty_chunk, "qwen4: slot penalty token chunk overflow");
    std::memcpy(st.host_penalty_tokens_pinned, tokens.data(),
                static_cast<std::size_t>(n) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(st.dev_penalty_tokens, st.host_penalty_tokens_pinned,
                               static_cast<std::size_t>(n) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    kernels::head::add_generated_tokens(sl.dev_penalty_state, vocab, st.dev_penalty_tokens, n, s);
    cuda::sync_setup(s);
}

const float* apply_slot_single_row_penalty(State& st, const SlotState& sl, int vocab,
                                           const float* logits_dev,
                                           const kernels::head::PenaltyParams& pen, Stream s) {
    if (!pen.active()) return logits_dev;
    float* const scratch_logits =
        st.prefill_dev_logits != nullptr ? st.prefill_dev_logits : st.dev_logits;
    if (logits_dev != scratch_logits) {
        CUDA_CHECK(cudaMemcpyAsync(scratch_logits, logits_dev,
                                   static_cast<std::size_t>(vocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
    }
    kernels::head::apply_penalties(scratch_logits, 1, vocab, vocab, sl.dev_penalty_state, nullptr,
                                   pen, s);
    return scratch_logits;
}

}

void Qwen4Runtime::reset_slot(int slot) {
    require_valid_slot(slot, "qwen4::reset_slot");
    if (state_->pending_gdn_fold.active && state_->pending_gdn_fold.slot == slot) {
        state_->pending_gdn_fold = PendingSoloGdnFold{};
    }
    if (ar_ && !ar_.poll().ok()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            if (st.aux_stream) cuda::drain_teardown(st.aux_stream.get());
            cuda::drain_teardown(st.stream.get());
        }
        ar_.recover();
    }

    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);
    const auto sl_idx = static_cast<std::size_t>(slot);

    SlotState& sl = state_->slots[sl_idx];
    if (sl.prefill.has_images && !sl.prefill.encoded_imgs.empty()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            cuda::sync_setup(st.stream.get());
        }
    }

    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& ss = st.slots[sl_idx];
        if (ss.gdn_base != nullptr && ss.gdn_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(ss.gdn_base, 0, ss.gdn_bytes, s));
        }
        if (st.front && ss.ple_conv != nullptr && ss.ple_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(ss.ple_conv, 0, ss.ple_bytes, s));
        }
        for (const int layer : st.full_layers) {
            const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
            if (ss.qsa_k_tail[f] != nullptr && tail_b > 0) {
                CUDA_CHECK(cudaMemsetAsync(ss.qsa_k_tail[f], 0, tail_b, s));
            }
            if (sealed) {
                if (ss.kv_k_sink[f] != nullptr && st.kv_sink_bytes > 0) {
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_k_sink[f], 0, st.kv_sink_bytes, s));
                }
                if (ss.kv_v_sink[f] != nullptr && st.kv_sink_bytes > 0) {
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_v_sink[f], 0, st.kv_sink_bytes, s));
                }
                if (ss.kv_k_win[f] != nullptr && st.kv_win_bytes > 0) {
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_k_win[f], 0, st.kv_win_bytes, s));
                }
                if (ss.kv_v_win[f] != nullptr && st.kv_win_bytes > 0) {
                    CUDA_CHECK(cudaMemsetAsync(ss.kv_v_win[f], 0, st.kv_win_bytes, s));
                }
            }
        }
        if (st.head && sl.ckpt_meta != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(sl.ckpt_meta, 0, sizeof(CheckpointMeta), s));
        }
    }

    sl.token_history.clear();
    sl.ckpt_token_history.clear();
    sl.prev_tokens = {-1, -1};
    sl.prev_tokens_len = 0;
    sl.ckpt_prev_tokens = {-1, -1};
    sl.ckpt_prev_tokens_len = 0;
    sl.cur_pos = 0;
    sl.sealed_blocks = kv::k_seal_sink_tokens / kv::k_seal_block_tokens;
    sl.ckpt_pos = 0;
    sl.rope_pos_delta = 0;
    sl.ckpt_rope_pos_delta = 0;
    sl.ckpt_meta_dirty = false;
    sl.has_first_logits = false;
    sl.suffix.reset();
    sl.suffix_aimd.reset();
    sl.draft_policy.reset_request();
    sl.prefill.clear();
    sl.decode.clear();

    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

void Qwen4Runtime::save_slot_checkpoint(int slot) {
    require_valid_slot(slot, "qwen4::save_slot_checkpoint");
    flush_pending_solo_gdn_fold();
    const auto sl_idx = static_cast<std::size_t>(slot);
    SlotState& sl = state_->slots[sl_idx];
    if (slot == 0 && !sl.has_first_logits && sl.cur_pos == 0 && state_->cur_pos > 0) {
        sync_legacy_to_slot0();
    }

    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);

    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& ss = st.slots[sl_idx];
        if (ss.gdn_base != nullptr && ss.ckpt_gdn != nullptr && ss.gdn_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss.ckpt_gdn, ss.gdn_base, ss.gdn_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (st.front && state_->has_ple && ss.ple_conv != nullptr && ss.ckpt_ple != nullptr &&
            ss.ple_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss.ckpt_ple, ss.ple_conv, ss.ple_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        for (std::size_t i = 0; i < st.full_layers.size(); ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(ss.ckpt_qsa_tail) + i * tail_b,
                                       ss.qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice, s));
            if (sealed) {
                CUDA_CHECK(cudaMemcpyAsync(ss.ckpt_k_sink[f], ss.kv_k_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss.ckpt_v_sink[f], ss.kv_v_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss.ckpt_k_win[f], ss.kv_k_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss.ckpt_v_win[f], ss.kv_v_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
        if (st.head) {
            const float* const src_logits =
                (sl.has_first_logits && sl.first_logits_dev != nullptr) ? sl.first_logits_dev
                                                                        : state_->dev_logits;
            if (sl.ckpt_logits != nullptr && src_logits != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    sl.ckpt_logits, src_logits,
                    static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToDevice, s));
            }
            if (sl.ckpt_meta != nullptr && state_->host_ckpt_meta_pinned != nullptr) {
                CheckpointMeta meta{};
                meta.rope_pos_delta = sl.rope_pos_delta;
                meta.pos = sl.cur_pos;
                if (!sl.token_history.empty()) {
                    const int hist_len = static_cast<int>(sl.token_history.size());
                    const int keep = std::min(hist_len, k_max_ple_ngram);
                    meta.tail_len = keep;
                    for (int k = 0; k < keep; ++k) {
                        meta.tail_tokens[k] =
                            sl.token_history[static_cast<std::size_t>(hist_len - keep + k)];
                    }
                } else {
                    const int keep = std::clamp(sl.prev_tokens_len, 0,
                                                std::min(2, k_max_ple_ngram));
                    meta.tail_len = keep;
                    for (int k = 0; k < keep; ++k) {
                        meta.tail_tokens[k] = sl.prev_tokens[static_cast<std::size_t>(k)];
                    }
                }
                if (state_->ckpt_meta_h2d_pending) {
                    state_->ckpt_meta_h2d_done.sync();
                    state_->ckpt_meta_h2d_pending = false;
                }
                state_->host_ckpt_meta_pinned[sl_idx] = meta;
                CUDA_CHECK(cudaMemcpyAsync(sl.ckpt_meta, &state_->host_ckpt_meta_pinned[sl_idx],
                                           sizeof(CheckpointMeta), cudaMemcpyHostToDevice, s));
                state_->ckpt_meta_h2d_done.record(s);
                state_->ckpt_meta_h2d_pending = true;
            }
        }
    }

    sl.ckpt_token_history = sl.token_history;
    sl.ckpt_prev_tokens = sl.prev_tokens;
    sl.ckpt_prev_tokens_len = sl.prev_tokens_len;
    sl.ckpt_pos = sl.cur_pos;
    sl.ckpt_rope_pos_delta = sl.rope_pos_delta;
    sl.ckpt_meta_dirty = false;
    sl.suffix.save_checkpoint();
    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

void Qwen4Runtime::restore_slot_checkpoint(int slot) {
    require_valid_slot(slot, "qwen4::restore_slot_checkpoint");
    if (state_->pending_gdn_fold.active && state_->pending_gdn_fold.slot == slot) {
        state_->pending_gdn_fold = PendingSoloGdnFold{};
    }
    const auto sl_idx = static_cast<std::size_t>(slot);
    SlotState& sl = state_->slots[sl_idx];

    if (sl.prefill.has_images && !sl.prefill.encoded_imgs.empty()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            cuda::sync_setup(st.stream.get());
        }
    }

    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);

    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& ss = st.slots[sl_idx];
        if (ss.gdn_base != nullptr && ss.ckpt_gdn != nullptr && ss.gdn_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss.gdn_base, ss.ckpt_gdn, ss.gdn_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (st.front && state_->has_ple && ss.ple_conv != nullptr && ss.ckpt_ple != nullptr &&
            ss.ple_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ss.ple_conv, ss.ckpt_ple, ss.ple_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        for (std::size_t i = 0; i < st.full_layers.size(); ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            CUDA_CHECK(cudaMemcpyAsync(ss.qsa_k_tail[f],
                                       static_cast<const std::byte*>(ss.ckpt_qsa_tail) + i * tail_b,
                                       tail_b, cudaMemcpyDeviceToDevice, s));
            if (sealed) {
                CUDA_CHECK(cudaMemcpyAsync(ss.kv_k_sink[f], ss.ckpt_k_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss.kv_v_sink[f], ss.ckpt_v_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss.kv_k_win[f], ss.ckpt_k_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(ss.kv_v_win[f], ss.ckpt_v_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
        if (st.head && sl.ckpt_logits != nullptr && sl.first_logits_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                sl.first_logits_dev, sl.ckpt_logits,
                static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice, s));
            if (slot == 0 && state_->dev_logits != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->dev_logits, sl.ckpt_logits,
                    static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToDevice, s));
            }
        }
    }

    const bool meta_dirty = sl.ckpt_meta_dirty || (slot == 0 && state_->ckpt_meta_dirty);
    if (meta_dirty && sl.ckpt_meta != nullptr && state_->host_ckpt_meta_pinned != nullptr) {
        const StageState& head = state_->head();
        const cuda::ScopedDevice guard(head.spec.device);
        const Stream hs = head.stream.get();
        CUDA_CHECK(cudaMemcpyAsync(&state_->host_ckpt_meta_pinned[sl_idx], sl.ckpt_meta,
                                   sizeof(CheckpointMeta), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        if (slot == 0) state_->ckpt_meta_h2d_pending = false;
        const CheckpointMeta meta = state_->host_ckpt_meta_pinned[sl_idx];
        const int pos = std::clamp(meta.pos, 0, state_->max_ctx);
        const int tail = std::clamp(meta.tail_len, 0, std::min(pos, k_max_ple_ngram));
        sl.ckpt_token_history.assign(static_cast<std::size_t>(pos), 0);
        for (int k = 0; k < tail; ++k) {
            sl.ckpt_token_history[static_cast<std::size_t>(pos - tail + k)] = meta.tail_tokens[k];
        }
        rebuild_prev_from_history(sl.ckpt_token_history, sl.ckpt_prev_tokens,
                                  sl.ckpt_prev_tokens_len);
        sl.ckpt_pos = pos;
        sl.ckpt_rope_pos_delta = meta.rope_pos_delta;
        sl.ckpt_meta_dirty = false;
        if (slot == 0) state_->ckpt_meta_dirty = false;
        sl.suffix.reset();
        sl.suffix.save_checkpoint();
    }

    sl.token_history = sl.ckpt_token_history;
    sl.prev_tokens = sl.ckpt_prev_tokens;
    sl.prev_tokens_len = sl.ckpt_prev_tokens_len;
    sl.cur_pos = sl.ckpt_pos;
    sl.sealed_blocks = sealed_blocks_at(sl.cur_pos);
    sl.rope_pos_delta = sl.ckpt_rope_pos_delta;
    sl.has_first_logits = (sl.first_logits_dev != nullptr && sl.ckpt_logits != nullptr);
    sl.suffix.restore_checkpoint();
    sl.suffix_aimd.reset();
    sl.draft_policy.on_loop_recovery();
    sl.prefill.clear();
    sl.decode.clear();

    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

void Qwen4Runtime::clone_slot_checkpoint(int src_slot, int dst_slot, int prefix_tokens) {
    require_valid_slot(src_slot, "qwen4::clone_slot_checkpoint");
    require_valid_slot(dst_slot, "qwen4::clone_slot_checkpoint");
    flush_pending_solo_gdn_fold();
    SEPPIA_CHECK(src_slot != dst_slot, "qwen4::clone_slot_checkpoint: src_slot == dst_slot");
    SEPPIA_CHECK(prefix_tokens >= 0 && prefix_tokens <= state_->max_ctx,
                 "qwen4::clone_slot_checkpoint: prefix_tokens out of range");

    const auto src_idx = static_cast<std::size_t>(src_slot);
    const auto dst_idx = static_cast<std::size_t>(dst_slot);
    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const kv::Format fmt = state_->kv_fmt;
    const std::size_t kb = kv::k_bytes(fmt, prefix_tokens, local_model_);
    const std::size_t vb = kv::v_bytes(fmt, prefix_tokens, local_model_);
    const std::size_t ab = kv::aux_bytes(fmt, prefix_tokens, local_model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t pb = static_cast<std::size_t>(math::ceil_div(prefix_tokens, ratio)) *
                           static_cast<std::size_t>(idx_hd);

    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& src = st.slots[src_idx];
        const StageSlotState& dst = st.slots[dst_idx];
        if (src.ckpt_base != nullptr && dst.ckpt_base != nullptr && st.ckpt_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst.ckpt_base, src.ckpt_base, st.ckpt_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (prefix_tokens > 0) {
            for (const int layer : st.full_layers) {
                const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
                if (kb > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.kv_k[f], src.kv_k[f], kb,
                                               cudaMemcpyDeviceToDevice, s));
                }
                if (vb > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.kv_v[f], src.kv_v[f], vb,
                                               cudaMemcpyDeviceToDevice, s));
                }
                if (ab > 0 && src.kv_aux[f] != nullptr && dst.kv_aux[f] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.kv_aux[f], src.kv_aux[f], ab,
                                               cudaMemcpyDeviceToDevice, s));
                }
                if (pb > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.qsa_k_pool[f], src.qsa_k_pool[f], pb,
                                               cudaMemcpyDeviceToDevice, s));
                }
            }
        }
    }

    const SlotState& src_sl = state_->slots[src_idx];
    SlotState& dst_sl = state_->slots[dst_idx];
    dst_sl.ckpt_token_history = src_sl.ckpt_token_history;
    if (static_cast<int>(dst_sl.ckpt_token_history.size()) > prefix_tokens) {
        dst_sl.ckpt_token_history.resize(static_cast<std::size_t>(prefix_tokens));
        rebuild_prev_from_history(dst_sl.ckpt_token_history, dst_sl.ckpt_prev_tokens,
                                  dst_sl.ckpt_prev_tokens_len);
    } else {
        dst_sl.ckpt_prev_tokens = src_sl.ckpt_prev_tokens;
        dst_sl.ckpt_prev_tokens_len = std::min(src_sl.ckpt_prev_tokens_len, prefix_tokens);
    }
    dst_sl.ckpt_pos = prefix_tokens;
    dst_sl.ckpt_rope_pos_delta = src_sl.ckpt_rope_pos_delta;
    dst_sl.ckpt_meta_dirty = src_sl.ckpt_meta_dirty;

    restore_slot_checkpoint(dst_slot);
    dst_sl.suffix.reset();
    if (!dst_sl.token_history.empty()) {
        dst_sl.suffix.append(0, dst_sl.token_history);
    }
    dst_sl.suffix.save_checkpoint();
    dst_sl.suffix_aimd.reset();
}

void Qwen4Runtime::clone_slot_live(int src_slot, int dst_slot, int prefix_tokens) {
    require_valid_slot(src_slot, "qwen4::clone_slot_live");
    require_valid_slot(dst_slot, "qwen4::clone_slot_live");
    flush_pending_solo_gdn_fold();
    SEPPIA_CHECK(src_slot != dst_slot, "qwen4::clone_slot_live: src_slot == dst_slot");
    SEPPIA_CHECK(prefix_tokens >= 0 && prefix_tokens <= state_->max_ctx,
                 "qwen4::clone_slot_live: prefix_tokens out of range");

    const auto src_idx = static_cast<std::size_t>(src_slot);
    const auto dst_idx = static_cast<std::size_t>(dst_slot);
    const SlotState& src_sl = state_->slots[src_idx];
    SlotState& dst_sl = state_->slots[dst_idx];

    if (dst_sl.prefill.has_images && !dst_sl.prefill.encoded_imgs.empty()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            cuda::sync_setup(st.stream.get());
        }
    }

    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const std::size_t kb = kv::k_bytes(fmt, prefix_tokens, local_model_);
    const std::size_t vb = kv::v_bytes(fmt, prefix_tokens, local_model_);
    const std::size_t ab = kv::aux_bytes(fmt, prefix_tokens, local_model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const std::size_t pb = static_cast<std::size_t>(math::ceil_div(prefix_tokens, ratio)) *
                           static_cast<std::size_t>(idx_hd);

    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        const StageSlotState& src = st.slots[src_idx];
        const StageSlotState& dst = st.slots[dst_idx];
        if (src.gdn_base != nullptr && dst.gdn_base != nullptr && src.gdn_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst.gdn_base, src.gdn_base, src.gdn_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (st.front && state_->has_ple && src.ple_conv != nullptr && dst.ple_conv != nullptr &&
            src.ple_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst.ple_conv, src.ple_conv, src.ple_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        for (const int layer : st.full_layers) {
            const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
            CUDA_CHECK(cudaMemcpyAsync(dst.qsa_k_tail[f], src.qsa_k_tail[f], tail_b,
                                       cudaMemcpyDeviceToDevice, s));
            if (sealed) {
                CUDA_CHECK(cudaMemcpyAsync(dst.kv_k_sink[f], src.kv_k_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(dst.kv_v_sink[f], src.kv_v_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(dst.kv_k_win[f], src.kv_k_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(dst.kv_v_win[f], src.kv_v_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
            if (prefix_tokens > 0) {
                if (kb > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.kv_k[f], src.kv_k[f], kb,
                                               cudaMemcpyDeviceToDevice, s));
                }
                if (vb > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.kv_v[f], src.kv_v[f], vb,
                                               cudaMemcpyDeviceToDevice, s));
                }
                if (ab > 0 && src.kv_aux[f] != nullptr && dst.kv_aux[f] != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.kv_aux[f], src.kv_aux[f], ab,
                                               cudaMemcpyDeviceToDevice, s));
                }
                if (pb > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(dst.qsa_k_pool[f], src.qsa_k_pool[f], pb,
                                               cudaMemcpyDeviceToDevice, s));
                }
            }
        }
        if (st.head && src_sl.first_logits_dev != nullptr && dst_sl.first_logits_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                dst_sl.first_logits_dev, src_sl.first_logits_dev,
                static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                cudaMemcpyDeviceToDevice, s));
        }
    }

    dst_sl.token_history = src_sl.token_history;
    if (static_cast<int>(dst_sl.token_history.size()) > prefix_tokens) {
        dst_sl.token_history.resize(static_cast<std::size_t>(prefix_tokens));
        rebuild_prev_from_history(dst_sl.token_history, dst_sl.prev_tokens, dst_sl.prev_tokens_len);
    } else {
        dst_sl.prev_tokens = src_sl.prev_tokens;
        dst_sl.prev_tokens_len = std::min(src_sl.prev_tokens_len, prefix_tokens);
    }
    dst_sl.cur_pos = prefix_tokens;
    dst_sl.sealed_blocks =
        (prefix_tokens == src_sl.cur_pos)
            ? src_sl.sealed_blocks
            : std::min(src_sl.sealed_blocks, sealed_blocks_at(prefix_tokens));
    dst_sl.rope_pos_delta = src_sl.rope_pos_delta;
    dst_sl.has_first_logits = (prefix_tokens == src_sl.cur_pos) && src_sl.has_first_logits;
    dst_sl.suffix.reset();
    if (!dst_sl.token_history.empty()) {
        dst_sl.suffix.append(0, dst_sl.token_history);
    }
    dst_sl.suffix_aimd.reset();
    dst_sl.draft_policy.reset_request();
    dst_sl.prefill.clear();
    dst_sl.decode.clear();

    if (dst_slot == 0) {
        sync_slot0_to_legacy();
    }
}

std::vector<ConstDeviceSpan> Qwen4Runtime::slot_checkpoint_read_spans(int slot,
                                                                      int prefix_tokens) const {
    require_valid_slot(slot, "qwen4::slot_checkpoint_read_spans");
    SEPPIA_CHECK(prefix_tokens >= 0 && prefix_tokens <= state_->max_ctx,
                 "qwen4::slot_checkpoint_read_spans: prefix_tokens out of range");

    std::vector<ConstDeviceSpan> out;
    const auto sl_idx = static_cast<std::size_t>(slot);
    const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
    const kv::Format fmt = state_->kv_fmt;
    const std::size_t kb = kv::k_bytes(fmt, prefix_tokens, local_model_);
    const std::size_t vb = kv::v_bytes(fmt, prefix_tokens, local_model_);
    const std::size_t ab = kv::aux_bytes(fmt, prefix_tokens, local_model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t pb = static_cast<std::size_t>(math::ceil_div(prefix_tokens, ratio)) *
                           static_cast<std::size_t>(idx_hd);

    for (const StageState& st : state_->stages) {
        const StageSlotState& ss = st.slots[sl_idx];
        if (ss.ckpt_base != nullptr && st.ckpt_bytes > 0) {
            out.push_back(ConstDeviceSpan{ss.ckpt_base, st.ckpt_bytes, 0, 1});
        }
        for (const int layer : st.full_layers) {
            const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
            out.push_back(ConstDeviceSpan{ss.kv_k[f], kb, 0, 1});
            out.push_back(ConstDeviceSpan{ss.kv_v[f], vb, 0, 1});
            if (ab > 0 && ss.kv_aux[f] != nullptr) {
                out.push_back(ConstDeviceSpan{ss.kv_aux[f], ab, 0, 1});
            }
            out.push_back(ConstDeviceSpan{ss.qsa_k_pool[f], pb, 0, 1});
        }
    }
    return out;
}

std::vector<DeviceSpan> Qwen4Runtime::slot_checkpoint_write_spans(int slot, int prefix_tokens) {
    require_valid_slot(slot, "qwen4::slot_checkpoint_write_spans");
    state_->slots[static_cast<std::size_t>(slot)].ckpt_meta_dirty = true;
    if (slot == 0) state_->ckpt_meta_dirty = true;
    const auto rd = slot_checkpoint_read_spans(slot, prefix_tokens);
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& s : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(s.ptr), s.row_bytes, s.stride_bytes, s.rows});
    }
    return out;
}

void Qwen4Runtime::adopt_slot_checkpoint(int slot, int prefix_tokens) {
    require_valid_slot(slot, "qwen4::adopt_slot_checkpoint");
    SEPPIA_CHECK(prefix_tokens >= 0 && prefix_tokens <= state_->max_ctx,
                 "qwen4::adopt_slot_checkpoint: prefix_tokens out of range");

    const auto sl_idx = static_cast<std::size_t>(slot);
    SlotState& sl = state_->slots[sl_idx];
    sl.ckpt_pos = prefix_tokens;
    sl.ckpt_meta_dirty = true;
    if (slot == 0) state_->ckpt_meta_dirty = true;
    restore_slot_checkpoint(slot);
}

const float* Qwen4Runtime::slot_checkpoint_logits_dev(int slot) const {
    require_valid_slot(slot, "qwen4::slot_checkpoint_logits_dev");
    return state_->slots[static_cast<std::size_t>(slot)].ckpt_logits;
}

void Qwen4Runtime::begin_slot_prefill(int slot, const PrefillRequest& req,
                                      draft::Drafter* drafter) {
    require_valid_slot(slot, "qwen4::begin_slot_prefill");
    flush_pending_solo_gdn_fold();
    const int total = static_cast<int>(req.tokens.size());
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                 "qwen4::begin_slot_prefill: prompt exceeds max_ctx_tokens");
    check_allreduce();

    const auto sl_idx = static_cast<std::size_t>(slot);
    SlotState& sl = state_->slots[sl_idx];
    if (sl.prefill.has_images && !sl.prefill.encoded_imgs.empty()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            cuda::sync_setup(st.stream.get());
        }
    }
    sl.prefill.clear();
    sl.decode.clear();

    if (req.start_pos < static_cast<int>(sl.token_history.size())) {
        sl.token_history.resize(static_cast<std::size_t>(req.start_pos));
        rebuild_prev_from_history(sl.token_history, sl.prev_tokens, sl.prev_tokens_len);
        sl.suffix.truncate(req.start_pos);
        sl.suffix_aimd.reset();
    } else if (req.start_pos == 0) {
        sl.token_history.clear();
        sl.prev_tokens = {-1, -1};
        sl.prev_tokens_len = 0;
        sl.suffix.reset();
        sl.suffix_aimd.reset();
    }
    if (req.start_pos < sl.cur_pos) {
        sl.sealed_blocks = std::min(sl.sealed_blocks, sealed_blocks_at(req.start_pos));
        sl.suffix.truncate(req.start_pos);
        sl.suffix_aimd.reset();
        sl.draft_policy.on_loop_recovery();
    }
    sl.cur_pos = req.start_pos;

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    SlotPrefillState& ps = sl.prefill;
    ps.drafter = active_drafter;
    ps.record_taps =
        req.record_taps && active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0;
    ps.start_pos = req.start_pos;
    ps.cursor = 0;

    if (total == 0) {
        ps.active = false;
        if (slot == 0) sync_slot0_to_legacy();
        return;
    }

    ps.tokens.assign(req.tokens.begin(), req.tokens.end());
    ps.has_images = !req.images.empty();
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;

    if (ps.has_images) {
        const cuda::ScopedDevice guard(state_->front().spec.device);
        ps.mrope_thw.resize(static_cast<std::size_t>(full_len) * 3u);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, vk::k_tile);
                const int nx = math::ceil_div(im.width_px, vk::k_tile);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3u;
                    ps.mrope_thw[off + 0] = p;
                    ps.mrope_thw[off + 1] = p + j / nx;
                    ps.mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen4::begin_slot_prefill: images present but vision disabled");
                    ps.encoded_imgs.push_back(EncodedPromptImage{
                        c_pos,
                        c_pos + n_im,
                        vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3u;
                ps.mrope_thw[off + 0] = p;
                ps.mrope_thw[off + 1] = p;
                ps.mrope_thw[off + 2] = p;
                ++p;
                ++c_pos;
            }
        }
        sl.rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
        if (draft::has_negative_tokens(req.tokens)) {
            draft::sanitize_tokens(req.tokens, ps.sanitized_tokens, img_pad_id);
        }
    } else if (req.start_pos == 0) {
        sl.rope_pos_delta = 0;
    }

    sl.has_first_logits = false;
    ps.active = true;
    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

PrefillSliceStatus Qwen4Runtime::advance_slot_prefill(int slot, int max_slice_tokens,
                                                      CancelToken cancel) {
    require_valid_slot(slot, "qwen4::advance_slot_prefill");
    check_allreduce();

    const auto sl_idx = static_cast<std::size_t>(slot);
    SlotState& sl = state_->slots[sl_idx];
    SlotPrefillState& ps = sl.prefill;
    const int total = static_cast<int>(ps.tokens.size());

    if (!ps.active || ps.cursor >= total) {
        if (ps.has_images && !ps.encoded_imgs.empty()) {
            for (StageState& st : state_->stages) {
                const cuda::ScopedDevice guard(st.spec.device);
                cuda::sync_setup(st.stream.get());
            }
        }
        ps.clear();
        return PrefillSliceStatus{0, total, total, true, false};
    }

    if (cancel.is_requested()) {
        return PrefillSliceStatus{0, ps.cursor, total, false, true};
    }

    const int chunk_cap = prefill_chunk_cap();
    const int slice_budget = max_slice_tokens > 0 ? max_slice_tokens : (total - ps.cursor);
    const int target_end = std::min(total, ps.cursor + slice_budget);
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;
    struct SlotPlePrefetchGuard {
        PlePrefetchWorker* worker = nullptr;
        ~SlotPlePrefetchGuard() noexcept {
            if (worker != nullptr) worker->cancel_noexcept();
        }
    };
    SlotPlePrefetchGuard prefetch_guard{&state_->ple_prefetch};
    const int slice_total = target_end - ps.cursor;
    const bool use_direct_uva =
        state_->has_ple && has_ple_uva() && slice_total < k_ple_uva_prefill_direct_max;
    const bool use_prefill_ple_buf =
        state_->has_ple && !use_direct_uva && state_->prefill_ple_max_stage_tokens > 0 &&
        static_cast<bool>(state_->front().prefill_ple_dev_raw[0]) &&
        static_cast<bool>(state_->front().prefill_ple_dev_raw[1]);
    const int ple_n_prev =
        state_->has_ple ? std::max(0, weights_->ple_table.params().ngram_size - 1) : 0;

    auto build_slot_prev_after =
        [&](std::span<const int32_t> added,
            std::array<int32_t, k_max_ple_ngram>& buf) -> std::span<const int32_t> {
        if (ple_n_prev <= 0) return {};
        const std::span<const int32_t> base = slot_ple_prev_span(sl, ple_n_prev);
        const int base_len = static_cast<int>(base.size());
        const int add_len = static_cast<int>(added.size());
        const int take_add = std::min(ple_n_prev, add_len);
        const int take_base = std::min(ple_n_prev - take_add, base_len);
        int out_n = 0;
        for (int i = 0; i < take_base; ++i) {
            buf[static_cast<std::size_t>(out_n++)] =
                base[static_cast<std::size_t>(base_len - take_base + i)];
        }
        for (int i = 0; i < take_add; ++i) {
            buf[static_cast<std::size_t>(out_n++)] =
                added[static_cast<std::size_t>(add_len - take_add + i)];
        }
        return std::span<const int32_t>(buf.data(), static_cast<std::size_t>(out_n));
    };

    int cur_ple_slot = 0;
    bool cur_ple_submitted = false;
    bool next_ple_submitted = false;
    if (use_prefill_ple_buf && ps.cursor < target_end) {
        const int first_n = std::min(chunk_cap, target_end - ps.cursor);
        std::array<int32_t, k_max_ple_ngram> p0{};
        submit_ple_prefetch(
            0, std::span<const int32_t>(ps.tokens.data() + ps.cursor, static_cast<std::size_t>(first_n)),
            build_slot_prev_after({}, p0));
        cur_ple_submitted = true;
    }

    int processed = 0;
    while (ps.cursor < target_end) {
        if (cancel.is_requested()) {
            if (slot == 0) sync_slot0_to_legacy();
            return PrefillSliceStatus{processed, ps.cursor, total, false, true};
        }

        const int done = ps.cursor;
        const int n = std::min(chunk_cap, target_end - done);
        const int pos0 = ps.start_pos + done;
        const std::span<const int32_t> chunk_toks(ps.tokens.data() + done,
                                                  static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            ps.sanitized_tokens.empty()
                ? chunk_toks
                : std::span<const int32_t>(ps.sanitized_tokens.data() + done,
                                           static_cast<std::size_t>(n));

        next_ple_submitted = false;
        bool cur_ple_h2d_done = false;
        auto prepare_staged_ple_for_chunk = [&] {
            if (!state_->has_ple || use_direct_uva || cur_ple_h2d_done) return;
            cur_ple_h2d_done = true;
            if (use_prefill_ple_buf) {
                if (!cur_ple_submitted) {
                    std::array<int32_t, k_max_ple_ngram> pcur{};
                    submit_ple_prefetch(cur_ple_slot, chunk_toks, build_slot_prev_after({}, pcur));
                    cur_ple_submitted = true;
                }
                finish_ple_prefetch_h2d(cur_ple_slot, n);
                if (done + n < target_end && !cancel.is_requested()) {
                    const int next_n = std::min(chunk_cap, target_end - (done + n));
                    std::array<int32_t, k_max_ple_ngram> pnext{};
                    submit_ple_prefetch(
                        cur_ple_slot ^ 1,
                        std::span<const int32_t>(ps.tokens.data() + done + n,
                                                 static_cast<std::size_t>(next_n)),
                        build_slot_prev_after(chunk_toks, pnext));
                    next_ple_submitted = true;
                }
            } else {
                std::array<int32_t, k_max_ple_ngram> pcur{};
                stage_ple_async(chunk_toks, build_slot_prev_after({}, pcur));
            }
        };

        if (state_->has_ple && !use_direct_uva && ple_layer == 0) {
            prepare_staged_ple_for_chunk();
        }

        if (is_tp()) {
            SEPPIA_CHECK(slot == 0, "qwen4::advance_slot_prefill: TP supports slot 0 only");
            const int tp = tp_size();
            StageState& st0 = state_->stages[0];
            std::array<nn::Ctx, k_max_stages> ctxs;
            std::array<nn::Tensor<__nv_bfloat16>, k_max_stages> hc_states{};
            std::array<nn::Tensor<__nv_bfloat16>, k_max_stages> hc_norms{};
            std::array<nn::Tensor<int32_t>, k_max_stages> mropes{};
            std::array<HcPrefillCache, k_max_stages> hc_caches{};
            nn::Tensor<uint16_t> taps0{};
            for (int r = 0; r < tp; ++r) {
                const auto ru = static_cast<std::size_t>(r);
                StageState& st = state_->stages[ru];
                const cuda::ScopedDevice guard(st.spec.device);
                ctxs[ru] = nn::Ctx::over(st.prefill_scratch.data(),
                                         st.prefill_scratch.capacity_bytes(), st.stream.get());
                hc_states[ru] = ctxs[ru].alloc<__nv_bfloat16>(n, hc_dim);
                hc_norms[ru] = ctxs[ru].alloc<__nv_bfloat16>(n, hc_dim);
                if (r == 0 && ps.record_taps) {
                    taps0 = ctxs[0].alloc<uint16_t>(n, num_taps_ * hidden);
                }
                if (ps.has_images) mropes[ru] = ctxs[ru].alloc<int32_t>(n, 3);
                hc_caches[ru] = alloc_hc_prefill_cache(ctxs[ru], n, hc_norms[ru]);
            }

            auto run_embed_rank = [&](StageState& st, nn::Ctx& c,
                                      nn::Tensor<__nv_bfloat16> hc_state) {
                auto sc = c.scope();
                nn::Embedding emb{};
                emb.table = weights_->stages[static_cast<std::size_t>(st.stage_idx)].embed;
                emb.paths = &cfg_.profile.precision.paths;
                nn::Tensor<__nv_bfloat16> emb_out{};
                if (weights_->embed_on_host) {
                    emb_out = emb.forward_host(c, safe_toks);
                } else {
                    auto tok_dev = c.alloc<int32_t>(n, 1);
                    CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                               static_cast<std::size_t>(n) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, c.stream));
                    emb_out = emb(c, tok_dev.data, n);
                }
                kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                              c.stream);
            };

            if (ps.has_images) {
                auto sc0 = ctxs[0].scope();
                nn::Tensor<__nv_bfloat16> emb0{};
                {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    CUDA_CHECK(cudaMemcpyAsync(
                        mropes[0].data, ps.mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u,
                        static_cast<std::size_t>(n) * 3u * sizeof(int32_t), cudaMemcpyHostToDevice,
                        st0.stream.get()));
                    nn::Embedding emb{};
                    emb.table = weights_->stages[0].embed;
                    emb.paths = &cfg_.profile.precision.paths;
                    if (weights_->embed_on_host) {
                        emb0 = emb.forward_host(ctxs[0], safe_toks);
                    } else {
                        auto tok_dev = ctxs[0].alloc<int32_t>(n, 1);
                        CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, ctxs[0].stream));
                        emb0 = emb(ctxs[0], tok_dev.data, n);
                    }
                    for (const EncodedPromptImage& ei : ps.encoded_imgs) {
                        const int ov_lo = std::max(pos0, ei.begin);
                        const int ov_hi = std::min(pos0 + n, ei.end);
                        if (ov_lo < ov_hi) {
                            const std::size_t row_bytes =
                                static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                            const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                              static_cast<std::size_t>(ov_lo - ei.begin) *
                                                  row_bytes;
                            auto* dst = reinterpret_cast<std::byte*>(emb0.data) +
                                        static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                            CUDA_CHECK(cudaMemcpyAsync(
                                dst, src, static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                cudaMemcpyDeviceToDevice, ctxs[0].stream));
                        }
                    }
                    kernels_q4::broadcast_hc_init(emb0.data, hc_states[0].data, n, hidden, hc_count,
                                                  ctxs[0].stream);
                }
                SEPPIA_CHECK(vision_links_.size() == static_cast<std::size_t>(tp - 1),
                             "qwen4::advance_slot_prefill: missing TP vision links");
                const std::size_t emb_bytes =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(hidden) *
                    sizeof(__nv_bfloat16);
                for (int r = 1; r < tp; ++r) {
                    const auto ru = static_cast<std::size_t>(r);
                    StageState& st_r = state_->stages[ru];
                    auto scr = ctxs[ru].scope();
                    auto emb_r = ctxs[ru].alloc<__nv_bfloat16>(n, hidden);
                    {
                        const cuda::ScopedDevice guard(st_r.spec.device);
                        CUDA_CHECK(cudaMemcpyAsync(
                            mropes[ru].data,
                            ps.mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u,
                            static_cast<std::size_t>(n) * 3u * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st_r.stream.get()));
                    }
                    vision_links_[ru - 1u].copy(emb0.data, emb_r.data, emb_bytes, st0.stream.get(),
                                                st_r.stream.get());
                    {
                        const cuda::ScopedDevice guard(st_r.spec.device);
                        kernels_q4::broadcast_hc_init(emb_r.data, hc_states[ru].data, n, hidden,
                                                      hc_count, ctxs[ru].stream);
                    }
                }
            } else {
                tp_pool_.run_all(tp, [&](int r) {
                    const auto ru = static_cast<std::size_t>(r);
                    StageState& st = state_->stages[ru];
                    const cuda::ScopedDevice guard(st.spec.device);
                    run_embed_rank(st, ctxs[ru], hc_states[ru]);
                });
            }

            std::array<bool, k_max_stages> hc_norm_valid{};
            std::array<bool, k_max_stages> hc_q8_valid{};

            auto run_tp_range = [&](int l_begin, int l_end) {
                const int pslot = use_prefill_ple_buf ? cur_ple_slot : -1;
                const auto psu = static_cast<std::size_t>(cur_ple_slot);
                tp_pool_.run_all(tp, [&](int r) {
                    const auto ru = static_cast<std::size_t>(r);
                    StageState& st = state_->stages[ru];
                    const cuda::ScopedDevice guard(st.spec.device);
                    HcPrefillCache* const cache_ptr = hc_caches[ru].active ? &hc_caches[ru] : nullptr;
                    for (int il = l_begin; il < l_end; ++il) {
                        run_layer(ctxs[ru], st, il, hc_states[ru], hc_norms[ru], hc_norm_valid[ru],
                                  hc_q8_valid[ru], next_layer_norm_w(st, il, l_end, false), false,
                                  pos0, nullptr, ps.has_images ? mropes[ru].data : nullptr, true,
                                  false, false, (r == 0 && ps.record_taps) ? taps0.data : nullptr,
                                  0, 1, 1, slot, pslot, nullptr, nullptr, nullptr, cache_ptr,
                                  next_layer_hc(st, il, l_end, false));
                        if (state_->has_ple && il == ple_layer) {
                            if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                                st.prefill_ple_consumed_event[psu].record(st.stream.get());
                                st.prefill_ple_dev_in_use[psu] = true;
                            } else {
                                st.ple_consumed_event.record(st.stream.get());
                                st.ple_dev_in_use = true;
                            }
                        }
                    }
                });
            };

            auto wait_ple_ready = [&] {
                const auto psu = static_cast<std::size_t>(cur_ple_slot);
                for (StageState& st : state_->stages) {
                    if (!st.front) continue;
                    const cuda::ScopedDevice guard(st.spec.device);
                    if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                        st.prefill_ple_ready_event[psu].wait(st.stream.get());
                    } else {
                        st.ple_ready_event.wait(st.stream.get());
                    }
                }
            };

            if (state_->has_ple && ple_layer > 0) {
                run_tp_range(0, ple_layer);
                prepare_staged_ple_for_chunk();
                wait_ple_ready();
                run_tp_range(ple_layer, model_.num_layers);
            } else {
                if (state_->has_ple && ple_layer == 0) wait_ple_ready();
                run_tp_range(0, model_.num_layers);
            }

            {
                const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
                if (ps.record_taps && last_slot >= 0) {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    bool dummy_q8 = false;
                    (void)run_hc_mix(ctxs[0], weights_->stages[0].hc_head, hc_states[0], {},
                                     nullptr, false, false, taps0.data, num_taps_, last_slot,
                                     dummy_q8, &st0, hc_caches[0].active ? &hc_caches[0] : nullptr);
                }
                if (done + n == total) {
                    float* const dst_logits =
                        sl.first_logits_dev != nullptr ? sl.first_logits_dev : state_->dev_logits;
                    if (is_sharded_head()) {
                        const int vocab_loc = head_vocab_loc();
                        tp_pool_.run_all(tp, [&](int r) {
                            const auto ru = static_cast<std::size_t>(r);
                            StageState& st = state_->stages[ru];
                            const cuda::ScopedDevice guard(st.spec.device);
                            auto last_hc = ctxs[ru].alloc<__nv_bfloat16>(1, hc_dim);
                            kernels_q4::select_row_bf16(hc_states[ru].data, n - 1, hc_dim,
                                                        last_hc.data, ctxs[ru].stream);
                            bool dummy_q8 = false;
                            auto final_h =
                                run_hc_mix(ctxs[ru], weights_->stages[ru].hc_head, last_hc, {},
                                           nullptr, false, false, nullptr, 0, -1, dummy_q8, &st);
                            float* const out_dst = (r == 0) ? dst_logits : st.dev_logits_shard;
                            make_stage_lm_head(r).forward(ctxs[ru], final_h,
                                                          {out_dst, 1, vocab_loc});
                        });
                        const std::size_t shard_bytes =
                            static_cast<std::size_t>(vocab_loc) * sizeof(float);
                        for (int r = 1; r < tp; ++r) {
                            const auto ru = static_cast<std::size_t>(r);
                            const StageState& st = state_->stages[ru];
                            tp_logit_links_[ru - 1u].copy(
                                st.dev_logits_shard,
                                dst_logits + ru * static_cast<std::size_t>(vocab_loc), shard_bytes,
                                st.stream.get(), st0.stream.get());
                        }
                    } else {
                        const cuda::ScopedDevice guard(st0.spec.device);
                        auto last_hc = ctxs[0].alloc<__nv_bfloat16>(1, hc_dim);
                        kernels_q4::select_row_bf16(hc_states[0].data, n - 1, hc_dim, last_hc.data,
                                                    ctxs[0].stream);
                        bool dummy_q8 = false;
                        auto final_h = run_hc_mix(ctxs[0], weights_->hc_head, last_hc, {}, nullptr,
                                                  false, false, nullptr, 0, -1, dummy_q8, &st0);
                        make_lm_head().forward(ctxs[0], final_h,
                                               {dst_logits, 1, model_.vocab_size});
                    }
                    sl.has_first_logits = true;
                }
                if (ps.drafter != nullptr) {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    const uint16_t* tap_ptr =
                        ps.record_taps
                            ? taps0.data
                            : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_states[0].data)
                                             : nullptr);
                    ps.drafter->note_prompt_slot(slot, safe_toks, tap_ptr, pos0, ctxs[0].stream);
                }
            }
            check_allreduce();
        } else {
            const __nv_bfloat16* prev_hc = nullptr;
            Stream prev_stream = nullptr;
            for (std::size_t si = 0; si < state_->stages.size(); ++si) {
                StageState& st = state_->stages[si];
                const cuda::ScopedDevice guard(st.spec.device);
                const Stream stream = st.stream.get();
                nn::Ctx c = nn::Ctx::over(st.prefill_scratch.data(),
                                          st.prefill_scratch.capacity_bytes(), stream);
                auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
                auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
                auto taps = (st.head && ps.record_taps) ? c.alloc<uint16_t>(n, num_taps_ * hidden)
                                                        : nn::Tensor<uint16_t>{};
                auto mrope_dev = ps.has_images ? c.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};
                nn::Tensor<int32_t> uva_tok_dev{};
                nn::Tensor<int32_t> uva_prev_dev{};
                if (st.front && use_direct_uva) {
                    uva_tok_dev = c.alloc<int32_t>(n, 1);
                    uva_prev_dev = c.alloc<int32_t>(k_max_ple_ngram, 1);
                    wait_penalty_h2d_all();
                    std::memcpy(state_->host_penalty_tokens_pinned, chunk_toks.data(),
                                static_cast<std::size_t>(n) * sizeof(int32_t));
                    std::array<int32_t, k_max_ple_ngram> pcur{};
                    pack_ple_prev(state_->host_penalty_tokens_pinned + n, ple_n_prev,
                                  build_slot_prev_after({}, pcur));
                    CUDA_CHECK(cudaMemcpyAsync(uva_tok_dev.data, state_->host_penalty_tokens_pinned,
                                               static_cast<std::size_t>(n) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(
                        uva_prev_dev.data, state_->host_penalty_tokens_pinned + n,
                        static_cast<std::size_t>(k_max_ple_ngram) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
                    st.penalty_h2d_done.record(stream);
                    st.penalty_h2d_in_flight = true;
                }
                if (ps.has_images) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        mrope_dev.data, ps.mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u,
                        static_cast<std::size_t>(n) * 3u * sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream));
                }
                if (st.front) {
                    auto sc = c.scope();
                    nn::Embedding emb{};
                    emb.table = weights_->stages[si].embed;
                    emb.paths = &cfg_.profile.precision.paths;
                    nn::Tensor<__nv_bfloat16> emb_out{};
                    if (weights_->embed_on_host) {
                        emb_out = emb.forward_host(c, safe_toks);
                    } else {
                        auto tok_dev = c.alloc<int32_t>(n, 1);
                        CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, c.stream));
                        emb_out = emb(c, tok_dev.data, n);
                    }
                    for (const EncodedPromptImage& ei : ps.encoded_imgs) {
                        const int ov_lo = std::max(pos0, ei.begin);
                        const int ov_hi = std::min(pos0 + n, ei.end);
                        if (ov_lo < ov_hi) {
                            const std::size_t row_bytes =
                                static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                            const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                              static_cast<std::size_t>(ov_lo - ei.begin) *
                                                  row_bytes;
                            auto* dst = reinterpret_cast<std::byte*>(emb_out.data) +
                                        static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                            CUDA_CHECK(cudaMemcpyAsync(
                                dst, src, static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                cudaMemcpyDeviceToDevice, c.stream));
                        }
                    }
                    kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                                  c.stream);
                } else {
                    links_[si - 1].copy(
                        prev_hc, hc_state.data,
                        static_cast<std::size_t>(n) * static_cast<std::size_t>(hc_dim) *
                            sizeof(__nv_bfloat16),
                        prev_stream, stream);
                }

                bool hc_norm_valid = false;
                bool hc_q8_valid = false;
                HcPrefillCache hc_cache = alloc_hc_prefill_cache(c, n, hc_norm);
                HcPrefillCache* const hc_cache_ptr = hc_cache.active ? &hc_cache : nullptr;
                const int pslot = use_prefill_ple_buf ? cur_ple_slot : -1;
                const auto psu = static_cast<std::size_t>(cur_ple_slot);
                for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
                    if (st.front && state_->has_ple && !use_direct_uva && il == ple_layer) {
                        if (ple_layer > 0) prepare_staged_ple_for_chunk();
                        if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                            st.prefill_ple_ready_event[psu].wait(stream);
                        } else {
                            st.ple_ready_event.wait(stream);
                        }
                    }
                    run_layer(c, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                              next_layer_norm_w(st, il, st.spec.layer_end, false), false, pos0,
                              nullptr, ps.has_images ? mrope_dev.data : nullptr, true, false, false,
                              (st.head && ps.record_taps) ? taps.data : nullptr, 0, 1, 1, slot,
                              pslot, use_direct_uva ? uva_tok_dev.data : nullptr,
                              use_direct_uva ? uva_prev_dev.data : nullptr, nullptr, hc_cache_ptr,
                              next_layer_hc(st, il, st.spec.layer_end, false));
                    if (st.front && state_->has_ple && !use_direct_uva && il == ple_layer) {
                        if (use_prefill_ple_buf && st.prefill_ple_dev_raw[psu]) {
                            st.prefill_ple_consumed_event[psu].record(stream);
                            st.prefill_ple_dev_in_use[psu] = true;
                        } else {
                            st.ple_consumed_event.record(stream);
                            st.ple_dev_in_use = true;
                        }
                    }
                }

                if (st.head) {
                    const int last_slot =
                        tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
                    if (ps.record_taps && last_slot >= 0) {
                        bool dummy_q8 = false;
                        (void)run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false,
                                         taps.data, num_taps_, last_slot, dummy_q8, &st,
                                         hc_cache_ptr);
                    }
                    if (done + n == total) {
                        auto last_hc = c.alloc<__nv_bfloat16>(1, hc_dim);
                        kernels_q4::select_row_bf16(hc_state.data, n - 1, hc_dim, last_hc.data,
                                                    c.stream);
                        bool dummy_q8 = false;
                        auto final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false,
                                                  false, nullptr, 0, -1, dummy_q8, &st);
                        float* const dst_logits = sl.first_logits_dev != nullptr
                                                      ? sl.first_logits_dev
                                                      : state_->dev_logits;
                        make_lm_head().forward(c, final_h, {dst_logits, 1, model_.vocab_size});
                        if (slot == 0 && state_->dev_logits != nullptr &&
                            dst_logits != state_->dev_logits) {
                            CUDA_CHECK(cudaMemcpyAsync(
                                state_->dev_logits, dst_logits,
                                static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                                cudaMemcpyDeviceToDevice, c.stream));
                        }
                        sl.has_first_logits = true;
                    }
                    if (ps.drafter != nullptr) {
                        const uint16_t* tap_ptr =
                            ps.record_taps
                                ? taps.data
                                : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data)
                                                 : nullptr);
                        ps.drafter->note_prompt_slot(slot, safe_toks, tap_ptr, pos0, c.stream);
                    }
                }
                prev_hc = hc_state.data;
                prev_stream = stream;
            }
        }

        sl.token_history.insert(sl.token_history.end(), chunk_toks.begin(), chunk_toks.end());
        push_prev_tokens(sl.prev_tokens, sl.prev_tokens_len, chunk_toks);
        sl.suffix.append(pos0, chunk_toks);
        ps.cursor += n;
        processed += n;
        sl.cur_pos = pos0 + n;
        if (kv::is_sealed(state_->kv_fmt)) {
            const int chunk_sealed =
                std::max(kv::k_seal_sink_tokens,
                         pos0 + n - kv::k_seal_distance_tokens + kv::k_seal_block_tokens - 1) /
                kv::k_seal_block_tokens;
            sl.sealed_blocks = std::max(sl.sealed_blocks, chunk_sealed);
        }
        if (use_prefill_ple_buf) {
            cur_ple_slot ^= 1;
            cur_ple_submitted = next_ple_submitted;
        }
    }

    const bool done_all = (ps.cursor >= total);
    if (done_all) {
        if (ps.has_images && !ps.encoded_imgs.empty()) {
            for (StageState& st : state_->stages) {
                const cuda::ScopedDevice guard(st.spec.device);
                cuda::sync_setup(st.stream.get());
            }
        }
        ps.clear();
    }
    if (slot == 0) {
        sync_slot0_to_legacy();
    }
    return PrefillSliceStatus{processed, done_all ? total : ps.cursor, total, done_all, false};
}

SlotStepResult Qwen4Runtime::begin_slot_decode(int slot, int max_new_tokens,
                                               const Sampling& sampling,
                                               std::span<const int32_t> prompt_ids,
                                               std::span<const int32_t> stop_ids,
                                               draft::Drafter* drafter, CancelToken cancel) {
    require_valid_slot(slot, "qwen4::begin_slot_decode");
    flush_pending_solo_gdn_fold();
    check_allreduce();

    const auto sl_idx = static_cast<std::size_t>(slot);
    SlotState& sl = state_->slots[sl_idx];
    if (sl.prefill.has_images && !sl.prefill.encoded_imgs.empty()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            cuda::sync_setup(st.stream.get());
        }
    }
    sl.prefill.clear();
    SlotDecodeState& dec = sl.decode;
    dec.clear();

    SlotStepResult res{};
    res.new_pos = sl.cur_pos;
    res.decode_graph_on = graphs_enabled_ && !perf::state().decode_graph.off;
    res.spec_graph_on = graphs_enabled_ && !perf::state().spec_graph.off;
    res.graph_off_reason =
        !graphs_enabled_
            ? "disabled by config"
            : (!res.decode_graph_on ? perf::state().decode_graph.reason
                                    : (!res.spec_graph_on ? perf::state().spec_graph.reason
                                                          : nullptr));
    res.drafter_synced = true;

    if (max_new_tokens <= 0) {
        res.finished = true;
        res.finish = FinishReason::length;
        return res;
    }
    if (cancel.is_requested()) {
        res.finished = true;
        res.finish = FinishReason::cancelled;
        return res;
    }

    const bool has_snaps =
        std::any_of(state_->stages.begin(), state_->stages.end(),
                    [](const StageState& st) { return static_cast<bool>(st.snap_arena); });

    dec.max_new_tokens = max_new_tokens;
    dec.samp = to_sampling_params(sampling);
    dec.greedy = (dec.samp.temperature <= 0.0f);
    dec.pen = to_penalty_params(sampling);
    dec.rng = kernels::head::SamplerRng{os::resolve_seed(sampling.seed), 0ULL};
    dec.stop_ids.assign(stop_ids.begin(), stop_ids.end());
    if (!sampling.forced.empty()) {
        sl.prefill.sanitized_tokens.assign(sampling.forced.begin(), sampling.forced.end());
    }
    dec.drafter = (drafter != nullptr && sampling.forced.empty() && has_snaps) ? drafter : nullptr;
    dec.use_spec = (dec.drafter != nullptr);

    const StageState& head = state_->head();
    const cuda::ScopedDevice head_guard(head.spec.device);
    const Stream hs = head.stream.get();
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};

    wait_penalty_h2d_all();
    init_slot_penalty_state(*state_, sl, model_.vocab_size, dec.pen, prompt_ids, hs);

    const float* const src_logits =
        (sl.has_first_logits && sl.first_logits_dev != nullptr)
            ? sl.first_logits_dev
            : (sl.ckpt_logits != nullptr ? sl.ckpt_logits : state_->dev_logits);
    SEPPIA_CHECK(src_logits != nullptr, "qwen4::begin_slot_decode: missing first-token logits");

    int32_t anchor = 0;
    if (!sl.prefill.sanitized_tokens.empty()) {
        if (dec.pen.active()) cuda::sync_download(hs);
        anchor = sl.prefill.sanitized_tokens[0];
    } else {
        const float* const eff_logits = apply_slot_single_row_penalty(
            *state_, sl, model_.vocab_size, src_logits, dec.pen, hs);
        nn::Ctx c =
            nn::Ctx::over(head.decode_scratch.data(), head.decode_scratch.capacity_bytes(), hs);
        nn::Sampler sampler{dec.samp};
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {eff_logits, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {eff_logits, 1, model_.vocab_size}, dec.rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
        anchor = *state_->host_out_token_pinned;
    }

    dec.generated = 1;
    dec.pending_anchor = anchor;
    dec.pending_draft_count = 0;
    sl.has_first_logits = false;
    {
        const std::array<int32_t, 1> anchor_arr{anchor};
        sl.suffix.append(sl.cur_pos, anchor_arr);
    }

    res.tokens[0] = anchor;
    res.token_count = 1;
    res.rounds = 0;
    res.new_pos = sl.cur_pos;

    const bool cancelled = cancel.is_requested();
    const bool hit_stop = is_stop_token(anchor, dec.stop_ids);
    const bool hit_len = (dec.generated >= dec.max_new_tokens);
    const bool hit_ctx = (sl.cur_pos >= state_->max_ctx);
    if (cancelled || hit_stop || hit_len || hit_ctx) {
        dec.active = false;
        dec.finished = true;
        dec.drafter_synced = true;
        res.finished = true;
        res.finish = finish_reason_of(cancelled, hit_stop, hit_len, false);
        res.drafter_synced = true;
        return res;
    }

    if (dec.pen.active()) {
        const std::array<int32_t, 1> rec{anchor};
        record_slot_penalty_tokens(*state_, sl, model_.vocab_size, rec, hs);
    }

    dec.active = true;
    dec.finished = false;
    dec.drafter_synced = true;

    if (dec.use_spec && dec.drafter != nullptr) {
        const uint64_t draft_seed =
            dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++);
        if (can_solo_tree_dflash2(dec.drafter, dec.pen.active(),
                                  !sl.prefill.sanitized_tokens.empty())) {
            auto* const df = dynamic_cast<dflash2::DFlash2*>(dec.drafter);
            sl.draft_policy.reset_request();
            dec.mega_draft_seed = dec.rng.seed ^ 0x9E3779B97F4A7C15ULL;
            const dflash2::TreeConfig tcfg = resolve_solo_tree_config(*df);
            const bool greedy_init = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
            const float draft_temp =
                greedy_init ? 0.0f : (dec.samp.temperature * dflash2::k_draft_temp_scale);
            (void)df->propose_tree_dev(anchor, nullptr, static_cast<int64_t>(sl.cur_pos), nullptr,
                                       draft_temp, greedy_init ? 0ULL : draft_seed, hs, slot,
                                       &tcfg);
            dec.pending_tree_on_device = true;
            dec.has_pending_tree = false;
            dec.has_pending_tree_evict = false;
            dec.has_pending_tree_meta = false;
            dec.has_pending_proposal = false;
        } else {
            dec.pending_prop = dec.drafter->propose_slot(slot, anchor, sl.cur_pos,
                                                         dec.samp.temperature, draft_seed, hs);
            dec.has_pending_proposal = true;
        }
    }

    return res;
}

bool Qwen4Runtime::try_step_batch_tree(std::span<const int> run_slots,
                                       std::span<const int> run_out_idx, int active_B,
                                       std::span<SlotStepResult> results) {
    if (active_B < 2 || active_B > 4 || is_tp() || state_ == nullptr ||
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

    StageState& st = state_->stages[0];
    if (st.dev_batch_tree == nullptr || st.dev_batch_tree_commit == nullptr ||
        st.dev_tree_verify == nullptr || state_->host_batch_tree_ring_pinned == nullptr ||
        state_->host_batch_tree_commit_ring_pinned == nullptr ||
        state_->host_tree_verify_pinned == nullptr || state_->host_tree_spec_pinned == nullptr) {
        return false;
    }

    dflash2::DFlash2* df = nullptr;
    bool all_greedy = true;
    int min_rem = state_->max_ctx;
    int max_k_req = 1;
    bool all_topk_pruned_ok = true;
    for (int b = 0; b < active_B; ++b) {
        const int slot = run_slots[static_cast<std::size_t>(b)];
        const SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        const SlotDecodeState& dec = sl.decode;
        const bool is_forced =
            static_cast<std::size_t>(dec.generated) < sl.prefill.sanitized_tokens.size();
        if (!dec.use_spec || dec.drafter == nullptr || dec.pen.active() || is_forced) {
            return false;
        }
        auto* const lane_df = dynamic_cast<dflash2::DFlash2*>(dec.drafter);
        if (lane_df == nullptr || !lane_df->supports_tree_mode()) return false;
        if (df == nullptr) {
            df = lane_df;
        } else if (df != lane_df) {
            return false;
        }
        const int rem = std::min(state_->max_ctx - sl.cur_pos, dec.max_new_tokens - dec.generated);
        min_rem = std::min(min_rem, rem);
        const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
        if (!lane_greedy) {
            all_greedy = false;
            if (dec.samp.top_k < 1 || dec.samp.top_k > kernels::head::pruned::k_max_top_k) {
                all_topk_pruned_ok = false;
            } else {
                max_k_req = std::max(max_k_req, dec.samp.top_k);
            }
        }
    }
    if (df == nullptr) return false;

    const int b_bucket = bucket_batch_size(active_B);
    const int max_nodes =
        std::min({min_rem, df->config().block_size, k_max_decode_m,
                  draft::DraftPolicy::k_max_batch_tree_nodes,
                  state_->max_decode_rows / std::max(1, b_bucket)});
    const int N = batch_draft_policy_.choose_batch_tree_nodes(active_B, max_nodes, all_greedy);
    if (N < draft::DraftPolicy::k_min_batch_tree_nodes || N > k_max_decode_m ||
        b_bucket * N > state_->max_decode_rows ||
        b_bucket * N > kernels::dense::k_max_batched_decode_m) {
        return false;
    }

    flush_pending_solo_gdn_fold();

    const cuda::ScopedDevice guard(st.spec.device);
    const Stream s = st.stream.get();
    const dflash2::TreeConfig base_tcfg = df->tree_config();

    std::array<dflash2::TreeSpec, kernels_q4::k_max_batch> lane_specs{};
    std::array<bool, kernels_q4::k_max_batch> have_spec{};
    bool need_d2h_existing = false;
    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const int slot = run_slots[bu];
        SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        SlotDecodeState& dec = sl.decode;
        if (dec.has_pending_tree && dflash2::validate_tree_spec(dec.pending_tree_spec) &&
            dec.pending_tree_spec.tokens[0] == dec.pending_anchor &&
            dec.pending_tree_spec.count >= N) {
            lane_specs[bu] = trim_tree_prefix(dec.pending_tree_spec, N);
            have_spec[bu] = true;
            dec.has_pending_tree = false;
            dec.pending_tree_on_device = false;
        } else if (dec.pending_tree_on_device) {
            const dflash2::TreeProposal tp = df->tree_proposal_buffers_slot(slot);
            if (tp.tree_spec_dev != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(&state_->host_tree_spec_pinned[b], tp.tree_spec_dev,
                                           sizeof(dflash2::TreeSpec), cudaMemcpyDeviceToHost, s));
                need_d2h_existing = true;
            }
            dec.pending_tree_on_device = false;
            dec.has_pending_tree = false;
        }
    }
    if (need_d2h_existing) {
        cuda::sync_download(s);
        for (int b = 0; b < active_B; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            if (have_spec[bu]) continue;
            const SlotDecodeState& dec =
                state_->slots[static_cast<std::size_t>(run_slots[bu])].decode;
            const dflash2::TreeSpec& sp = state_->host_tree_spec_pinned[b];
            if (dflash2::validate_tree_spec(sp) && sp.tokens[0] == dec.pending_anchor &&
                sp.count >= N) {
                lane_specs[bu] = trim_tree_prefix(sp, N);
                have_spec[bu] = true;
            }
        }
    }

    std::array<dflash2::BatchTreeReq, kernels_q4::k_max_batch> miss_reqs{};
    std::array<int, kernels_q4::k_max_batch> miss_lanes{};
    int miss_n = 0;
    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        if (have_spec[bu]) continue;
        const int slot = run_slots[bu];
        SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        SlotDecodeState& dec = sl.decode;
        const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
        const float draft_temp =
            lane_greedy ? 0.0f : (dec.samp.temperature * dflash2::k_draft_temp_scale);
        dflash2::BatchTreeReq r{};
        r.slot = slot;
        r.anchor_token = dec.pending_anchor;
        r.anchor_dev = nullptr;
        r.token_pos = sl.cur_pos;
        r.temperature = draft_temp;
        r.seed = dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++);
        r.target_nodes = N;
        r.tree_temp = base_tcfg.temp;
        r.depth_decay = base_tcfg.depth_decay;
        r.max_width = base_tcfg.max_width;
        miss_reqs[static_cast<std::size_t>(miss_n)] = r;
        miss_lanes[static_cast<std::size_t>(miss_n)] = b;
        ++miss_n;
    }
    if (miss_n > 0) {
        df->propose_batch_tree_dev(
            std::span<const dflash2::BatchTreeReq>(miss_reqs.data(), static_cast<std::size_t>(miss_n)),
            s);
        for (int i = 0; i < miss_n; ++i) {
            const int b = miss_lanes[static_cast<std::size_t>(i)];
            const int slot = run_slots[static_cast<std::size_t>(b)];
            const dflash2::TreeProposal tp = df->tree_proposal_buffers_slot(slot);
            CUDA_CHECK(cudaMemcpyAsync(&state_->host_tree_spec_pinned[b], tp.tree_spec_dev,
                                       sizeof(dflash2::TreeSpec), cudaMemcpyDeviceToHost, s));
        }
        cuda::sync_download(s);
        for (int i = 0; i < miss_n; ++i) {
            const int b = miss_lanes[static_cast<std::size_t>(i)];
            const auto bu = static_cast<std::size_t>(b);
            const SlotDecodeState& dec =
                state_->slots[static_cast<std::size_t>(run_slots[bu])].decode;
            const dflash2::TreeSpec& sp = state_->host_tree_spec_pinned[b];
            if (dflash2::validate_tree_spec(sp) && sp.tokens[0] == dec.pending_anchor &&
                sp.count >= 1) {
                lane_specs[bu] = trim_tree_prefix(sp, std::min(sp.count, N));
            } else {
                const std::array<int32_t, 1> root_tok{dec.pending_anchor};
                lane_specs[bu] = dflash2::make_linear_tree_spec(1, root_tok);
            }
            have_spec[bu] = true;
        }
    }

    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;
    const int ple_n_prev =
        state_->has_ple ? std::max(0, weights_->ple_table.params().ngram_size - 1) : 0;

    std::array<int, kernels_q4::k_max_batch> round_pos_arr{};
    std::array<int, kernels_q4::k_max_batch> rope_pos_arr{};
    int max_end_pos = 0;
    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const SlotState& sl = state_->slots[static_cast<std::size_t>(run_slots[bu])];
        round_pos_arr[bu] = sl.cur_pos;
        rope_pos_arr[bu] =
            static_cast<int>(static_cast<int64_t>(sl.cur_pos) + sl.rope_pos_delta);
        max_end_pos = std::max(max_end_pos, sl.cur_pos + lane_specs[bu].count);
    }
    const bool batch_sparse = (max_end_pos > idx_budget && top_blocks > 0);

    BatchInputStageSlot batch_in{};
    BatchTreeStageSlot batch_tree{};
    for (int b = 0; b < kernels_q4::k_max_batch; ++b) {
        if (b < active_B) {
            const auto bu = static_cast<std::size_t>(b);
            const int slot = run_slots[bu];
            const SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
            const dflash2::TreeSpec& sp = lane_specs[bu];
            const int mv = sp.count;
            const int pos0 = round_pos_arr[bu];
            const int rope_pos0 = rope_pos_arr[bu];
            const int end_pos = pos0 + mv;
            const int qsa_blocks = kernels::attn::qsa_committed_blocks(pos0, 0, idx_ratio, true);
            int eff_splits = 1;
            if (batch_sparse) {
                const int eff_keys =
                    std::min(end_pos, std::max(idx_budget, top_blocks * idx_ratio));
                eff_splits = std::clamp(math::ceil_div(std::max(1, eff_keys), 32), 1,
                                        kernels::attn::k_gqa_max_splits);
            } else {
                eff_splits = std::clamp(math::ceil_div(std::max(1, end_pos), 16), 1,
                                        kernels::attn::k_gqa_max_splits);
            }
            batch_in.attn_lanes[b] =
                kernels::attn::AttnLaneControl{slot, 1, pos0, rope_pos0, mv, qsa_blocks, eff_splits};
            batch_in.gdn_lanes[b] = kernels::gdn::BatchLaneControl{slot, 1, mv, -1};
            batch_in.q4_lanes[b] =
                kernels_q4::Qwen4BatchLaneDesc{slot, 1, pos0, rope_pos0, mv, -1};
            batch_in.pen_params[b] = kernels_q4::PenaltyParams{1.0f, 0.0f, 0.0f};
            batch_tree.num_nodes[b] = mv;
            batch_tree.active[b] = 1;
            for (int j = 0; j < N; ++j) {
                if (j < mv) {
                    batch_in.tokens[b * N + j] = sp.tokens[j];
                    batch_tree.parents_i8[b * N + j] = sp.parent[j];
                    batch_tree.parents_i32[b * N + j] = static_cast<int32_t>(sp.parent[j]);
                    batch_tree.depths_i32[b * N + j] = static_cast<int32_t>(sp.depth[j]);
                    batch_tree.attn_masks[b * N + j] = sp.attn_mask[j];
                } else {
                    batch_in.tokens[b * N + j] = sp.tokens[0];
                    batch_tree.parents_i8[b * N + j] = -1;
                    batch_tree.parents_i32[b * N + j] = -1;
                    batch_tree.depths_i32[b * N + j] = 0;
                    batch_tree.attn_masks[b * N + j] = 1ULL;
                }
            }
            if (state_->has_ple) {
                pack_ple_prev(batch_in.ple_prev + b * k_max_ple_ngram, ple_n_prev,
                              slot_ple_prev_span(sl, ple_n_prev));
            }
        } else {
            batch_in.attn_lanes[b] =
                kernels::attn::AttnLaneControl{state_->dummy_slot, 0, 0, 0, 0, 0, 1};
            batch_in.gdn_lanes[b] = kernels::gdn::BatchLaneControl{state_->dummy_slot, 0, 0, -1};
            batch_in.q4_lanes[b] =
                kernels_q4::Qwen4BatchLaneDesc{state_->dummy_slot, 0, 0, 0, 0, -1};
            batch_in.pen_params[b] = kernels_q4::PenaltyParams{1.0f, 0.0f, 0.0f};
            batch_tree.num_nodes[b] = 0;
            batch_tree.active[b] = 0;
            for (int j = 0; j < k_max_ple_ngram; ++j) {
                batch_in.ple_prev[b * k_max_ple_ngram + j] = -1;
            }
        }
    }

    const int m_total = b_bucket * N;
    HeadMode batch_hm = HeadMode::full_logits;
    int batch_top_k = 0;
    if (all_greedy) {
        const HeadMode cand = select_unsharded_head_mode(m_total, true, 1, false);
        if (cand == HeadMode::pruned_argmax || cand == HeadMode::fused_argmax) {
            batch_hm = cand;
        }
    } else if (all_topk_pruned_ok) {
        const HeadMode cand = select_unsharded_head_mode(m_total, false, max_k_req, false);
        if (cand == HeadMode::pruned_topk) {
            batch_hm = HeadMode::pruned_topk;
            batch_top_k = max_k_req;
        }
    }

    const auto round_t0 = std::chrono::steady_clock::now();
    bool graph_ok = graphs_enabled_;
    const char* graph_err = graphs_enabled_ ? nullptr : "disabled by config";
    (void)run_decode_batch_impl(b_bucket, N, batch_in, graphs_enabled_, true, max_end_pos, graph_ok,
                                graph_err, batch_hm, batch_top_k, &batch_tree);
    const bool step_dec_graph_on = graphs_enabled_ && !perf::state().decode_graph.off;
    const bool step_spec_graph_on = graph_ok;
    const char* const step_graph_err =
        !graph_ok ? graph_err
                  : (!step_dec_graph_on ? perf::state().decode_graph.reason : nullptr);

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    if (batch_hm == HeadMode::pruned_argmax || batch_hm == HeadMode::fused_argmax) {
        kernels::head::VerifyTreeGreedyBatchedArgs vgb{};
        vgb.target_argmax_dev = state_->dev_argmax;
        vgb.tree_tokens_dev = st.dev_batch_input->tokens;
        vgb.tree_parents_dev = st.dev_batch_tree->parents_i32;
        vgb.num_nodes_dev = st.dev_batch_tree->num_nodes;
        vgb.active_dev = st.dev_batch_tree->active;
        vgb.b_bucket = b_bucket;
        vgb.m_stride = N;
        vgb.out = st.dev_tree_verify;
        kernels::head::verify_tree_greedy_batched(vgb, s);
        CUDA_CHECK(cudaMemcpyAsync(
            state_->host_tree_verify_pinned, st.dev_tree_verify,
            static_cast<std::size_t>(active_B) * sizeof(kernels::head::TreeVerifyResult),
            cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
    } else if (batch_hm == HeadMode::pruned_topk) {
        const std::size_t elems =
            static_cast<std::size_t>(m_total) * static_cast<std::size_t>(batch_top_k);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_ids_pinned, state_->dev_topk_ids,
                                   elems * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_vals_pinned, state_->dev_topk_vals,
                                   elems * sizeof(float), cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
        for (int b = 0; b < active_B; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            SlotDecodeState& dec = state_->slots[static_cast<std::size_t>(run_slots[bu])].decode;
            const int mv = lane_specs[bu].count;
            std::array<int32_t, k_max_decode_m> par_i32{};
            for (int j = 0; j < mv; ++j) {
                par_i32[static_cast<std::size_t>(j)] = static_cast<int32_t>(lane_specs[bu].parent[j]);
            }
            const int32_t* const lane_ids =
                state_->host_topk_ids_pinned +
                static_cast<std::size_t>(b * N) * static_cast<std::size_t>(batch_top_k);
            const float* const lane_vals =
                state_->host_topk_vals_pinned +
                static_cast<std::size_t>(b * N) * static_cast<std::size_t>(batch_top_k);
            const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
            const int lane_k = lane_greedy ? 1 : dec.samp.top_k;
            state_->host_tree_verify_pinned[b] =
                verify_tree_topk_host(lane_ids, lane_vals, mv, lane_k, batch_top_k,
                                      lane_specs[bu].tokens, par_i32.data(), dec.samp, dec.rng);
        }
    } else {
        for (int b = 0; b < active_B; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const int slot = run_slots[bu];
            SlotDecodeState& dec = state_->slots[static_cast<std::size_t>(slot)].decode;
            const int mv = lane_specs[bu].count;
            const float* const lane_logits =
                state_->dev_logits +
                static_cast<std::size_t>(b * N) * static_cast<std::size_t>(model_.vocab_size);
            const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
            if (lane_greedy) {
                kernels::head::VerifyTreeGreedyArgs vg{};
                vg.target_logits_dev = lane_logits;
                vg.vocab = model_.vocab_size;
                vg.logits_stride_elems = model_.vocab_size;
                vg.tree_tokens_dev = st.dev_batch_input->tokens + b * N;
                vg.tree_parents_dev = st.dev_batch_tree->parents_i32 + b * N;
                vg.num_nodes = mv;
                vg.out = &st.dev_tree_verify[b];
                kernels::head::verify_tree_greedy(vg, s);
            } else {
                kernels::head::VerifyTreeStochasticArgs vs{};
                vs.target_logits_dev = lane_logits;
                vs.vocab = model_.vocab_size;
                vs.target_stride_elems = model_.vocab_size;
                vs.params = dec.samp;
                vs.tree_tokens_dev = st.dev_batch_input->tokens + b * N;
                vs.tree_parents_dev = st.dev_batch_tree->parents_i32 + b * N;
                vs.draft_probs_dev = nullptr;
                vs.num_nodes = mv;
                vs.rng_seed = dec.rng.seed;
                vs.rng_counter = dec.rng.counter;
                dec.rng.counter += 2ULL;
                vs.scratch_probs_f32 =
                    state_->verify_probs +
                    static_cast<std::size_t>(b * N) * static_cast<std::size_t>(model_.vocab_size);
                vs.scratch_resid_f32 =
                    state_->verify_resid +
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(model_.vocab_size);
                vs.out = &st.dev_tree_verify[b];
                vs.ws = hws;
                kernels::head::verify_tree_stochastic(vs, s);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            state_->host_tree_verify_pinned, st.dev_tree_verify,
            static_cast<std::size_t>(active_B) * sizeof(kernels::head::TreeVerifyResult),
            cudaMemcpyDeviceToHost, s));
        cuda::sync_download(s);
    }

    const double round_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - round_t0)
            .count();

    BatchTreeCommitSlot commit_slot{};
    std::array<int, kernels_q4::k_max_batch> accepted_arr{};
    std::array<int, kernels_q4::k_max_batch> emit_n_arr{};
    std::array<int, kernels_q4::k_max_batch> keep_len_arr{};
    std::array<bool, kernels_q4::k_max_batch> terminal_arr{};
    std::array<FinishReason, kernels_q4::k_max_batch> finish_arr{};
    std::array<int32_t, kernels_q4::k_max_batch> next_anchor_arr{};
    std::array<std::array<int32_t, k_max_decode_m>, kernels_q4::k_max_batch> committed_toks{};
    int total_acc = 0;
    int total_emitted = 0;

    for (int b = 0; b < kernels_q4::k_max_batch; ++b) {
        if (b < active_B) {
            const auto bu = static_cast<std::size_t>(b);
            const int slot = run_slots[bu];
            const SlotDecodeState& dec = state_->slots[static_cast<std::size_t>(slot)].decode;
            const int mv = lane_specs[bu].count;
            const kernels::head::TreeVerifyResult& tv = state_->host_tree_verify_pinned[b];
            const int acc = std::clamp(tv.accepted_count, 0, mv - 1);
            const int round_len = acc + 1;
            bool hit_stop = false;
            int emit_n = 0;
            for (int i = 0; i < round_len; ++i) {
                if (dec.generated + emit_n >= dec.max_new_tokens) break;
                const int32_t tok = tv.accepted_tokens[i];
                committed_toks[bu][static_cast<std::size_t>(emit_n++)] = tok;
                if (is_stop_token(tok, dec.stop_ids)) {
                    hit_stop = true;
                    break;
                }
            }
            const int keep_len = std::max(1, emit_n);
            const int new_pos = round_pos_arr[bu] + keep_len;
            const bool hit_len = (dec.generated + emit_n >= dec.max_new_tokens);
            const bool hit_ctx =
                (round_pos_arr[bu] + emit_n >= state_->max_ctx) || (new_pos >= state_->max_ctx);
            const bool terminal = hit_stop || hit_len || hit_ctx;

            accepted_arr[bu] = acc;
            emit_n_arr[bu] = emit_n;
            keep_len_arr[bu] = keep_len;
            terminal_arr[bu] = terminal;
            finish_arr[bu] = finish_reason_of(false, hit_stop, hit_len, false);
            next_anchor_arr[bu] = tv.bonus_token;
            total_acc += acc;
            total_emitted += emit_n;

            commit_slot.attn_lanes[b] = kernels::attn::AttnLaneControl{
                slot, 1, round_pos_arr[bu], rope_pos_arr[bu], keep_len, 0, 1, keep_len - 1};
            commit_slot.gdn_lanes[b] =
                kernels::gdn::BatchLaneControl{slot, 1, mv, keep_len - 1};
            commit_slot.q4_lanes[b] = kernels_q4::Qwen4BatchLaneDesc{
                slot, 1, round_pos_arr[bu], rope_pos_arr[bu], keep_len, keep_len - 1};
            commit_slot.path_lens[b] = keep_len;
            for (int j = 0; j < keep_len; ++j) {
                commit_slot.path_nodes[b * N + j] =
                    std::clamp(tv.accepted_path_nodes[j], 0, mv - 1);
            }
        } else {
            commit_slot.attn_lanes[b] =
                kernels::attn::AttnLaneControl{state_->dummy_slot, 0, 0, 0, 0, 0, 1, -1};
            commit_slot.gdn_lanes[b] =
                kernels::gdn::BatchLaneControl{state_->dummy_slot, 0, 0, -1};
            commit_slot.q4_lanes[b] =
                kernels_q4::Qwen4BatchLaneDesc{state_->dummy_slot, 0, 0, 0, 0, -1};
            commit_slot.path_lens[b] = 0;
        }
    }

    const auto cr = static_cast<std::size_t>(state_->batch_tree_commit_ring_slot);
    state_->batch_tree_commit_ring_slot =
        (state_->batch_tree_commit_ring_slot + 1) % k_input_stage_slots;
    if (st.batch_tree_commit_h2d_in_flight[cr]) {
        st.batch_tree_commit_h2d_done[cr].sync();
        st.batch_tree_commit_h2d_in_flight[cr] = false;
    }
    BatchTreeCommitSlot* const host_tc = &state_->host_batch_tree_commit_ring_pinned[cr];
    *host_tc = commit_slot;
    CUDA_CHECK(cudaMemcpyAsync(st.dev_batch_tree_commit, host_tc, sizeof(BatchTreeCommitSlot),
                               cudaMemcpyHostToDevice, s));
    st.batch_tree_commit_h2d_done[cr].record(s);
    st.batch_tree_commit_h2d_in_flight[cr] = true;

    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    if (!st.gdn_layers.empty()) {
        kernels::gdn::BatchTreeReplayCommitParams bp = st.gdn_batch_tree_replay_params;
        bp.b_bucket = b_bucket;
        bp.m_stride = N;
        bp.path_stride = N;
        bp.commit_conv = true;
        bp.lanes_dev = st.dev_batch_tree_commit->gdn_lanes;
        bp.path_nodes_dev = st.dev_batch_tree_commit->path_nodes;
        bp.path_lens_dev = st.dev_batch_tree_commit->path_lens;
        kernels::gdn::commit_replay_tree_batched(bp, s);
    }
    if (state_->has_ple && st.ple_conv_in_stash != nullptr && st.d_ple_conv_states != nullptr) {
        kernels_q4::ple_dilated_conv1d_commit_tree_batched(
            st.ple_conv_in_stash, st.d_ple_conv_states, st.dev_batch_tree_commit->q4_lanes,
            st.dev_batch_tree_commit->path_nodes, N, st.dev_batch_tree_commit->path_lens, b_bucket,
            N, hc_dim, s);
    }

    const int nf = st.num_full();
    if (nf > 0) {
        const StageWeights& sw = weights_->stages[0];
        const int iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;
        const int idx_kv = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
        const int rotary_dim = model_.effective_rotary_dim();
        const kernels::attn::GqaShape gqa_shape{
            .q_heads = local_model_.q_heads,
            .kv_heads = local_model_.kv_heads,
            .head_dim = local_model_.head_dim,
        };
        for (int i = 0; i < nf; ++i) {
            const int il = st.full_layers[static_cast<std::size_t>(i)];
            const LayerWeights& lw = sw.layers[static_cast<std::size_t>(il)];
            const auto f = static_cast<std::size_t>(full_attn_index(il, iv));
            kernels::attn::GqaCompactTreeKvBatched cmp{};
            cmp.format = state_->kv_fmt;
            cmp.b_bucket = b_bucket;
            cmp.m_stride = N;
            cmp.path_stride = N;
            cmp.lanes_dev = st.dev_batch_tree_commit->attn_lanes;
            cmp.slots_dev = st.d_attn_slots[f];
            cmp.path_nodes_dev = st.dev_batch_tree_commit->path_nodes;
            cmp.path_lens_dev = st.dev_batch_tree_commit->path_lens;
            cmp.shape = gqa_shape;
            kernels::attn::gqa_compact_tree_kv_batched(cmp, s);

            if (st.tree_k_idx_stash[f] != nullptr && st.tree_k_idx_gathered != nullptr) {
                kernels_q4::gather_tree_taps_batched_bf16(
                    reinterpret_cast<const uint16_t*>(st.tree_k_idx_stash[f]),
                    reinterpret_cast<uint16_t*>(st.tree_k_idx_gathered),
                    st.dev_batch_tree_commit->q4_lanes, st.dev_batch_tree_commit->path_nodes, N,
                    st.dev_batch_tree_commit->path_lens, b_bucket, N, N, idx_kv * idx_hd, s);
                kernels::attn::QsaIndexAppendBatched app{};
                app.k_raw = st.tree_k_idx_gathered;
                app.k_raw_row_stride = idx_kv * idx_hd;
                app.k_norm_weight = lw.qsa.idx_k_norm;
                app.norm_eps = model_.rms_norm_eps;
                app.rotary_dim = rotary_dim;
                app.rope_theta = model_.rope_theta;
                app.head_dim = idx_hd;
                app.compress_ratio = idx_ratio;
                app.b_bucket = b_bucket;
                app.m_stride = N;
                app.lanes_dev = st.dev_batch_tree_commit->attn_lanes;
                app.slots_dev = st.d_attn_slots[f];
                app.record_tail_snap = false;
                kernels::attn::qsa_index_append_only_batched(app, s);
            }
        }
    }

    const int tap_cols = num_taps_ * model_.hidden;
    const bool has_taps =
        df->has_taps() && state_->dev_taps != nullptr && num_taps_ > 0 &&
        st.dev_batch_taps_gathered != nullptr;
    if (has_taps) {
        kernels_q4::gather_tree_taps_batched_bf16(
            state_->dev_taps, st.dev_batch_taps_gathered, st.dev_batch_tree_commit->q4_lanes,
            st.dev_batch_tree_commit->path_nodes, N, st.dev_batch_tree_commit->path_lens, b_bucket,
            N, N, tap_cols, s);
    }

    std::array<draft::BatchAdvanceReq, kernels_q4::k_max_batch> tap_reqs{};
    int tap_req_n = 0;
    std::array<int, kernels_q4::k_max_batch> cont_slots{};
    int cont_n = 0;
    int next_min_rem = state_->max_ctx;
    bool next_all_greedy = true;
    bool touched_slot0 = false;

    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const int slot = run_slots[bu];
        if (slot == 0) touched_slot0 = true;
        SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        SlotDecodeState& dec = sl.decode;
        const int emit_n = emit_n_arr[bu];
        const int keep_len = keep_len_arr[bu];
        const int new_pos = round_pos_arr[bu] + keep_len;

        std::array<int32_t, k_max_decode_m> mat_toks{};
        for (int j = 0; j < keep_len; ++j) {
            const int node = commit_slot.path_nodes[b * N + j];
            mat_toks[static_cast<std::size_t>(j)] = lane_specs[bu].tokens[node];
        }
        const std::span<const int32_t> mat_span(mat_toks.data(), static_cast<std::size_t>(keep_len));
        sl.token_history.insert(sl.token_history.end(), mat_span.begin(), mat_span.end());
        push_prev_tokens(sl.prev_tokens, sl.prev_tokens_len, mat_span);
        const std::span<const int32_t> emit_span(committed_toks[bu].data(),
                                                 static_cast<std::size_t>(emit_n));
        sl.suffix.append(round_pos_arr[bu] + 1, emit_span);
        sl.cur_pos = new_pos;
        seal_slot_committed_blocks(slot, new_pos);
        dec.generated += emit_n;

        if (has_taps) {
            draft::BatchAdvanceReq tr{};
            tr.slot = slot;
            tr.verified_tokens = emit_span;
            tr.verified_taps_bf16_dev =
                st.dev_batch_taps_gathered +
                static_cast<std::size_t>(b * N) * static_cast<std::size_t>(tap_cols);
            tr.first_verified_pos = round_pos_arr[bu] + 1;
            tr.skip_draft = true;
            tap_reqs[static_cast<std::size_t>(tap_req_n++)] = tr;
        } else {
            df->observe_tokens(emit_span);
            df->set_slot_length(slot, new_pos);
        }

        SlotStepResult& out_res = results[static_cast<std::size_t>(run_out_idx[bu])];
        out_res = SlotStepResult{};
        for (int i = 0; i < emit_n; ++i) {
            out_res.tokens[static_cast<std::size_t>(i)] =
                committed_toks[bu][static_cast<std::size_t>(i)];
        }
        out_res.token_count = emit_n;
        out_res.draft_proposed = std::max(0, lane_specs[bu].count - 1);
        out_res.draft_accepted = accepted_arr[bu];
        out_res.rounds = 1;
        out_res.new_pos = new_pos;
        out_res.decode_graph_on = step_dec_graph_on;
        out_res.spec_graph_on = step_spec_graph_on;
        out_res.graph_off_reason = step_graph_err;
        out_res.drafter_synced = true;

        if (terminal_arr[bu]) {
            dec.active = false;
            dec.finished = true;
            dec.has_pending_proposal = false;
            dec.has_pending_tree = false;
            dec.pending_tree_on_device = false;
            dec.drafter_synced = true;
            out_res.finished = true;
            out_res.finish = finish_arr[bu];
        } else {
            dec.pending_anchor = next_anchor_arr[bu];
            dec.has_pending_proposal = false;
            dec.has_pending_tree = false;
            dec.pending_tree_on_device = false;
            out_res.finished = false;
            cont_slots[static_cast<std::size_t>(cont_n++)] = slot;
            const int rem =
                std::min(state_->max_ctx - new_pos, dec.max_new_tokens - dec.generated);
            next_min_rem = std::min(next_min_rem, rem);
            if (!(dec.samp.temperature <= 0.0f || dec.samp.top_k == 1)) next_all_greedy = false;
        }
    }

    if (tap_req_n > 0) {
        df->advance_batch(
            std::span<const draft::BatchAdvanceReq>(tap_reqs.data(),
                                                    static_cast<std::size_t>(tap_req_n)),
            s);
    }

    if (round_ms > 0.0) {
        batch_draft_policy_.observe_cost(m_total, round_ms);
        batch_draft_policy_.observe_batch_spec_round(active_B, total_emitted, round_ms);
    }
    batch_draft_policy_.observe_batch_tree_accept(
        N, static_cast<double>(total_acc) / static_cast<double>(active_B));

    if (cont_n >= 2) {
        const int next_b = bucket_batch_size(cont_n);
        const int next_max =
            std::min({next_min_rem, df->config().block_size, k_max_decode_m,
                      draft::DraftPolicy::k_max_batch_tree_nodes,
                      state_->max_decode_rows / std::max(1, next_b)});
        const int next_N =
            batch_draft_policy_.choose_batch_tree_nodes(cont_n, next_max, next_all_greedy);
        if (next_N >= draft::DraftPolicy::k_min_batch_tree_nodes) {
            std::array<dflash2::BatchTreeReq, kernels_q4::k_max_batch> next_reqs{};
            for (int i = 0; i < cont_n; ++i) {
                const int slot = cont_slots[static_cast<std::size_t>(i)];
                SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
                SlotDecodeState& dec = sl.decode;
                const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
                const float draft_temp =
                    lane_greedy ? 0.0f : (dec.samp.temperature * dflash2::k_draft_temp_scale);
                dflash2::BatchTreeReq r{};
                r.slot = slot;
                r.anchor_token = dec.pending_anchor;
                r.anchor_dev = nullptr;
                r.token_pos = sl.cur_pos;
                r.temperature = draft_temp;
                r.seed = dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++);
                r.target_nodes = next_N;
                r.tree_temp = base_tcfg.temp;
                r.depth_decay = base_tcfg.depth_decay;
                r.max_width = base_tcfg.max_width;
                next_reqs[static_cast<std::size_t>(i)] = r;
                dec.pending_tree_on_device = true;
            }
            df->propose_batch_tree_dev(std::span<const dflash2::BatchTreeReq>(
                                           next_reqs.data(), static_cast<std::size_t>(cont_n)),
                                       s);
        }
    } else if (cont_n == 1) {
        const int slot = cont_slots[0];
        SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        SlotDecodeState& dec = sl.decode;
        if (can_solo_tree_dflash2(dec.drafter, dec.pen.active(),
                                  !sl.prefill.sanitized_tokens.empty())) {
            const dflash2::TreeConfig tcfg = resolve_solo_tree_config(*df);
            const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
            const float draft_temp =
                lane_greedy ? 0.0f : (dec.samp.temperature * dflash2::k_draft_temp_scale);
            const uint64_t draft_seed =
                dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++);
            (void)df->propose_tree_dev(dec.pending_anchor, nullptr,
                                       static_cast<int64_t>(sl.cur_pos), nullptr, draft_temp,
                                       draft_seed, s, slot, &tcfg);
            dec.pending_tree_on_device = true;
        }
    }

    if (touched_slot0) {
        sync_slot0_to_legacy();
    }
    return true;
}

void Qwen4Runtime::step_decode_batch(std::span<const int> active_slots,
                                     std::span<SlotStepResult> results) {
    SEPPIA_CHECK(results.size() >= active_slots.size(),
                 "qwen4::step_decode_batch: results span smaller than active_slots");
    if (active_slots.empty()) return;

    const int raw_B = static_cast<int>(active_slots.size());
    SEPPIA_CHECK(raw_B <= num_slots_ && raw_B <= kernels_q4::k_max_batch,
                 "qwen4::step_decode_batch: active_slots exceeds slot capacity");
    check_allreduce();

    std::array<bool, kernels_q4::k_max_batch> seen_slot{};
    std::array<int, kernels_q4::k_max_batch> run_slots{};
    std::array<int, kernels_q4::k_max_batch> run_out_idx{};
    int active_B = 0;

    const bool default_dec_graph_on = graphs_enabled_ && !perf::state().decode_graph.off;
    const bool default_spec_graph_on = graphs_enabled_ && !perf::state().spec_graph.off;
    const char* const default_graph_reason =
        !graphs_enabled_
            ? "disabled by config"
            : (!default_dec_graph_on ? perf::state().decode_graph.reason
                                     : (!default_spec_graph_on ? perf::state().spec_graph.reason
                                                               : nullptr));

    for (int i = 0; i < raw_B; ++i) {
        const int slot = active_slots[static_cast<std::size_t>(i)];
        require_valid_slot(slot, "qwen4::step_decode_batch");
        const auto sl_u = static_cast<std::size_t>(slot);
        SEPPIA_CHECK(sl_u < seen_slot.size() && !seen_slot[sl_u],
                     "qwen4::step_decode_batch: duplicate slot in active_slots");
        seen_slot[sl_u] = true;

        SlotState& sl = state_->slots[sl_u];
        SlotDecodeState& dec = sl.decode;
        SEPPIA_CHECK(dec.active && !dec.finished,
                     "qwen4::step_decode_batch: slot is not in active decode phase");

        if (sl.cur_pos >= state_->max_ctx || dec.generated >= dec.max_new_tokens) {
            SlotStepResult& out_res = results[static_cast<std::size_t>(i)];
            out_res = SlotStepResult{};
            out_res.new_pos = sl.cur_pos;
            out_res.finished = true;
            out_res.finish =
                (dec.generated >= dec.max_new_tokens) ? FinishReason::length : FinishReason::ctx_limit;
            out_res.decode_graph_on = default_dec_graph_on;
            out_res.spec_graph_on = default_spec_graph_on;
            out_res.graph_off_reason = default_graph_reason;
            out_res.drafter_synced = !dec.use_spec;
            dec.active = false;
            dec.finished = true;
            dec.has_pending_proposal = false;
            dec.drafter_synced = out_res.drafter_synced;
            continue;
        }
        run_slots[static_cast<std::size_t>(active_B)] = slot;
        run_out_idx[static_cast<std::size_t>(active_B)] = i;
        ++active_B;
    }

    if (active_B == 0) return;

    const StageState& head = state_->head();
    const cuda::ScopedDevice head_guard(head.spec.device);
    const Stream hs = head.stream.get();

    if (active_B == 1) {
        const int slot = run_slots[0];
        SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        SlotDecodeState& dec = sl.decode;
        const bool is_forced =
            static_cast<std::size_t>(dec.generated) < sl.prefill.sanitized_tokens.size();
        const int rem_ctx = state_->max_ctx - sl.cur_pos;
        const int rem_gen = dec.max_new_tokens - dec.generated;
        const int wide_min = wide_verify_min_draft();
        const int wide_cap = std::min({15, wide_verify_max_draft(), rem_ctx - 1, rem_gen - 1});
        if (dec.use_spec && dec.drafter != nullptr && !is_forced && dec.samp.temperature <= 0.0f &&
            wide_cap >= wide_min &&
            can_wide_suffix_verify(dec.pen.active(), sl.rope_pos_delta != 0)) {
            std::array<int32_t, 15> wide_buf{};
            const int wide_k = draft::lookup_wide_suffix(
                sl.suffix, sl.suffix_aimd, wide_cap,
                std::span<int32_t>(wide_buf.data(), static_cast<std::size_t>(wide_cap)),
                dec.samp.temperature);
            if (wide_k >= wide_min) {
                flush_pending_solo_gdn_fold();
                dec.has_pending_tree = false;
                dec.has_pending_tree_evict = false;
                dec.has_pending_tree_meta = false;
                dec.pending_tree_on_device = false;
                if (slot == 0) sync_slot0_to_legacy();
                const int round_pos = sl.cur_pos;
                const int wm = wide_k + 1;
                std::array<int32_t, 16> wide_batch{};
                std::array<int32_t, 16> wide_committed{};
                wide_batch[0] = dec.pending_anchor;
                for (int i = 0; i < wide_k; ++i) {
                    wide_batch[static_cast<std::size_t>(i + 1)] =
                        wide_buf[static_cast<std::size_t>(i)];
                }
                WideVerifyState ws{};
                const WideVerifyResult wres = run_wide_suffix_verify(
                    slot, std::span<const int32_t>(wide_batch.data(), static_cast<std::size_t>(wm)),
                    round_pos, dec.drafter->has_taps() && num_taps_ > 0, ws);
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
                    if (dec.generated + w_emit >= dec.max_new_tokens) break;
                    ++w_emit;
                    if (is_stop_token(wide_committed[static_cast<std::size_t>(i)], dec.stop_ids)) {
                        w_stop = true;
                        break;
                    }
                }
                const int w_keep = std::max(0, w_emit - 1);
                const int new_pos = round_pos + w_keep + 1;
                const bool hit_len = (dec.generated + w_emit >= dec.max_new_tokens);
                const bool hit_ctx =
                    (round_pos + w_emit >= state_->max_ctx) || (new_pos >= state_->max_ctx);
                const bool terminal = w_stop || hit_len || hit_ctx;

                commit_wide_suffix_verify(ws, w_keep + 1);
                sl.suffix_aimd.on_round(wide_k, w_acc);
                const std::span<const int32_t> mat_span(wide_batch.data(),
                                                        static_cast<std::size_t>(w_keep + 1));
                sl.token_history.insert(sl.token_history.end(), mat_span.begin(), mat_span.end());
                push_prev_tokens(sl.prev_tokens, sl.prev_tokens_len, mat_span);
                const std::span<const int32_t> emit_span(wide_committed.data(),
                                                         static_cast<std::size_t>(w_emit));
                sl.suffix.append(round_pos + 1, emit_span);
                sl.cur_pos = new_pos;
                dec.generated += w_emit;

                SlotStepResult& out_res = results[static_cast<std::size_t>(run_out_idx[0])];
                out_res = SlotStepResult{};
                for (int i = 0; i < w_emit; ++i) {
                    out_res.tokens[static_cast<std::size_t>(i)] =
                        wide_committed[static_cast<std::size_t>(i)];
                }
                out_res.token_count = w_emit;
                out_res.draft_proposed = wide_k;
                out_res.draft_accepted = w_acc;
                out_res.rounds = 1;
                out_res.new_pos = new_pos;
                out_res.decode_graph_on = default_dec_graph_on;
                out_res.spec_graph_on = default_spec_graph_on;
                out_res.graph_off_reason = default_graph_reason;
                out_res.drafter_synced = true;

                if (terminal) {
                    dec.drafter->finish_round_slot(
                        slot,
                        std::span<const int32_t>(wide_committed.data(),
                                                 static_cast<std::size_t>(w_keep)),
                        nullptr, wres.taps_dev, round_pos + 1, hs);
                    dec.active = false;
                    dec.finished = true;
                    dec.has_pending_proposal = false;
                    dec.drafter_synced = true;
                    out_res.finished = true;
                    out_res.finish = finish_reason_of(false, w_stop, hit_len, false);
                } else {
                    dec.pending_anchor = wres.next_tok;
                    if (can_solo_tree_dflash2(dec.drafter, dec.pen.active(), false)) {
                        dec.drafter->finish_round_slot(
                            slot,
                            std::span<const int32_t>(wide_committed.data(),
                                                     static_cast<std::size_t>(w_acc)),
                            nullptr, wres.taps_dev, round_pos + 1, hs);
                        const int next_rem_ctx = state_->max_ctx - new_pos;
                        const int next_rem_gen = dec.max_new_tokens - dec.generated;
                        const int next_wide_cap =
                            std::min({static_cast<int>(wide_buf.size()), wide_verify_max_draft(),
                                      next_rem_ctx - 1, next_rem_gen - 1});
                        const bool next_is_wide =
                            (next_wide_cap >= wide_min) &&
                            (draft::lookup_wide_suffix(
                                 sl.suffix, sl.suffix_aimd, next_wide_cap,
                                 std::span<int32_t>(wide_buf.data(),
                                                    static_cast<std::size_t>(next_wide_cap)),
                                 dec.samp.temperature) >= wide_min);
                        dec.has_pending_tree = false;
                        dec.has_pending_tree_evict = false;
                        dec.has_pending_tree_meta = false;
                        dec.has_pending_proposal = false;
                        if (!next_is_wide) {
                            auto* const df = dynamic_cast<dflash2::DFlash2*>(dec.drafter);
                            const dflash2::TreeConfig tcfg = resolve_solo_tree_config(*df);
                            (void)df->propose_tree_dev(
                                wres.next_tok, nullptr, static_cast<int64_t>(new_pos), nullptr,
                                0.0f, 0ULL, hs, slot, &tcfg);
                            dec.pending_tree_on_device = true;
                        } else {
                            dec.pending_tree_on_device = false;
                        }
                    } else {
                        const uint64_t draft_seed =
                            dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++);
                        if (w_acc > k_max_decode_m) {
                            dec.drafter->finish_round_slot(
                                slot,
                                std::span<const int32_t>(wide_committed.data(),
                                                         static_cast<std::size_t>(w_acc)),
                                nullptr, wres.taps_dev, round_pos + 1, hs);
                            dec.pending_prop = dec.drafter->propose_slot(
                                slot, wres.next_tok, new_pos, dec.samp.temperature, draft_seed, hs);
                        } else {
                            dec.pending_prop = dec.drafter->advance_slot(
                                slot, emit_span, nullptr, wres.taps_dev, round_pos + 1,
                                dec.samp.temperature, draft_seed, hs);
                        }
                        dec.has_pending_proposal = true;
                    }
                    out_res.finished = false;
                }
                if (slot == 0) sync_slot0_to_legacy();
                return;
            }
        }

        if (dec.use_spec && can_solo_tree_dflash2(dec.drafter, dec.pen.active(), is_forced)) {
            auto* const df = dynamic_cast<dflash2::DFlash2*>(dec.drafter);
            if (dec.mega_draft_seed == 0ULL) {
                dec.mega_draft_seed = dec.rng.seed ^ 0x9E3779B97F4A7C15ULL;
            }
            uint64_t draft_seed =
                dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count);
            SlotStepResult& out_res = results[static_cast<std::size_t>(run_out_idx[0])];
            bool hit_stop = false;
            bool hit_len = false;
            bool hit_ctx = false;
            if (run_solo_tree_step(slot, *df, dec.samp, dec.rng, dec.stop_ids, dec.max_new_tokens,
                                   dec.generated, dec.pending_anchor, sl.draft_policy,
                                   dec.has_pending_tree, dec.has_pending_tree_evict,
                                   dec.has_pending_tree_meta, dec.pending_tree_spec,
                                   dec.pending_tree_evict, dec.pending_tree_meta, draft_seed,
                                   dec.mega_draft_seed, out_res, hit_stop, hit_len, hit_ctx,
                                   false)) {
                dec.pending_draft_count = static_cast<int>(draft_seed - dec.rng.seed);
                dec.has_pending_proposal = false;
                out_res.rounds = 1;
                out_res.new_pos = sl.cur_pos;
                out_res.decode_graph_on = graphs_enabled_ && !perf::state().decode_graph.off;
                out_res.spec_graph_on = graphs_enabled_ && !perf::state().spec_graph.off;
                out_res.graph_off_reason =
                    !graphs_enabled_
                        ? "disabled by config"
                        : (!out_res.decode_graph_on
                               ? perf::state().decode_graph.reason
                               : (!out_res.spec_graph_on ? perf::state().spec_graph.reason
                                                         : nullptr));
                out_res.drafter_synced = true;
                if (hit_stop || hit_len || hit_ctx) {
                    dec.active = false;
                    dec.finished = true;
                    dec.has_pending_tree = false;
                    dec.pending_tree_on_device = false;
                    dec.drafter_synced = true;
                    out_res.finished = true;
                    out_res.finish = finish_reason_of(false, hit_stop, hit_len, false);
                } else {
                    out_res.finished = false;
                }
                if (slot == 0) sync_slot0_to_legacy();
                return;
            }
        }
    } else if (try_step_batch_tree(
                   std::span<const int>(run_slots.data(), static_cast<std::size_t>(active_B)),
                   std::span<const int>(run_out_idx.data(), static_cast<std::size_t>(active_B)),
                   active_B, results)) {
        return;
    }

    flush_pending_solo_gdn_fold();
    for (int b = 0; b < active_B; ++b) {
        const int slot = run_slots[static_cast<std::size_t>(b)];
        SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        SlotDecodeState& dec = sl.decode;
        if (dec.use_spec && dec.drafter != nullptr && !dec.has_pending_proposal &&
            (dec.has_pending_tree || dec.pending_tree_on_device)) {
            const uint64_t draft_seed =
                dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++);
            dec.pending_prop = dec.drafter->propose_slot(slot, dec.pending_anchor, sl.cur_pos,
                                                         dec.samp.temperature, draft_seed, hs);
            dec.has_pending_proposal = true;
        }
        dec.has_pending_tree = false;
        dec.has_pending_tree_evict = false;
        dec.has_pending_tree_meta = false;
        dec.pending_tree_on_device = false;
    }

    const int b_bucket = bucket_batch_size(active_B);
    const int draft_cap = batch_draft_cap(b_bucket);

    std::array<int, kernels_q4::k_max_batch> max_k_arr{};
    std::array<int, kernels_q4::k_max_batch> k_draft_arr{};
    std::array<bool, kernels_q4::k_max_batch> wait_count_d2h{};
    bool need_draft_sync = false;

    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const SlotState& sl = state_->slots[static_cast<std::size_t>(run_slots[bu])];
        const SlotDecodeState& dec = sl.decode;
        if (!dec.use_spec || !dec.has_pending_proposal || draft_cap <= 0) continue;

        const draft::Proposal& prop = dec.pending_prop;
        const int rem_ctx = state_->max_ctx - sl.cur_pos;
        const int rem_gen = dec.max_new_tokens - dec.generated;
        const int max_k = std::max(
            0, std::min({prop.max_tokens, draft_cap, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1}));
        max_k_arr[bu] = max_k;
        if (max_k <= 0 || prop.tokens_dev == nullptr) continue;

        if (prop.host_count >= 0) {
            const int kd = std::min(prop.host_count, max_k);
            k_draft_arr[bu] = kd;
            if (kd > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->host_draft_tokens_pinned + b * k_max_decode_m, prop.tokens_dev,
                    static_cast<std::size_t>(kd) * sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
                need_draft_sync = true;
            }
        } else {
            if (prop.count_dev != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_count_pinned + b, prop.count_dev,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
                wait_count_d2h[bu] = true;
            }
            CUDA_CHECK(cudaMemcpyAsync(
                state_->host_draft_tokens_pinned + b * k_max_decode_m, prop.tokens_dev,
                static_cast<std::size_t>(max_k) * sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
            need_draft_sync = true;
        }
    }

    if (need_draft_sync) {
        cuda::sync_download(hs);
        for (int b = 0; b < active_B; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            if (wait_count_d2h[bu]) {
                k_draft_arr[bu] = std::clamp(state_->host_draft_count_pinned[b], 0, max_k_arr[bu]);
            } else if (max_k_arr[bu] > 0) {
                const SlotDecodeState& dec =
                    state_->slots[static_cast<std::size_t>(run_slots[bu])].decode;
                if (dec.use_spec && dec.has_pending_proposal && dec.pending_prop.host_count < 0 &&
                    dec.pending_prop.count_dev == nullptr && dec.pending_prop.tokens_dev != nullptr) {
                    k_draft_arr[bu] = max_k_arr[bu];
                }
            }
        }
    }

    std::array<std::array<int32_t, k_max_decode_m>, kernels_q4::k_max_batch> lane_tokens{};
    std::array<int, kernels_q4::k_max_batch> round_pos_arr{};
    std::array<int, kernels_q4::k_max_batch> rope_pos_arr{};
    bool any_k_draft = false;
    int max_slot_m = 1;
    int max_end_pos = 0;

    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const SlotState& sl = state_->slots[static_cast<std::size_t>(run_slots[bu])];
        const SlotDecodeState& dec = sl.decode;
        const int kd = k_draft_arr[bu];
        if (kd > 0) any_k_draft = true;
        max_slot_m = std::max(max_slot_m, kd + 1);
        round_pos_arr[bu] = sl.cur_pos;
        rope_pos_arr[bu] =
            static_cast<int>(static_cast<int64_t>(sl.cur_pos) + sl.rope_pos_delta);
        max_end_pos = std::max(max_end_pos, sl.cur_pos + kd + 1);
        lane_tokens[bu][0] = dec.pending_anchor;
        for (int i = 0; i < kd; ++i) {
            lane_tokens[bu][static_cast<std::size_t>(i + 1)] =
                state_->host_draft_tokens_pinned[b * k_max_decode_m + i];
        }
    }

    const bool use_single_slot0 = (active_B == 1 && run_slots[0] == 0);
    const bool spec_batch = any_k_draft;
    const int m_stride =
        active_B == 1 ? (k_draft_arr[0] + 1) : bucket_m_stride(max_slot_m);
    const int m_total = use_single_slot0 ? m_stride : (b_bucket * m_stride);

    HeadMode batch_head_mode = HeadMode::full_logits;
    int batch_top_k = 0;
    if (!is_sharded_head()) {
        bool all_eligible = true;
        bool all_greedy = true;
        int max_k_req = 1;
        for (int b = 0; b < active_B; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const SlotState& sl = state_->slots[static_cast<std::size_t>(run_slots[bu])];
            const SlotDecodeState& dec = sl.decode;
            const bool is_forced =
                static_cast<std::size_t>(dec.generated) < sl.prefill.sanitized_tokens.size();
            if (is_forced || dec.pen.active()) {
                all_eligible = false;
                break;
            }
            if (k_draft_arr[bu] > 0 && dec.pending_prop.mode != draft::Mode::greedy_only) {
                all_eligible = false;
                break;
            }
            const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
            if (!lane_greedy) {
                all_greedy = false;
                if (dec.samp.top_k < 1 || dec.samp.top_k > kernels::head::pruned::k_max_top_k) {
                    all_eligible = false;
                    break;
                }
                max_k_req = std::max(max_k_req, dec.samp.top_k);
            }
        }
        if (all_eligible) {
            const HeadMode cand =
                select_unsharded_head_mode(m_total, all_greedy, max_k_req, false);
            if (cand == HeadMode::pruned_argmax || cand == HeadMode::fused_argmax) {
                batch_head_mode = cand;
            } else if (cand == HeadMode::pruned_topk) {
                batch_head_mode = HeadMode::pruned_topk;
                batch_top_k = max_k_req;
            }
        }
    }

    const auto plain_t0 = std::chrono::steady_clock::now();
    bool step_dec_graph_on = graphs_enabled_;
    bool step_spec_graph_on = graphs_enabled_;
    const char* step_graph_err = graphs_enabled_ ? nullptr : "disabled by config";

    if (use_single_slot0) {
        sync_slot0_to_legacy();
        set_inputs(std::span<const int32_t>(lane_tokens[0].data(),
                                            static_cast<std::size_t>(m_stride)),
                   round_pos_arr[0]);
        (void)run_decode_impl(m_stride, graphs_enabled_, spec_batch, batch_head_mode, false,
                              batch_top_k);
        step_dec_graph_on = graphs_enabled_ && !perf::state().decode_graph.off;
        step_spec_graph_on = graphs_enabled_ && !perf::state().spec_graph.off;
        step_graph_err =
            !graphs_enabled_
                ? "disabled by config"
                : (!step_dec_graph_on ? perf::state().decode_graph.reason
                                      : (!step_spec_graph_on ? perf::state().spec_graph.reason
                                                             : nullptr));
    } else {
        const int idx_ratio =
            model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
        const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
        const int top_blocks = idx_budget / idx_ratio;
        const bool batch_sparse = (max_end_pos > idx_budget && top_blocks > 0);
        const int ple_n_prev =
            state_->has_ple ? std::max(0, weights_->ple_table.params().ngram_size - 1) : 0;

        BatchInputStageSlot batch_in{};
        for (int b = 0; b < kernels_q4::k_max_batch; ++b) {
            if (b < active_B) {
                const auto bu = static_cast<std::size_t>(b);
                const int slot = run_slots[bu];
                const SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
                const SlotDecodeState& dec = sl.decode;
                const int kd = k_draft_arr[bu];
                const int mv = kd + 1;
                const int pos0 = round_pos_arr[bu];
                const int rope_pos0 = rope_pos_arr[bu];
                const int end_pos = pos0 + mv;
                const int qsa_blocks = math::ceil_div(end_pos, idx_ratio);
                int eff_splits = 1;
                if (batch_sparse) {
                    const int eff_keys =
                        std::min(end_pos, std::max(idx_budget, top_blocks * idx_ratio));
                    eff_splits = std::clamp(math::ceil_div(std::max(1, eff_keys), 32), 1,
                                            kernels::attn::k_gqa_max_splits);
                } else {
                    eff_splits = std::clamp(math::ceil_div(std::max(1, end_pos), 16), 1,
                                            kernels::attn::k_gqa_max_splits);
                }
                batch_in.attn_lanes[b] = kernels::attn::AttnLaneControl{
                    slot, 1, pos0, rope_pos0, mv, qsa_blocks, eff_splits};
                batch_in.gdn_lanes[b] = kernels::gdn::BatchLaneControl{slot, 1, mv, -1};
                batch_in.q4_lanes[b] =
                    kernels_q4::Qwen4BatchLaneDesc{slot, 1, pos0, rope_pos0, mv, -1};
                const bool is_forced =
                    static_cast<std::size_t>(dec.generated) < sl.prefill.sanitized_tokens.size();
                batch_in.pen_params[b] = (!is_forced && dec.pen.active())
                                             ? to_batch_penalty_params(dec.pen)
                                             : kernels_q4::PenaltyParams{1.0f, 0.0f, 0.0f};
                for (int j = 0; j < mv; ++j) {
                    batch_in.tokens[b * m_stride + j] =
                        lane_tokens[bu][static_cast<std::size_t>(j)];
                }
                if (state_->has_ple) {
                    pack_ple_prev(batch_in.ple_prev + b * k_max_ple_ngram, ple_n_prev,
                                  slot_ple_prev_span(sl, ple_n_prev));
                }
            } else {
                batch_in.attn_lanes[b] =
                    kernels::attn::AttnLaneControl{state_->dummy_slot, 0, 0, 0, 0, 0, 1};
                batch_in.gdn_lanes[b] =
                    kernels::gdn::BatchLaneControl{state_->dummy_slot, 0, 0, -1};
                batch_in.q4_lanes[b] =
                    kernels_q4::Qwen4BatchLaneDesc{state_->dummy_slot, 0, 0, 0, 0, -1};
                batch_in.pen_params[b] = kernels_q4::PenaltyParams{1.0f, 0.0f, 0.0f};
                for (int j = 0; j < k_max_ple_ngram; ++j) {
                    batch_in.ple_prev[b * k_max_ple_ngram + j] = -1;
                }
            }
        }

        bool graph_ok = graphs_enabled_;
        const char* graph_err = graphs_enabled_ ? nullptr : "disabled by config";
        (void)run_decode_batch_impl(b_bucket, m_stride, batch_in, graphs_enabled_, spec_batch,
                                    max_end_pos, graph_ok, graph_err, batch_head_mode, batch_top_k);
        if (spec_batch) {
            step_dec_graph_on = graphs_enabled_ && !perf::state().decode_graph.off;
            step_spec_graph_on = graph_ok;
            step_graph_err =
                !graph_ok ? graph_err : (!step_dec_graph_on ? perf::state().decode_graph.reason
                                                            : nullptr);
        } else {
            step_dec_graph_on = graph_ok;
            step_spec_graph_on = graphs_enabled_ && !perf::state().spec_graph.off;
            step_graph_err =
                !graph_ok ? graph_err : (!step_spec_graph_on ? perf::state().spec_graph.reason
                                                             : nullptr);
        }
    }

    const bool fast_argmax_head =
        (batch_head_mode == HeadMode::pruned_argmax || batch_head_mode == HeadMode::fused_argmax);
    const bool fast_topk_head = (batch_head_mode == HeadMode::pruned_topk);

    if (fast_argmax_head) {
        const cuda::ScopedDevice guard_after_fwd(head.spec.device);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   static_cast<std::size_t>(m_total) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
    } else if (fast_topk_head) {
        const cuda::ScopedDevice guard_after_fwd(head.spec.device);
        const std::size_t elems =
            static_cast<std::size_t>(m_total) * static_cast<std::size_t>(batch_top_k);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_ids_pinned, state_->dev_topk_ids,
                                   elems * sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
        CUDA_CHECK(cudaMemcpyAsync(state_->host_topk_vals_pinned, state_->dev_topk_vals,
                                   elems * sizeof(float), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
    } else {
        const cuda::ScopedDevice guard_after_fwd(head.spec.device);
        bool any_pen_active = false;
        for (int b = 0; b < active_B; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const SlotState& sl = state_->slots[static_cast<std::size_t>(run_slots[bu])];
            const bool is_forced =
                static_cast<std::size_t>(sl.decode.generated) < sl.prefill.sanitized_tokens.size();
            if (!is_forced && sl.decode.pen.active()) {
                any_pen_active = true;
                break;
            }
        }

        if (any_pen_active) {
            if (use_single_slot0) {
                SlotState& sl0 = state_->slots[0];
                kernels::head::apply_penalties(
                    state_->dev_logits, m_stride, model_.vocab_size, model_.vocab_size,
                    sl0.dev_penalty_state, spec_batch ? sl0.decode.pending_prop.tokens_dev : nullptr,
                    sl0.decode.pen, hs);
            } else {
                kernels_q4::apply_penalties_batched(
                    state_->dev_logits, state_->dev_penalty_state, head.dev_batch_input->pen_params,
                    head.dev_batch_input->q4_lanes, b_bucket, m_stride, model_.vocab_size, hs,
                    spec_batch ? head.dev_batch_input->tokens : nullptr, 1);
            }
        }

        const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                           state_->head_counters, state_->head_counter_bytes};
        bool any_verify_d2h = false;
        bool any_sample_d2h = false;

        for (int b = 0; b < active_B; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            const int slot = run_slots[bu];
            SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
            SlotDecodeState& dec = sl.decode;
            const bool is_forced =
                static_cast<std::size_t>(dec.generated) < sl.prefill.sanitized_tokens.size();
            if (is_forced) continue;

            const int kd = k_draft_arr[bu];
            const int mv = kd + 1;
            const int row0 = use_single_slot0 ? 0 : (b * m_stride);
            const float* const lane_logits =
                state_->dev_logits +
                static_cast<std::size_t>(row0) * static_cast<std::size_t>(model_.vocab_size);
            nn::Ctx c =
                nn::Ctx::over(head.decode_scratch.data(), head.decode_scratch.capacity_bytes(), hs);
            nn::Sampler sampler{dec.samp};

            if (kd > 0) {
                draft::Proposal clipped = dec.pending_prop;
                clipped.max_tokens = kd;
                clipped.host_count = kd;
                const kernels::head::VerifyScratch vsc{
                    state_->verify_probs != nullptr
                        ? (state_->verify_probs + static_cast<std::size_t>(row0) *
                                                      static_cast<std::size_t>(model_.vocab_size))
                        : nullptr,
                    state_->verify_resid != nullptr
                        ? (state_->verify_resid + static_cast<std::size_t>(slot) *
                                                      static_cast<std::size_t>(model_.vocab_size))
                        : nullptr,
                    nullptr,
                    nullptr,
                };
                sampler.verify(c, {lane_logits, mv, model_.vocab_size}, clipped, dec.rng,
                               state_->dev_accept + b, model_.vocab_size, vsc, hws);
                any_verify_d2h = true;
            } else {
                if (sampler.params.temperature <= 0.0f) {
                    sampler.argmax(c, {lane_logits, 1, model_.vocab_size}, state_->dev_argmax + b,
                                   model_.vocab_size, hws);
                } else {
                    sampler.sample(c, {lane_logits, 1, model_.vocab_size}, dec.rng,
                                   state_->dev_argmax + b, model_.vocab_size, hws);
                }
                any_sample_d2h = true;
            }
        }

        if (any_verify_d2h) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->host_accept_pinned, state_->dev_accept,
                static_cast<std::size_t>(active_B) * sizeof(kernels::head::AcceptResult),
                cudaMemcpyDeviceToHost, hs));
        }
        if (any_sample_d2h) {
            CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                       static_cast<std::size_t>(active_B) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, hs));
        }
        if (any_verify_d2h || any_sample_d2h || any_pen_active) {
            cuda::sync_download(hs);
        }
        check_allreduce();
    }

    std::array<std::array<int32_t, k_max_decode_m>, kernels_q4::k_max_batch> committed{};
    std::array<int, kernels_q4::k_max_batch> accepted_arr{};
    std::array<int32_t, kernels_q4::k_max_batch> next_tok_arr{};
    std::array<int, kernels_q4::k_max_batch> emit_n_arr{};
    std::array<int, kernels_q4::k_max_batch> keep_acc_arr{};
    std::array<bool, kernels_q4::k_max_batch> terminal_arr{};
    std::array<FinishReason, kernels_q4::k_max_batch> finish_arr{};
    bool any_continuing_pen = false;

    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        SlotState& sl = state_->slots[static_cast<std::size_t>(run_slots[bu])];
        SlotDecodeState& dec = sl.decode;
        const int kd = k_draft_arr[bu];
        const bool is_forced =
            static_cast<std::size_t>(dec.generated) < sl.prefill.sanitized_tokens.size();
        const int row0 = use_single_slot0 ? 0 : (b * m_stride);

        int accepted = 0;
        int32_t next_tok = 0;
        if (is_forced) {
            accepted = 0;
            next_tok = sl.prefill.sanitized_tokens[static_cast<std::size_t>(dec.generated)];
        } else if (fast_argmax_head) {
            int acc = 0;
            while (acc < kd && state_->host_out_token_pinned[row0 + acc] ==
                                   lane_tokens[bu][static_cast<std::size_t>(acc + 1)]) {
                ++acc;
            }
            accepted = acc;
            next_tok = state_->host_out_token_pinned[row0 + acc];
        } else if (fast_topk_head) {
            const int32_t* const lane_ids =
                state_->host_topk_ids_pinned +
                static_cast<std::size_t>(row0) * static_cast<std::size_t>(batch_top_k);
            const float* const lane_vals =
                state_->host_topk_vals_pinned +
                static_cast<std::size_t>(row0) * static_cast<std::size_t>(batch_top_k);
            const bool lane_greedy = (dec.samp.temperature <= 0.0f || dec.samp.top_k == 1);
            if (lane_greedy) {
                int acc = 0;
                while (acc < kd && lane_ids[acc * batch_top_k] ==
                                       lane_tokens[bu][static_cast<std::size_t>(acc + 1)]) {
                    ++acc;
                }
                accepted = acc;
                next_tok = lane_ids[acc * batch_top_k];
            } else if (kd > 0) {
                const kernels::head::AcceptResult ar = verify_accept_topk_host(
                    lane_ids, lane_vals, kd + 1, dec.samp.top_k, batch_top_k,
                    std::span<const int32_t>(lane_tokens[bu].data() + 1,
                                             static_cast<std::size_t>(kd)),
                    dec.samp, dec.rng);
                accepted = std::clamp(ar.accepted, 0, kd);
                next_tok = ar.next;
            } else {
                accepted = 0;
                next_tok = sample_topk_host(lane_ids, lane_vals, dec.samp.top_k, dec.samp, dec.rng);
            }
        } else if (kd > 0) {
            accepted = std::clamp(state_->host_accept_pinned[b].accepted, 0, kd);
            next_tok = state_->host_accept_pinned[b].next;
        } else {
            accepted = 0;
            next_tok = state_->host_out_token_pinned[b];
        }

        for (int i = 0; i < accepted; ++i) {
            committed[bu][static_cast<std::size_t>(i)] =
                lane_tokens[bu][static_cast<std::size_t>(i + 1)];
        }
        committed[bu][static_cast<std::size_t>(accepted)] = next_tok;

        const int round_len = accepted + 1;
        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (dec.generated + emit_n >= dec.max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[bu][static_cast<std::size_t>(i)], dec.stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        const int keep_acc = std::max(0, emit_n - 1);
        const int new_pos = round_pos_arr[bu] + keep_acc + 1;
        const bool hit_len = (dec.generated + emit_n >= dec.max_new_tokens);
        const bool hit_ctx = (round_pos_arr[bu] + emit_n >= state_->max_ctx) ||
                             (new_pos >= state_->max_ctx);
        const bool terminal = hit_stop || hit_len || hit_ctx;

        accepted_arr[bu] = accepted;
        next_tok_arr[bu] = next_tok;
        emit_n_arr[bu] = emit_n;
        keep_acc_arr[bu] = keep_acc;
        terminal_arr[bu] = terminal;
        finish_arr[bu] = finish_reason_of(false, hit_stop, hit_len, false);
        if (!terminal && dec.pen.active()) {
            any_continuing_pen = true;
        }
    }

    if (use_single_slot0) {
        if (spec_batch) {
            commit_verify_to(keep_acc_arr[0]);
            seal_slot_committed_blocks(0, round_pos_arr[0] + keep_acc_arr[0] + 1);
        }
        if (!terminal_arr[0] && state_->slots[0].decode.pen.active()) {
            const cuda::ScopedDevice guard(head.spec.device);
            record_slot_penalty_tokens(
                *state_, state_->slots[0], model_.vocab_size,
                std::span<const int32_t>(committed[0].data(),
                                         static_cast<std::size_t>(emit_n_arr[0])),
                hs);
        }
    } else if (spec_batch || any_continuing_pen) {
        BatchCommitStageSlot commit_slot{};
        std::fill(std::begin(commit_slot.tokens), std::end(commit_slot.tokens), -1);
        for (int b = 0; b < kernels_q4::k_max_batch; ++b) {
            if (b < active_B) {
                const auto bu = static_cast<std::size_t>(b);
                const int slot = run_slots[bu];
                const int mv = k_draft_arr[bu] + 1;
                const int keep_acc = keep_acc_arr[bu];
                commit_slot.gdn_lanes[b] =
                    kernels::gdn::BatchLaneControl{slot, 1, mv, keep_acc};
                commit_slot.q4_lanes[b] = kernels_q4::Qwen4BatchLaneDesc{
                    slot, 1, round_pos_arr[bu], rope_pos_arr[bu], mv, keep_acc};
                if (!terminal_arr[bu] &&
                    state_->slots[static_cast<std::size_t>(slot)].decode.pen.active()) {
                    for (int i = 0; i < emit_n_arr[bu]; ++i) {
                        commit_slot.tokens[b * k_max_decode_m + i] =
                            committed[bu][static_cast<std::size_t>(i)];
                    }
                }
            } else {
                commit_slot.gdn_lanes[b] =
                    kernels::gdn::BatchLaneControl{state_->dummy_slot, 0, 0, -1};
                commit_slot.q4_lanes[b] =
                    kernels_q4::Qwen4BatchLaneDesc{state_->dummy_slot, 0, 0, 0, 0, -1};
            }
        }

        const auto cring = static_cast<std::size_t>(state_->batch_commit_ring_slot);
        state_->batch_commit_ring_slot =
            (state_->batch_commit_ring_slot + 1) % k_input_stage_slots;
        for (StageState& st : state_->stages) {
            if (!spec_batch && !st.head) continue;
            if (!st.batch_commit_h2d_in_flight[cring]) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            st.batch_commit_h2d_done[cring].sync();
            st.batch_commit_h2d_in_flight[cring] = false;
        }
        BatchCommitStageSlot* const host_commit = &state_->host_batch_commit_ring_pinned[cring];
        *host_commit = commit_slot;

        for (StageState& st : state_->stages) {
            if (!spec_batch && !st.head) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            const Stream s = st.stream.get();
            CUDA_CHECK(cudaMemcpyAsync(st.dev_batch_commit, host_commit,
                                       sizeof(BatchCommitStageSlot), cudaMemcpyHostToDevice, s));
            st.batch_commit_h2d_done[cring].record(s);
            st.batch_commit_h2d_in_flight[cring] = true;

            if (spec_batch) {
                if (!st.gdn_layers.empty()) {
                    kernels::gdn::BatchReplayCommitParams rp = st.gdn_batch_replay_params;
                    rp.b_bucket = b_bucket;
                    rp.m_stride = m_stride;
                    rp.lanes_dev = st.dev_batch_commit->gdn_lanes;
                    kernels::gdn::commit_replay_batched(rp, s);
                }
                if (st.snap_copy_count > 0 && st.d_batch_snap_descs != nullptr) {
                    kernels_q4::commit_snap_states_batched(st.d_batch_snap_descs,
                                                           st.snap_copy_count,
                                                           st.dev_batch_commit->q4_lanes,
                                                           b_bucket, s);
                }
            }
            if (st.head && any_continuing_pen) {
                kernels_q4::record_penalty_tokens_batched(
                    state_->dev_penalty_state, st.dev_batch_commit->tokens,
                    st.dev_batch_commit->q4_lanes, b_bucket, k_max_decode_m, model_.vocab_size,
                    s, true);
            }
        }
    }

    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    int next_active_B = 0;
    for (int b = 0; b < active_B; ++b) {
        if (!terminal_arr[static_cast<std::size_t>(b)]) ++next_active_B;
    }
    const int next_b_bucket = bucket_batch_size(next_active_B);
    const int next_draft_cap = batch_draft_cap(next_b_bucket);
    const bool next_skip_draft = (next_draft_cap == 0);

    struct PendingDrafterCall {
        draft::Drafter* drafter = nullptr;
        draft::BatchAdvanceReq req{};
        bool terminal = false;
    };
    std::array<PendingDrafterCall, kernels_q4::k_max_batch> pending_calls{};
    int pending_count = 0;
    bool any_terminal_spec = false;
    bool touched_slot0 = false;

    for (int b = 0; b < active_B; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        const int slot = run_slots[bu];
        if (slot == 0) touched_slot0 = true;
        SlotState& sl = state_->slots[static_cast<std::size_t>(slot)];
        SlotDecodeState& dec = sl.decode;
        const int keep_acc = keep_acc_arr[bu];
        const int emit_n = emit_n_arr[bu];
        const int new_pos = round_pos_arr[bu] + keep_acc + 1;
        const std::span<const int32_t> mat_span(lane_tokens[bu].data(),
                                                static_cast<std::size_t>(keep_acc + 1));
        sl.token_history.insert(sl.token_history.end(), mat_span.begin(), mat_span.end());
        push_prev_tokens(sl.prev_tokens, sl.prev_tokens_len, mat_span);
        sl.suffix.append(round_pos_arr[bu] + 1,
                         std::span<const int32_t>(committed[bu].data(),
                                                  static_cast<std::size_t>(emit_n)));
        sl.cur_pos = new_pos;
        if (!use_single_slot0 || spec_batch) {
            seal_slot_committed_blocks(slot, new_pos);
        }
        dec.generated += emit_n;

        const int row0 = use_single_slot0 ? 0 : (b * m_stride);
        const uint16_t* lane_taps = nullptr;
        if (dec.use_spec && dec.drafter != nullptr) {
            if (wants_raw_hc_ && state_->dev_hc_mid != nullptr) {
                lane_taps = reinterpret_cast<const uint16_t*>(state_->dev_hc_mid) +
                            static_cast<std::size_t>(row0) * static_cast<std::size_t>(hc_dim);
            } else if (dec.drafter->has_taps() && state_->dev_taps != nullptr && num_taps_ > 0) {
                lane_taps = state_->dev_taps +
                            static_cast<std::size_t>(row0) *
                                static_cast<std::size_t>(num_taps_ * model_.hidden);
            }
        }

        SlotStepResult& out_res = results[static_cast<std::size_t>(run_out_idx[bu])];
        out_res = SlotStepResult{};
        for (int i = 0; i < emit_n; ++i) {
            out_res.tokens[static_cast<std::size_t>(i)] =
                committed[bu][static_cast<std::size_t>(i)];
        }
        out_res.token_count = emit_n;
        out_res.draft_proposed = k_draft_arr[bu];
        out_res.draft_accepted = accepted_arr[bu];
        out_res.rounds = 1;
        out_res.new_pos = new_pos;
        out_res.decode_graph_on = step_dec_graph_on;
        out_res.spec_graph_on = step_spec_graph_on;
        out_res.graph_off_reason = step_graph_err;
        out_res.drafter_synced = true;

        if (terminal_arr[bu]) {
            if (dec.use_spec && dec.drafter != nullptr) {
                if (active_B == 1) {
                    const cuda::ScopedDevice guard(head.spec.device);
                    dec.drafter->finish_round_slot(
                        slot,
                        std::span<const int32_t>(committed[bu].data(),
                                                 static_cast<std::size_t>(keep_acc)),
                        nullptr, lane_taps, round_pos_arr[bu] + 1, hs);
                    for (const StageState& st : state_->stages) {
                        if (st.stage_idx == state_->head_stage_idx) continue;
                        const cuda::ScopedDevice st_guard(st.spec.device);
                        cuda::sync_download(st.stream.get());
                    }
                } else {
                    draft::BatchAdvanceReq req{};
                    req.slot = slot;
                    req.verified_tokens = std::span<const int32_t>(
                        committed[bu].data(), static_cast<std::size_t>(emit_n));
                    req.verified_taps_bf16_dev = lane_taps;
                    req.first_verified_pos = round_pos_arr[bu] + 1;
                    req.skip_draft = true;
                    pending_calls[static_cast<std::size_t>(pending_count++)] =
                        PendingDrafterCall{dec.drafter, req, true};
                    any_terminal_spec = true;
                }
            }
            dec.active = false;
            dec.finished = true;
            dec.has_pending_proposal = false;
            dec.drafter_synced = true;
            out_res.finished = true;
            out_res.finish = finish_arr[bu];
        } else {
            dec.pending_anchor = next_tok_arr[bu];
            if (dec.use_spec && dec.drafter != nullptr) {
                if (active_B == 1) {
                    const cuda::ScopedDevice guard(head.spec.device);
                    const uint64_t draft_seed =
                        dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++);
                    dec.pending_prop = dec.drafter->advance_slot(
                        slot,
                        std::span<const int32_t>(committed[bu].data(),
                                                 static_cast<std::size_t>(emit_n)),
                        nullptr, lane_taps, round_pos_arr[bu] + 1, dec.samp.temperature, draft_seed,
                        hs);
                    dec.has_pending_proposal = true;
                } else {
                    const uint64_t draft_seed =
                        next_skip_draft
                            ? 0u
                            : (dec.rng.seed + static_cast<uint64_t>(dec.pending_draft_count++));
                    draft::BatchAdvanceReq req{};
                    req.slot = slot;
                    req.verified_tokens = std::span<const int32_t>(
                        committed[bu].data(), static_cast<std::size_t>(emit_n));
                    req.verified_taps_bf16_dev = lane_taps;
                    req.first_verified_pos = round_pos_arr[bu] + 1;
                    req.temperature = dec.samp.temperature;
                    req.seed = draft_seed;
                    req.skip_draft = next_skip_draft;
                    req.max_draft_tokens = next_skip_draft ? 0 : next_draft_cap;
                    pending_calls[static_cast<std::size_t>(pending_count++)] =
                        PendingDrafterCall{dec.drafter, req, false};
                    dec.has_pending_proposal = !next_skip_draft;
                }
            }
            out_res.finished = false;
        }
    }

    if (pending_count > 0) {
        const cuda::ScopedDevice guard(head.spec.device);
        std::array<bool, kernels_q4::k_max_batch> dispatched{};
        std::array<draft::BatchAdvanceReq, kernels_q4::k_max_batch> group_reqs{};
        for (int i = 0; i < pending_count; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            if (dispatched[iu]) continue;
            draft::Drafter* const dptr = pending_calls[iu].drafter;
            int gcount = 0;
            for (int j = i; j < pending_count; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                if (pending_calls[ju].drafter == dptr) {
                    dispatched[ju] = true;
                    group_reqs[static_cast<std::size_t>(gcount++)] = pending_calls[ju].req;
                }
            }
            dptr->advance_batch(std::span<const draft::BatchAdvanceReq>(
                                    group_reqs.data(), static_cast<std::size_t>(gcount)),
                                hs);
        }
        for (int i = 0; i < pending_count; ++i) {
            const PendingDrafterCall& pc = pending_calls[static_cast<std::size_t>(i)];
            if (!pc.terminal && !pc.req.skip_draft) {
                state_->slots[static_cast<std::size_t>(pc.req.slot)].decode.pending_prop =
                    pc.drafter->proposal_buffers_slot(pc.req.slot);
            }
        }
        if (any_terminal_spec) {
            for (const StageState& st : state_->stages) {
                if (st.stage_idx == state_->head_stage_idx) continue;
                const cuda::ScopedDevice st_guard(st.spec.device);
                cuda::sync_download(st.stream.get());
            }
        }
    }

    if (touched_slot0) {
        sync_slot0_to_legacy();
    }
    if (active_B >= 2 && !spec_batch) {
        const double round_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - plain_t0)
                .count();
        batch_draft_policy_.observe_batch_plain_round(active_B, round_ms);
    }
}

void Qwen4Runtime::abort_slot(int slot, draft::Drafter* drafter) {
    require_valid_slot(slot, "qwen4::abort_slot");
    flush_pending_solo_gdn_fold();
    const auto sl_idx = static_cast<std::size_t>(slot);
    SlotState& sl = state_->slots[sl_idx];

    if (sl.prefill.has_images && !sl.prefill.encoded_imgs.empty()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            cuda::sync_setup(st.stream.get());
        }
    }

    const StageState& head = state_->head();
    {
        const cuda::ScopedDevice guard(head.spec.device);
        const Stream hs = head.stream.get();
        if (sl.prefill.active || sl.decode.active) {
            cuda::sync_download(hs);
        }
        draft::Drafter* const active_drafter =
            drafter != nullptr
                ? drafter
                : (sl.decode.drafter != nullptr ? sl.decode.drafter : sl.prefill.drafter);
        if (active_drafter != nullptr) {
            active_drafter->reset_slot(slot, hs);
        }
    }

    sl.prefill.clear();
    sl.decode.clear();
    sl.suffix_aimd.reset();
    sl.draft_policy.on_loop_recovery();
    sl.decode.drafter_synced = false;
    sl.has_first_logits = false;
    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

}
