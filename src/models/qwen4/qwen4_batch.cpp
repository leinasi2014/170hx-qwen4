#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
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
    sl.prefill.clear();
    sl.decode.clear();

    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

void Qwen4Runtime::save_slot_checkpoint(int slot) {
    require_valid_slot(slot, "qwen4::save_slot_checkpoint");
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
    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

void Qwen4Runtime::restore_slot_checkpoint(int slot) {
    require_valid_slot(slot, "qwen4::restore_slot_checkpoint");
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
    }

    sl.token_history = sl.ckpt_token_history;
    sl.prev_tokens = sl.ckpt_prev_tokens;
    sl.prev_tokens_len = sl.ckpt_prev_tokens_len;
    sl.cur_pos = sl.ckpt_pos;
    sl.sealed_blocks = sealed_blocks_at(sl.cur_pos);
    sl.rope_pos_delta = sl.ckpt_rope_pos_delta;
    sl.has_first_logits = (sl.first_logits_dev != nullptr && sl.ckpt_logits != nullptr);
    sl.prefill.clear();
    sl.decode.clear();

    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

void Qwen4Runtime::clone_slot_checkpoint(int src_slot, int dst_slot, int prefix_tokens) {
    require_valid_slot(src_slot, "qwen4::clone_slot_checkpoint");
    require_valid_slot(dst_slot, "qwen4::clone_slot_checkpoint");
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
}

void Qwen4Runtime::clone_slot_live(int src_slot, int dst_slot, int prefix_tokens) {
    require_valid_slot(src_slot, "qwen4::clone_slot_live");
    require_valid_slot(dst_slot, "qwen4::clone_slot_live");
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
    } else if (req.start_pos == 0) {
        sl.token_history.clear();
        sl.prev_tokens = {-1, -1};
        sl.prev_tokens_len = 0;
    }
    if (req.start_pos < sl.cur_pos) {
        sl.sealed_blocks = std::min(sl.sealed_blocks, sealed_blocks_at(req.start_pos));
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
    const bool use_prefill_ple_buf =
        state_->has_ple && state_->prefill_ple_max_stage_tokens > 0 &&
        static_cast<bool>(state_->front().prefill_ple_dev_raw);

    auto stage_ple_for = [&](int offset) {
        const int cur_n = std::min(chunk_cap, target_end - offset);
        const std::span<const int32_t> cur_toks(ps.tokens.data() + offset,
                                                static_cast<std::size_t>(cur_n));
        const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
        const std::span<const int32_t> prev_span = slot_ple_prev_span(sl, n_prev);
        stage_ple_prefill_async(cur_toks, prev_span);
        if (offset + cur_n < total) {
            const int next_n = std::min(chunk_cap, total - (offset + cur_n));
            const std::span<const int32_t> next_toks(ps.tokens.data() + offset + cur_n,
                                                     static_cast<std::size_t>(next_n));
            const int next_prev = std::min(n_prev, cur_n);
            const std::span<const int32_t> next_prev_span(
                next_prev > 0 ? (cur_toks.data() + (cur_n - next_prev)) : nullptr,
                static_cast<std::size_t>(next_prev));
            pretouch_ple_async(next_toks, next_prev_span);
        }
    };

    int processed = 0;
    bool ple_staged_for_cur = false;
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

        if (state_->has_ple && ple_layer == 0 && !ple_staged_for_cur) {
            stage_ple_for(done);
            ple_staged_for_cur = true;
        }

        if (is_tp()) {
            SEPPIA_CHECK(slot == 0, "qwen4::advance_slot_prefill: TP supports slot 0 only");
            StageState& st0 = state_->stages[0];
            StageState& st1 = state_->stages[1];
            nn::Ctx c0 = nn::Ctx::over(st0.prefill_scratch.data(),
                                       st0.prefill_scratch.capacity_bytes(), st0.stream.get());
            nn::Ctx c1 = nn::Ctx::over(st1.prefill_scratch.data(),
                                       st1.prefill_scratch.capacity_bytes(), st1.stream.get());
            auto hc_state0 = c0.alloc<__nv_bfloat16>(n, hc_dim);
            auto hc_norm0 = c0.alloc<__nv_bfloat16>(n, hc_dim);
            auto taps0 = ps.record_taps ? c0.alloc<uint16_t>(n, num_taps_ * hidden)
                                        : nn::Tensor<uint16_t>{};
            auto mrope0 = ps.has_images ? c0.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};

            auto hc_state1 = c1.alloc<__nv_bfloat16>(n, hc_dim);
            auto hc_norm1 = c1.alloc<__nv_bfloat16>(n, hc_dim);
            auto mrope1 = ps.has_images ? c1.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};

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
                auto sc0 = c0.scope();
                auto sc1 = c1.scope();
                nn::Tensor<__nv_bfloat16> emb0{};
                {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    CUDA_CHECK(cudaMemcpyAsync(
                        mrope0.data, ps.mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u,
                        static_cast<std::size_t>(n) * 3u * sizeof(int32_t), cudaMemcpyHostToDevice,
                        st0.stream.get()));
                    nn::Embedding emb{};
                    emb.table = weights_->stages[0].embed;
                    emb.paths = &cfg_.profile.precision.paths;
                    if (weights_->embed_on_host) {
                        emb0 = emb.forward_host(c0, safe_toks);
                    } else {
                        auto tok_dev = c0.alloc<int32_t>(n, 1);
                        CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, c0.stream));
                        emb0 = emb(c0, tok_dev.data, n);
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
                                cudaMemcpyDeviceToDevice, c0.stream));
                        }
                    }
                    kernels_q4::broadcast_hc_init(emb0.data, hc_state0.data, n, hidden, hc_count,
                                                  c0.stream);
                }
                auto emb1 = c1.alloc<__nv_bfloat16>(n, hidden);
                {
                    const cuda::ScopedDevice guard(st1.spec.device);
                    CUDA_CHECK(cudaMemcpyAsync(
                        mrope1.data, ps.mrope_thw.data() + static_cast<std::size_t>(pos0) * 3u,
                        static_cast<std::size_t>(n) * 3u * sizeof(int32_t), cudaMemcpyHostToDevice,
                        st1.stream.get()));
                }
                SEPPIA_CHECK(vision_link_.has_value(),
                             "qwen4::advance_slot_prefill: missing TP vision link");
                vision_link_->copy(emb0.data, emb1.data,
                                   static_cast<std::size_t>(n) *
                                       static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16),
                                   st0.stream.get(), st1.stream.get());
                {
                    const cuda::ScopedDevice guard(st1.spec.device);
                    kernels_q4::broadcast_hc_init(emb1.data, hc_state1.data, n, hidden, hc_count,
                                                  c1.stream);
                }
            } else {
                tp_worker_.run_pair(
                    [&] {
                        const cuda::ScopedDevice guard(st0.spec.device);
                        run_embed_rank(st0, c0, hc_state0);
                    },
                    [&] {
                        const cuda::ScopedDevice guard(st1.spec.device);
                        run_embed_rank(st1, c1, hc_state1);
                    });
            }

            bool hc_norm_valid0 = false;
            bool hc_q8_valid0 = false;
            bool hc_norm_valid1 = false;
            bool hc_q8_valid1 = false;

            auto run_tp_range = [&](int l_begin, int l_end) {
                tp_worker_.run_pair(
                    [&] {
                        const cuda::ScopedDevice guard(st0.spec.device);
                        for (int il = l_begin; il < l_end; ++il) {
                            run_layer(c0, st0, il, hc_state0, hc_norm0, hc_norm_valid0,
                                      hc_q8_valid0, next_layer_norm_w(st0, il, l_end, false), false,
                                      pos0, nullptr, ps.has_images ? mrope0.data : nullptr, true,
                                      false, false, ps.record_taps ? taps0.data : nullptr, 0, 1, 1,
                                      slot, use_prefill_ple_buf);
                            if (state_->has_ple && il == ple_layer) {
                                if (use_prefill_ple_buf && st0.prefill_ple_dev_raw) {
                                    st0.prefill_ple_consumed_event.record(st0.stream.get());
                                    st0.prefill_ple_dev_in_use = true;
                                } else {
                                    st0.ple_consumed_event.record(st0.stream.get());
                                    st0.ple_dev_in_use = true;
                                }
                            }
                        }
                    },
                    [&] {
                        const cuda::ScopedDevice guard(st1.spec.device);
                        for (int il = l_begin; il < l_end; ++il) {
                            run_layer(c1, st1, il, hc_state1, hc_norm1, hc_norm_valid1,
                                      hc_q8_valid1, next_layer_norm_w(st1, il, l_end, false), false,
                                      pos0, nullptr, ps.has_images ? mrope1.data : nullptr, true,
                                      false, false, nullptr, 0, 1, 1, slot, use_prefill_ple_buf);
                            if (state_->has_ple && il == ple_layer) {
                                if (use_prefill_ple_buf && st1.prefill_ple_dev_raw) {
                                    st1.prefill_ple_consumed_event.record(st1.stream.get());
                                    st1.prefill_ple_dev_in_use = true;
                                } else {
                                    st1.ple_consumed_event.record(st1.stream.get());
                                    st1.ple_dev_in_use = true;
                                }
                            }
                        }
                    });
            };

            auto wait_ple_ready = [&] {
                for (StageState& st : state_->stages) {
                    if (!st.front) continue;
                    const cuda::ScopedDevice guard(st.spec.device);
                    if (use_prefill_ple_buf && st.prefill_ple_dev_raw) {
                        st.prefill_ple_ready_event.wait(st.stream.get());
                    } else {
                        st.ple_ready_event.wait(st.stream.get());
                    }
                }
            };

            if (state_->has_ple && ple_layer > 0) {
                run_tp_range(0, ple_layer);
                if (!ple_staged_for_cur) {
                    stage_ple_for(done);
                    ple_staged_for_cur = true;
                }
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
                    (void)run_hc_mix(c0, weights_->stages[0].hc_head, hc_state0, {}, nullptr, false,
                                     false, taps0.data, num_taps_, last_slot, dummy_q8, &st0);
                }
                if (done + n == total) {
                    float* const dst_logits =
                        sl.first_logits_dev != nullptr ? sl.first_logits_dev : state_->dev_logits;
                    if (is_sharded_head()) {
                        const int vocab_loc = head_vocab_loc();
                        tp_worker_.run_pair(
                            [&] {
                                const cuda::ScopedDevice guard(st0.spec.device);
                                auto last_hc = c0.alloc<__nv_bfloat16>(1, hc_dim);
                                kernels_q4::select_row_bf16(hc_state0.data, n - 1, hc_dim,
                                                            last_hc.data, c0.stream);
                                bool dummy_q8 = false;
                                auto final_h =
                                    run_hc_mix(c0, weights_->stages[0].hc_head, last_hc, {},
                                               nullptr, false, false, nullptr, 0, -1, dummy_q8,
                                               &st0);
                                make_stage_lm_head(0).forward(c0, final_h,
                                                              {dst_logits, 1, vocab_loc});
                            },
                            [&] {
                                const cuda::ScopedDevice guard(st1.spec.device);
                                auto last_hc = c1.alloc<__nv_bfloat16>(1, hc_dim);
                                kernels_q4::select_row_bf16(hc_state1.data, n - 1, hc_dim,
                                                            last_hc.data, c1.stream);
                                bool dummy_q8 = false;
                                auto final_h =
                                    run_hc_mix(c1, weights_->stages[1].hc_head, last_hc, {},
                                               nullptr, false, false, nullptr, 0, -1, dummy_q8,
                                               &st1);
                                make_stage_lm_head(1).forward(
                                    c1, final_h, {st1.dev_logits_shard, 1, vocab_loc});
                            });
                        tp_logit_link_->copy(st1.dev_logits_shard, dst_logits + vocab_loc,
                                             static_cast<std::size_t>(vocab_loc) * sizeof(float),
                                             st1.stream.get(), st0.stream.get());
                    } else {
                        const cuda::ScopedDevice guard(st0.spec.device);
                        auto last_hc = c0.alloc<__nv_bfloat16>(1, hc_dim);
                        kernels_q4::select_row_bf16(hc_state0.data, n - 1, hc_dim, last_hc.data,
                                                    c0.stream);
                        bool dummy_q8 = false;
                        auto final_h = run_hc_mix(c0, weights_->hc_head, last_hc, {}, nullptr,
                                                  false, false, nullptr, 0, -1, dummy_q8, &st0);
                        make_lm_head().forward(c0, final_h, {dst_logits, 1, model_.vocab_size});
                    }
                    sl.has_first_logits = true;
                }
                if (ps.drafter != nullptr) {
                    const cuda::ScopedDevice guard(st0.spec.device);
                    const uint16_t* tap_ptr =
                        ps.record_taps
                            ? taps0.data
                            : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state0.data)
                                             : nullptr);
                    ps.drafter->note_prompt_slot(slot, safe_toks, tap_ptr, pos0, c0.stream);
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
                for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
                    if (st.front && state_->has_ple && il == ple_layer) {
                        if (ple_layer > 0 && !ple_staged_for_cur) {
                            stage_ple_for(done);
                            ple_staged_for_cur = true;
                        }
                        if (use_prefill_ple_buf && st.prefill_ple_dev_raw) {
                            st.prefill_ple_ready_event.wait(stream);
                        } else {
                            st.ple_ready_event.wait(stream);
                        }
                    }
                    run_layer(c, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                              next_layer_norm_w(st, il, st.spec.layer_end, false), false, pos0,
                              nullptr, ps.has_images ? mrope_dev.data : nullptr, true, false, false,
                              (st.head && ps.record_taps) ? taps.data : nullptr, 0, 1, 1, slot,
                              use_prefill_ple_buf);
                    if (st.front && state_->has_ple && il == ple_layer) {
                        if (use_prefill_ple_buf && st.prefill_ple_dev_raw) {
                            st.prefill_ple_consumed_event.record(stream);
                            st.prefill_ple_dev_in_use = true;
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
                                         taps.data, num_taps_, last_slot, dummy_q8, &st);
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
        ple_staged_for_cur = false;
        if (state_->has_ple && ps.cursor < target_end && !cancel.is_requested()) {
            stage_ple_for(ps.cursor);
            ple_staged_for_cur = true;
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
    dec.rng = kernels::head::SamplerRng{sampling.seed.value_or(1337ULL), 0ULL};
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
        dec.pending_prop =
            dec.drafter->propose_slot(slot, anchor, sl.cur_pos, dec.samp.temperature, draft_seed,
                                      hs);
        dec.has_pending_proposal = true;
    }

    return res;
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

    bool step_dec_graph_on = graphs_enabled_;
    bool step_spec_graph_on = graphs_enabled_;
    const char* step_graph_err = graphs_enabled_ ? nullptr : "disabled by config";

    if (use_single_slot0) {
        sync_slot0_to_legacy();
        set_inputs(std::span<const int32_t>(lane_tokens[0].data(),
                                            static_cast<std::size_t>(m_stride)),
                   round_pos_arr[0]);
        (void)run_decode_impl(m_stride, graphs_enabled_, spec_batch);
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
            } else {
                batch_in.attn_lanes[b] =
                    kernels::attn::AttnLaneControl{state_->dummy_slot, 0, 0, 0, 0, 0, 1};
                batch_in.gdn_lanes[b] =
                    kernels::gdn::BatchLaneControl{state_->dummy_slot, 0, 0, -1};
                batch_in.q4_lanes[b] =
                    kernels_q4::Qwen4BatchLaneDesc{state_->dummy_slot, 0, 0, 0, 0, -1};
                batch_in.pen_params[b] = kernels_q4::PenaltyParams{1.0f, 0.0f, 0.0f};
            }
        }

        bool graph_ok = graphs_enabled_;
        const char* graph_err = graphs_enabled_ ? nullptr : "disabled by config";
        (void)run_decode_batch_impl(b_bucket, m_stride, batch_in, graphs_enabled_, spec_batch,
                                    max_end_pos, graph_ok, graph_err);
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

    {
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
        const SlotState& sl = state_->slots[static_cast<std::size_t>(run_slots[bu])];
        const SlotDecodeState& dec = sl.decode;
        const int kd = k_draft_arr[bu];
        const bool is_forced =
            static_cast<std::size_t>(dec.generated) < sl.prefill.sanitized_tokens.size();

        int accepted = 0;
        int32_t next_tok = 0;
        if (is_forced) {
            accepted = 0;
            next_tok = sl.prefill.sanitized_tokens[static_cast<std::size_t>(dec.generated)];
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
    const bool next_skip_draft = (batch_draft_cap(bucket_batch_size(next_active_B)) == 0);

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
}

void Qwen4Runtime::abort_slot(int slot, draft::Drafter* drafter) {
    require_valid_slot(slot, "qwen4::abort_slot");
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
    sl.decode.drafter_synced = false;
    sl.has_first_logits = false;
    if (slot == 0) {
        sync_slot0_to_legacy();
    }
}

}
