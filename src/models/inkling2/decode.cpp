#include "models/inkling2/runtime_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/os.h"
#include "nn/attn.h"
#include "nn/head.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace seppia::models::inkling2 {
namespace {

namespace attn = kernels::attn;
namespace ctrl = kernels::control;
namespace dense = kernels::dense;
namespace head = kernels::head;
namespace moe = kernels::moe;

}  // namespace

const float* Inkling2Runtime::run_step(int m) {
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    if (!cfg_.use_cuda_graphs) return run_step_eager(m);
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                 "Inkling2Runtime::run_step: width not enabled");
    const auto su = static_cast<std::size_t>(slot);
    SEPPIA_CHECK(step_graphs_[su].is_ready(), "Inkling2Runtime::run_step: graph not captured");
    step_graphs_[su].launch(stream_.get());
    return scratch_->out(m).logits;
}

const float* Inkling2Runtime::run_step_eager(int m) {
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    const int slot = width_slot(m);
    SEPPIA_CHECK(slot >= 0 && width_enabled_[static_cast<std::size_t>(slot)],
                 "Inkling2Runtime::run_step_eager: width not enabled");
    const auto su = static_cast<std::size_t>(slot);
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    run_decode(m, scratch_->pos_dev, step_has_history_[su], record_taps, stream_.get());
    return scratch_->out(m).logits;
}

void Inkling2Runtime::run_greedy_step1() {
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);
    if (cfg_.use_cuda_graphs && greedy_step1_graph_.is_ready()) {
        greedy_step1_graph_.launch(stream_.get());
        return;
    }
    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
    const DecodeOut& out1 = scratch_->out(1);
    run_decode(1, scratch_->pos_dev, false, record_taps, stream_.get(), nullptr, nullptr, false);
    head::pruned::argmax(out1.xf, 1, pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                         scratch_->sampled_dev, pruned_unembed_.ws, stream_.get());
}

const float* Inkling2Runtime::decode_logits(int32_t token, int position) {
    const int32_t tok[1] = {token};
    set_inputs(tok, position);
    return run_step(1);
}

void Inkling2Runtime::init_penalty_state(const head::PenaltyParams& pen,
                                         std::span<const int32_t> prompt_ids,
                                         MappedControlBlock* host_blk, MappedControlBlock* dev_blk,
                                         Stream s) {
    if (!pen.active()) return;
    CUDA_CHECK(cudaMemsetAsync(scratch_->penalty_state_dev, 0,
                               static_cast<std::size_t>(k_vocab_unpadded) * sizeof(uint32_t), s));
    if (pen.repetition == 1.0f || prompt_ids.empty()) return;
    std::size_t off = 0;
    while (off < prompt_ids.size()) {
        const int n = static_cast<int>(
            std::min<std::size_t>(prompt_ids.size() - off, MappedControlBlock::k_penalty_chunk));
        if (off > 0) {
            chain_done_[0].record(s);
            chain_done_[0].sync();
        }
        std::memcpy(host_blk->penalty_tokens, prompt_ids.data() + off,
                    static_cast<std::size_t>(n) * sizeof(int32_t));
        head::mark_prompt_tokens(scratch_->penalty_state_dev, k_vocab_unpadded,
                                 dev_blk->penalty_tokens, n, s);
        off += static_cast<std::size_t>(n);
    }
}

void Inkling2Runtime::record_penalty_tokens(std::span<const int32_t> toks,
                                            MappedControlBlock* host_blk,
                                            MappedControlBlock* dev_blk, Stream s) {
    if (toks.empty()) return;
    const int n =
        static_cast<int>(std::min<std::size_t>(toks.size(), MappedControlBlock::k_penalty_chunk));
    std::memcpy(host_blk->penalty_tokens, toks.data(), static_cast<std::size_t>(n) * sizeof(int32_t));
    head::add_generated_tokens(scratch_->penalty_state_dev, k_vocab_unpadded,
                               dev_blk->penalty_tokens, n, s);
}

const float* Inkling2Runtime::apply_single_row_penalty(const float* logits_dev,
                                                       const head::PenaltyParams& pen, Stream s) {
    if (!pen.active()) return logits_dev;
    float* dst = scratch_->out(1).logits;
    if (logits_dev != dst) {
        CUDA_CHECK(cudaMemcpyAsync(dst, logits_dev,
                                   static_cast<std::size_t>(k_vocab_unpadded) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
    }
    head::apply_penalties(dst, 1, k_vocab_unpadded, k_logits_stride, scratch_->penalty_state_dev,
                          nullptr, pen, s);
    return dst;
}

SpecStats Inkling2Runtime::run_plain_decode_forced(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    SpecStats stats{};
    const Stream s = stream_.get();
    auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    const head::SamplingParams sp = make_sampling_params(sampling);
    const head::PenaltyParams pen = make_penalty_params(sampling);
    head::SamplerRng rng{os::resolve_seed(sampling.seed), 0};
    init_penalty_state(pen, prompt_ids, host_blk, dev_blk, s);

    int pos = start_pos;
    const float* cur_logits = first_logits_dev;
    for (int i = 0; i < max_new_tokens; ++i) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        int32_t tok = 0;
        if (static_cast<std::size_t>(i) < sampling.forced.size()) {
            if (i == 0 || pen.active()) {
                chain_done_[0].record(s);
                chain_done_[0].sync();
            }
            tok = sampling.forced[static_cast<std::size_t>(i)];
        } else {
            const float* eff_logits = apply_single_row_penalty(cur_logits, pen, s);
            tok = sample_host_token(eff_logits, sp, rng, host_blk, dev_blk, chain_done_[0], s);
        }
        ++stats.generated_tokens;
        const bool stopped_by_cb = on_tokens && !on_tokens(std::span<const int32_t>(&tok, 1));
        const bool cancelled = cancel.is_requested();
        const bool hit_stop = is_stop_token(tok, stop_ids);
        const bool hit_len = (stats.generated_tokens >= max_new_tokens);
        const bool hit_ctx = (pos >= cfg_.max_ctx_tokens);
        if (cancelled || hit_stop || hit_len || stopped_by_cb || hit_ctx) {
            stats.finish = finish_reason_of(cancelled, hit_stop, hit_len, stopped_by_cb);
            break;
        }
        if (pen.active()) {
            record_penalty_tokens(std::span<const int32_t>(&tok, 1), host_blk, dev_blk, s);
        }
        cur_logits = decode_logits(tok, pos);
        ++pos;
        state_->length = pos;
    }
    stats.materialized_tokens = pos - start_pos;
    stats.drafter_synced = (stats.materialized_tokens == 0);
    return stats;
}

SpecStats Inkling2Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "inkling2::run_plain_decode: null logits");
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (cancel.is_requested()) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }

    if (!sampling.forced.empty() || make_penalty_params(sampling).active()) {
        return run_plain_decode_forced(first_logits_dev, start_pos, max_new_tokens, sampling,
                                       stop_ids, on_tokens, cancel, prompt_ids);
    }

    const Stream s = stream_.get();
    auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    const head::SamplingParams sp = make_sampling_params(sampling);
    head::SamplerRng rng{os::resolve_seed(sampling.seed), 0};

    sample_one_row(first_logits_dev, sp, rng, scratch_->sampled_dev, s);

    const bool use_pruned_greedy = (sp.temperature <= 0.0f) && pruned_unembed_.ready;
    int pos = start_pos;
    bool inflight_step = false;
    int inflight_pos = -1;

    auto launch_speculative_step = [&](int step_pos) {
        const int slot = step_pos & 1;
        ctrl::chain_advance(scratch_->sampled_dev, scratch_->token_dev, scratch_->pos_dev, step_pos,
                            &dev_blk->chain_tokens[slot], state_->control_ptrs(),
                            scratch_->undo[static_cast<std::size_t>(slot)], s);
        chain_done_[static_cast<std::size_t>(slot)].record(s);
        if (use_pruned_greedy) {
            run_greedy_step1();
        } else {
            const float* next_logits = run_step(1);
            sample_one_row(next_logits, sp, rng, scratch_->sampled_dev, s);
        }
        inflight_step = true;
        inflight_pos = step_pos;
    };

    if (max_new_tokens > 1 && pos < cfg_.max_ctx_tokens) {
        launch_speculative_step(pos);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev, sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, s));
        chain_done_[0].record(s);
        inflight_step = false;
    }

    for (int i = 0; i < max_new_tokens; ++i) {
        const int slot = inflight_step ? (inflight_pos & 1) : 0;
        chain_done_[static_cast<std::size_t>(slot)].sync();
        const int32_t tok = static_cast<const volatile int32_t*>(host_blk->chain_tokens)[slot];
        ++stats.generated_tokens;

        const bool stopped_by_cb = on_tokens && !on_tokens(std::span<const int32_t>(&tok, 1));
        const bool cancelled = cancel.is_requested();
        const bool hit_stop = is_stop_token(tok, stop_ids);
        const bool hit_len = (stats.generated_tokens >= max_new_tokens);
        const bool hit_ctx = (pos >= cfg_.max_ctx_tokens);

        if (cancelled || hit_stop || hit_len || stopped_by_cb || hit_ctx) {
            if (inflight_step) {
                ctrl::chain_undo(state_->control_ptrs(),
                                 scratch_->undo[static_cast<std::size_t>(inflight_pos & 1)],
                                 inflight_pos, s);
                inflight_step = false;
            }
            stats.finish = finish_reason_of(cancelled, hit_stop, hit_len, stopped_by_cb);
            state_->length = pos;
            break;
        }

        ++pos;
        state_->length = pos;

        if (stats.generated_tokens + 1 < max_new_tokens && pos < cfg_.max_ctx_tokens) {
            launch_speculative_step(pos);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                       sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
            chain_done_[0].record(s);
            inflight_step = false;
        }
    }

    stats.materialized_tokens = pos - start_pos;
    stats.drafter_synced = (stats.materialized_tokens == 0);
    return stats;
}

void Inkling2Runtime::decode_visit_attn(
    nn::Ctx& c, int v, int l, int p, int m, const Layer& layer, const ResidualBlocks& rb,
    const DecodeOut* out, const BlockTables* bt, const float* part, const float* y2, float* hid,
    const float* base, const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
    bool history, bool record_taps, int& tap, const int64_t* pos_dev, const uint8_t* tree_mask_dev,
    const int8_t* pos_delta_dev, const dense::WorkspaceBytes& dense_wb, float* msgs_buf,
    float* proj_out, float* y) {
    auto attn_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const gpu::Paths& p_cfg = cfg_.profile.precision.paths;
    auto xin = c.alloc<uint16_t>(3 * m, k_hidden);
    auto mixf = msgs ? c.alloc<float>(3 * m, k_hidden) : nn::Tensor<float>{};
    auto d_ws_buf = msgs ? c.alloc_ws(dense_wb.scratch_bytes) : nn::Workspace{};
    auto attn_out = c.alloc<uint16_t>(m, k_q_heads * k_head_dim);

    const bool is_tap = (tap < 3 && v == k_tap_visits[static_cast<std::size_t>(tap)]);
    if (!c.is_measuring()) {
        dense::Mix msg_mix{};
        if (msgs) {
            const int i = l - k_loop_start;
            const auto pm1 = static_cast<std::size_t>(p - 1);
            const float* src_base = i == 0 ? part : rb.e[pm1];
            const float* src_write = i == 0 ? y2 : nullptr;
            const float* mq = weights_->message_queries + static_cast<std::size_t>(i) * 4 * k_hidden;
            msg_mix = make_mix_args(m, bt->msg_blocks_dev[pm1], 1, src_base, src_write,
                                    prev_mlp_edit, i == 0 ? rb.e[pm1] : nullptr, mq, 4, nullptr,
                                    nullptr, msgs_buf);
            if (i == 0) write = nullptr;
        }

        const float* attn_q = l > 0 ? layer.attn_query : nullptr;
        const int attn_nq = l > 0 ? layer.attn_query_count : 1;
        float* partial_out = hid != base ? hid : nullptr;

        dense::Mix ap =
            msgs ? make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                                 prev_mlp_edit, partial_out, attn_q, attn_nq, nullptr, nullptr,
                                 mixf.data)
                 : make_mix_args(m, bt->attn_blocks_dev[vu], bt->attn_nblocks[vu], base, write,
                                 prev_mlp_edit, partial_out, attn_q, attn_nq, layer.attn_norm3,
                                 xin.data, nullptr);

        if (is_tap && record_taps) {
            ap.new_bf16 = out->taps + static_cast<std::size_t>(tap) * k_hidden;
            ap.new_bf16_stride = static_cast<int64_t>(k_num_taps) * k_hidden;
        }

        if (msgs) {
            dense::Gates g{};
            g.h = mixf.data;
            g.h_shared = !layer.full;
            g.msg = msgs_buf;
            g.num_gates = 3;
            g.m = m;
            g.w_down = layer.qkv_gate_down;
            g.w_forget = layer.qkv_gate_forget;
            g.w_gain = layer.qkv_gate_gain;
            g.norm_w = layer.attn_norm3;
            g.out_bf16 = xin.data;
            g.workspace = dense::Workspace{d_ws_buf.data, d_ws_buf.bytes, scratch_->dense_counters,
                                           scratch_->dense_counter_bytes};
            dense::mix_pair_gates(ap, msg_mix, g, cfg_.facts, p_cfg, c.stream);
        } else {
            dense::mix(ap, p_cfg, c.stream);
        }

        const bool single = !layer.full && !msgs;
        const int* segs =
            layer.full ? seg_full_ : (single ? seg_sliding_single_ : seg_sliding_multi_);
        dense::proj(xin.data, m, layer.wproj, segs, num_segs(layer.full), proj_out, cfg_.facts,
                    p_cfg, c.stream);
    }
    if (is_tap) ++tap;

    nn::Attention attn_mod{};
    attn_mod.facts = &cfg_.facts;
    attn_mod.paths = &p_cfg;
    attn_mod.max_ctx_tokens =
        layer.full ? (state_->max_ctx_tokens > 0 ? state_->max_ctx_tokens : state_->cap_ctx_tokens)
                   : k_window;
    attn_mod.window = layer.full ? 0 : k_window;
    attn_mod.log_scaling = layer.full;

    attn::Decode a{};
    a.proj = proj_out;
    a.m = m;
    a.q_scale = layer.q_scale;
    a.r_scale = layer.r_scale;
    a.rel_proj = layer.rel_proj;
    a.conv_k_state = state_->conv_k_at(v);
    a.conv_v_state = state_->conv_v_at(v);
    a.pos = pos_dev;
    a.tree_mask = tree_mask_dev;
    a.pos_delta = pos_delta_dev;
    a.out = attn_out.data;

    nn::KvView kv_view{};
    if (layer.full) {
        const int fi = k_full_index[vu];
        a.k_conv = layer.k_static;
        a.v_conv = layer.v_static;
        kv_view = nn::KvView::from_cache(state_->kv_cache_view(), fi);
        kv_view.capacity_rows = attn_mod.max_ctx_tokens;
    } else {
        const int ri = k_ring_index[vu];
        a.k_conv = layer.k_conv;
        a.v_conv = layer.v_conv;
        kv_view.k = state_->k_ring_at(ri);
        kv_view.v = state_->v_ring_at(ri);
        kv_view.kpos = state_->ring_pos_at(ri);
        kv_view.format = kv::Format::bf16;
        kv_view.capacity_rows = k_window;
        kv_view.window = k_window;
    }

    uint32_t* attn_ctrs = c.is_measuring() ? measure_counter_sentinel() : scratch_->attn_counters;
    const std::size_t attn_ctr_b = c.is_measuring() ? 256 : scratch_->attn_counter_bytes;
    attn_mod.decode(c, a, kv_view, attn_ctrs, attn_ctr_b);
    if (!c.is_measuring()) {
        if (tree_mask_dev != nullptr) {
            dense::proj_conv_tree(attn_out.data, m, layer.wo, layer.attn_conv,
                                  state_->conv_attn_at(v), y,
                                  history ? (out->hist_attn + vu * m * k_hidden) : nullptr,
                                  tree_mask_dev, cfg_.facts, p_cfg, c.stream);
        } else {
            dense::proj_conv(attn_out.data, m, layer.wo, layer.attn_conv, state_->conv_attn_at(v),
                             y, history ? (out->hist_attn + vu * m * k_hidden) : nullptr,
                             cfg_.facts, p_cfg, c.stream);
        }
    }
}

void Inkling2Runtime::decode_visit_moe(nn::Ctx& c, int v, int m, int r_rows, const Layer& layer,
                                       const DecodeOut* out, const BlockTables* bt,
                                       const float* hid, bool boundary, bool msgs, bool history,
                                       const uint8_t* tree_mask_dev,
                                       const dense::WorkspaceBytes& dense_wb,
                                       const float* msgs_buf, const float* proj_out,
                                       const float* y, float* part, float* y2) {
    auto mlp_scope = c.scope();
    const auto vu = static_cast<std::size_t>(v);
    const gpu::Paths& p_cfg = cfg_.profile.precision.paths;
    const std::size_t slab = static_cast<std::size_t>(m) * k_hidden;
    auto xm = c.alloc<__nv_bfloat16>(m, k_hidden);
    auto mixm = msgs ? c.alloc<float>(m, k_hidden) : nn::Tensor<float>{};
    auto idx = c.alloc<int32_t>(m, k_top_k);
    auto wts = c.alloc<float>(m, k_top_k);
    {
        auto rt_scope = c.scope();
        auto d_ws_buf = c.alloc_ws(dense_wb.scratch_bytes);
        if (!c.is_measuring()) {
            const float* mbase = boundary ? nullptr : hid;
            dense::Mix mp =
                msgs ? make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y,
                                     edit_.attn_at(v), part, layer.mlp_query, 1, nullptr, nullptr,
                                     mixm.data)
                     : make_mix_args(m, bt->mlp_blocks_dev[vu], bt->mlp_nblocks[vu], mbase, y,
                                     edit_.attn_at(v), part, layer.mlp_query, 1, layer.mlp_norm,
                                     xm.data, nullptr);
            if (history) {
                mp.copies[0] = dense::MixRowCopy{proj_out + k_seg_begin[k_seg_k], r_rows,
                                                 out->hist_k + vu * m * k_kv_dim, k_kv_dim,
                                                 k_kv_dim};
                mp.copies[1] = dense::MixRowCopy{proj_out + k_seg_begin[k_seg_v], r_rows,
                                                 out->hist_v + vu * m * k_kv_dim, k_kv_dim,
                                                 k_kv_dim};
            }
            dense::Workspace dws{d_ws_buf.data, d_ws_buf.bytes, scratch_->dense_counters,
                                 scratch_->dense_counter_bytes};
            dense::Router rt{};
            rt.x_bf16 = xm.data;
            rt.m = m;
            rt.w_bf16 = layer.router_bf16;
            rt.bias = layer.router_bias;
            rt.idx = idx.data;
            rt.wts = wts.data;
            rt.workspace = dws;

            if (msgs) {
                dense::Gates g{};
                g.h = mixm.data;
                g.h_shared = false;
                g.msg = msgs_buf + 3 * slab;
                g.num_gates = 1;
                g.m = m;
                g.w_down = layer.mlp1_gate_down;
                g.w_forget = layer.mlp1_gate_forget;
                g.w_gain = layer.mlp1_gate_gain;
                g.norm_w = layer.mlp_norm;
                g.out_bf16 = xm.data;
                g.workspace = dws;
                dense::mix_gate_router(mp, g, rt, cfg_.facts, p_cfg, c.stream);
            } else {
                dense::mix_router(mp, rt, cfg_.facts, p_cfg, c.stream);
            }
        }
    }

    nn::MoE moe_mod{};
    moe_mod.experts = layer.experts;
    moe_mod.facts = &cfg_.facts;
    moe_mod.paths = &p_cfg;
    moe::Workspace mws{};
    mws.counters = c.is_measuring() ? measure_counter_sentinel() : scratch_->moe_counters;
    mws.counter_bytes = c.is_measuring() ? 256 : scratch_->moe_counter_bytes;
    moe_mod.decode(c, xm, idx.data, wts.data, layer.mlp_conv, state_->conv_mlp_at(v), y2,
                   (!c.is_measuring() && history) ? (out->hist_mlp + vu * m * k_hidden) : nullptr,
                   tree_mask_dev, mws);
}

void Inkling2Runtime::decode_pass(nn::Ctx& c, int m, const DecodeOut* out, const BlockTables* bt,
                                  const int64_t* pos_dev, bool history, bool record_taps,
                                  const uint8_t* tree_mask_dev, const int8_t* pos_delta_dev,
                                  bool emit_logits) {
    SEPPIA_CHECK(m >= 1 && m <= 8, "inkling2::decode_pass: invalid m");
    const ResidualBlocks rb = alloc_residual_blocks(c, m);
    auto part = c.alloc<float>(m, k_hidden);
    auto y2 = c.alloc<float>(m, k_hidden);

    const gpu::Paths& p_cfg = cfg_.profile.precision.paths;
    const auto dense_wb = dense::workspace_bytes(cfg_.facts, p_cfg, m);

    if (!c.is_measuring()) {
        if (kv::is_sealed(state_->kv_format)) {
            attn::SealStep ss{};
            ss.format = state_->kv_format;
            ss.pos = pos_dev;
            ss.m = m;
            for (int fi = 0; fi < k_full_visits; ++fi) {
                const auto fiu = static_cast<std::size_t>(fi);
                ss.k_cache[fi] = state_->k_full[fiu];
                ss.v_cache[fi] = state_->v_full[fiu];
                ss.aux_cache[fi] = state_->aux_full[fiu];
                ss.k_win[fi] = state_->k_win_at(fi);
                ss.v_win[fi] = state_->v_win_at(fi);
            }
            attn::seal_step(ss, c.stream);
        }
        dense::embed(scratch_->token_dev, m, weights_->embed, weights_->embed_norm, rb.b0, p_cfg,
                     c.stream);
    }

    int prev_v = -1;
    int tap = 0;

    for (int v = 0; v < k_visits; ++v) {
        auto v_scope = c.scope();
        const auto vu = static_cast<std::size_t>(v);
        const int l = k_visit_plan[vu].layer;
        const int p = k_visit_plan[vu].pass;
        const Layer& layer = weights_->layers[static_cast<std::size_t>(l)];
        const bool msgs = layer.loop && p > 0;
        const bool boundary = (l % k_block_layers == 0);

        auto [hid, base, write] = visit_inputs(rb, part.data, y2.data, v, l, p);
        const edit::Visit prev_mlp_edit = prev_v >= 0 ? edit_.mlp_at(prev_v) : edit::Visit{};

        auto msgs_buf = msgs ? c.alloc<float>(4 * m, k_hidden) : nn::Tensor<float>{};
        const int r_rows = proj_rows(layer.full);
        auto proj_out = c.alloc<float>(m, r_rows);
        auto y = c.alloc<float>(m, k_hidden);

        decode_visit_attn(c, v, l, p, m, layer, rb, out, bt, part.data, y2.data, hid, base, write,
                          prev_mlp_edit, msgs, history, record_taps, tap, pos_dev, tree_mask_dev,
                          pos_delta_dev, dense_wb, msgs_buf.data, proj_out.data, y.data);
        decode_visit_moe(c, v, m, r_rows, layer, out, bt, hid, boundary, msgs, history,
                         tree_mask_dev, dense_wb, msgs_buf.data, proj_out.data, y.data, part.data,
                         y2.data);
        prev_v = v;
    }

    if (c.is_measuring()) return;

    dense::Mix fp = make_mix_args(m, bt->final_blocks_dev, 4, part.data, y2.data,
                                  edit_.mlp_at(prev_v), nullptr, weights_->final_query, 1,
                                  weights_->final_norm, out->xf, nullptr);
    if (record_taps) {
        fp.out_copy = out->taps + static_cast<std::size_t>(tap) * k_hidden;
        fp.out_copy_stride = static_cast<int64_t>(k_num_taps) * k_hidden;
    }
    dense::mix(fp, p_cfg, c.stream);
    if (emit_logits) {
        dense::head(out->xf, m, weights_->unembed, out->logits, cfg_.facts, p_cfg, c.stream);
    }
}

void Inkling2Runtime::run_decode(int m, const int64_t* pos_dev, bool history, bool record_taps,
                                 Stream s, const uint8_t* tree_mask_dev,
                                 const int8_t* pos_delta_dev, bool emit_logits) {
    nn::Ctx c = nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, s);
    decode_pass(c, m, &scratch_->out(m), &scratch_->tables(m), pos_dev, history, record_taps,
                tree_mask_dev, pos_delta_dev, emit_logits);
}

std::size_t Inkling2Runtime::measure_decode_scratch(int max_m) {
    std::size_t peak = 0;
    for (int wm : k_decode_widths) {
        if (wm > max_m) continue;
        nn::Ctx m = nn::Ctx::measure();
        decode_pass(m, wm, nullptr, nullptr, nullptr, wm > 1, cfg_.enable_spec, nullptr, nullptr,
                    true);
        peak = std::max(peak, m.total_bytes());
    }
    {
        nn::Ctx m = nn::Ctx::measure();
        nn::Sampler sampler{head::SamplingParams{1.0f, 0, 1.0f, 0.0f, 0.0f}};
        head::Workspace hws{};
        hws.counters = measure_counter_sentinel();
        hws.counter_bytes = 256;
        head::SamplerRng rng{};
        draft::Proposal prop{};
        sampler.verify(m, {nullptr, max_m, k_vocab_unpadded}, prop, rng, nullptr, k_logits_stride,
                       {}, hws);
        peak = std::max(peak, m.total_bytes());
    }
    return peak;
}

}  // namespace seppia::models::inkling2
