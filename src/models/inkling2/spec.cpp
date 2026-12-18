#include "models/inkling2/runtime_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/os.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace seppia::models::inkling2 {
namespace {

namespace ctrl = kernels::control;
namespace dense = kernels::dense;
namespace head = kernels::head;

int pick_host_width(int draft_count, int rem_ctx, std::span<const int> verify_widths) noexcept {
    if (draft_count <= 0 || rem_ctx < 2 || verify_widths.empty()) return 1;
    const int want = std::min(draft_count + 1, rem_ctx);
    int chosen = 1;
    for (int w : verify_widths) {
        if (w > rem_ctx) break;
        chosen = w;
        if (w >= want) return w;
    }
    return chosen;
}

ctrl::VerifyRecord unpack_verify_record(const MappedControlBlock* host_blk,
                                        std::array<int32_t, 8>& round_tokens) noexcept {
    ctrl::VerifyRecord rec{};
    std::memcpy(&rec, &host_blk->verify_record, sizeof(rec));
    for (int i = 0; i < rec.accepted; ++i) {
        round_tokens[static_cast<std::size_t>(i)] = rec.drafts[i];
    }
    round_tokens[static_cast<std::size_t>(rec.accepted)] = rec.next;
    return rec;
}

}  // namespace

void Inkling2Runtime::emit_greedy_verify_branch(Stream cs, int m,
                                                const draft::Proposal& branch_prop,
                                                int32_t* argmax_dst, bool is_forced,
                                                MappedControlBlock* dev_blk) {
    const DecodeOut& out = scratch_->out(m);
    if (pruned_unembed_.ready && !is_forced) {
        head::pruned::argmax(out.xf, m, pruned_unembed_.unpadded_weights, pruned_unembed_.index,
                             argmax_dst, pruned_unembed_.ws, cs);
        head::verify_accept_greedy(argmax_dst, m, branch_prop, scratch_->accept_result_dev, cs);
    } else {
        if (!is_forced) {
            dense::head(out.xf, m, weights_->unembed, out.logits, cfg_.facts,
                        cfg_.profile.precision.paths, cs);
        }
        const head::SamplingParams greedy_sp{0.0f, 0, 1.0f, 0.0f, 0.0f};
        head::SamplerRng dummy_rng{};
        verify_logits(out.logits, m, branch_prop, greedy_sp, dummy_rng,
                      is_forced ? dev_blk->forced_window : nullptr, scratch_->accept_result_dev,
                      cs);
    }
    const float* hist[4]{};
    hist_ptrs_for(out, hist);
    ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, scratch_->pos_dev, 0,
                          &scratch_->accept_result_dev->accepted, 0, m, cs);
}

void Inkling2Runtime::prepare_spec_graphs(bool use_greedy_switch, bool use_tree_spec, bool forced,
                                          const ctrl::Widths& widths,
                                          const draft::Proposal& fixed_prop,
                                          draft::Drafter& drafter, draft::DeviceDrafter* dspark,
                                          MappedControlBlock* dev_blk, Stream s) {
#if CUDART_VERSION >= 12080
    if (use_greedy_switch &&
        (!scratch_->has_greedy_accept_graph || scratch_->greedy_accept_forced != forced)) {
        scratch_->greedy_accept_graph.reset();
        scratch_->greedy_accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, widths.n,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                ctrl::width_select(&dev_blk->selected_width, widths,
                                   static_cast<ctrl::ConditionalHandle>(h), cs);
            },
            [&](Stream cs, int branch_idx) {
                const int m = verify_widths_[static_cast<std::size_t>(branch_idx)];
                emit_greedy_verify_branch(cs, m, fixed_prop, scratch_->sampled_dev, forced,
                                          dev_blk);
                ctrl::verify_publish(&dev_blk->selected_width,
                                     &scratch_->accept_result_dev->accepted,
                                     &scratch_->accept_result_dev->next, scratch_->token_dev,
                                     &dev_blk->verify_record, cs);
            });
        scratch_->greedy_accept_forced = forced;
        scratch_->has_greedy_accept_graph = true;
    }

    if (use_tree_spec && !tree_spec_.accept_ready) {
        const auto* tprop = dspark->tree_proposal_dev();
        tree_spec_.accept_graph = cuda::Graph::capture_switch(
            capture_stream_.get(), s, 5,
            [&](Stream cs, cuda::Graph::ConditionalHandle h) {
                kernels::draft::tree_branch_select(tree_spec_.branch_dev(),
                                                   static_cast<uint64_t>(h), cs);
            },
            [&](Stream cs, int br) {
                const int bm = (br == 0) ? 2 : ((br == 1 || br == 3) ? 4 : 8);
                const DecodeOut& out = scratch_->out(bm);
                if (br < 3) {
                    draft::Proposal tree_lin_prop = fixed_prop;
                    tree_lin_prop.tokens_dev = tprop->tokens + 1;
                    emit_greedy_verify_branch(cs, bm, tree_lin_prop, tree_spec_.argmax_dev(), false,
                                              dev_blk);
                    kernels::draft::tree_publish_linear(
                        &dev_blk->selected_width, &scratch_->accept_result_dev->accepted,
                        &scratch_->accept_result_dev->next, scratch_->token_dev,
                        static_cast<kernels::draft::TreeAcceptRecord*>(tree_spec_.record_dev_ptr()),
                        cs);
                } else {
                    if (pruned_unembed_.ready) {
                        head::pruned::argmax(out.xf, bm, pruned_unembed_.unpadded_weights,
                                             pruned_unembed_.index, tree_spec_.argmax_dev(),
                                             pruned_unembed_.ws, cs);
                    } else {
                        dense::head(out.xf, bm, weights_->unembed, out.logits, cfg_.facts,
                                    cfg_.profile.precision.paths, cs);
                        nn::Ctx c =
                            nn::Ctx::over(scratch_->decode_base, scratch_->decode_bytes, cs);
                        nn::Sampler sampler{};
                        head::Workspace hws{};
                        hws.counters = scratch_->head_counters;
                        hws.counter_bytes = scratch_->head_counter_bytes;
                        sampler.argmax(c, {out.logits, bm, k_vocab_unpadded},
                                       tree_spec_.argmax_dev(), k_logits_stride, hws);
                    }
                    kernels::draft::tree_greedy_accept(
                        tprop, bm, tree_spec_.argmax_dev(), drafter.has_taps() ? out.taps : nullptr,
                        &scratch_->accept_result_dev->accepted, &scratch_->accept_result_dev->next,
                        static_cast<kernels::draft::TreeAcceptRecord*>(tree_spec_.record_dev_ptr()),
                        cs);
                }
            });
        tree_spec_.accept_ready = true;
    }
#else
    (void)use_greedy_switch;
    (void)use_tree_spec;
    (void)forced;
    (void)fixed_prop;
    (void)drafter;
    (void)s;
#endif

    if (dspark != nullptr) {
        kernels::draft::RoundInputs ri{};
        ri.num_widths = widths.n;
        for (int i = 0; i < widths.n; ++i) {
            ri.widths[i] = widths.w[i];
            ri.taps_bf16[i] = scratch_->out(widths.w[i]).taps;
        }
        ri.width_dev = &dev_blk->selected_width;
        ri.accepted_dev = &scratch_->accept_result_dev->accepted;
        ri.next_greedy_dev = &scratch_->accept_result_dev->next;
        ri.next_sampled_dev = &scratch_->accept_result_dev->next;
        if (!dspark->has_round_binding(ri)) {
            dspark->bind_round(ri, capture_stream_.get());
        }
    }
}

SpecStats Inkling2Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    SEPPIA_CHECK(first_logits_dev != nullptr, "inkling2::run_spec_decode: null logits");
    if (state_->max_ctx_tokens == 0) finalize_ctx_and_graphs(cfg_.max_ctx_tokens);

    if (!cfg_.enable_spec || verify_widths_.empty()) {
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

    const Stream s = stream_.get();
    auto* host_blk = static_cast<MappedControlBlock*>(chain_host_.data());
    auto* dev_blk = static_cast<MappedControlBlock*>(chain_host_.device_ptr());
    const head::SamplingParams sp = make_sampling_params(sampling);
    const head::PenaltyParams pen = make_penalty_params(sampling);
    const bool has_pen = pen.active();
    head::SamplerRng rng{os::resolve_seed(sampling.seed), 0};
    init_penalty_state(pen, prompt_ids, host_blk, dev_blk, s);
    auto next_draft_seed = [&]() noexcept {
        return math::splitmix64(rng.seed ^ math::splitmix64(rng.counter++));
    };

    const bool forced = !sampling.forced.empty();
    const bool greedy = (sp.temperature <= 0.0f) || forced;
    const ctrl::Widths widths = pack_verify_widths(verify_widths_);
    const int max_verify_w = verify_widths_.back();

    int32_t anchor = 0;
    if (forced) {
        chain_done_[0].record(s);
        chain_done_[0].sync();
        anchor = sampling.forced[0];
    } else {
        const float* eff_logits = apply_single_row_penalty(first_logits_dev, pen, s);
        anchor = sample_host_token(eff_logits, sp, rng, host_blk, dev_blk, chain_done_[0], s);
    }

    ++stats.generated_tokens;
    const bool anchor_stopped = on_tokens && !on_tokens(std::span<const int32_t>(&anchor, 1));
    const bool anchor_cancelled = cancel.is_requested();
    const bool anchor_stop = is_stop_token(anchor, stop_ids);
    const bool anchor_len = (stats.generated_tokens >= max_new_tokens);
    const bool anchor_ctx = (start_pos >= cfg_.max_ctx_tokens);
    if (anchor_cancelled || anchor_stop || anchor_len || anchor_stopped || anchor_ctx) {
        stats.finish =
            finish_reason_of(anchor_cancelled, anchor_stop, anchor_len, anchor_stopped);
        return stats;
    }
    if (has_pen) {
        record_penalty_tokens(std::span<const int32_t>(&anchor, 1), host_blk, dev_blk, s);
    }

    const draft::Proposal fixed_prop = drafter.proposal_buffers();
    const bool use_greedy_switch = has_verify_switch_ && greedy && !has_pen &&
                                   (drafter_ == &drafter) && (fixed_prop.tokens_dev != nullptr);
    draft::DeviceDrafter* dspark =
        (use_greedy_switch && !forced) ? dynamic_cast<draft::DeviceDrafter*>(&drafter) : nullptr;
    const bool use_tree_spec = (dspark != nullptr) && tree_spec_.verify_ready &&
                               (tree_spec_.bound_prop == dspark->tree_proposal_dev()) &&
                               (tree_spec_.record_host.data() != nullptr);

    prepare_spec_graphs(use_greedy_switch, use_tree_spec, forced, widths, fixed_prop, drafter,
                        dspark, dev_blk, s);

    int pos = start_pos;
    draft::Proposal prop = drafter.propose(anchor, pos, sp.temperature, next_draft_seed(), s);
    std::array<int32_t, 8> round_tokens{};

    for (;;) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            if (pos > start_pos) stats.drafter_synced = false;
            break;
        }
        const int rem_ctx = cfg_.max_ctx_tokens - pos;
        if (rem_ctx <= 0) {
            stats.finish = FinishReason::ctx_limit;
            if (pos > start_pos) stats.drafter_synced = false;
            break;
        }

        const int32_t anchor_in[1] = {anchor};
        ctrl::set_step_inputs(anchor_in, 1, pos, scratch_->token_dev, scratch_->pos_dev, s);

        if (forced) {
            for (int i = 0; i < 8; ++i) {
                const std::size_t idx = static_cast<std::size_t>(stats.generated_tokens + i);
                host_blk->forced_window[i] =
                    idx < sampling.forced.size() ? sampling.forced[idx] : 0;
            }
        }

        const bool can_switch = has_verify_switch_ && (drafter_ == &drafter) &&
                                (rem_ctx >= max_verify_w) && (prop.host_count < 0);

        int m = 1;
        int acc = 0;
        int32_t bonus = 0;
        bool round_is_tree = false;
        std::array<uint8_t, 8> round_path{};

        const bool crossing_tree_edge =
            (dspark != nullptr) && !dspark->tree_enabled_at(pos) &&
            dspark->tree_enabled_at(pos + max_verify_w + draft::Dspark::k_block);
        const bool overlap = can_switch && use_greedy_switch && (dspark != nullptr) &&
                             !crossing_tree_edge &&
                             (rem_ctx >= max_verify_w + draft::Dspark::k_block);
        const bool round_tree_active =
            use_tree_spec && tree_spec_.accept_ready && dspark->tree_enabled_at(pos);

        if (can_switch && round_tree_active) {
            tree_spec_.verify_graph.launch(s);
            tree_spec_.accept_graph.launch(s);
            chain_done_[0].record(s);
            if (overlap) prop = dspark->advance_device(pos, s);
            chain_done_[0].sync();

            kernels::draft::TreeAcceptRecord trec{};
            std::memcpy(&trec, tree_spec_.record_host_ptr(), sizeof(trec));
            m = trec.m;
            acc = trec.accepted;
            bonus = trec.next;
            round_is_tree = (trec.is_tree != 0);
            for (int k = 0; k < trec.path_len; ++k) {
                round_path[static_cast<std::size_t>(k)] = trec.path[k];
            }
            for (int k = 0; k <= acc; ++k) {
                round_tokens[static_cast<std::size_t>(k)] = trec.tokens[k];
            }
        } else if (can_switch && use_greedy_switch) {
            verify_switch_graph_.launch(s);
            scratch_->greedy_accept_graph.launch(s);
            chain_done_[0].record(s);
            if (overlap) prop = dspark->advance_device(pos, s);
            chain_done_[0].sync();

            const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
            m = rec.m;
            acc = rec.accepted;
            bonus = rec.next;
        } else {
            bool used_pruned = false;
            if (can_switch) {
                verify_switch_graph_.launch(s);
                if (has_pen && !forced && prop.count_dev != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[1], prop.count_dev,
                                               sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                }
                chain_done_[0].record(s);
                chain_done_[0].sync();
                m = static_cast<const volatile int32_t&>(host_blk->selected_width);
                const DecodeOut& out_m = scratch_->out(m);
                dense::head(out_m.xf, m, weights_->unembed, out_m.logits, cfg_.facts,
                            cfg_.profile.precision.paths, s);
            } else {
                if (prop.host_count >= 0) {
                    m = pick_host_width(prop.host_count, rem_ctx, verify_widths_);
                    if (m > 1 && prop.tokens_dev != nullptr) {
                        const int n_d = std::min(m - 1, prop.max_tokens);
                        ctrl::verify_select(nullptr, prop.tokens_dev, prop.count_dev, n_d,
                                            k_default_spec_threshold, widths, scratch_->token_dev,
                                            scratch_->verify_width_dev, 0, s);
                    }
                } else if (rem_ctx >= 2 && prop.tokens_dev != nullptr && prop.max_tokens >= 1) {
                    const int max_d = std::min(prop.max_tokens, ctrl::k_max_draft_tokens);
                    ctrl::verify_select(prop.confidences_dev, prop.tokens_dev, prop.count_dev,
                                        max_d, k_default_spec_threshold, widths,
                                        scratch_->token_dev, &dev_blk->selected_width, 0, s);
                    if (has_pen && !forced && prop.count_dev != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[1], prop.count_dev,
                                                   sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                    }
                    chain_done_[0].record(s);
                    chain_done_[0].sync();
                    m = static_cast<const volatile int32_t&>(host_blk->selected_width);
                    while (m > rem_ctx) {
                        int smaller = 1;
                        for (int w : verify_widths_) {
                            if (w < m && w <= rem_ctx) smaller = w;
                        }
                        m = smaller;
                    }
                } else {
                    m = 1;
                }

                host_blk->selected_width = m;
                if (m > 1) {
                    ctrl::verify_save(state_->control_ptrs(), scratch_->backup, scratch_->pos_dev,
                                      0, m, s);
                }
                if (greedy && !forced && !has_pen && pruned_unembed_.ready &&
                    !cfg_.use_cuda_graphs) {
                    const int slot = width_slot(m);
                    const bool record_taps = (drafter_ != nullptr && drafter_->has_taps());
                    const DecodeOut& out_m = scratch_->out(m);
                    run_decode(m, scratch_->pos_dev,
                               step_has_history_[static_cast<std::size_t>(slot)], record_taps, s,
                               nullptr, nullptr, false);
                    head::pruned::argmax(out_m.xf, m, pruned_unembed_.unpadded_weights,
                                         pruned_unembed_.index, scratch_->sampled_dev,
                                         pruned_unembed_.ws, s);
                    used_pruned = true;
                } else if (greedy && !forced && !has_pen && pruned_unembed_.ready && m == 1) {
                    run_greedy_step1();
                    used_pruned = true;
                } else {
                    (void)run_step(m);
                }
            }

            const DecodeOut& out_m = scratch_->out(m);
            if (m == 1) {
                if (forced &&
                    static_cast<std::size_t>(stats.generated_tokens) < sampling.forced.size()) {
                    if (has_pen) {
                        chain_done_[0].record(s);
                        chain_done_[0].sync();
                    }
                    bonus = sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
                } else if (used_pruned) {
                    CUDA_CHECK(cudaMemcpyAsync(&dev_blk->chain_tokens[0], scratch_->sampled_dev,
                                               sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                    chain_done_[0].record(s);
                    chain_done_[0].sync();
                    bonus = static_cast<const volatile int32_t*>(host_blk->chain_tokens)[0];
                } else {
                    if (has_pen) {
                        head::apply_penalties(out_m.logits, 1, k_vocab_unpadded, k_logits_stride,
                                              scratch_->penalty_state_dev, nullptr, pen, s);
                    }
                    bonus =
                        sample_host_token(out_m.logits, sp, rng, host_blk, dev_blk, chain_done_[0],
                                          s);
                }
                acc = 0;
                round_tokens[0] = bonus;
            } else {
                if (used_pruned) {
                    head::verify_accept_greedy(scratch_->sampled_dev, m, prop,
                                               scratch_->accept_result_dev, s);
                } else {
                    if (has_pen && !forced) {
                        int avail_d = std::min(m - 1, prop.max_tokens);
                        if (prop.host_count >= 0) {
                            avail_d = std::min(avail_d, prop.host_count);
                        } else if (prop.count_dev != nullptr) {
                            const int dev_c =
                                static_cast<const volatile int32_t*>(host_blk->chain_tokens)[1];
                            avail_d = std::clamp(dev_c, 0, avail_d);
                        }
                        head::apply_penalties(out_m.logits, avail_d + 1, k_vocab_unpadded,
                                              k_logits_stride, scratch_->penalty_state_dev,
                                              avail_d > 0 ? prop.tokens_dev : nullptr, pen, s);
                    }
                    draft::Proposal verify_prop = prop;
                    if (verify_prop.host_count >= 0) {
                        verify_prop.max_tokens =
                            std::min(verify_prop.max_tokens, verify_prop.host_count);
                    }
                    verify_logits(out_m.logits, m, verify_prop, sp, rng,
                                  forced ? dev_blk->forced_window : nullptr,
                                  scratch_->accept_result_dev, s);
                }
                const float* hist[4]{};
                hist_ptrs_for(out_m, hist);
                ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist,
                                      scratch_->pos_dev, 0, &scratch_->accept_result_dev->accepted,
                                      0, m, s);
                ctrl::verify_publish(&dev_blk->selected_width,
                                     &scratch_->accept_result_dev->accepted,
                                     &scratch_->accept_result_dev->next, scratch_->token_dev,
                                     &dev_blk->verify_record, s);
                chain_done_[0].record(s);
                chain_done_[0].sync();

                const ctrl::VerifyRecord rec = unpack_verify_record(host_blk, round_tokens);
                acc = rec.accepted;
                bonus = rec.next;
            }
        }

        ++stats.rounds;
        stats.accepted_tokens += acc;

        const int round_len = acc + 1;
        int emit_n = 0;
        bool hit_stop = false;
        bool hit_len = false;
        while (emit_n < round_len) {
            const int32_t tok = round_tokens[static_cast<std::size_t>(emit_n)];
            ++emit_n;
            ++stats.generated_tokens;
            if (is_stop_token(tok, stop_ids)) {
                hit_stop = true;
                break;
            }
            if (stats.generated_tokens >= max_new_tokens) {
                hit_len = true;
                break;
            }
        }

        const bool stopped_by_cb =
            on_tokens &&
            !on_tokens(std::span<const int32_t>(round_tokens.data(),
                                                static_cast<std::size_t>(emit_n)));
        const bool cancelled = cancel.is_requested();
        const bool hit_ctx = (pos + emit_n >= cfg_.max_ctx_tokens);
        const bool terminal = cancelled || hit_stop || hit_len || stopped_by_cb || hit_ctx;

        const uint16_t* taps_m = drafter.has_taps() ? scratch_->out(m).taps : nullptr;
        auto compact_tree_path = [&](int path_len) {
            const float* hist[4]{};
            hist_ptrs_for(scratch_->out(m), hist);
            state_->compact_tree(pos, m, round_path.data(), path_len, scratch_->backup, hist, s);
        };

        if (terminal) {
            const int keep_acc = emit_n - 1;
            if (round_is_tree) {
                compact_tree_path(keep_acc + 1);
            } else if (m > 1 && keep_acc < acc) {
                const float* hist[4]{};
                hist_ptrs_for(scratch_->out(m), hist);
                ctrl::verify_rollback(state_->control_ptrs(), scratch_->backup, hist, nullptr, pos,
                                      nullptr, keep_acc + 1, m, s);
            }
            if (overlap && keep_acc == acc) {
                dspark->finish_overlapped(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    keep_acc + 1, s);
            } else {
                for (int i = 0; i < keep_acc; ++i) {
                    host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
                }
                drafter.finish_round(
                    std::span<const int32_t>(round_tokens.data(),
                                             static_cast<std::size_t>(keep_acc)),
                    keep_acc > 0 ? dev_blk->verified_tokens : nullptr, taps_m, pos + 1, s);
            }
            pos = pos + keep_acc + 1;
            state_->length = pos;
            stats.finish = finish_reason_of(cancelled, hit_stop, hit_len, stopped_by_cb);
            break;
        }

        if (round_is_tree) compact_tree_path(acc + 1);

        if (has_pen) {
            record_penalty_tokens(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                host_blk, dev_blk, s);
        }

        if (overlap) {
            dspark->finish_overlapped(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                round_len, s);
        } else {
            for (int i = 0; i < round_len; ++i) {
                host_blk->verified_tokens[i] = round_tokens[static_cast<std::size_t>(i)];
            }
            prop = drafter.advance(
                std::span<const int32_t>(round_tokens.data(), static_cast<std::size_t>(round_len)),
                dev_blk->verified_tokens, taps_m, pos + 1, sp.temperature, next_draft_seed(), s);
        }

        pos += round_len;
        state_->length = pos;
        anchor = bonus;
    }

    stats.materialized_tokens = pos - start_pos;
    return stats;
}

}  // namespace seppia::models::inkling2
