#include "engine/cuda/slot_pool.h"

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "core/host/check.h"
#include "core/host/perf.h"
#include "models/inkling2/inkling2.h"
#include "models/qwen4/qwen4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia {
namespace {

constexpr int k_min_fitted_ctx_tokens = 16;

bool starts_with_tokens(std::span<const int32_t> full, std::span<const int32_t> prefix) noexcept {
    return !prefix.empty() && prefix.size() <= full.size() &&
           std::equal(prefix.begin(), prefix.end(), full.begin());
}

struct AgedKey {
    int neg_age;
    int remaining;
    int64_t start_order;
    auto operator<=>(const AgedKey&) const noexcept = default;
};

struct LeaderKey {
    int neg_cur_pos;
    int fork_dist;
    int neg_peers;
    int remaining;
    int neg_age;
    int64_t start_order;
    auto operator<=>(const LeaderKey&) const noexcept = default;
};

struct SrpfKey {
    int remaining;
    int neg_age;
    int64_t start_order;
    auto operator<=>(const SrpfKey&) const noexcept = default;
};

void park_checkpoint_if_dirty(tier::Store* store, models::ModelRuntime& runtime,
                              draft::Drafter* drafter, int min_park_tokens, int slot,
                              bool has_checkpoint, bool& checkpoint_dirty,
                              std::span<const int32_t> checkpoint_ids, uint64_t protected_id) {
    if (store == nullptr || !has_checkpoint) return;
    const int n = static_cast<int>(checkpoint_ids.size());
    if (n < min_park_tokens || !checkpoint_dirty) {
        store->note_skipped_park();
        return;
    }

    tier::Entry entry;
    entry.tokens.assign(checkpoint_ids.begin(), checkpoint_ids.end());
    if (drafter != nullptr) {
        const std::span<const int32_t> ctx = drafter->context_tokens_slot(slot);
        entry.drafter_context.assign(ctx.begin(), ctx.end());
    }

    std::vector<ConstDeviceSpan> src = runtime.slot_checkpoint_read_spans(slot, n);
    if (drafter != nullptr) {
        const std::vector<ConstDeviceSpan> draft_spans = drafter->checkpoint_read_spans_slot(slot);
        src.insert(src.end(), draft_spans.begin(), draft_spans.end());
    }
    if (protected_id != 0) {
        (void)store->park_protected(std::move(entry), src, runtime.stream(), protected_id);
    } else {
        (void)store->park(std::move(entry), src, runtime.stream());
    }
    checkpoint_dirty = false;
}

}

int shared_fork_prefix_tokens(std::span<const int32_t> a, std::span<const int32_t> b) noexcept {
    const std::size_t limit = std::min(a.size(), b.size());
    if (limit <= static_cast<std::size_t>(k_min_shared_prefix_fork_tokens)) return 0;
    const std::size_t cap = limit - 1;
    const auto mm =
        std::mismatch(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(cap), b.begin());
    return align_fork_prefix(static_cast<int>(mm.first - a.begin()));
}

PrefillSlicePlan plan_cooperative_prefill(std::span<const PrefillSlotView> candidates,
                                          int starvation_slices) noexcept {
    PrefillSlicePlan plan{};
    const int n = static_cast<int>(
        std::min<std::size_t>(candidates.size(), static_cast<std::size_t>(k_max_batch_limit)));
    if (n <= 0) return plan;

    std::array<std::array<int, k_max_batch_limit>, k_max_batch_limit> shared_fork{};
    for (int i = 0; i < n; ++i) {
        if (!candidates[static_cast<std::size_t>(i)].fork_eligible) continue;
        for (int j = i + 1; j < n; ++j) {
            if (!candidates[static_cast<std::size_t>(j)].fork_eligible) continue;
            const int l = shared_fork_prefix_tokens(
                candidates[static_cast<std::size_t>(i)].prompt_ids,
                candidates[static_cast<std::size_t>(j)].prompt_ids);
            shared_fork[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = l;
            shared_fork[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = l;
        }
    }

    std::array<bool, k_max_batch_limit> behind_leader{};
    std::array<int, k_max_batch_limit> next_fork_pos{};
    std::array<int, k_max_batch_limit> peer_count{};

    for (int i = 0; i < n; ++i) {
        const PrefillSlotView& a = candidates[static_cast<std::size_t>(i)];
        if (!a.fork_eligible) continue;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const int l = shared_fork[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            if (l < k_min_shared_prefix_fork_tokens) continue;
            const PrefillSlotView& b = candidates[static_cast<std::size_t>(j)];
            if (a.cur_pos >= l || b.cur_pos >= l) continue;
            if (b.cur_pos > a.cur_pos) {
                behind_leader[static_cast<std::size_t>(i)] = true;
            } else {
                ++peer_count[static_cast<std::size_t>(i)];
                int& nf = next_fork_pos[static_cast<std::size_t>(i)];
                nf = (nf == 0) ? l : std::min(nf, l);
            }
        }
    }

    const auto aged_key = [&](int idx) noexcept {
        const PrefillSlotView& v = candidates[static_cast<std::size_t>(idx)];
        return AgedKey{-v.age_slices, v.remaining_prefill_tokens, v.start_order};
    };
    const auto leader_key = [&](int idx) noexcept {
        const PrefillSlotView& v = candidates[static_cast<std::size_t>(idx)];
        return LeaderKey{-v.cur_pos,
                         next_fork_pos[static_cast<std::size_t>(idx)] - v.cur_pos,
                         -peer_count[static_cast<std::size_t>(idx)],
                         v.remaining_prefill_tokens,
                         -v.age_slices,
                         v.start_order};
    };
    const auto srpf_key = [&](int idx) noexcept {
        const PrefillSlotView& v = candidates[static_cast<std::size_t>(idx)];
        return SrpfKey{v.remaining_prefill_tokens, -v.age_slices, v.start_order};
    };

    int chosen_idx = -1;
    for (int i = 0; i < n; ++i) {
        if (behind_leader[static_cast<std::size_t>(i)] ||
            candidates[static_cast<std::size_t>(i)].age_slices < starvation_slices) {
            continue;
        }
        if (chosen_idx < 0 || aged_key(i) < aged_key(chosen_idx)) chosen_idx = i;
    }

    if (chosen_idx < 0) {
        for (int i = 0; i < n; ++i) {
            if (behind_leader[static_cast<std::size_t>(i)] ||
                peer_count[static_cast<std::size_t>(i)] <= 0) {
                continue;
            }
            if (chosen_idx < 0 || leader_key(i) < leader_key(chosen_idx)) chosen_idx = i;
        }
    }

    if (chosen_idx < 0) {
        for (int i = 0; i < n; ++i) {
            if (behind_leader[static_cast<std::size_t>(i)]) continue;
            if (chosen_idx < 0 || srpf_key(i) < srpf_key(chosen_idx)) chosen_idx = i;
        }
    }

    if (chosen_idx < 0) return plan;

    const PrefillSlotView& leader = candidates[static_cast<std::size_t>(chosen_idx)];
    plan.slot = leader.slot;
    plan.target_fork_pos = next_fork_pos[static_cast<std::size_t>(chosen_idx)];
    for (int i = 0; i < n; ++i) {
        if (i == chosen_idx) continue;
        const PrefillSlotView& other = candidates[static_cast<std::size_t>(i)];
        if (other.slot < 0 || other.slot >= k_max_batch_limit) continue;
        bool shielded = behind_leader[static_cast<std::size_t>(i)];
        if (!shielded) {
            const int l =
                shared_fork[static_cast<std::size_t>(chosen_idx)][static_cast<std::size_t>(i)];
            if (l >= k_min_shared_prefix_fork_tokens && leader.cur_pos < l && other.cur_pos < l &&
                other.cur_pos <= leader.cur_pos) {
                shielded = true;
            }
        }
        plan.age_shielded[static_cast<std::size_t>(other.slot)] = shielded;
    }
    return plan;
}

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, [] {
        models::inkling2::register_family();
        models::qwen4::register_family();
    });
}

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                          bool allow_pruned_unembed, bool enable_spec) {
    models::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.ple_path = resolved.options.ple_path;
    cfg.devices = resolved_devices(resolved.options);
    cfg.parallel = resolved.options.parallel;
    cfg.allreduce = resolved.options.allreduce;
    cfg.vision_disabled = resolved.options.overrides.has_vision.has_value() &&
                          !*resolved.options.overrides.has_vision;
    cfg.model = ModelConfig{};
    cfg.facts = facts;
    cfg.profile = resolved.profile;
    cfg.policy = resolved.weight_policy;
    cfg.max_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.cap_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    cfg.use_pruned_unembed = allow_pruned_unembed;
    cfg.enable_spec = enable_spec;
    cfg.max_batch = resolved.options.max_batch;
    cfg.prefill_slice_tokens = resolved.options.prefill_slice_tokens;
    return cfg;
}

int fit_multi_slot_ctx_or_throw(const gpu::Profile& profile, std::size_t free_vram_bytes,
                                std::size_t margin_bytes, const char* caller,
                                const ModelConfig& model, int num_slots,
                                std::size_t multi_slot_overhead_bytes) {
    if (num_slots <= 1) {
        if (profile.ctx.mode != gpu::CtxMode::auto_fit) return profile.ctx.tokens;
        const int fitted = gpu::fit_ctx(free_vram_bytes, margin_bytes, profile.precision.kv,
                                        profile.ctx.tokens, model);
        if (fitted < k_min_fitted_ctx_tokens) {
            throw std::runtime_error(std::string(caller) +
                                     ": insufficient free VRAM to fit minimum context");
        }
        return fitted;
    }

    const std::size_t after_margin =
        free_vram_bytes > margin_bytes ? (free_vram_bytes - margin_bytes) : 0;
    const std::size_t pool_bytes =
        after_margin > multi_slot_overhead_bytes ? (after_margin - multi_slot_overhead_bytes) : 0;
    const std::size_t per_slot_bytes = pool_bytes / static_cast<std::size_t>(num_slots);
    const int fitted =
        gpu::fit_ctx(per_slot_bytes, 0, profile.precision.kv, profile.ctx.tokens, model);

    if (profile.ctx.mode != gpu::CtxMode::auto_fit) {
        if (fitted < profile.ctx.tokens) {
            throw std::runtime_error(
                std::string(caller) + ": fixed context of " + std::to_string(profile.ctx.tokens) +
                " tokens across " + std::to_string(num_slots) +
                " slots exceeds available VRAM (max fit per slot: " + std::to_string(fitted) +
                " tokens)");
        }
        return profile.ctx.tokens;
    }

    if (fitted < k_min_fitted_ctx_tokens) {
        throw std::runtime_error(std::string(caller) +
                                 ": insufficient free VRAM to fit minimum context across " +
                                 std::to_string(num_slots) + " slots");
    }
    return fitted;
}

ModelConfig fit_model_for_parallel(ModelConfig model, ParallelMode parallel,
                                   std::span<const models::DeviceShare> shares) noexcept {
    if (parallel == ParallelMode::tp && shares.size() > 1 && model.indexer_head_dim > 0) {
        const double share = std::max(shares.front().fraction, 1e-6);
        model.indexer_head_dim *= std::max(1, static_cast<int>(std::lround(1.0 / share)));
    }
    return model;
}

int fit_ctx_or_throw(const gpu::Profile& profile, std::size_t margin_bytes, const char* caller,
                     const ModelConfig& model, std::span<const models::DeviceShare> shares,
                     int num_slots, std::size_t multi_slot_overhead_bytes) {
    if (num_slots <= 1 && profile.ctx.mode != gpu::CtxMode::auto_fit) {
        return profile.ctx.tokens;
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t fit_margin = margin_bytes;
    if (shares.empty()) {
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    } else {
        free_bytes = std::numeric_limits<std::size_t>::max();
        fit_margin = 0;
        for (const models::DeviceShare& s : shares) {
            std::size_t dev_free = 0;
            std::size_t dev_total = 0;
            const cuda::ScopedDevice guard(s.device);
            CUDA_CHECK(cudaMemGetInfo(&dev_free, &dev_total));
            const std::size_t dev_avail = dev_free > margin_bytes ? (dev_free - margin_bytes) : 0;
            const double scaled = static_cast<double>(dev_avail) / std::max(s.fraction, 1e-6);
            free_bytes = std::min(free_bytes, static_cast<std::size_t>(scaled));
        }
    }
    return fit_multi_slot_ctx_or_throw(profile, free_bytes, fit_margin, caller, model, num_slots,
                                       multi_slot_overhead_bytes);
}

SlotPool::SlotPool(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
                   int min_park_tokens)
    : runtime_(runtime),
      drafter_(drafter),
      store_(store),
      min_park_tokens_(std::max(0, min_park_tokens)),
      slots_(static_cast<std::size_t>(std::clamp(runtime.num_slots(), 1, k_max_batch_limit))) {}

int SlotPool::active_slots() const noexcept {
    int active = 0;
    for (const SlotEntry& s : slots_) {
        if (s.busy) ++active;
    }
    return active;
}

int SlotPool::used_ctx_tokens() const noexcept {
    std::size_t busy_max = 0;
    bool any_busy = false;
    std::size_t all_max = 0;
    for (const SlotEntry& s : slots_) {
        all_max = std::max(all_max, s.tokens_in_state.size());
        if (s.busy) {
            any_busy = true;
            busy_max = std::max(busy_max, s.tokens_in_state.size());
        }
    }
    return static_cast<int>(any_busy ? busy_max : all_max);
}

void SlotPool::check_slot(int slot) const {
    SEPPIA_CHECK(slot >= 0 && static_cast<std::size_t>(slot) < slots_.size(),
                 "SlotPool: slot out of range");
}

int SlotPool::slot_used_ctx_tokens(int slot) const {
    check_slot(slot);
    return static_cast<int>(slots_[static_cast<std::size_t>(slot)].tokens_in_state.size());
}

bool SlotPool::is_slot_busy(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].busy;
}

bool SlotPool::is_prefill_completed(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].prefill_completed;
}

bool SlotPool::is_checkpoint_dirty(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].checkpoint_dirty;
}

bool SlotPool::has_checkpoint(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].has_checkpoint;
}

std::span<const int32_t> SlotPool::slot_tokens(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].tokens_in_state;
}

std::span<const int32_t> SlotPool::slot_checkpoint_tokens(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].checkpoint_ids;
}

void SlotPool::park_slot_if_dirty(int slot) {
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    park_checkpoint_if_dirty(store_, runtime_, drafter_, min_park_tokens_, slot, s.has_checkpoint,
                             s.checkpoint_dirty, s.checkpoint_ids, 0);
}

void SlotPool::reset_slot_cold(int slot) {
    runtime_.reset_slot(slot);
    if (drafter_ != nullptr) drafter_->reset_slot(slot, runtime_.stream());
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    s.tokens_in_state.clear();
    s.checkpoint_ids.clear();
    s.has_checkpoint = false;
    s.checkpoint_has_logits = true;
    s.preserve_fork_checkpoint = false;
    s.checkpoint_dirty = false;
    s.drafter_in_step = true;
    s.prefill_completed = false;
}

SlotPool::AcquiredSlot SlotPool::clone_checkpoint_into(int src_slot, int dst_slot, int matched,
                                                       std::size_t prompt_len) {
    const SlotEntry& src = slots_[static_cast<std::size_t>(src_slot)];
    const std::vector<int32_t> cloned_ids = src.checkpoint_ids;
    const bool src_has_logits = src.checkpoint_has_logits;
    runtime_.clone_slot_checkpoint(src_slot, dst_slot, matched);
    if (drafter_ != nullptr) {
        drafter_->clone_checkpoint_slot(src_slot, dst_slot, runtime_.stream());
        drafter_->restore_checkpoint_slot(dst_slot, runtime_.stream());
    }
    SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
    ds.checkpoint_ids = cloned_ids;
    ds.tokens_in_state = ds.checkpoint_ids;
    ds.has_checkpoint = true;
    ds.checkpoint_has_logits = src_has_logits;
    ds.preserve_fork_checkpoint = false;
    ds.checkpoint_dirty = false;
    ds.drafter_in_step = true;
    ds.prefill_completed = src_has_logits && (static_cast<std::size_t>(matched) == prompt_len);
    ds.busy = true;
    ds.last_used_tick = ++tick_;
    return AcquiredSlot{dst_slot, matched, ReuseMode::checkpoint,
                        src_has_logits ? runtime_.slot_checkpoint_logits_dev(dst_slot) : nullptr};
}

SlotPool::AcquiredSlot SlotPool::acquire(std::span<const int32_t> prompt_ids) {
    SEPPIA_CHECK(!prompt_ids.empty(), "SlotPool::acquire: prompt is empty");
    const std::size_t n = prompt_ids.size();

    int empty_idle_slot = -1;
    int lru_idle_slot = -1;
    uint64_t lru_idle_tick = std::numeric_limits<uint64_t>::max();

    int best_idle_slot = -1;
    int best_idle_matched = 0;
    bool best_idle_is_extend = false;
    uint64_t best_idle_tick = 0;

    int best_busy_src = -1;
    int best_busy_matched = 0;

    for (std::size_t i = 0; i < slots_.size(); ++i) {
        const SlotEntry& s = slots_[i];
        const int idx = static_cast<int>(i);
        if (!s.busy) {
            if (empty_idle_slot < 0 && s.tokens_in_state.empty() && !s.has_checkpoint) {
                empty_idle_slot = idx;
            }
            const bool lru_is_preserved =
                lru_idle_slot >= 0 &&
                slots_[static_cast<std::size_t>(lru_idle_slot)].preserve_fork_checkpoint;
            if (lru_idle_slot < 0 || (!s.preserve_fork_checkpoint && lru_is_preserved) ||
                (s.preserve_fork_checkpoint == lru_is_preserved &&
                 s.last_used_tick < lru_idle_tick)) {
                lru_idle_slot = idx;
                lru_idle_tick = s.last_used_tick;
            }

            const bool can_ext = (drafter_ == nullptr || s.drafter_in_step) &&
                                 s.tokens_in_state.size() < n &&
                                 starts_with_tokens(prompt_ids, s.tokens_in_state);
            const bool can_ckpt = !can_ext && s.has_checkpoint &&
                                  (s.checkpoint_has_logits || s.checkpoint_ids.size() < n) &&
                                  starts_with_tokens(prompt_ids, s.checkpoint_ids);
            if (can_ext || can_ckpt) {
                const int matched = static_cast<int>(can_ext ? s.tokens_in_state.size()
                                                             : s.checkpoint_ids.size());
                const bool better =
                    matched > best_idle_matched ||
                    (matched == best_idle_matched && can_ext && !best_idle_is_extend) ||
                    (matched == best_idle_matched && can_ext == best_idle_is_extend &&
                     s.last_used_tick > best_idle_tick);
                if (better) {
                    best_idle_slot = idx;
                    best_idle_matched = matched;
                    best_idle_is_extend = can_ext;
                    best_idle_tick = s.last_used_tick;
                }
            }
        } else if (s.has_checkpoint && (s.checkpoint_has_logits || s.checkpoint_ids.size() < n) &&
                   starts_with_tokens(prompt_ids, s.checkpoint_ids)) {
            const int matched = static_cast<int>(s.checkpoint_ids.size());
            if (matched > best_busy_matched) {
                best_busy_src = idx;
                best_busy_matched = matched;
            }
        }
    }

    if (empty_idle_slot >= 0) lru_idle_slot = empty_idle_slot;
    if (lru_idle_slot < 0) {
        throw std::runtime_error("SlotPool::acquire: no idle slot available");
    }

    const int best_vram_matched = std::max(best_idle_matched, best_busy_matched);
    std::optional<tier::PrefixMatch> parked_match;
    if (store_ != nullptr) {
        const int min_tokens = std::max(min_park_tokens_, best_vram_matched + 1);
        parked_match = store_->find_prefix(prompt_ids, min_tokens);
    }

    if (parked_match.has_value()) {
        const int dst_slot = lru_idle_slot;
        const uint64_t restore_id = parked_match->id;
        const std::shared_ptr<const tier::Meta> meta = store_->meta(restore_id);
        SlotEntry& victim = slots_[static_cast<std::size_t>(dst_slot)];
        park_checkpoint_if_dirty(store_, runtime_, drafter_, min_park_tokens_, dst_slot,
                                 victim.has_checkpoint, victim.checkpoint_dirty,
                                 victim.checkpoint_ids, restore_id);

        if (meta != nullptr && !meta->entry.tokens.empty() && meta->entry.tokens.size() < n) {
            const int matched = static_cast<int>(meta->entry.tokens.size());
            if (drafter_ != nullptr) {
                drafter_->adopt_checkpoint_slot(dst_slot, meta->entry.drafter_context,
                                                runtime_.stream());
            }
            std::vector<DeviceSpan> dst = runtime_.slot_checkpoint_write_spans(dst_slot, matched);
            if (drafter_ != nullptr) {
                const std::vector<DeviceSpan> draft_spans =
                    drafter_->checkpoint_write_spans_slot(dst_slot);
                dst.insert(dst.end(), draft_spans.begin(), draft_spans.end());
            }
            if (store_->restore(restore_id, dst, runtime_.stream())) {
                runtime_.adopt_slot_checkpoint(dst_slot, matched);
                if (drafter_ != nullptr) {
                    drafter_->restore_checkpoint_slot(dst_slot, runtime_.stream());
                }
                SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
                ds.checkpoint_ids = meta->entry.tokens;
                ds.tokens_in_state = ds.checkpoint_ids;
                ds.has_checkpoint = true;
                ds.checkpoint_has_logits = false;
                ds.preserve_fork_checkpoint = false;
                ds.checkpoint_dirty = false;
                ds.drafter_in_step = true;
                ds.prefill_completed = false;
                ds.busy = true;
                ds.last_used_tick = ++tick_;
                return AcquiredSlot{dst_slot, matched, ReuseMode::parked, nullptr};
            }
        }
        perf::state().note(
            "tier_restore_evicted",
            "parked entry evicted under tight budget; falling back to reset + prefill");
        reset_slot_cold(dst_slot);
        SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
        ds.busy = true;
        ds.last_used_tick = ++tick_;
        return AcquiredSlot{dst_slot, 0, ReuseMode::none, nullptr};
    }

    if (best_busy_matched > best_idle_matched) {
        const int dst_slot = lru_idle_slot;
        park_slot_if_dirty(dst_slot);
        return clone_checkpoint_into(best_busy_src, dst_slot, best_busy_matched, n);
    }

    if (best_idle_matched > 0) {
        if (best_idle_is_extend) {
            SlotEntry& s = slots_[static_cast<std::size_t>(best_idle_slot)];
            s.prefill_completed = false;
            s.busy = true;
            s.last_used_tick = ++tick_;
            return AcquiredSlot{best_idle_slot, best_idle_matched, ReuseMode::extend, nullptr};
        }

        const SlotEntry& src = slots_[static_cast<std::size_t>(best_idle_slot)];
        if (slots_.size() > 1 && empty_idle_slot >= 0 && empty_idle_slot != best_idle_slot &&
            src.tokens_in_state.size() > src.checkpoint_ids.size()) {
            return clone_checkpoint_into(best_idle_slot, empty_idle_slot, best_idle_matched, n);
        }

        runtime_.restore_slot_checkpoint(best_idle_slot);
        if (drafter_ != nullptr) {
            drafter_->restore_checkpoint_slot(best_idle_slot, runtime_.stream());
        }
        SlotEntry& s = slots_[static_cast<std::size_t>(best_idle_slot)];
        s.tokens_in_state = s.checkpoint_ids;
        s.drafter_in_step = true;
        s.prefill_completed =
            s.checkpoint_has_logits && (static_cast<std::size_t>(best_idle_matched) == n);
        s.busy = true;
        s.last_used_tick = ++tick_;
        return AcquiredSlot{
            best_idle_slot, best_idle_matched, ReuseMode::checkpoint,
            s.checkpoint_has_logits ? runtime_.slot_checkpoint_logits_dev(best_idle_slot)
                                    : nullptr};
    }

    const int dst_slot = lru_idle_slot;
    park_slot_if_dirty(dst_slot);
    reset_slot_cold(dst_slot);
    SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
    ds.busy = true;
    ds.last_used_tick = ++tick_;
    return AcquiredSlot{dst_slot, 0, ReuseMode::none, nullptr};
}

void SlotPool::save_shared_prefix_checkpoint(int slot, std::span<const int32_t> prefix_ids) {
    check_slot(slot);
    SEPPIA_CHECK(!prefix_ids.empty(), "SlotPool::save_shared_prefix_checkpoint: empty prefix");
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    SEPPIA_CHECK(s.busy, "SlotPool::save_shared_prefix_checkpoint: slot is not busy");

    runtime_.save_slot_checkpoint(slot);
    if (drafter_ != nullptr) drafter_->save_checkpoint_slot(slot, runtime_.stream());

    s.checkpoint_ids.assign(prefix_ids.begin(), prefix_ids.end());
    s.tokens_in_state = s.checkpoint_ids;
    s.has_checkpoint = true;
    s.checkpoint_has_logits = false;
    s.preserve_fork_checkpoint = true;
    s.checkpoint_dirty = true;
    s.drafter_in_step = true;
    s.last_used_tick = ++tick_;
}

void SlotPool::clone_shared_prefix_to_slot(int src_slot, int dst_slot, int prefix_tokens) {
    check_slot(src_slot);
    check_slot(dst_slot);
    SEPPIA_CHECK(src_slot != dst_slot, "SlotPool::clone_shared_prefix_to_slot: identical slots");
    const SlotEntry& src = slots_[static_cast<std::size_t>(src_slot)];
    SlotEntry& dst = slots_[static_cast<std::size_t>(dst_slot)];
    SEPPIA_CHECK(src.has_checkpoint && static_cast<int>(src.checkpoint_ids.size()) == prefix_tokens,
                 "SlotPool::clone_shared_prefix_to_slot: checkpoint length mismatch");
    SEPPIA_CHECK(dst.busy, "SlotPool::clone_shared_prefix_to_slot: dst slot is not busy");

    if (dst.has_checkpoint && dst.checkpoint_dirty &&
        static_cast<int>(dst.checkpoint_ids.size()) >= min_park_tokens_) {
        park_slot_if_dirty(dst_slot);
    }

    const std::vector<int32_t> prefix_ids = src.checkpoint_ids;
    runtime_.clone_slot_checkpoint(src_slot, dst_slot, prefix_tokens);
    if (drafter_ != nullptr) {
        drafter_->clone_checkpoint_slot(src_slot, dst_slot, runtime_.stream());
        drafter_->restore_checkpoint_slot(dst_slot, runtime_.stream());
    }

    dst.checkpoint_ids = prefix_ids;
    dst.tokens_in_state = dst.checkpoint_ids;
    dst.has_checkpoint = true;
    dst.checkpoint_has_logits = false;
    dst.preserve_fork_checkpoint = false;
    dst.checkpoint_dirty = false;
    dst.drafter_in_step = true;
    dst.prefill_completed = false;
    dst.last_used_tick = ++tick_;
}

void SlotPool::note_prefill_complete(int slot, std::span<const int32_t> prompt_ids,
                                     int stable_prefix_tokens) {
    check_slot(slot);
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    if (stable_prefix_tokens > 0 &&
        static_cast<std::size_t>(stable_prefix_tokens) < prompt_ids.size()) {
        s.tokens_in_state.assign(prompt_ids.begin(), prompt_ids.end());
        s.drafter_in_step = true;
        s.prefill_completed = true;
        s.last_used_tick = ++tick_;
        return;
    }
    if (s.preserve_fork_checkpoint && s.has_checkpoint &&
        s.checkpoint_ids.size() < prompt_ids.size() &&
        starts_with_tokens(prompt_ids, s.checkpoint_ids)) {
        bool other_preserves = false;
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            if (static_cast<int>(i) == slot) continue;
            const SlotEntry& other = slots_[i];
            if (other.preserve_fork_checkpoint && other.has_checkpoint &&
                other.checkpoint_ids == s.checkpoint_ids) {
                other_preserves = true;
                break;
            }
        }
        if (!other_preserves) {
            s.tokens_in_state.assign(prompt_ids.begin(), prompt_ids.end());
            s.drafter_in_step = true;
            s.prefill_completed = true;
            s.last_used_tick = ++tick_;
            return;
        }
    }

    runtime_.save_slot_checkpoint(slot);
    if (drafter_ != nullptr) drafter_->save_checkpoint_slot(slot, runtime_.stream());

    s.tokens_in_state.assign(prompt_ids.begin(), prompt_ids.end());
    s.checkpoint_ids = s.tokens_in_state;
    s.has_checkpoint = true;
    s.checkpoint_has_logits = true;
    s.preserve_fork_checkpoint = false;
    s.checkpoint_dirty = true;
    s.drafter_in_step = true;
    s.prefill_completed = true;
    s.last_used_tick = ++tick_;
}

void SlotPool::note_decoded(int slot, std::span<const int32_t> materialized_tokens,
                            bool drafter_synced) {
    check_slot(slot);
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    if (!materialized_tokens.empty()) {
        s.tokens_in_state.insert(s.tokens_in_state.end(), materialized_tokens.begin(),
                                 materialized_tokens.end());
    }
    if (!drafter_synced) s.drafter_in_step = false;
    s.last_used_tick = ++tick_;
}

void SlotPool::release_slot(int slot, bool cancelled) {
    check_slot(slot);
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    if (!s.busy) return;

    if (!s.prefill_completed) {
        (void)cancelled;
        if (s.has_checkpoint) {
            runtime_.restore_slot_checkpoint(slot);
            if (drafter_ != nullptr) drafter_->restore_checkpoint_slot(slot, runtime_.stream());
            s.tokens_in_state = s.checkpoint_ids;
            s.drafter_in_step = true;
        } else {
            reset_slot_cold(slot);
        }
    }
    s.prefill_completed = false;
    s.busy = false;
    s.last_used_tick = ++tick_;
}

void SlotPool::forget_slot(int slot) noexcept {
    if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) return;
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    s.tokens_in_state.clear();
    s.checkpoint_ids.clear();
    s.has_checkpoint = false;
    s.checkpoint_has_logits = true;
    s.preserve_fork_checkpoint = false;
    s.checkpoint_dirty = false;
    s.drafter_in_step = true;
    s.prefill_completed = false;
    s.busy = false;

    if (active_slots() == 0) {
        runtime_.drain_all();
        cuda::drain_teardown(runtime_.stream());
    }
    try {
        runtime_.abort_slot(slot, drafter_);
    } catch (...) {
    }
}

void SlotPool::note_stable_reuse(const Prompt& prompt, int reused_tokens) {
    if (prompt.stable_prefix_tokens > 0 && reused_tokens < prompt.stable_prefix_tokens) {
        perf::state().note(
            "loop_recovery_cold",
            "loop recovery checkpoint shorter than stable prompt prefix; re-prefilling delta");
    }
}

SlotPool::PrefillOutcome SlotPool::prepare_and_prefill(const Prompt& prompt, CancelToken cancel) {
    const std::span<const int32_t> ids = prompt.ids;
    SEPPIA_CHECK(!ids.empty(), "SlotPool::prepare_and_prefill: prompt is empty");
    const AcquiredSlot acq = acquire(ids);
    note_stable_reuse(prompt, acq.reused_tokens);
    const float* last_logits_dev = acq.last_logits_dev;

    if (static_cast<std::size_t>(acq.reused_tokens) < ids.size()) {
        const models::PrefillRequest req{
            .tokens = ids.subspan(static_cast<std::size_t>(acq.reused_tokens)),
            .images = prompt.images,
            .start_pos = acq.reused_tokens,
            .record_taps = drafter_ != nullptr && drafter_->has_taps(),
            .cancel = cancel,
        };
        const models::PrefillResult pre = runtime_.prefill(req, drafter_);
        if (pre.cancelled) {
            release_slot(acq.slot, true);
            return PrefillOutcome{acq.slot, nullptr, acq.reused_tokens, acq.reuse, true};
        }
        last_logits_dev = pre.last_logits_dev;
        note_prefill_complete(acq.slot, ids, prompt.stable_prefix_tokens);
    }

    return PrefillOutcome{acq.slot, last_logits_dev, acq.reused_tokens, acq.reuse, false};
}

}
